"""Autonomous market-intelligence agent (offline and replay modes).

Replay: polls GET /v1/session; for every new OPEN event it runs the tool chain
  FETCH -> VALIDATE -> DRIFT_CHECK -> [RETRAIN_REQUESTED] -> PREDICT | ABSTAIN -> SUBMIT
and, in a background thread when drift/bias is actionable,
  TRAIN -> QUALITY_CHECK -> PROMOTE | REJECT.
Every action is appended to agent_events.jsonl and (replay only) queued for
POST /v1/agent-events by a separate sender thread, so evidence never delays a prediction.

Offline: uses DATASET_PATH only and never constructs an API client.

Agent states (GET /agent/status "state"): STARTING, BOOTSTRAPPING, WAITING, LISTENING,
PROCESSING, SUBMITTING, FINISHED, OFFLINE_IDLE, ERROR.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from nvda import policy
from nvda.client import ApiResponse, MarketClient, parse_utc, utc_iso
from nvda.config import Settings, load_settings
from nvda.data import load_csv, make_labels, snapshot_sha256, to_frame, validate_bars
from nvda.drift import data_drift, extreme_feature_z, performance_drift
from nvda.features import latest_feature_row
from nvda.model import Registry, train_and_gate
from nvda.store import HistoryStore, JsonlLog, StateStore, archive_snapshot

log = logging.getLogger("nvda.agent")

PERMANENT = {401, 403, 409, 413, 422}
MAX_EVIDENCE_BYTES = 60_000


class AgentHooks:
    """Metric hooks (bound to Prometheus by the API service). Default: no-op."""

    def prediction(self, status: str) -> None: ...
    def latency(self, seconds: float) -> None: ...
    def validation_failures(self, n: int) -> None: ...
    def drift(self, detected: bool) -> None: ...
    def retrain(self, outcome: str) -> None: ...
    def submission_failure(self) -> None: ...
    def evidence_failure(self) -> None: ...
    def model_loaded(self, version: str | None) -> None: ...
    def event_seen(self, phase: str) -> None: ...


def jsonable(x: Any) -> Any:
    """Make details JSON-safe (numpy scalars, NaN/inf -> None, tuples -> lists)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return f if math.isfinite(f) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def baseline_probability(df) -> float:
    """Instructor's causal baseline: UP fraction of the last <=60 visible labels, clipped."""
    y = make_labels(df).dropna().tail(policy.BASELINE_WINDOW)
    if not len(y):
        return 0.5
    return float(np.clip(y.mean(), *policy.BASELINE_CLIP))


class Agent:
    def __init__(self, settings: Settings, client: MarketClient | None = None,
                 hooks: AgentHooks | None = None):
        self.s = settings
        ev = Path(settings.evidence_path)
        ev.mkdir(parents=True, exist_ok=True)
        self.ev = ev
        self.session_key = settings.session_id if settings.replay else "offline"
        self.registry = Registry(settings.model_dir)
        self.state = StateStore(ev, self.session_key)
        self.history = HistoryStore(ev, self.session_key)
        self.pred_log = JsonlLog(ev / "predictions.jsonl")
        self.event_log = JsonlLog(ev / "agent_events.jsonl")
        self.receipt_log = JsonlLog(ev / "agent_receipts.jsonl")
        # offline mode never builds a client: it cannot contact the central API
        self.client = (client or MarketClient(settings.market_api_url, settings.market_api_token)) \
            if settings.replay else None
        self.hooks = hooks or AgentHooks()
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self._evidence_wake = threading.Event()
        self.train_thread: threading.Thread | None = None
        self.sender_thread: threading.Thread | None = None
        self.bundle = None
        self.manifest: dict[str, Any] | None = None
        self.evidence_deadline: float | None = None
        last = None
        for sub in self.state.get("submissions", {}).values():
            last = sub.get("payload") or last
        self.latest_prediction: dict[str, Any] | None = last
        self.status: dict[str, Any] = {
            "roll_no": settings.roll_no, "last_event_id": None, "state": "STARTING", "last_action": None,
            "model_version": None, "drift_detected": bool(self.state.get("drift_detected")),
            "last_receipt_id": None, "mode": settings.data_mode, "phase": None,
            "session_id": self.session_key, "training": False, "last_error": None,
            "events_processed": len(self.state.get("events_processed", [])), "updated_utc": utc_iso(),
            "drift_statistic": None, "matured_predictions": None, "matured_model_brier": None,
            "matured_baseline_brier": None,
        }

    # ================================================================== status / model
    def _set(self, **kw: Any) -> None:
        with self.lock:
            self.status.update(kw, updated_utc=utc_iso())

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.status)

    def ready(self) -> bool:
        return self.bundle is not None

    def reload_model(self) -> None:
        loaded = self.registry.load_current()   # hash-verified; rolls back if corrupt
        with self.lock:
            self.bundle, self.manifest = loaded if loaded else (None, None)
            self.status["model_version"] = self.manifest["model_version"] if self.manifest else None
        self.hooks.model_loaded(self.status["model_version"])

    def maybe_reload(self) -> None:
        """Pick up a model promoted outside this process (e.g. `make train`) or a fallback."""
        cur = self.registry.current()
        if (cur or {}).get("model_version") != self.model_version and not self.status.get("training"):
            old = self.model_version
            self.reload_model()
            log.info("serving model reloaded: %s -> %s", old, self.model_version)

    @property
    def model_version(self) -> str | None:
        return self.manifest["model_version"] if self.manifest else None

    # ================================================================== evidence
    def record(self, action: str, outcome: str, event_id: str | None, details: dict[str, Any],
               central: bool = True) -> str:
        """Local trace (always) + central evidence outbox (replay only)."""
        ts = utc_iso()
        details = jsonable(details)
        evidence_id = self.state.next_evidence_id(f"{event_id or 'session'}-{action.lower()}")
        rec = {"timestamp_utc": ts, "roll_no": self.s.roll_no, "session_id": self.session_key,
               "event_id": event_id, "action": action, "outcome": outcome,
               "model_version": self.model_version, "details": details, "evidence_id": evidence_id}
        self.event_log.append(rec)
        self._set(last_action=action)
        log.info("%s %s %s", event_id or "-", action, outcome)
        if self.s.replay and central:
            payload = {"schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": self.s.session_id,
                       "event_id": event_id, "evidence_id": evidence_id, "timestamp_utc": ts,
                       "action": action, "outcome": outcome, "model_version": self.model_version,
                       "details": details}
            if len(MarketClient.serialize(payload)) > MAX_EVIDENCE_BYTES:
                payload["details"] = {"truncated": True, "keys": sorted(details)[:50],
                                      "local_ref": f"agent_events.jsonl#{evidence_id}"}

            def put(d: dict) -> None:
                d["evidence"][evidence_id] = {"payload": payload, "status": "PENDING", "receipt": None,
                                              "attempts": 0}
            self.state.update(put)
            self._evidence_wake.set()
        return evidence_id

    def _deliver_evidence_once(self) -> int:
        """Send pending evidence; returns how many remain pending."""
        items = self.state.get("evidence", {})
        pending = [(k, v) for k, v in items.items() if v["status"] == "PENDING"]
        for eid, item in pending:
            if self.stop_event.is_set():
                break

            def on_attempt(n: int, resp: ApiResponse, eid=eid, item=item) -> None:
                ok = resp.status in (200, 201)
                self.receipt_log.append({
                    "timestamp_utc": utc_iso(), "evidence_id": eid, "attempt_no": item["attempts"] + n,
                    "payload": item["payload"], "http_status": resp.status,
                    "receipt": resp.body if ok else None, "error": None if ok else resp.error})
                if not ok:
                    self.hooks.evidence_failure()

            limit = self.client.server_now() + 20
            if self.evidence_deadline:
                limit = min(limit, self.evidence_deadline)
            resp = self.client.post_agent_event(item["payload"], limit, on_attempt)

            def save(d: dict, eid=eid, resp=resp) -> None:
                it = d["evidence"][eid]
                it["attempts"] += 1
                if resp.status in (200, 201):
                    it["status"], it["receipt"] = "ACCEPTED", resp.body
                elif resp.status in PERMANENT:
                    it["status"], it["error"] = f"REJECTED_{resp.status}", resp.error
            self.state.update(save)
            if resp.status is None or resp.status not in (200, 201) and resp.status not in PERMANENT:
                break   # transient: back off, keep order
        return sum(1 for v in self.state.get("evidence", {}).values() if v["status"] == "PENDING")

    def _sender_loop(self) -> None:
        while not self.stop_event.is_set():
            self._evidence_wake.wait(2.0)
            self._evidence_wake.clear()
            try:
                remaining = self._deliver_evidence_once()
            except Exception as exc:  # never kill the sender
                log.warning("evidence sender error: %s", type(exc).__name__)
                remaining = 1
            if self.state.get("finished") and (remaining == 0 or (
                    self.evidence_deadline and self.client.server_now() > self.evidence_deadline)):
                log.info("evidence delivery complete (%d pending at stop)", remaining)
                return
            if remaining:
                self.stop_event.wait(2.0)

    # ================================================================== training
    def _train(self, df, trigger: dict[str, Any], event_id: str | None, data_sha: str | None) -> str:
        """Train -> gate -> promote/reject on visible validated data; records everything."""
        self._set(training=True)
        t0 = time.time()
        old = self.manifest
        if self.s.replay and trigger.get("type") != "bootstrap":
            data_version = f"replay:{self.s.session_id}:{event_id or 'warmup'}:through-{df['date'].iloc[-1]}"
        else:
            data_version = trigger.get("data_version", "dev-csv")
        try:
            out = train_and_gate(df, self.registry, data_sha, data_version, trigger=trigger,
                                 mlflow_uri=self.s.mlflow_tracking_uri)
        except Exception as exc:
            self.record("TRAIN", "FAILED", event_id, {"trigger": trigger, "error": f"{type(exc).__name__}: {exc}"[:300]})
            self.hooks.retrain("failed")
            self._set(training=False)
            return "failed"
        label_cutoff = str(df["date"].iloc[-1]) if len(df) else None
        if out.decision == "blocked":
            self.record("TRAIN", "BLOCKED", event_id, {
                "trigger": trigger, "reason": out.reason, "data_version": data_version,
                "label_cutoff": label_cutoff, "visible_valid_rows": len(df),
                "will_resume": "automatically when enough labeled rows are visible"})
            self.state.update(lambda d: d.__setitem__("pending_retrain", trigger | {"event_id": event_id}))
            self.hooks.retrain("blocked")
            self._set(training=False)
            return "blocked"
        m = out.manifest or {}
        vm = m.get("validation_metrics", {})
        self.record("TRAIN", "COMPLETED", event_id, {
            "trigger": trigger, "trigger_evidence_id": trigger.get("evidence_id"),
            "data_version": data_version, "data_sha256": data_sha, "label_cutoff": label_cutoff,
            "candidate_version": out.model_version, "family": m.get("family"),
            "train_rows": m.get("train_rows"), "holdout": m.get("holdout"),
            "mlflow_run_id": out.mlflow_run_id, "duration_s": round(time.time() - t0, 2)})
        self.record("QUALITY_CHECK", "PASS" if out.decision == "promoted" else "FAIL", event_id, {
            "candidate_version": out.model_version, "incumbent_version": m.get("incumbent_version"),
            "candidate": vm.get("candidate"), "baseline": vm.get("baseline"), "incumbent": vm.get("incumbent"),
            "gate": out.gate, "criteria": {
                "max_brier_vs_baseline": policy.GATE_MAX_BRIER_VS_BASELINE,
                "max_brier_vs_incumbent": policy.GATE_MAX_BRIER_VS_INCUMBENT,
                "max_abs_logit": policy.GATE_MAX_ABS_LOGIT, "min_train_rows": policy.MIN_TRAIN_ROWS}})
        if out.decision == "promoted":
            self.reload_model()
            serving = self.manifest or {}
            self.record("PROMOTE", "SERVING", event_id, {
                "old_version": old["model_version"] if old else None,
                "old_sha256": old["model_sha256"] if old else None,
                "new_version": out.model_version, "new_sha256": m.get("model_sha256"),
                "serving_version_after_reload": serving.get("model_version"),
                "serving_hash_verified": serving.get("model_sha256") == m.get("model_sha256"),
                "trained_through": m.get("trained_through"), "mlflow_run_id": out.mlflow_run_id})
        else:
            self.record("REJECT", "INCUMBENT_KEPT", event_id, {
                "candidate_version": out.model_version, "reason": out.reason,
                "serving_version": out.serving_version, "mlflow_run_id": out.mlflow_run_id})
        self.state.update(lambda d: d.__setitem__("pending_retrain", None))
        self.hooks.retrain(out.decision)
        self._set(training=False)
        return out.decision

    def start_training(self, df, trigger: dict[str, Any], event_id: str | None, data_sha: str | None,
                       background: bool = True) -> None:
        if self.train_thread and self.train_thread.is_alive():
            # one training run at a time; keep the trigger so it resumes afterwards
            self.state.update(lambda d: d.__setitem__("pending_retrain", trigger | {"event_id": event_id}))
            return
        if not background:
            self._train(df, trigger, event_id, data_sha)
            return
        self.train_thread = threading.Thread(target=self._train, args=(df, trigger, event_id, data_sha),
                                             daemon=True, name="retrain")
        self.train_thread.start()

    def manual_retrain(self) -> dict[str, Any]:
        """Operator-requested retrain on currently visible data; same gate as drift retrains."""
        if self.train_thread and self.train_thread.is_alive():
            return {"started": False, "message": "a training run is already in progress"}
        if self.s.replay:
            bars = self.history.ordered()
            source = f"visible replay history ({self.s.session_id})"
        else:
            bars = load_csv(self.s.dataset_path)
            source = "DATASET_PATH (local CSV)"
        if not bars:
            return {"started": False, "message": "no visible data yet"}
        report = validate_bars(bars)
        df = to_frame(report.valid)
        sha = snapshot_sha256(bars)
        trigger = {"type": "manual", "reason": "operator console request", "source": source}
        if not self.s.replay:
            from nvda.train import dvc_label
            trigger["data_version"] = dvc_label(Path(self.s.dataset_path))
        rid = self.record("RETRAIN_REQUESTED", "MANUAL", None, trigger | {"visible_valid_rows": len(df)})
        self.start_training(df, trigger | {"evidence_id": rid}, None, sha)
        return {"started": True, "message": f"training started on {len(df)} valid rows from {source}",
                "evidence_id": rid}

    def bootstrap(self) -> None:
        """Load the serving model; if none exists, train one from the development CSV."""
        self._set(state="STARTING")
        self.reload_model()
        if self.bundle is not None:
            return
        self._set(state="BOOTSTRAPPING")
        try:
            bars = load_csv(self.s.dataset_path)
        except Exception as exc:
            self.record("ERROR", "BOOTSTRAP_DATA_UNAVAILABLE", None, {"error": type(exc).__name__})
            return
        report = validate_bars(bars)
        from nvda.train import dvc_label
        self._train(to_frame(report.valid), {"type": "bootstrap", "reason": "no serving model",
                                             "data_version": dvc_label(Path(self.s.dataset_path))},
                    None, snapshot_sha256(bars))

    # ================================================================== decision tools
    def check_drift(self, df, event_id: str | None, auto_retrain: bool, data_sha: str | None) -> dict[str, Any]:
        trained_through = self.manifest["trained_through"] if self.manifest else None
        dd = data_drift(df, trained_through)
        matured = [x for x in sorted(self.state.get("ledger", {}).values(), key=lambda e: e["as_of"])
                   if x.get("y") is not None]
        pd_ = performance_drift(matured)
        detected = bool(dd["detected"] or pd_["detected"])
        processed = len(self.state.get("events_processed", []))
        last = self.state.get("last_retrain_event_index")
        cooldown_ok = last is None or processed - last >= policy.RETRAIN_COOLDOWN_EVENTS
        actionable = detected and cooldown_ok and auto_retrain
        details = {"data": dd, "performance": pd_, "statistic": dd.get("statistic"),
                   "threshold": policy.CUSUM_H, "window": policy.DRIFT_RECENT_WINDOW,
                   "actionable": actionable, "cooldown_events": policy.RETRAIN_COOLDOWN_EVENTS,
                   "events_since_last_retrain": None if last is None else processed - last}
        ev_id = self.record("DRIFT_CHECK", "DETECTED" if detected else dd["status"] if dd["status"] != "OK" else "OK",
                            event_id, details)
        self.state.update(lambda d: d.__setitem__("drift_detected", detected))
        self._set(drift_detected=detected, drift_statistic=dd.get("statistic"),
                  matured_predictions=pd_.get("matured"), matured_model_brier=pd_.get("model_brier"),
                  matured_baseline_brier=pd_.get("baseline_brier"))
        self.hooks.drift(detected)
        if actionable:
            trigger = {"type": "drift", "evidence_id": ev_id, "drifted_signals": dd.get("drifted_signals"),
                       "data_statistic": dd.get("statistic"), "perf_detected": pd_.get("perf_detected"),
                       "bias_detected": pd_.get("bias_detected"), "as_of": str(df["date"].iloc[-1])}
            self.record("RETRAIN_REQUESTED", "REQUESTED", event_id, {
                "trigger_evidence_id": ev_id, "trigger": trigger,
                "label_cutoff": str(df["date"].iloc[-1]), "visible_valid_rows": len(df),
                "required_labeled_rows": policy.MIN_TRAIN_ROWS + policy.HOLDOUT_SIZE})
            self.state.update(lambda d: d.__setitem__("last_retrain_event_index", processed))
            self.start_training(df.copy(), trigger, event_id, data_sha)
        elif auto_retrain and self.state.get("pending_retrain") and not (self.train_thread and self.train_thread.is_alive()):
            trigger = self.state.get("pending_retrain") | {"resumed_at_as_of": str(df["date"].iloc[-1])}
            self.record("RETRAIN_REQUESTED", "RESUMED", event_id, {
                "trigger_evidence_id": trigger.get("evidence_id"), "trigger": trigger,
                "label_cutoff": str(df["date"].iloc[-1]), "visible_valid_rows": len(df)})
            self.start_training(df.copy(), trigger, event_id, data_sha)
        return {"detected": detected, "evidence_id": ev_id}

    def decide(self, df, as_of: str | None, as_of_valid: bool, event_id: str | None,
               target_date: str | None, data_sha: str | None, drift_detected: bool) -> dict[str, Any]:
        """Build the prediction envelope (PREDICTED or a justified ABSTAINED)."""
        with self.lock:
            bundle, man = self.bundle, self.manifest
        env = {"schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": self.session_key,
               "event_id": event_id, "symbol": "NVDA", "as_of": as_of, "target_date": target_date,
               "status": "ABSTAINED", "direction": None, "probability_up": None,
               "model_version": man["model_version"] if man else None,
               "model_sha256": man["model_sha256"] if man else None,
               "trained_through": man["trained_through"] if man else None,
               "data_sha256": data_sha, "drift_detected": bool(drift_detected), "reason_code": None}
        info: dict[str, Any] = {}
        if not as_of_valid or data_sha is None:
            env["reason_code"] = "INVALID_DATA"
        elif bundle is None:
            env["reason_code"] = "MODEL_UNAVAILABLE"
        elif man["trained_through"] > as_of:
            env["reason_code"] = "MODEL_UNAVAILABLE"     # never serve a model that saw later data
            info["why"] = "serving model trained_through is after as_of"
        else:
            row = latest_feature_row(df) if len(df) and str(df["date"].iloc[-1]) == as_of else None
            if row is None:
                env["reason_code"] = "INSUFFICIENT_DATA"
            else:
                z = extreme_feature_z(df, man["trained_through"])
                info["extreme_feature"] = z
                p = float(bundle.predict_proba(row)[0])
                if z.get("unsafe"):
                    env["reason_code"] = "DRIFT_UNSAFE"
                elif not math.isfinite(p):
                    env["reason_code"] = "MODEL_UNAVAILABLE"
                else:
                    p = round(min(1.0, max(0.0, p)), 6)
                    env.update(status="PREDICTED", probability_up=p, direction="UP" if p > 0.5 else "DOWN",
                               reason_code="OK")
                    info["baseline_p"] = round(baseline_probability(df), 6)
        if env["status"] == "ABSTAINED":
            env["model_version"] = env["model_version"] if bundle is not None else None
        return env | {"_info": info}

    # ================================================================== submission
    def submit(self, env: dict[str, Any], deadline: float | None) -> ApiResponse | None:
        """Persist the exact envelope, then POST it (identical bytes on every retry)."""
        eid = env["event_id"]
        if self.state.get("submissions", {}).get(eid, {}).get("status") == "ACCEPTED":
            return None

        def persist(d: dict) -> None:
            cur = d["submissions"].get(eid)
            if cur is None:
                d["submissions"][eid] = {"payload": env, "status": "PENDING", "receipt": None,
                                         "attempts": 0, "http_status": None, "error": None,
                                         "deadline_utc": utc_iso(deadline) if deadline else None}
        self.state.update(persist)
        payload = self.state.get("submissions")[eid]["payload"]   # never a different payload
        self._set(state="SUBMITTING")
        base_attempts = self.state.get("submissions")[eid]["attempts"]

        def on_attempt(n: int, resp: ApiResponse) -> None:
            ok = resp.status in (200, 201)
            self.pred_log.append({
                "timestamp_utc": utc_iso(), "roll_no": self.s.roll_no, "session_id": self.s.session_id,
                "event_id": eid, "attempt_no": base_attempts + n, "payload": payload,
                "http_status": resp.status, "receipt": resp.body if ok else None,
                "error": None if ok else (resp.error or "unexpected response")})
            self.state.update(lambda d: d["submissions"][eid].__setitem__("attempts", base_attempts + n))
            if not ok:
                self.hooks.submission_failure()

        resp = self.client.post_prediction(payload, deadline, on_attempt)
        accepted = resp.status in (200, 201) and isinstance(resp.body, dict) and resp.body.get("receipt_id")

        def save(d: dict) -> None:
            s = d["submissions"][eid]
            s["http_status"] = resp.status
            if accepted:
                s["status"], s["receipt"], s["error"] = "ACCEPTED", resp.body, None
            elif resp.status in PERMANENT:
                s["status"], s["error"] = f"REJECTED_{resp.status}", resp.error
            else:
                s["status"], s["error"] = "PENDING", resp.error
        self.state.update(save)
        if accepted:
            self.hooks.prediction(payload["status"])
            self._set(last_receipt_id=resp.body["receipt_id"])
        self.record("SUBMIT", "ACCEPTED" if accepted else f"FAILED_{resp.status}", eid, {
            "http_status": resp.status, "receipt": resp.body if accepted else None,
            "error": None if accepted else resp.error, "status": payload["status"],
            "attempts": self.state.get("submissions")[eid]["attempts"]})
        return resp

    # ================================================================== replay
    def _fetch(self, event_id: str | None, deadline: float | None, tag: str) -> tuple[list | None, str | None, dict]:
        resp = self.client.get_bars(self.s.bars_limit, deadline)
        if resp.status != 200 or not isinstance(resp.body, dict):
            self.record("FETCH", f"FAILED_{resp.status}", event_id, {"error": resp.error, "limit": self.s.bars_limit})
            return None, None, {}
        archive = archive_snapshot(self.ev, self.s.session_id, tag, resp.raw)
        bars = resp.body.get("bars")
        return bars, archive, resp.body

    def warm_up(self, sess: dict[str, Any]) -> None:
        if self.state.get("warmed_up"):
            return
        bars, archive, body = self._fetch(None, None, "warmup")
        if bars is None:
            return
        if body.get("session_id") != self.s.session_id:
            self.record("FETCH", "IDENTITY_MISMATCH", None, {"received_session_id": body.get("session_id")})
            return
        sha = snapshot_sha256(bars) if isinstance(bars, list) else None
        self.record("FETCH", "OK", None, {"kind": "warm-up", "rows": len(bars) if isinstance(bars, list) else None,
                                          "data_sha256": sha, "archive": archive})
        merge = self.history.merge(bars if isinstance(bars, list) else [])
        rep = merge["report"]
        if rep.n_invalid:
            self.hooks.validation_failures(rep.n_invalid)
        self.record("VALIDATE", "PASS" if rep.ok else "FAIL", None, rep.summary() | {
            "history_rows": merge["history_rows"]})
        df = to_frame(self.history.ordered())
        if self.manifest and len(df) and self.manifest["trained_through"] > str(df["date"].iloc[-1]):
            trig = {"type": "model_trained_beyond_visible_data",
                    "serving_trained_through": self.manifest["trained_through"]}
            self.record("RETRAIN_REQUESTED", "REQUESTED", None, {"trigger": trig, "label_cutoff": str(df["date"].iloc[-1])})
            self.start_training(df, trig, None, sha)
        self.state.update(lambda d: d.__setitem__("warmed_up", True))

    def settle_labels(self) -> int:
        bars = self.history.bars

        def fn(d: dict) -> int:
            n = 0
            for e in d["ledger"].values():
                a, t = bars.get(e["as_of"]), bars.get(e["target_date"])
                if a and t:
                    y = 1.0 if t["close"] > a["close"] else 0.0
                    if e.get("y") is None:
                        n += 1
                        e["matured_utc"] = utc_iso()
                    e["y"] = y
            return n
        return self.state.update(fn)

    def process_event(self, sess: dict[str, Any]) -> str:
        """One decision for one OPEN event. Returns 'done', 'repoll' or 'retry'."""
        eid, as_of, target = sess["event_id"], sess["as_of"], sess["next_session"]
        deadline = parse_utc(sess.get("deadline_utc"))
        t0 = time.perf_counter()
        self._set(state="PROCESSING", last_event_id=eid, phase="OPEN")
        bars, archive, body = self._fetch(eid, (deadline - 5) if deadline else None, eid)
        if bars is None:
            if deadline and self.client.server_now() > deadline - 10:
                env = self.decide(to_frame([]), as_of, False, eid, target, None, False)
                self._decision(env, eid, deadline, t0, {"why": "snapshot unavailable before deadline"})
                return "done"
            return "retry"
        if (body.get("session_id"), body.get("event_id"), body.get("as_of")) != (self.s.session_id, eid, as_of):
            self.record("FETCH", "EVENT_MISMATCH", eid, {
                "expected": {"event_id": eid, "as_of": as_of},
                "received": {"session_id": body.get("session_id"), "event_id": body.get("event_id"),
                             "as_of": body.get("as_of")}, "archive": archive, "action": "discarded; re-polling"})
            return "repoll"
        is_list = isinstance(bars, list)
        sha = snapshot_sha256(bars) if is_list else None
        self.record("FETCH", "OK", eid, {"rows": len(bars) if is_list else None, "data_sha256": sha,
                                         "archive": archive, "as_of": as_of, "limit": self.s.bars_limit})
        merge = self.history.merge(bars if is_list else [])
        rep = merge["report"]
        valid_dates = {b["date"] for b in rep.valid}
        as_of_valid = is_list and as_of in valid_dates and as_of not in rep.duplicate_dates
        if rep.n_invalid:
            self.hooks.validation_failures(rep.n_invalid)
        self.record("VALIDATE", "PASS" if rep.ok and as_of_valid else "FAIL", eid, rep.summary() | {
            "as_of_valid": as_of_valid, "repaired_dates": merge["repaired_dates"],
            "removed_dates": merge["removed_dates"], "history_rows": merge["history_rows"]})
        self.settle_labels()
        df = to_frame(self.history.ordered(until=as_of))
        drift = self.check_drift(df, eid, auto_retrain=True, data_sha=sha)
        env = self.decide(df, as_of, as_of_valid, eid, target, sha, drift["detected"])
        self._decision(env, eid, deadline, t0, {})
        return "done"

    def _decision(self, env: dict[str, Any], eid: str, deadline: float | None, t0: float,
                  extra: dict[str, Any]) -> None:
        info = env.pop("_info", {}) | extra
        if env["status"] == "PREDICTED":
            self.record("PREDICT", "PREDICTED", eid, {"probability_up": env["probability_up"],
                                                     "direction": env["direction"], **info})
            ledger = {"as_of": env["as_of"], "target_date": env["target_date"],
                      "probability_up": env["probability_up"], "baseline_p": info.get("baseline_p", 0.5),
                      "model_version": env["model_version"], "y": None}
            self.state.update(lambda d: d["ledger"].__setitem__(eid, ledger))
        else:
            self.record("ABSTAIN", env["reason_code"], eid, {"reason_code": env["reason_code"], **info})
        with self.lock:
            self.latest_prediction = env
        self.state.update(lambda d: d["events_processed"].append(eid) if eid not in d["events_processed"] else None)
        self._set(events_processed=len(self.state.get("events_processed", [])))
        self.submit(env, deadline)
        self.hooks.latency(time.perf_counter() - t0)
        self._set(state="LISTENING")

    def handle_open(self, sess: dict[str, Any]) -> str:
        eid = sess["event_id"]
        sub = self.state.get("submissions", {}).get(eid)
        if sub and sub["status"] == "ACCEPTED":
            self._set(state="LISTENING")
            return "done"
        if sub and sub["status"] == "PENDING":
            # restart or transient failure: resend the SAME persisted payload, never a new forecast
            self.submit(sub["payload"], parse_utc(sess.get("deadline_utc")))
            return "done"
        if sub:  # permanently rejected (401/403/409/422): do not blindly retry
            return "done"
        return self.process_event(sess)

    def handle_closed(self, sess: dict[str, Any]) -> None:
        eid = sess.get("event_id")
        sub = self.state.get("submissions", {}).get(eid) if eid else None
        if sub and sub["status"] == "PENDING":
            # identical retry may recover the original receipt; no new submission is created
            self.submit(sub["payload"], self.client.server_now() + 10)
        self._set(state="LISTENING")

    def handle_finished(self, sess: dict[str, Any]) -> None:
        self.evidence_deadline = parse_utc(sess.get("evidence_deadline_utc"))
        if not self.state.get("finished"):
            bars, archive, body = self._fetch(None, None, "final")
            if bars is not None and isinstance(bars, list):
                merge = self.history.merge(bars)
                newly = self.settle_labels()
                matured = [x for x in self.state.get("ledger", {}).values() if x.get("y") is not None]
                perf = performance_drift(sorted(matured, key=lambda e: e["as_of"]))
                self._set(matured_predictions=perf.get("matured"), matured_model_brier=perf.get("model_brier"),
                          matured_baseline_brier=perf.get("baseline_brier"))
                self.record("FETCH", "OK", None, {"kind": "final", "rows": len(bars), "archive": archive,
                                                  "data_sha256": snapshot_sha256(bars)})
                self.record("VALIDATE", "PASS" if merge["report"].ok else "FAIL", None,
                            merge["report"].summary() | {"newly_matured": newly})
                self.record("DRIFT_CHECK", perf["status"], None, {"performance": perf, "final": True,
                                                                  "matured": len(matured)})
            self.state.update(lambda d: d.__setitem__("finished", True))
            self._evidence_wake.set()
        self._set(state="FINISHED", phase="FINISHED")

    def run_replay(self) -> None:
        self.bootstrap()
        self.sender_thread = threading.Thread(target=self._sender_loop, daemon=True, name="evidence-sender")
        self.sender_thread.start()
        while not self.stop_event.is_set():
            wait = self.s.poll_seconds
            try:
                resp = self.client.get_session()
                if resp.status != 200 or not isinstance(resp.body, dict):
                    self._set(state="ERROR", last_error=f"session http={resp.status} {resp.error or ''}"[:200])
                    if resp.status in (401, 403):
                        self.record("ERROR", f"AUTH_{resp.status}", None, {"error": resp.error,
                                    "action": "check MARKET_API_TOKEN / SESSION_ID"}, central=False)
                        wait = max(wait, 30)
                    self.stop_event.wait(wait)
                    continue
                sess = resp.body
                wait = float(sess.get("poll_seconds") or self.s.poll_seconds)
                self.maybe_reload()
                if sess.get("session_id") != self.s.session_id:
                    self._set(state="ERROR", last_error="session_id mismatch")
                    self.stop_event.wait(wait)
                    continue
                phase = sess.get("phase")
                self._set(phase=phase)
                self.hooks.event_seen(phase or "UNKNOWN")
                if phase == "WAITING":
                    self._set(state="WAITING")
                    self.warm_up(sess)
                elif phase == "OPEN" and sess.get("event_id"):
                    if self.handle_open(sess) == "repoll":
                        wait = 0.5
                elif phase == "CLOSED":
                    self.handle_closed(sess)
                elif phase == "FINISHED":
                    self.handle_finished(sess)
                    break   # stop prediction polling; evidence sender continues until cutoff
            except Exception as exc:   # keep listening; record the failure
                self._set(state="ERROR", last_error=f"{type(exc).__name__}: {exc}"[:200])
                try:
                    self.record("ERROR", type(exc).__name__, self.status.get("last_event_id"),
                                {"error": str(exc)[:300]})
                except Exception:
                    pass
                log.exception("agent loop error")
            self.stop_event.wait(wait)
        if self.sender_thread:
            self.sender_thread.join()

    # ================================================================== offline
    def offline_cycle(self) -> None:
        self._set(state="PROCESSING")
        t0 = time.perf_counter()
        bars = load_csv(self.s.dataset_path)
        sha = snapshot_sha256(bars)
        self.record("FETCH", "OK", None, {"source": "DATASET_PATH (local CSV)", "rows": len(bars),
                                          "data_sha256": sha})
        rep = validate_bars(bars)
        if rep.n_invalid:
            self.hooks.validation_failures(rep.n_invalid)
        self.record("VALIDATE", "PASS" if rep.ok else "FAIL", None, rep.summary())
        df = to_frame(rep.valid)
        as_of = str(df["date"].iloc[-1]) if len(df) else None
        drift = self.check_drift(df, None, auto_retrain=True, data_sha=sha)
        # offline: the next trading date is not known (never computed by adding a day)
        env = self.decide(df, as_of, as_of is not None, None, None, sha, drift["detected"])
        info = env.pop("_info", {})
        self.record("PREDICT" if env["status"] == "PREDICTED" else "ABSTAIN",
                    env["status"] if env["status"] == "PREDICTED" else env["reason_code"], None,
                    {"probability_up": env["probability_up"], "local_only": True, **info})
        with self.lock:
            self.latest_prediction = env
        self.hooks.prediction(env["status"])
        self.hooks.latency(time.perf_counter() - t0)
        self._set(state="OFFLINE_IDLE")

    def run_offline(self) -> None:
        self.bootstrap()
        last_mtime = None
        while not self.stop_event.is_set():
            try:
                mtime = Path(self.s.dataset_path).stat().st_mtime
                reloaded_from = self.model_version
                self.maybe_reload()
                if mtime != last_mtime or self.model_version != reloaded_from:
                    self.offline_cycle()
                    last_mtime = mtime
            except Exception as exc:
                self._set(state="ERROR", last_error=f"{type(exc).__name__}: {exc}"[:200])
                log.exception("offline cycle error")
            self.stop_event.wait(self.s.poll_seconds)  # cheap: re-decides only on data or model change

    def run(self) -> None:
        (self.run_replay if self.s.replay else self.run_offline)()

    def stop(self) -> None:
        self.stop_event.set()
        self._evidence_wake.set()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    s = load_settings()
    log.info("starting agent: %s", s.public())
    agent = Agent(s)
    try:
        agent.run()
    except KeyboardInterrupt:
        agent.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
