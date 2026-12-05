"""Student-built mock of the instructor market API (development and tests only).

    uvicorn nvda.mock_server:app --port 9000      (or: python -m nvda.mock_server)

Implements the documented contract: GET /v1/session, GET /v1/bars, POST /v1/predictions,
POST /v1/agent-events, bearer auth, idempotent receipts (201/200/409), 422 schema checks,
deadlines, WAITING -> OPEN -> CLOSED -> ... -> FINISHED. Fault injection (env):

  MOCK_MALFORMED="4:null_close,7:negative_volume,9:duplicate_date,12:bad_ohlc"
      the as_of bar released at that event is malformed; later snapshots repair it
  MOCK_DRIFT_FROM=8 MOCK_DRIFT_VOL=2.5 MOCK_DRIFT_VOLUME=3
      bars released from that event on have scaled returns / volume
  MOCK_FAIL_RATE=0.1        random 503 on any request
  MOCK_RATE_LIMIT_EVERY=7   every Nth request gets 429 with Retry-After: 1
  MOCK_FAST=1               close an event as soon as a prediction is accepted

GET /mock/state and GET /mock/score are inspection helpers (no auth); POST /mock/advance
forces the next phase transition. It never contacts any external service.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from nvda.data import load_csv, to_frame, validate_bars

ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
           "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
REASONS = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
PRED_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
             "status", "direction", "probability_up", "model_version", "model_sha256", "trained_through",
             "data_sha256", "drift_detected", "reason_code"}
EVID_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
             "action", "outcome", "model_version", "details"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _err(status: int, code: str, msg: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error_code": code, "message": msg}, status_code=status, headers=headers)


class MockMarket:
    def __init__(self, env: dict[str, str] | None = None):
        e = dict(os.environ if env is None else env)
        self.token = e.get("MOCK_TOKEN", "dev-token")
        self.roll_no = e.get("MOCK_ROLL_NO") or e.get("ROLL_NO") or "21I-0525"
        self.session_id = e.get("MOCK_SESSION_ID", "mock-01")
        self.warmup = int(e.get("MOCK_WARMUP_ROWS", 1000))
        self.n_events = int(e.get("MOCK_EVENTS", 20))
        self.wait_s = float(e.get("MOCK_WAIT_SECONDS", 5))
        self.window_s = float(e.get("MOCK_WINDOW_SECONDS", 30))
        self.gap_s = float(e.get("MOCK_GAP_SECONDS", 2))
        self.poll_s = float(e.get("MOCK_POLL_SECONDS", 1))
        self.fast = e.get("MOCK_FAST", "1") == "1"
        self.auto = e.get("MOCK_AUTO", "1") == "1"
        self.grace_s = float(e.get("MOCK_EVIDENCE_GRACE_SECONDS", 600))
        self.fail_rate = float(e.get("MOCK_FAIL_RATE", 0))
        self.rl_every = int(e.get("MOCK_RATE_LIMIT_EVERY", 0))
        self.rng = random.Random(int(e.get("MOCK_SEED", 7)))
        self.malformed: dict[int, str] = {}
        for part in filter(None, (e.get("MOCK_MALFORMED") or "").split(",")):
            k, kind = part.split(":")
            self.malformed[int(k)] = kind.strip()
        drift_from = int(e.get("MOCK_DRIFT_FROM", 0))
        rows = to_frame(validate_bars(load_csv(e.get("MOCK_DATASET", "data/nvda.csv"))).valid)
        need = self.warmup + self.n_events + 1
        if len(rows) < need:
            raise ValueError(f"mock dataset has {len(rows)} rows; needs {need}")
        rows = rows.iloc[:need].reset_index(drop=True)
        if drift_from:
            rows = self._inject_drift(rows, self.warmup + drift_from - 1,
                                      float(e.get("MOCK_DRIFT_VOL", 1)), float(e.get("MOCK_DRIFT_VOLUME", 1)))
        self.bars: list[dict[str, Any]] = [
            {"date": r.date, "open": round(float(r.open), 4), "high": round(float(r.high), 4),
             "low": round(float(r.low), 4), "close": round(float(r.close), 4), "volume": int(r.volume)}
            for r in rows.itertuples()]
        self.lock = threading.RLock()
        self.phase = "WAITING"
        self.event = 0                      # 1..n_events while OPEN/CLOSED
        self.t_phase = time.time()
        self.deadline: float | None = None
        self.accepted_at: float | None = None
        self.finished_at: float | None = None
        self.predictions: dict[str, dict[str, Any]] = {}   # event_id -> {payload, receipt}
        self.evidence: dict[str, dict[str, Any]] = {}      # evidence_id -> {payload, receipt}
        self.requests = 0
        self.log: list[dict[str, Any]] = []
        if self.auto:
            threading.Thread(target=self._ticker, daemon=True, name="mock-ticker").start()

    # ------------------------------------------------------------------ data
    @staticmethod
    def _inject_drift(df, start: int, vol: float, volume: float):
        d = df.copy()
        for i in range(start, len(d)):
            prev_new, prev_old = d.at[i - 1, "close"], df.at[i - 1, "close"]
            for c in ("open", "high", "low", "close"):
                d.at[i, c] = prev_new * math.exp(vol * math.log(df.at[i, c] / prev_old))
            px = [d.at[i, c] for c in ("open", "high", "low", "close")]
            d.at[i, "high"], d.at[i, "low"] = max(px), min(px)
            d.at[i, "volume"] = int(round(df.at[i, "volume"] * volume))
        return d

    def visible(self) -> int:
        if self.phase == "WAITING":
            return self.warmup
        if self.phase == "FINISHED":
            return self.warmup + self.n_events + 1
        return self.warmup + self.event

    def event_id(self, k: int | None = None) -> str:
        return f"evt-{(k or self.event):04d}"

    def as_of(self) -> str | None:
        return None if self.phase == "WAITING" else self.bars[self.visible() - 1]["date"]

    def next_session(self) -> str | None:
        return self.bars[self.visible()]["date"] if self.phase in ("OPEN", "CLOSED") else None

    def snapshot(self, limit: int) -> list[dict[str, Any]]:
        vis = [dict(b) for b in self.bars[: self.visible()]]
        kind = self.malformed.get(self.event) if self.phase in ("OPEN", "CLOSED") else None
        if kind:  # the newly released bar is malformed in THIS event's snapshots only
            last = vis[-1]
            if kind == "null_close":
                last["close"] = None
            elif kind == "negative_volume":
                last["volume"] = -abs(last["volume"]) - 1
            elif kind == "bad_ohlc":
                last["high"], last["low"] = last["low"] * 0.9, last["high"] * 1.1
            elif kind == "duplicate_date":
                vis.append(dict(last, close=round(last["close"] * 1.01, 4)))
            elif kind == "string_price":
                last["open"] = "n/a"
        return vis[-limit:]

    # ------------------------------------------------------------------ timeline
    def _ticker(self) -> None:
        while True:
            time.sleep(0.2)
            self.tick()

    def tick(self, force: bool = False) -> None:
        with self.lock:
            now = time.time()
            if self.phase == "WAITING" and (force or now - self.t_phase >= self.wait_s):
                self._open(1)
            elif self.phase == "OPEN":
                done = now >= (self.deadline or now) or (
                    self.fast and self.accepted_at is not None and now - self.accepted_at >= 0.5)
                if force or done:
                    self.phase, self.t_phase = "CLOSED", now
            elif self.phase == "CLOSED" and (force or now - self.t_phase >= self.gap_s):
                if self.event >= self.n_events:
                    self.phase, self.t_phase, self.finished_at = "FINISHED", now, now
                    self.deadline = None
                else:
                    self._open(self.event + 1)

    def _open(self, k: int) -> None:
        now = time.time()
        self.phase, self.event, self.t_phase = "OPEN", k, now
        self.deadline, self.accepted_at = now + self.window_s, None

    def session_doc(self) -> dict[str, Any]:
        with self.lock:
            open_or_closed = self.phase in ("OPEN", "CLOSED")
            return {
                "session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                "as_of": self.as_of(), "next_session": self.next_session(),
                "event_id": self.event_id() if open_or_closed else None,
                "deadline_utc": _iso(self.deadline) if open_or_closed and self.deadline else None,
                "poll_seconds": self.poll_s,
                "evidence_deadline_utc": _iso(self.finished_at + self.grace_s) if self.finished_at else None,
            }

    # ------------------------------------------------------------------ validation
    def check_prediction(self, p: Any) -> tuple[int, str, str] | None:
        if not isinstance(p, dict) or set(p) != PRED_KEYS:
            missing = PRED_KEYS - set(p) if isinstance(p, dict) else PRED_KEYS
            return 422, "INVALID_SCHEMA", f"keys mismatch; missing={sorted(missing)}"
        if p["schema_version"] != "1.0" or p["symbol"] != "NVDA":
            return 422, "INVALID_SCHEMA", "schema_version/symbol"
        if p["roll_no"] != self.roll_no or p["session_id"] != self.session_id:
            return 403, "IDENTITY_MISMATCH", "roll_no/session_id do not match credentials"
        if not isinstance(p["drift_detected"], bool):
            return 422, "INVALID_SCHEMA", "drift_detected must be boolean"
        if p["status"] == "PREDICTED":
            pu = p["probability_up"]
            if not isinstance(pu, (int, float)) or isinstance(pu, bool) or not math.isfinite(pu) or not 0 <= pu <= 1:
                return 422, "INVALID_PROBABILITY", "probability_up must be finite in [0,1]"
            if p["direction"] != ("UP" if pu > 0.5 else "DOWN") or p["reason_code"] != "OK":
                return 422, "INVALID_DIRECTION", "direction must be UP iff probability_up > 0.5"
            for k in ("model_sha256", "data_sha256"):
                if not isinstance(p[k], str) or not HEX64.match(p[k]):
                    return 422, "INVALID_HASH", f"{k} must be lowercase sha256 hex"
            if not p["trained_through"] or p["trained_through"] > p["as_of"]:
                return 422, "INVALID_TRAINED_THROUGH", "trained_through must be <= as_of"
        elif p["status"] == "ABSTAINED":
            if p["direction"] is not None or p["probability_up"] is not None or p["reason_code"] not in REASONS:
                return 422, "INVALID_ABSTENTION", "abstention needs null direction/probability and a reason"
            if p["data_sha256"] is None and p["reason_code"] != "INVALID_DATA":
                return 422, "INVALID_HASH", "data_sha256 may be null only for INVALID_DATA"
        else:
            return 422, "INVALID_STATUS", "status must be PREDICTED or ABSTAINED"
        return None


MARKET = None
app = FastAPI(title="NVDA mock instructor API (development only)")


def market() -> MockMarket:
    global MARKET
    if MARKET is None:
        MARKET = MockMarket()
    return MARKET


def reset_market(env: dict[str, str] | None = None) -> MockMarket:
    """Tests: rebuild the mock with a specific configuration."""
    global MARKET
    MARKET = MockMarket(env)
    return MARKET


@app.middleware("http")
async def faults_and_auth(request: Request, call_next):
    m = market()
    if request.url.path.startswith("/v1/"):
        with m.lock:
            m.requests += 1
            n = m.requests
        if request.headers.get("authorization") != f"Bearer {m.token}":
            return _err(401, "UNAUTHORIZED", "invalid or missing bearer token")
        if m.rl_every and n % m.rl_every == 0:
            return _err(429, "RATE_LIMITED", "slow down", {"Retry-After": "1"})
        if m.fail_rate and m.rng.random() < m.fail_rate:
            return _err(503, "UNAVAILABLE", "temporary unavailability (injected)")
    return await call_next(request)


@app.get("/v1/session")
def get_session():
    return market().session_doc()


@app.get("/v1/bars")
def get_bars(limit: int = 750):
    m = market()
    if not 1 <= limit <= 1500:
        return _err(422, "INVALID_LIMIT", "limit must be 1..1500")
    with m.lock:
        s = m.session_doc()
        return {"session_id": m.session_id, "event_id": s["event_id"], "as_of": s["as_of"],
                "bars": m.snapshot(limit)}


@app.post("/v1/predictions")
async def post_prediction(request: Request):
    m = market()
    try:
        p = json.loads(await request.body())
    except ValueError:
        return _err(422, "INVALID_JSON", "body is not JSON")
    bad = m.check_prediction(p)
    if bad:
        return _err(bad[0], bad[1], bad[2])
    with m.lock:
        prior = m.predictions.get(p["event_id"])
        if prior:
            if prior["payload"] == p:
                return JSONResponse(prior["receipt"], status_code=200)
            return _err(409, "CONFLICT", "a different record was already accepted for this event")
        if m.phase != "OPEN" or p["event_id"] != m.event_id():
            return _err(409, "EVENT_CLOSED", "event is not open")
        if time.time() > (m.deadline or 0):
            return _err(409, "DEADLINE_PASSED", "deadline passed")
        if p["as_of"] != m.as_of() or p["target_date"] != m.next_session():
            return _err(422, "INVALID_DATES", "as_of/target_date do not match the event")
        receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _iso(time.time()), "status": "ACCEPTED"}
        m.predictions[p["event_id"]] = {"payload": p, "receipt": receipt, "event": m.event}
        m.accepted_at = time.time()
        return JSONResponse(receipt, status_code=201)


@app.post("/v1/agent-events")
async def post_agent_event(request: Request):
    m = market()
    raw = await request.body()
    if len(raw) > 64 * 1024:
        return _err(413, "TOO_LARGE", "maximum 64 KiB")
    try:
        p = json.loads(raw)
    except ValueError:
        return _err(422, "INVALID_JSON", "body is not JSON")
    if not isinstance(p, dict) or set(p) != EVID_KEYS:
        return _err(422, "INVALID_SCHEMA", "agent-event keys mismatch")
    if p["roll_no"] != m.roll_no or p["session_id"] != m.session_id:
        return _err(403, "IDENTITY_MISMATCH", "roll_no/session_id do not match credentials")
    eid = p["evidence_id"]
    ok = (p["schema_version"] == "1.0" and isinstance(eid, str) and 0 < len(eid) <= 128
          and p["action"] in ACTIONS and isinstance(p["outcome"], str) and p["outcome"]
          and isinstance(p["details"], dict) and (p["model_version"] is None or isinstance(p["model_version"], str)))
    try:
        datetime.fromisoformat(str(p["timestamp_utc"]).replace("Z", "+00:00"))
    except ValueError:
        ok = False
    if not ok:
        return _err(422, "INVALID_SCHEMA", "agent-event field types")
    with m.lock:
        released = {m.event_id(k) for k in range(1, m.event + 1)}
        if p["event_id"] is not None and p["event_id"] not in released:
            return _err(409, "UNKNOWN_EVENT", "event_id was not released")
        prior = m.evidence.get(eid)
        if prior:
            if prior["payload"] == p:
                return JSONResponse(prior["receipt"], status_code=200)
            return _err(409, "CONFLICT", "evidence_id reused with different content")
        if m.finished_at and time.time() > m.finished_at + m.grace_s:
            return _err(409, "EVIDENCE_CLOSED", "evidence cutoff passed")
        receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _iso(time.time()), "status": "ACCEPTED"}
        m.evidence[eid] = {"payload": p, "receipt": receipt}
        return JSONResponse(receipt, status_code=201)


# ---------------------------------------------------------------------- inspection helpers
@app.get("/mock/state")
def mock_state():
    m = market()
    with m.lock:
        actions: dict[str, int] = {}
        for x in m.evidence.values():
            actions[x["payload"]["action"]] = actions.get(x["payload"]["action"], 0) + 1
        return {"session": m.session_doc(), "predictions": len(m.predictions), "evidence": len(m.evidence),
                "evidence_by_action": actions, "requests": m.requests,
                "malformed_events": m.malformed}


@app.post("/mock/advance")
def mock_advance():
    market().tick(force=True)
    return market().session_doc()


@app.get("/mock/score")
def mock_score():
    """Instructor-style scoring on clean events: Brier vs the 60-label causal baseline."""
    m = market()
    with m.lock:
        rows, model_b, base_b = [], [], []
        for k in range(1, m.n_events + 1):
            i = m.warmup + k - 1
            if k in m.malformed or i + 1 >= len(m.bars) or k > m.event:
                continue
            closes = [b["close"] for b in m.bars[: i + 1]]
            labels = [1.0 if closes[j + 1] > closes[j] else 0.0 for j in range(len(closes) - 1)][-60:]
            base = float(np.clip(np.mean(labels), 0.05, 0.95)) if labels else 0.5
            y = 1.0 if m.bars[i + 1]["close"] > m.bars[i]["close"] else 0.0
            rec = m.predictions.get(m.event_id(k))
            pu = rec["payload"]["probability_up"] if rec else None
            loss = 1.0 if pu is None else (pu - y) ** 2
            model_b.append(loss)
            base_b.append((base - y) ** 2)
            rows.append({"event_id": m.event_id(k), "y": y, "probability_up": pu, "baseline": round(base, 4),
                         "status": rec["payload"]["status"] if rec else "MISSED"})
        mb = float(np.mean(model_b)) if model_b else None
        bb = float(np.mean(base_b)) if base_b else None
        skill = None if not mb or not bb else max(0.0, min(1.0, 1 - mb / bb))
        return {"clean_events": len(rows), "model_brier": mb, "baseline_brier": bb,
                "skill_marks_equivalent": None if skill is None else round(2 * skill, 4),
                "coverage": sum(r["status"] == "PREDICTED" for r in rows) / len(rows) if rows else None,
                "events": rows}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("MOCK_PORT", 9000)))
