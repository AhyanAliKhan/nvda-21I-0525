"""Student-hosted service on port 8000 (local inspection; the instructor API is separate).

    python -m nvda.api            or   uvicorn --factory nvda.api:create_app --port 8000

Starting the service starts the agent automatically (offline or replay, chosen by DATA_MODE).
No endpoint ever returns the bearer token or the Slack webhook.

Endpoints:
  GET /health             200 while the process is alive: {status:"ok", roll_no}
  GET /ready              200 if a hash-verified model is loaded and evidence is writable, else 503
  GET /prediction/latest  last attempted prediction envelope, 404 before the first attempt
  GET /metrics            Prometheus text exposition
  GET /agent/status       {roll_no,last_event_id,state,last_action,model_version,drift_detected,
                           last_receipt_id, ...}

Operator console (GET /, see nvda.console_page):
  GET  /console/state            mode, remote connection (never the token), console availability
  POST /console/test             cloud backend calls the remote machine's /v1/session and /v1/bars
  POST /console/connect          test, then switch the running agent to replay against it
  POST /console/disconnect       back to the configuration from .env
  POST /console/retrain          operator-requested retrain (same quality gate)
  GET  /console/events           recent agent decision traces
  GET  /console/models           model registry and promotion history
  POST /console/demo/data-quality  validation rules on sample malformed bars (no side effects)
  POST /console/demo/drift         CUSUM on the dev CSV, clean vs injected shift (no side effects)
State-changing console calls need the X-Console-Key header (CONSOLE_ACCESS_KEY).
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import threading
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from nvda import policy
from nvda.agent import Agent, jsonable
from nvda.client import utc_iso
from nvda.config import Settings, load_settings
from nvda.console_page import PAGE
from nvda.data import load_csv, to_frame, validate_bars
from nvda.drift import data_drift
from nvda.metrics import Metrics, PrometheusHooks
from nvda.remote import (ConnectionStore, RemoteError, SavedConnection, allow_private, check_fields,
                         key_ok, test_connection, validate_url)

log = logging.getLogger("nvda.api")

STATUS_FIELDS = ("roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected",
                 "last_receipt_id")


def _writable(path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".ready-probe"
        probe.write_text("ok")
        probe.unlink()
        return True
    except OSError:
        return False


class RemoteRequest(BaseModel):
    url: str = ""
    api_key: str = ""
    session_id: str = ""


class Supervisor:
    """Owns the running agent thread so the console can replace the agent without a restart."""

    def __init__(self, app: FastAPI, base: Settings, metrics: Metrics):
        self.app, self.base, self.metrics = app, base, metrics
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()
        self.store = ConnectionStore(base.evidence_path)
        self.last_test: dict[str, Any] | None = None

    @property
    def agent(self) -> Agent:
        return self.app.state.agent

    def start(self) -> None:
        self.thread = threading.Thread(target=self.agent.run, daemon=True, name="agent")
        self.thread.start()
        log.info("agent started automatically: %s", self.app.state.settings.public())

    def stop(self) -> None:
        self.agent.stop()
        if self.thread:
            self.thread.join(timeout=20)

    def switch(self, settings: Settings) -> None:
        with self.lock:
            self.stop()
            agent = Agent(settings, hooks=PrometheusHooks(self.metrics))
            self.metrics.bind(agent)
            self.app.state.agent, self.app.state.settings = agent, settings
            self.start()


def replay_settings(base: Settings, c: SavedConnection) -> Settings:
    return dataclasses.replace(base, data_mode="replay", market_api_url=c.url,
                               market_api_token=c.token, session_id=c.session_id)


def _tail_jsonl(path, n: int, actions: set[str] | None) -> list[dict]:
    out: deque = deque(maxlen=n)
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if actions is None or rec.get("action") in actions:
                    out.append(rec)
    except FileNotFoundError:
        pass
    return list(reversed(out))


def _inject_shift(bars: list[dict], n: int, vol: float, volume: float) -> list[dict]:
    """Copy of bars with the last n sessions' returns/ranges scaled by vol and volume scaled."""
    out = [dict(b) for b in bars]
    start = len(out) - n
    prev_new = out[start - 1]["close"]
    for i in range(start, len(out)):
        old_prev, b = bars[i - 1]["close"], bars[i]
        r = math.log(b["close"] / old_prev)
        new_close = prev_new * math.exp(vol * r)
        f = new_close / b["close"]
        o, h, l, c = b["open"] * f, b["high"] * f, b["low"] * f, new_close
        top, bot = max(o, c), min(o, c)
        h, l = top + vol * (h - top), max(bot - vol * (bot - l), bot * 0.5)
        out[i] = b | {"open": round(o, 4), "high": round(h, 4), "low": round(l, 4), "close": round(c, 4),
                      "volume": int(b["volume"] * volume)}
        prev_new = new_close
    return out


def create_app(settings: Settings | None = None, agent: Agent | None = None, start_agent: bool = True) -> FastAPI:
    s = settings or load_settings()   # replay without credentials fails here, clearly
    store = ConnectionStore(s.evidence_path)
    saved = store.load() if (agent is None and not s.replay) else None
    if saved:   # a console-made connection survives restarts (env replay config always wins)
        s = replay_settings(s, saved)
    metrics = Metrics()
    agent = agent or Agent(s, hooks=PrometheusHooks(metrics))
    if isinstance(agent.hooks, PrometheusHooks):
        metrics = agent.hooks.m
    metrics.bind(agent)
    base = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_agent:
            sup.start()
        yield
        sup.stop()

    app = FastAPI(title=f"NVDA market intelligence ({s.roll_no})", version="1.1", lifespan=lifespan)
    app.state.agent, app.state.metrics, app.state.settings = agent, metrics, s
    sup = Supervisor(app, base, metrics)
    app.state.supervisor = sup

    def denied(key: str | None) -> JSONResponse | None:
        ok, msg = key_ok(key)
        return None if ok else JSONResponse({"ok": False, "status": "FAILED", "message": msg}, status_code=403)

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": s.roll_no}

    @app.get("/ready")
    def ready():
        a = app.state.agent
        ok = a.ready() and _writable(app.state.settings.evidence_path)
        body = {"ready": ok, "model_version": a.get_status().get("model_version")}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def prediction_latest():
        p = app.state.agent.latest_prediction
        if not p:
            return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"},
                                status_code=404)
        return {k: v for k, v in p.items() if not k.startswith("_")}

    @app.get("/agent/status")
    def agent_status():
        st = app.state.agent.get_status()
        return {k: st.get(k) for k in STATUS_FIELDS} | {k: v for k, v in st.items() if k not in STATUS_FIELDS}

    @app.get("/metrics")
    def prom():
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    # ------------------------------------------------------------------ operator console
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def console():
        return HTMLResponse(PAGE)

    @app.get("/console/state")
    def console_state():
        cur: Settings = app.state.settings
        c = store.load()
        return {"roll_no": cur.roll_no, "mode": cur.data_mode,
                "source": "console" if c and cur.replay and cur.market_api_url == c.url else
                          ("env" if cur.replay else "offline"),
                "remote": {"url": cur.market_api_url, "session_id": cur.session_id,
                           "token_configured": bool(cur.market_api_token)} if cur.replay else None,
                "saved_connection": c.public() if c else None,
                "last_test": sup.last_test,
                "console_enabled": bool(os.environ.get("CONSOLE_ACCESS_KEY")),
                "private_targets_allowed": allow_private(),
                "policy": {"cusum_k": policy.CUSUM_K, "cusum_h": policy.CUSUM_H,
                           "recent_window": policy.DRIFT_RECENT_WINDOW,
                           "reference_window": policy.DRIFT_REFERENCE_WINDOW,
                           "gate_max_brier_vs_baseline": policy.GATE_MAX_BRIER_VS_BASELINE,
                           "gate_max_brier_vs_incumbent": policy.GATE_MAX_BRIER_VS_INCUMBENT,
                           "gate_max_abs_logit": policy.GATE_MAX_ABS_LOGIT,
                           "retrain_cooldown_events": policy.RETRAIN_COOLDOWN_EVENTS}}

    def _prepare(req: RemoteRequest) -> tuple[str, str, str]:
        url = validate_url(req.url)
        token, sid = check_fields(req.api_key, req.session_id)
        return url, token, sid

    @app.post("/console/test")
    def console_test(req: RemoteRequest, x_console_key: str | None = Header(None)):
        if (d := denied(x_console_key)):
            return d
        try:
            url, token, sid = _prepare(req)
        except RemoteError as exc:
            return JSONResponse({"ok": False, "status": "FAILED", "message": str(exc)}, status_code=400)
        res = test_connection(url, token, sid)
        sup.last_test = {k: res.get(k) for k in ("ok", "status", "url", "message", "tested_utc", "latency_ms")}
        log.info("console test %s -> %s", url, res["status"])
        return res

    @app.post("/console/connect")
    def console_connect(req: RemoteRequest, x_console_key: str | None = Header(None)):
        if (d := denied(x_console_key)):
            return d
        try:
            url, token, sid = _prepare(req)
        except RemoteError as exc:
            return JSONResponse({"ok": False, "status": "FAILED", "message": str(exc)}, status_code=400)
        res = test_connection(url, token, sid)
        sup.last_test = {k: res.get(k) for k in ("ok", "status", "url", "message", "tested_utc", "latency_ms")}
        if not res["ok"]:
            return JSONResponse(res, status_code=502)
        sid = sid or res.get("session_id") or ""
        if not sid:
            return JSONResponse(res | {"ok": False, "status": "FAILED",
                                       "message": "remote did not report a session_id; enter it"}, status_code=400)
        c = SavedConnection(url, token, sid, utc_iso())
        store.save(c)
        sup.switch(replay_settings(sup.base, c))
        log.info("console connected agent to %s session=%s", url, sid)
        return res | {"connected": True, "mode": "replay", "session_id": sid,
                      "message": f"Connected: the agent is now listening to {url} (session {sid})"}

    @app.post("/console/disconnect")
    def console_disconnect(x_console_key: str | None = Header(None)):
        if (d := denied(x_console_key)):
            return d
        store.clear()
        sup.switch(sup.base)
        return {"ok": True, "mode": sup.base.data_mode, "message": "Disconnected: back to the .env configuration"}

    @app.post("/console/retrain")
    def console_retrain(x_console_key: str | None = Header(None)):
        if (d := denied(x_console_key)):
            return d
        return app.state.agent.manual_retrain()

    @app.get("/console/events")
    def console_events(limit: int = 40, action: str | None = None):
        limit = max(1, min(limit, 200))
        actions = {a.strip().upper() for a in action.split(",")} if action else None
        path = app.state.settings.evidence_path / "agent_events.jsonl"
        return {"events": _tail_jsonl(path, limit, actions)}

    @app.get("/console/models")
    def console_models():
        doc = app.state.agent.registry.snapshot()
        models = [{"model_version": v, "status": m.get("status"), "family": m.get("family"),
                   "trained_through": m.get("trained_through"), "data_version": m.get("data_version"),
                   "holdout_brier": (m.get("validation_metrics") or {}).get("candidate", {}).get("brier"),
                   "baseline_brier": (m.get("validation_metrics") or {}).get("baseline", {}).get("brier"),
                   "gate_passed": (m.get("gate") or {}).get("passed"), "mlflow_run_id": m.get("mlflow_run_id"),
                   "model_sha256": (m.get("model_sha256") or "")[:16], "created_utc": m.get("created_utc")}
                  for v, m in doc.get("models", {}).items()]
        return {"serving": doc.get("current"), "models": models[::-1], "history": doc.get("history", [])[::-1][:30]}

    @app.post("/console/demo/data-quality")
    def demo_quality():
        bars = load_csv(app.state.settings.dataset_path)
        real = validate_bars(bars)
        last = dict(bars[-1])
        base_day = to_frame(real.valid)["date"].iloc[-1]
        days = [f"2099-01-{d:02d}" for d in range(2, 9)]   # synthetic dates, clearly not real sessions

        def bar(i: int, **kw: Any) -> dict:
            return last | {"date": days[i]} | kw

        samples = [
            ("valid bar", bar(0)),
            ("null close", bar(1, close=None)),
            ("negative volume", bar(2, volume=-500)),
            ("high below low", bar(3, high=last["low"] - 1)),
            ("close above high", bar(4, close=last["high"] + 5)),
            ("invalid date", bar(5) | {"date": "2099-02-30"}),
            ("duplicate date, row 1 (whole date rejected)", bar(6)),
            ("duplicate date, row 2 (whole date rejected)", bar(6, close=last["close"] * 1.01,
                                                                 high=last["high"] * 1.01)),
        ]
        rep = validate_bars([b for _, b in samples])
        by_index = {r["index"]: r["reasons"] for r in rep.invalid}
        checks = [{"case": name, "bar": jsonable(b), "valid": i not in by_index, "reasons": by_index.get(i, [])}
                  for i, (name, b) in enumerate(samples)]
        return {"dataset": {"path": str(app.state.settings.dataset_path), "last_date": str(base_day),
                            **real.summary()},
                "rules": ["valid ISO date, unique in the snapshot", "open/high/low/close finite and > 0",
                          "low <= min(open, close), high >= max(open, close), low <= high",
                          "volume a nonnegative integer"],
                "samples": checks, "summary": rep.summary(),
                "policy": "invalid bars are rejected, never repaired; the agent abstains with INVALID_DATA "
                          "when the as_of bar is affected"}

    @app.post("/console/demo/drift")
    def demo_drift(sessions: int = 8, vol: float = 2.0, volume: float = 3.0):
        sessions = max(3, min(sessions, policy.DRIFT_RECENT_WINDOW))
        vol, volume = max(0.25, min(vol, 5.0)), max(0.25, min(volume, 10.0))
        rep = validate_bars(load_csv(app.state.settings.dataset_path))
        clean = rep.valid
        shifted = _inject_shift(clean, sessions, vol, volume)
        return {"injected": {"last_sessions": sessions, "volatility_x": vol, "volume_x": volume},
                "clean": jsonable(data_drift(to_frame(clean), None)),
                "shifted": jsonable(data_drift(to_frame(validate_bars(shifted).valid), None)),
                "note": "Same frozen CUSUM code the agent runs on every event (reference = 120 sessions "
                        "before the 15-session recent window). No state is changed."}

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), log_level="info")


if __name__ == "__main__":
    main()
