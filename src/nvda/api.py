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
"""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nvda.agent import Agent
from nvda.config import Settings, load_settings
from nvda.metrics import Metrics, PrometheusHooks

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


def create_app(settings: Settings | None = None, agent: Agent | None = None, start_agent: bool = True) -> FastAPI:
    s = settings or load_settings()   # replay without credentials fails here, clearly
    metrics = Metrics()
    agent = agent or Agent(s, hooks=PrometheusHooks(metrics))
    if isinstance(agent.hooks, PrometheusHooks):
        metrics = agent.hooks.m
    metrics.bind(agent)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        thread = None
        if start_agent:
            thread = threading.Thread(target=agent.run, daemon=True, name="agent")
            thread.start()
            log.info("agent started automatically: %s", s.public())
        yield
        agent.stop()
        if thread:
            thread.join(timeout=10)

    app = FastAPI(title=f"NVDA market intelligence ({s.roll_no})", version="1.0", lifespan=lifespan)
    app.state.agent, app.state.metrics, app.state.settings = agent, metrics, s

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": s.roll_no}

    @app.get("/ready")
    def ready():
        ok = agent.ready() and _writable(s.evidence_path)
        body = {"ready": ok, "model_version": agent.get_status().get("model_version")}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def prediction_latest():
        p = agent.latest_prediction
        if not p:
            return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"},
                                status_code=404)
        return {k: v for k, v in p.items() if not k.startswith("_")}

    @app.get("/agent/status")
    def agent_status():
        st = agent.get_status()
        return {k: st.get(k) for k in STATUS_FIELDS} | {k: v for k, v in st.items() if k not in STATUS_FIELDS}

    @app.get("/metrics")
    def prom():
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), log_level="info")


if __name__ == "__main__":
    main()
