"""End-to-end agent runs against the in-process mock of the instructor API, plus the service API."""
from __future__ import annotations

import collections
import json
import threading

import pytest
from fastapi.testclient import TestClient

from conftest import make_bars, write_csv
from nvda.agent import Agent
from nvda.api import create_app

BARS = make_bars(530, seed=3)
DEV = BARS[:480]                  # agent bootstraps on the first 480 sessions


def run_agent(settings, timeout=120) -> Agent:
    agent = Agent(settings)
    t = threading.Thread(target=agent.run, daemon=True)
    t.start()
    t.join(timeout)
    agent.stop()
    assert not t.is_alive(), "agent did not reach FINISHED in time"
    return agent


def events(settings):
    p = settings.evidence_path / "agent_events.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def replay(mock_api, settings_factory, tmp_path):
    def start(**mock_env):
        url, market = mock_api(bars=BARS, MOCK_WARMUP_ROWS=480, **mock_env)
        write_csv(tmp_path / "dev.csv", DEV)
        s = settings_factory(DATA_MODE="replay", MARKET_API_URL=url, MARKET_API_TOKEN="test-token",
                             SESSION_ID="test-01")
        return s, market
    return start


def test_full_replay_with_malformed_bar_drift_retraining_and_evidence(replay):
    s, market = replay(MOCK_EVENTS=10, MOCK_MALFORMED="3:null_close", MOCK_DRIFT_FROM=2,
                       MOCK_DRIFT_VOL=3, MOCK_DRIFT_VOLUME=5, MOCK_RATE_LIMIT_EVERY=11)
    agent = run_agent(s)
    ev = events(s)
    decisions = collections.Counter(r["event_id"] for r in ev if r["action"] in ("PREDICT", "ABSTAIN"))
    assert len(decisions) == 10 and set(decisions.values()) == {1}          # one decision per event
    assert len(market.predictions) == 10                                     # all accepted centrally
    abst = {r["event_id"]: r["outcome"] for r in ev if r["action"] == "ABSTAIN"}
    assert abst == {"evt-0003": "INVALID_DATA"}
    # every processed event has FETCH -> VALIDATE -> DRIFT_CHECK -> decision -> SUBMIT, in that order
    for eid in decisions:
        seq = [r["action"] for r in ev if r["event_id"] == eid and r["action"] in
               ("FETCH", "VALIDATE", "DRIFT_CHECK", "PREDICT", "ABSTAIN", "SUBMIT")]
        assert seq[:3] == ["FETCH", "VALIDATE", "DRIFT_CHECK"] and seq[-1] == "SUBMIT"
    # injected drift -> automatic retraining with a recorded gate decision and deployment outcome
    acts = [r["action"] for r in ev if r["event_id"]]
    assert "RETRAIN_REQUESTED" in acts and "QUALITY_CHECK" in acts and ("PROMOTE" in acts or "REJECT" in acts)
    req = next(r for r in ev if r["action"] == "RETRAIN_REQUESTED" and r["event_id"])
    assert req["details"]["trigger_evidence_id"].startswith(req["event_id"])
    # central evidence: at least one DRIFT_CHECK per processed event, all accepted
    central = [x["payload"] for x in market.evidence.values()]
    assert sum(1 for p in central if p["action"] == "DRIFT_CHECK" and p["event_id"]) >= 10
    assert all(v["status"] == "ACCEPTED" for v in agent.state.get("evidence").values())
    # predictions.jsonl: one record per attempt with the exact payload; never the token
    preds = [json.loads(x) for x in (s.evidence_path / "predictions.jsonl").read_text().splitlines()]
    assert {p["event_id"] for p in preds if p["http_status"] in (200, 201)} == set(decisions)
    for p in preds:
        assert set(p) >= {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload",
                          "http_status", "receipt", "error"}
        assert p["payload"] == market.predictions[p["event_id"]]["payload"]
    for f in ("predictions.jsonl", "agent_events.jsonl", "agent_receipts.jsonl"):
        assert "test-token" not in (s.evidence_path / f).read_text()
    # raw malformed snapshot preserved as received
    raw = json.loads(next((s.evidence_path / "snapshots" / "test-01").glob("evt-0003-*.json")).read_bytes())
    assert raw["bars"][-1]["close"] is None
    assert agent.get_status()["state"] == "FINISHED"


def test_restart_never_makes_a_second_decision(replay):
    s, market = replay(MOCK_EVENTS=4)
    run_agent(s)
    first = events(s)
    receipts = {k: v["receipt"]["receipt_id"] for k, v in market.predictions.items()}
    agent = run_agent(s)                                     # restart on the same evidence volume
    second = events(s)[len(first):]
    assert not [r for r in second if r["action"] in ("PREDICT", "ABSTAIN", "SUBMIT", "TRAIN")]
    assert {k: v["receipt"]["receipt_id"] for k, v in market.predictions.items()} == receipts
    assert agent.ready()                                     # model reloaded from the registry


def test_pending_payload_is_resent_unchanged_after_crash(replay):
    """Crash after persisting the envelope but before the receipt: the same bytes are re-sent."""
    s, market = replay(MOCK_EVENTS=2, MOCK_AUTO=0)
    agent = Agent(s)
    agent.bootstrap()
    market.tick(force=True)                                  # WAITING -> OPEN evt-0001
    sess = agent.client.get_session().body
    orig_submit = agent.submit
    agent.submit = lambda env, deadline: agent.state.update(  # persist only, then "crash"
        lambda d: d["submissions"].__setitem__(env["event_id"], {"payload": env, "status": "PENDING",
                                                                 "receipt": None, "attempts": 0}))
    agent.process_event(sess)
    persisted = agent.state.get("submissions")["evt-0001"]["payload"]
    assert not market.predictions
    restarted = Agent(s)
    restarted.reload_model()
    restarted.handle_open(sess)
    assert market.predictions["evt-0001"]["payload"] == persisted
    assert restarted.state.get("submissions")["evt-0001"]["status"] == "ACCEPTED"
    del orig_submit


def test_offline_mode_never_builds_a_client_and_writes_no_central_logs(settings_factory, tmp_path):
    write_csv(tmp_path / "dev.csv", DEV)
    s = settings_factory()
    agent = Agent(s)
    assert agent.client is None
    agent.bootstrap()
    agent.offline_cycle()
    assert agent.latest_prediction["status"] == "PREDICTED" and agent.latest_prediction["event_id"] is None
    assert not (s.evidence_path / "predictions.jsonl").exists()
    assert not (s.evidence_path / "agent_receipts.jsonl").exists()


def test_service_endpoints_and_metrics(settings_factory, tmp_path):
    write_csv(tmp_path / "dev.csv", DEV)
    s = settings_factory()
    app = create_app(s, start_agent=False)
    agent = app.state.agent
    with TestClient(app) as c:
        assert c.get("/health").json() == {"status": "ok", "roll_no": "21I-0525"}
        assert c.get("/ready").status_code == 503
        assert c.get("/prediction/latest").status_code == 404
        st = c.get("/agent/status").json()
        assert {"roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected",
                "last_receipt_id"} <= set(st)
        text = c.get("/metrics").text
        for name in ("nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected",
                     "nvda_model_retrains_total", "nvda_prediction_latency_seconds", "nvda_submission_failures_total"):
            assert name in text
        agent.bootstrap()
        agent.offline_cycle()
        assert c.get("/ready").json()["ready"] is True
        assert c.get("/prediction/latest").json()["status"] == "PREDICTED"
        text = c.get("/metrics").text
        assert 'nvda_predictions_total{status="PREDICTED"} 1.0' in text
        assert 'nvda_model_retrains_total{outcome="promoted"} 1.0' in text


def test_make_train_model_is_picked_up_by_running_agent(settings_factory, tmp_path):
    from nvda.train import main as train_main
    write_csv(tmp_path / "dev.csv", DEV)
    s = settings_factory()
    agent = Agent(s)
    agent.bootstrap()
    v1 = agent.model_version
    import os
    old = dict(os.environ)
    os.environ.update({"ROLL_NO": s.roll_no, "DATASET_PATH": str(s.dataset_path),
                       "EVIDENCE_PATH": str(s.evidence_path), "MLFLOW_TRACKING_URI": s.mlflow_tracking_uri,
                       "DATA_MODE": "offline"})
    try:
        assert train_main([]) == 0
    finally:
        os.environ.clear()
        os.environ.update(old)
    agent.maybe_reload()
    assert agent.model_version == "nvda-v2" != v1
    assert (s.evidence_path / "model_manifest.json").exists()
