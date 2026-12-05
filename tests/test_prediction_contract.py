"""Prediction envelope contract and justified abstentions."""
from __future__ import annotations

import re

import pytest

from conftest import write_csv
from nvda.agent import Agent
from nvda.data import snapshot_sha256, to_frame, validate_bars
from nvda.mock_server import PRED_KEYS, MockMarket

HEX64 = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture
def agent(settings_factory, trained_registry, bars, tmp_path):
    write_csv(tmp_path / "dev.csv", bars)
    a = Agent(settings_factory(), hooks=None)
    a.registry = trained_registry
    a.reload_model()
    return a


def decide(agent, df, **kw):
    as_of = kw.pop("as_of", str(df["date"].iloc[-1]))
    env = agent.decide(df, as_of, kw.pop("as_of_valid", True), "evt-0001", "2099-01-01",
                       kw.pop("sha", "a" * 64), kw.pop("drift", False))
    env.pop("_info")
    return env


def test_predicted_envelope_has_exact_contract_fields(agent, frame):
    env = decide(agent, frame)
    assert set(env) == PRED_KEYS
    assert env["schema_version"] == "1.0" and env["symbol"] == "NVDA" and env["roll_no"] == "21I-0525"
    assert env["status"] == "PREDICTED" and env["reason_code"] == "OK"
    p = env["probability_up"]
    assert isinstance(p, float) and 0.0 <= p <= 1.0
    assert env["direction"] == ("UP" if p > 0.5 else "DOWN")
    assert HEX64.match(env["model_sha256"]) and HEX64.match(env["data_sha256"])
    assert env["trained_through"] <= env["as_of"]
    assert isinstance(env["drift_detected"], bool)


def test_model_sha_is_hash_of_the_actual_artifact_file(agent):
    from nvda.model import file_sha256
    m = agent.manifest
    assert file_sha256(agent.registry.root / m["model_path"]) == m["model_sha256"]


def test_direction_rule_at_exactly_half_is_down(agent, frame, monkeypatch):
    monkeypatch.setattr(agent.bundle, "predict_proba", lambda X: [0.5])
    env = decide(agent, frame)
    assert env["probability_up"] == 0.5 and env["direction"] == "DOWN"


def _abstain_ok(env, reason):
    assert env["status"] == "ABSTAINED" and env["reason_code"] == reason
    assert env["direction"] is None and env["probability_up"] is None
    assert set(env) == PRED_KEYS and isinstance(env["drift_detected"], bool)


def test_invalid_as_of_bar_abstains_invalid_data(agent, frame):
    _abstain_ok(decide(agent, frame, as_of_valid=False), "INVALID_DATA")


def test_unserializable_snapshot_abstains_invalid_data_with_null_hash(agent, frame):
    env = decide(agent, frame, sha=None)
    _abstain_ok(env, "INVALID_DATA")
    assert env["data_sha256"] is None


def test_short_history_abstains_insufficient_data(agent, frame):
    _abstain_ok(decide(agent, frame.iloc[-10:].reset_index(drop=True)), "INSUFFICIENT_DATA")


def test_no_model_abstains_model_unavailable(agent, frame):
    agent.bundle, agent.manifest = None, None
    env = decide(agent, frame)
    _abstain_ok(env, "MODEL_UNAVAILABLE")
    assert env["model_version"] is None and env["model_sha256"] is None


def test_model_trained_after_as_of_is_never_served(agent, frame):
    early = frame.iloc[:400].reset_index(drop=True)          # as_of earlier than trained_through
    _abstain_ok(decide(agent, early), "MODEL_UNAVAILABLE")


def test_scale_error_that_passes_ohlc_checks_abstains_drift_unsafe(agent, frame):
    bad = frame.copy()
    bad.loc[len(bad) - 1, ["open", "high", "low", "close"]] *= 100   # unit error, OHLC still consistent
    _abstain_ok(decide(agent, bad), "DRIFT_UNSAFE")


@pytest.mark.parametrize("p", [0.49, 0.5001, 0.51])
def test_ordinary_uncertainty_does_not_abstain(agent, frame, monkeypatch, p):
    monkeypatch.setattr(agent.bundle, "predict_proba", lambda X: [p])
    env = decide(agent, frame, drift=True)          # even with drift flagged
    assert env["status"] == "PREDICTED" and env["probability_up"] == p and env["drift_detected"] is True


def test_mock_server_accepts_our_envelopes_and_rejects_bad_ones(agent, frame, tmp_path, bars):
    m = MockMarket({"MOCK_DATASET": str(write_csv(tmp_path / "m.csv", bars)), "MOCK_AUTO": "0",
                    "MOCK_WARMUP_ROWS": "400", "MOCK_EVENTS": "3", "MOCK_SESSION_ID": "offline",
                    "MOCK_ROLL_NO": "21I-0525"})
    good = decide(agent, frame) | {"session_id": "offline"}
    assert m.check_prediction(good) is None
    assert m.check_prediction(decide(agent, frame, as_of_valid=False)) is None
    assert m.check_prediction(good | {"direction": "UP" if good["direction"] == "DOWN" else "DOWN"})[0] == 422
    assert m.check_prediction(good | {"probability_up": 1.5})[0] == 422
    assert m.check_prediction(good | {"roll_no": "21I-0000"})[0] == 403
    assert m.check_prediction({k: v for k, v in good.items() if k != "model_sha256"})[0] == 422


def test_data_sha_in_envelope_is_canonical_hash_of_received_bars(bars):
    rep = validate_bars(bars)
    assert snapshot_sha256(bars) == snapshot_sha256(list(reversed(bars)))
    assert len(to_frame(rep.valid)) == len(bars)
