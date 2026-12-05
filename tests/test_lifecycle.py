"""Model lifecycle: promotion, rejection, fallback/rollback, blocked retraining, drift and bias."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from nvda import model as M
from nvda import policy
from nvda.drift import cusum, data_drift, performance_drift
from nvda.model import Registry, load_bundle, quality_gate, train_and_gate


@pytest.fixture
def registry(tmp_path, trained_registry):
    """Private copy of the session registry (one promoted model) so tests can mutate it."""
    dst = tmp_path / "models"
    shutil.copytree(trained_registry.root, dst)
    return Registry(dst)


def _uri(tmp_path):
    return (tmp_path / "mlruns").resolve().as_uri()


def test_bootstrap_candidate_is_promoted_and_serving(trained_registry):
    snap = trained_registry.snapshot()
    cur = trained_registry.current()
    assert snap["current"] == cur["model_version"] == "nvda-v1" and cur["status"] == "promoted"
    assert cur["gate"]["passed"] and snap["history"][-1]["action"] == "PROMOTE"
    bundle, m = trained_registry.load_current()
    assert bundle.version == m["model_version"]


def test_overconfident_candidate_is_rejected_and_incumbent_keeps_serving(registry, frame, tmp_path, monkeypatch):
    """A broken training run (always predicts UP with certainty) must fail the gate."""
    monkeypatch.setitem(M.FAMILIES, "broken_constant",
                        lambda: DummyClassifier(strategy="constant", constant=1))
    before = registry.current()
    out = train_and_gate(frame, registry, "0" * 64, "synthetic", trigger={"type": "test-rejection"},
                         family_override="broken_constant", mlflow_uri=_uri(tmp_path))
    assert out.decision == "rejected"
    failed = {c["check"] for c in out.gate["checks"] if not c["passed"]}
    assert {"max_abs_logit", "brier_vs_baseline"} <= failed
    assert registry.current()["model_version"] == before["model_version"] == out.serving_version
    assert registry.snapshot()["models"][out.model_version]["status"] == "rejected"
    assert registry.snapshot()["history"][-1]["action"] == "REJECT"


def test_good_candidate_replaces_incumbent(registry, frame, tmp_path):
    out = train_and_gate(frame, registry, "0" * 64, "synthetic", trigger={"type": "test-promotion"},
                         mlflow_uri=_uri(tmp_path))
    assert out.decision == "promoted" and registry.current()["model_version"] == out.model_version == "nvda-v2"
    assert registry.snapshot()["models"]["nvda-v1"]["status"] == "superseded"
    assert out.mlflow_run_id  # real MLflow run with lineage


def test_corrupted_serving_artifact_falls_back_to_previous_model(registry, frame, tmp_path):
    train_and_gate(frame, registry, "0" * 64, "synthetic", mlflow_uri=_uri(tmp_path))
    cur = registry.current()
    (registry.root / cur["model_path"]).write_bytes(b"corrupted")
    bundle, m = registry.load_current()
    assert m["model_version"] == "nvda-v1" and registry.current()["model_version"] == "nvda-v1"
    assert registry.snapshot()["models"][cur["model_version"]]["status"] == "rolled_back"
    assert registry.snapshot()["history"][-1]["action"] == "ROLLBACK"


def test_no_intact_model_means_none(registry):
    (registry.root / registry.current()["model_path"]).unlink()
    assert registry.load_current() is None


def test_artifact_roundtrip_reproduces_predictions(trained_registry, frame):
    from nvda.features import latest_feature_row
    bundle, m = trained_registry.load_current()
    again = load_bundle(trained_registry.root / m["model_path"])
    row = latest_feature_row(frame)
    assert bundle.predict_proba(row)[0] == again.predict_proba(row)[0]


def test_insufficient_labeled_data_blocks_training(registry, frame, tmp_path):
    out = train_and_gate(frame.iloc[:300], registry, None, "tiny", mlflow_uri=_uri(tmp_path))
    assert out.decision == "blocked" and "insufficient" in out.reason
    assert registry.current()["model_version"] == "nvda-v1"


def test_gate_unit_criteria():
    y = np.array([1, 0] * 100)
    base = np.full(200, 0.5)
    ok = quality_gate(y, np.full(200, 0.5), base, None, 300, True)
    assert ok.passed
    assert not quality_gate(y, np.full(200, 0.5), base, None, 100, True).passed       # too few rows
    assert not quality_gate(y, np.full(200, 0.5), base, None, 300, False).passed      # round-trip failed
    worse_than_incumbent = quality_gate(y, np.full(200, 0.5), base, np.where(y == 1, 0.6, 0.4), 300, True)
    assert not worse_than_incumbent.passed
    # incumbent compared only on rows it never saw
    mask = np.zeros(200, bool)
    mask[150:] = True
    g = quality_gate(y, np.full(200, 0.5), base, np.full(200, 0.5), 300, True, inc_mask=mask)
    assert [c for c in g.checks if c["check"] == "brier_vs_incumbent"][0]["value"]["rows"] == 50


# ---------------------------------------------------------------------------- drift / bias
def test_cusum_detects_shift_both_directions():
    assert cusum(np.zeros(15), 1.0)[0] == 0.0
    s, d = cusum(np.full(5, 3.0), 1.0)
    assert s == pytest.approx(10.0) and d == "up"
    assert cusum(np.full(5, -3.0), 1.0)[1] == "down"


def test_no_data_drift_on_stationary_history(frame):
    tt = frame["date"].iloc[-policy.DRIFT_RECENT_WINDOW - 1]
    r = data_drift(frame, tt)
    assert r["status"] == "OK" and not r["detected"] and r["statistic"] <= policy.CUSUM_H
    assert r["reference"]["source"] == "serving_model_training_window"


def test_volume_and_volatility_shift_detected(frame):
    tt = frame["date"].iloc[-policy.DRIFT_RECENT_WINDOW - 1]
    vol = frame.copy()
    vol.loc[len(vol) - 6:, "volume"] *= 5
    r = data_drift(vol, tt)
    assert r["detected"] and "log_volume" in r["drifted_signals"]
    wide = frame.copy()
    idx = wide.index[-8:]
    mid = (wide.loc[idx, "high"] + wide.loc[idx, "low"]) / 2
    wide.loc[idx, "high"] = mid + (wide.loc[idx, "high"] - mid) * 4 + wide.loc[idx, "close"] * 0.02
    wide.loc[idx, "low"] = mid - (mid - wide.loc[idx, "low"]) * 4 - wide.loc[idx, "close"] * 0.02
    assert "log_range" in data_drift(wide, tt)["drifted_signals"]


def test_drift_check_needs_enough_rows(frame):
    assert data_drift(frame.iloc[:40], None)["status"] == "INSUFFICIENT_DATA"


def test_performance_and_bias_drift_on_matured_labels():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 30).astype(float)
    calibrated = [{"probability_up": 0.5, "baseline_p": 0.5, "y": v} for v in y]
    assert performance_drift(calibrated)["detected"] is False
    biased = [{"probability_up": 0.9, "baseline_p": 0.5, "y": 0.0} for _ in range(30)]
    r = performance_drift(biased)
    assert r["bias_detected"] and r["perf_detected"] and r["detected"]
    few = performance_drift(biased[:5])
    assert few["status"] == "INSUFFICIENT_LABELS" and not few["detected"] and few["model_brier"] > 0.5
