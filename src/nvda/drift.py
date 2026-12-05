"""Drift and bias detection (data distribution + matured prediction performance).

Data drift: two-sided CUSUM on standardized daily signals. Reference = the last
DRIFT_REFERENCE_WINDOW visible sessions on or before the serving model's trained_through
(the regime the model was fitted on); if too few are visible, the sessions immediately
before the recent window. All thresholds come from nvda.policy (frozen).

Performance/bias drift uses only MATURED predictions, i.e. events whose target-date close
is now visible and valid; outcomes are never inferred from anything else.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from nvda import policy
from nvda.features import FEATURE_COLUMNS, build_features


def drift_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Per-session monitoring signals (not model features): volatility and volume level."""
    close = df["close"].astype(float)
    r = np.log(close).diff()
    out = pd.DataFrame({
        "date": df["date"],
        "log_absret": np.log(r.abs() + 1e-3),
        "log_range": np.log((df["high"] - df["low"]) / close + 1e-4),
        "log_volume": np.log1p(df["volume"].astype(float)),
    })
    return out.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def cusum(z: np.ndarray, k: float) -> tuple[float, str | None]:
    """Max of the two-sided CUSUM over the sequence; returns (statistic, direction)."""
    hi = lo = best = 0.0
    direction = None
    for v in z:
        hi = max(0.0, hi + v - k)
        lo = max(0.0, lo - v - k)
        if hi > best:
            best, direction = hi, "up"
        if lo > best:
            best, direction = lo, "down"
    return best, direction


def _reference(sig: pd.DataFrame, trained_through: str | None) -> tuple[pd.DataFrame, str]:
    recent_start = len(sig) - policy.DRIFT_RECENT_WINDOW
    if trained_through:
        ref = sig[sig["date"] <= trained_through].tail(policy.DRIFT_REFERENCE_WINDOW)
        if len(ref) >= policy.DRIFT_MIN_REFERENCE:
            return ref, "serving_model_training_window"
    lo = max(0, recent_start - policy.DRIFT_REFERENCE_WINDOW)
    return sig.iloc[lo:max(lo, recent_start)], "rolling_before_recent_window"


def data_drift(df: pd.DataFrame, trained_through: str | None) -> dict[str, Any]:
    """CUSUM data-drift verdict on validated, ascending history `df`."""
    sig = drift_signals(df)
    base = {"method": "two_sided_cusum", "k": policy.CUSUM_K, "threshold": policy.CUSUM_H,
            "recent_window": policy.DRIFT_RECENT_WINDOW, "reference_window": policy.DRIFT_REFERENCE_WINDOW}
    if len(sig) < policy.DRIFT_MIN_RECENT + policy.DRIFT_MIN_REFERENCE:
        return base | {"status": "INSUFFICIENT_DATA", "detected": False, "statistic": None,
                       "rows": len(sig)}
    ref, source = _reference(sig, trained_through)
    recent = sig.tail(policy.DRIFT_RECENT_WINDOW)
    if trained_through and source == "serving_model_training_window":
        recent = recent[recent["date"] > ref["date"].iloc[-1]] if len(recent) else recent
        # sessions the model was trained on are not "recent" evidence of drift
    if len(recent) < policy.DRIFT_MIN_RECENT:
        # fall back to the full recent window when the model is very fresh
        recent = sig.tail(policy.DRIFT_RECENT_WINDOW)
        fresh = True
    else:
        fresh = False
    signals: dict[str, Any] = {}
    for col in policy.DRIFT_SIGNALS:
        mu, sd = float(ref[col].mean()), float(ref[col].std())
        if not math.isfinite(sd) or sd <= 0:
            signals[col] = {"cusum": None, "reason": "degenerate_reference"}
            continue
        z = ((recent[col] - mu) / sd).to_numpy()
        stat, direction = cusum(z, policy.CUSUM_K)
        signals[col] = {"cusum": round(stat, 4), "direction": direction,
                        "ref_mean": round(mu, 5), "ref_std": round(sd, 5),
                        "recent_mean": round(float(recent[col].mean()), 5),
                        "detected": stat > policy.CUSUM_H}
    stats = [s["cusum"] for s in signals.values() if s.get("cusum") is not None]
    statistic = max(stats) if stats else None
    detected = any(s.get("detected") for s in signals.values())
    return base | {
        "status": "DETECTED" if detected else "OK",
        "detected": bool(detected),
        "statistic": statistic,
        "drifted_signals": [c for c, s in signals.items() if s.get("detected")],
        "signals": signals,
        "reference": {"source": source, "rows": len(ref), "first_date": str(ref["date"].iloc[0]),
                      "last_date": str(ref["date"].iloc[-1])},
        "recent": {"rows": len(recent), "first_date": str(recent["date"].iloc[0]),
                   "last_date": str(recent["date"].iloc[-1]), "overlaps_training": fresh},
    }


def performance_drift(matured: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired Brier test vs the causal baseline, and calibration-in-the-large bias test.

    Each matured item: {"probability_up", "baseline_p", "y"} for a PREDICTED event.
    """
    m = matured[-policy.PERF_WINDOW:]
    n = len(m)
    base = {"method": "paired_brier_z + mean_error_z", "matured": n, "min_matured": policy.PERF_MIN_MATURED,
            "perf_z_threshold": policy.PERF_Z, "bias_z_threshold": policy.BIAS_Z}
    if n == 0:
        return base | {"status": "INSUFFICIENT_LABELS", "detected": False, "perf_detected": False,
                       "bias_detected": False}
    p = np.array([x["probability_up"] for x in m], float)
    b = np.array([x["baseline_p"] for x in m], float)
    y = np.array([x["y"] for x in m], float)
    if n < policy.PERF_MIN_MATURED:   # report the scores, but no verdict on too few labels
        return base | {"status": "INSUFFICIENT_LABELS", "detected": False, "perf_detected": False,
                       "bias_detected": False, "model_brier": round(float(np.mean((p - y) ** 2)), 6),
                       "baseline_brier": round(float(np.mean((b - y) ** 2)), 6)}
    d = (p - y) ** 2 - (b - y) ** 2                       # >0 = model worse than baseline
    se_d = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("inf")
    if se_d > 0:
        perf_z = float(d.mean() / se_d)
    else:  # identical loss gap on every event: any nonzero gap is certain, not "no evidence"
        perf_z = 0.0 if d.mean() == 0 else math.copysign(1e6, float(d.mean()))
    err = p - y
    se_e = math.sqrt(float(np.mean(p * (1 - p))) / n)
    bias_z = float(err.mean() / se_e) if se_e > 0 else 0.0
    perf, bias = perf_z > policy.PERF_Z, abs(bias_z) > policy.BIAS_Z
    return base | {
        "status": "DETECTED" if (perf or bias) else "OK",
        "detected": bool(perf or bias), "perf_detected": bool(perf), "bias_detected": bool(bias),
        "model_brier": round(float(np.mean((p - y) ** 2)), 6),
        "baseline_brier": round(float(np.mean((b - y) ** 2)), 6),
        "perf_z": round(perf_z, 4), "mean_error": round(float(err.mean()), 6), "bias_z": round(bias_z, 4),
        "accuracy": round(float(np.mean((p > 0.5) == (y == 1))), 4),
    }


def extreme_feature_z(df: pd.DataFrame, trained_through: str | None) -> dict[str, Any]:
    """Max |z| of the latest feature row against the reference feature distribution."""
    feats = build_features(df)
    feats.insert(0, "date", df["date"].to_numpy())
    feats = feats.dropna()
    if len(feats) < policy.DRIFT_MIN_REFERENCE + 1:
        return {"max_abs_z": None, "feature": None, "threshold": policy.DRIFT_UNSAFE_MAX_Z}
    hist = feats.iloc[:-1]
    ref = hist[hist["date"] <= trained_through].tail(policy.DRIFT_REFERENCE_WINDOW) if trained_through else hist.iloc[0:0]
    if len(ref) < policy.DRIFT_MIN_REFERENCE:
        ref = hist.tail(policy.DRIFT_REFERENCE_WINDOW)
    last = feats.iloc[-1]
    worst, name = 0.0, None
    for col in FEATURE_COLUMNS:
        sd = float(ref[col].std())
        if sd > 0 and math.isfinite(sd):
            z = abs(float(last[col]) - float(ref[col].mean())) / sd
            if z > worst:
                worst, name = z, col
    return {"max_abs_z": round(worst, 3), "feature": name, "threshold": policy.DRIFT_UNSAFE_MAX_Z,
            "unsafe": worst > policy.DRIFT_UNSAFE_MAX_Z}
