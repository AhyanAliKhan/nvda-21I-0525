"""Reproduce the drift-threshold calibration with the frozen implementation (nvda.drift).

    python scripts/drift_calibration.py [--data data/nvda.csv] [--step 3]

For every position t in the development data, the model is assumed trained through
t - RECENT, and data_drift() is evaluated on history up to t:
  - null: real data, unchanged (alerts here are false alarms or genuine NVDA regime change);
  - injected: the last m sessions are transformed (volatility x2 / x0.5, volume x3).
Prints the alert rate per scenario. Development data only; no central API.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda import policy  # noqa: E402
from nvda.data import load_csv, to_frame, validate_bars  # noqa: E402
from nvda.drift import data_drift  # noqa: E402


def scale_vol(df, k, m):
    """Scale the last m sessions' log-returns and ranges around the previous close by k."""
    d = df.copy()
    for i in range(len(d) - m, len(d)):
        prev = d.at[i - 1, "close"]
        for c in ("open", "high", "low", "close"):
            d.at[i, c] = prev * float(np.exp(k * np.log(df.at[i, c] / df.at[i - 1, "close"])))
        hi, lo = d.loc[i, ["open", "high", "low", "close"]].max(), d.loc[i, ["open", "high", "low", "close"]].min()
        d.at[i, "high"], d.at[i, "low"] = hi, lo
    return d


def scale_volume(df, k, m):
    d = df.copy()
    d.loc[len(d) - m:, "volume"] = (d.loc[len(d) - m:, "volume"] * k).round().astype(int)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nvda.csv")
    ap.add_argument("--step", type=int, default=3)
    args = ap.parse_args()
    df = to_frame(validate_bars(load_csv(args.data)).valid)
    start = policy.DRIFT_REFERENCE_WINDOW + policy.DRIFT_RECENT_WINDOW + 25
    positions = range(start, len(df), args.step)
    scenarios = {"null (no injection)": lambda h, m: h}
    for m in (3, 5, 8):
        scenarios[f"volatility x2, last {m}"] = lambda h, m=m: scale_vol(h, 2.0, m)
        scenarios[f"volatility x0.5, last {m}"] = lambda h, m=m: scale_vol(h, 0.5, m)
        scenarios[f"volume x3, last {m}"] = lambda h, m=m: scale_volume(h, 3.0, m)
    print(f"positions={len(positions)} k={policy.CUSUM_K} h={policy.CUSUM_H} "
          f"ref={policy.DRIFT_REFERENCE_WINDOW} recent={policy.DRIFT_RECENT_WINDOW}")
    print("| Scenario | Alert rate |\n|---|---:|")
    for name, fn in scenarios.items():
        hits = 0
        for t in positions:
            hist = df.iloc[: t + 1].reset_index(drop=True)
            trained_through = hist["date"].iloc[-policy.DRIFT_RECENT_WINDOW - 1]
            m = int(name.rsplit(" ", 1)[-1]) if "last" in name else 0
            res = data_drift(fn(hist, m) if m else hist, trained_through)
            hits += bool(res["detected"])
        print(f"| {name} | {hits / len(positions):.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
