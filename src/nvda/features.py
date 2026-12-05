"""Causal, scale-free features for next-session direction.

Every feature at row t uses only rows <= t (rolling windows and shift(+k) only; never
shift(-k)). Features are ratios/returns/z-scores, so a change in price level or a
split-adjusted basis does not by itself move them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10",
    "vol_5", "vol_20", "vol_ratio",
    "range_pct", "body_pct", "gap",
    "dist_ma10", "dist_ma20",
    "volume_z20",
]
# Longest lookback: 20-session rolling window on 1-day returns needs 21 rows.
MIN_HISTORY = 21


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame aligned with df (same index) containing FEATURE_COLUMNS.

    Rows without enough history contain NaN and must be dropped by the caller.
    """
    close = df["close"].astype(float)
    logc = np.log(close)
    r1 = logc.diff()

    f = pd.DataFrame(index=df.index)
    f["ret_1"] = r1
    f["ret_2"] = r1.shift(1)
    f["ret_3"] = r1.shift(2)
    f["ret_5"] = logc - logc.shift(5)
    f["ret_10"] = logc - logc.shift(10)
    f["vol_5"] = r1.rolling(5).std()
    f["vol_20"] = r1.rolling(20).std()
    f["vol_ratio"] = f["vol_5"] / f["vol_20"]
    f["range_pct"] = (df["high"] - df["low"]) / close
    f["body_pct"] = (close - df["open"]) / df["open"]
    f["gap"] = np.log(df["open"] / close.shift(1))
    f["dist_ma10"] = close / close.rolling(10).mean() - 1.0
    f["dist_ma20"] = close / close.rolling(20).mean() - 1.0
    lv = np.log1p(df["volume"].astype(float))          # log1p: volume 0 is valid
    sd = lv.rolling(20).std()
    f["volume_z20"] = (lv - lv.rolling(20).mean()) / sd.replace(0.0, np.nan)
    return f.replace([np.inf, -np.inf], np.nan)[FEATURE_COLUMNS]


def latest_feature_row(df: pd.DataFrame) -> pd.DataFrame | None:
    """Features for the last row (the as_of session), or None if history is insufficient."""
    if len(df) < MIN_HISTORY:
        return None
    row = build_features(df).iloc[[-1]]
    return None if row.isna().any(axis=None) else row
