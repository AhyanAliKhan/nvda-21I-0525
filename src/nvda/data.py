"""Data ingestion, normalization, validation and canonical hashing for NVDA daily bars.

Rules follow the dataset table in the assignment README:
- date: valid ISO YYYY-MM-DD, unique within a snapshot
- open/high/low/close: finite, positive numbers
- low <= min(open, close), high >= max(open, close), low <= high
- volume: nonnegative integer (fractional or negative values are invalid)

Invalid rows are reported with reasons and are never repaired or fabricated.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close")


# --------------------------------------------------------------------------- ingestion
def load_csv(path: str | Path) -> list[dict[str, Any]]:
    """Load the development CSV as a list of raw bar dicts (same shape as the API's bars)."""
    df = pd.read_csv(path, dtype={"date": str})
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV {path} is missing required columns: {missing}")
    bars = []
    for rec in df[list(REQUIRED_COLUMNS)].to_dict(orient="records"):
        bars.append({k: _to_native(v) for k, v in rec.items()})
    return bars


def _to_native(v: Any) -> Any:
    """Convert pandas/numpy scalars to plain Python; NaN becomes None (missing)."""
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def extract_symbol(source_csv: str | Path, symbol: str = "NVDA", until: str | None = None) -> pd.DataFrame:
    """Filter a multi-ticker file (date,open,high,low,close,volume,Name) to one symbol."""
    df = pd.read_csv(source_csv, dtype={"date": str})
    if "Name" in df.columns:
        df = df[df["Name"] == symbol].drop(columns=["Name"])
    df = df[list(REQUIRED_COLUMNS)].sort_values("date", kind="stable")
    if until:
        df = df[df["date"] <= until]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- validation
@dataclass
class ValidationReport:
    """Result of validating one snapshot."""

    total_rows: int
    valid: list[dict[str, Any]] = field(default_factory=list)   # normalized valid bars, ascending
    invalid: list[dict[str, Any]] = field(default_factory=list) # {"index", "date", "reasons", "bar"}
    duplicate_dates: list[str] = field(default_factory=list)
    out_of_order: bool = False

    @property
    def n_invalid(self) -> int:
        return len(self.invalid)

    @property
    def ok(self) -> bool:
        return not self.invalid and not self.duplicate_dates

    def summary(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "valid_rows": len(self.valid),
            "invalid_rows": self.n_invalid,
            "duplicate_dates": self.duplicate_dates,
            "out_of_order": self.out_of_order,
            "invalid_examples": [
                {"date": r["date"], "reasons": r["reasons"]} for r in self.invalid[:10]
            ],
        }


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _valid_date(v: Any) -> bool:
    if not isinstance(v, str) or len(v) != 10:
        return False
    try:
        return _date.fromisoformat(v).isoformat() == v
    except ValueError:
        return False


def validate_bar(bar: Any) -> list[str]:
    """Return the list of rule violations for one bar (empty list = valid)."""
    if not isinstance(bar, dict):
        return ["not_an_object"]
    reasons: list[str] = []
    for col in REQUIRED_COLUMNS:
        if col not in bar or bar[col] is None:
            reasons.append(f"missing_{col}")
    if reasons:
        return reasons

    if not _valid_date(bar["date"]):
        reasons.append("invalid_date")

    prices_ok = True
    for col in PRICE_COLUMNS:
        v = bar[col]
        if not _is_number(v):
            reasons.append(f"non_numeric_{col}")
            prices_ok = False
        elif not math.isfinite(v):
            reasons.append(f"non_finite_{col}")
            prices_ok = False
        elif v <= 0:
            reasons.append(f"non_positive_{col}")
            prices_ok = False
    if prices_ok:
        o, h, lo, c = (float(bar[k]) for k in PRICE_COLUMNS)
        if lo > h:
            reasons.append("low_above_high")
        if h < max(o, c):
            reasons.append("high_below_open_or_close")
        if lo > min(o, c):
            reasons.append("low_above_open_or_close")

    vol = bar["volume"]
    if not _is_number(vol):
        reasons.append("non_numeric_volume")
    elif not math.isfinite(vol):
        reasons.append("non_finite_volume")
    elif float(vol) != int(vol):
        reasons.append("fractional_volume")
    elif vol < 0:
        reasons.append("negative_volume")
    return reasons


def normalize_bar(bar: dict[str, Any]) -> dict[str, Any]:
    """Return a clean copy of a VALID bar with canonical Python types."""
    return {
        "date": bar["date"],
        "open": float(bar["open"]),
        "high": float(bar["high"]),
        "low": float(bar["low"]),
        "close": float(bar["close"]),
        "volume": int(bar["volume"]),
    }


def validate_bars(bars: Iterable[Any]) -> ValidationReport:
    """Validate a whole snapshot.

    Every row sharing a duplicated date is treated as invalid: the snapshot is ambiguous
    for that date and we refuse to guess which row is right.
    """
    bars = list(bars)
    report = ValidationReport(total_rows=len(bars))
    dates = [b.get("date") if isinstance(b, dict) else None for b in bars]
    seen: dict[Any, int] = {}
    for d in dates:
        seen[d] = seen.get(d, 0) + 1
    dup = {d for d, n in seen.items() if n > 1 and d is not None}
    report.duplicate_dates = sorted(str(d) for d in dup)

    str_dates = [d for d in dates if isinstance(d, str)]
    report.out_of_order = str_dates != sorted(str_dates)

    for i, bar in enumerate(bars):
        reasons = validate_bar(bar)
        d = bar.get("date") if isinstance(bar, dict) else None
        if d in dup:
            reasons.append("duplicate_date")
        if reasons:
            report.invalid.append({"index": i, "date": d, "reasons": reasons, "bar": bar})
        else:
            report.valid.append(normalize_bar(bar))
    report.valid.sort(key=lambda b: b["date"])
    return report


def to_frame(valid_bars: list[dict[str, Any]]) -> pd.DataFrame:
    """DataFrame of validated bars indexed by position, ascending date."""
    df = pd.DataFrame(valid_bars, columns=list(REQUIRED_COLUMNS))
    return df.sort_values("date", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- labels
def make_labels(df: pd.DataFrame) -> pd.Series:
    """y_t = 1 if close[t+1] > close[t] else 0 (ties DOWN). Last row has no label (NaN)."""
    nxt = df["close"].shift(-1)
    y = (nxt > df["close"]).astype("float")
    y[nxt.isna()] = float("nan")
    return y


# --------------------------------------------------------------------------- hashing
def canonical_json(bars: list[Any]) -> str:
    """Canonical serialization from the integration contract.

    Bars sorted by date (stable for duplicate dates), recursively sorted keys, compact
    separators, UTF-8, no NaN. Raises ValueError when the snapshot cannot be serialized.
    """
    ordered = sorted(bars, key=lambda b: str(b.get("date")) if isinstance(b, dict) else "")
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def snapshot_sha256(bars: list[Any]) -> str | None:
    """Lowercase SHA-256 hex of the canonical snapshot, or None if it cannot be serialized."""
    try:
        payload = canonical_json(bars)
    except (ValueError, TypeError):
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
