"""Data ingestion, validation, labels, canonical hashing and snapshot history."""
from __future__ import annotations

import json
import math

import pytest

from conftest import REAL_CSV
from nvda.data import (canonical_json, load_csv, make_labels, snapshot_sha256, to_frame, validate_bar,
                       validate_bars)
from nvda.store import HistoryStore

GOOD = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000}


@pytest.mark.parametrize("change, reason", [
    ({"close": None}, "missing_close"),
    ({"volume": -5}, "negative_volume"),
    ({"volume": 10.5}, "fractional_volume"),
    ({"open": "n/a"}, "non_numeric_open"),
    ({"close": float("nan")}, "non_finite_close"),
    ({"low": -1.0}, "non_positive_low"),
    ({"high": 118.0}, "low_above_high"),
    ({"high": 122.0}, "high_below_open_or_close"),
    ({"low": 121.0}, "low_above_open_or_close"),
    ({"date": "2025-02-30"}, "invalid_date"),
    ({"date": "06/03/2025"}, "invalid_date"),
    ({"volume": True}, "non_numeric_volume"),
])
def test_malformed_bar_is_rejected_with_reason(change, reason):
    assert reason in validate_bar(GOOD | change)


def test_valid_bar_and_zero_volume_accepted():
    assert validate_bar(GOOD) == []
    assert validate_bar(GOOD | {"volume": 0}) == []          # zero volume is permitted by the API
    assert validate_bar(GOOD | {"volume": 210000000.0}) == []  # integral float volume is fine


def test_non_object_and_missing_fields():
    assert validate_bar(["2025-03-06", 1, 2, 3, 4, 5]) == ["not_an_object"]
    assert "missing_volume" in validate_bar({k: v for k, v in GOOD.items() if k != "volume"})


def test_duplicate_dates_invalidate_every_copy_and_valid_rows_are_normalized():
    rows = [GOOD | {"date": "2025-03-05", "close": 121.0}, GOOD, GOOD | {"close": 122.0},
            GOOD | {"date": "2025-03-07", "volume": 5.0}]
    rep = validate_bars(rows)
    assert rep.duplicate_dates == ["2025-03-06"]
    assert sorted(r["index"] for r in rep.invalid) == [1, 2]
    assert [b["date"] for b in rep.valid] == ["2025-03-05", "2025-03-07"]
    assert isinstance(rep.valid[1]["volume"], int) and isinstance(rep.valid[0]["open"], float)


def test_out_of_order_snapshot_is_detected_and_sorted():
    rows = [GOOD | {"date": "2025-03-07"}, GOOD]
    rep = validate_bars(rows)
    assert rep.out_of_order and [b["date"] for b in rep.valid] == ["2025-03-06", "2025-03-07"]


def test_labels_ties_are_down_and_last_row_unlabeled():
    df = to_frame([GOOD | {"date": d, "close": c, "high": 200.0, "low": 1.0}
                   for d, c in [("2025-03-03", 10), ("2025-03-04", 11), ("2025-03-05", 11), ("2025-03-06", 9)]])
    y = make_labels(df)
    assert list(y[:3]) == [1.0, 0.0, 0.0] and math.isnan(y.iloc[3])


def test_canonical_hash_matches_reference_serialization():
    bars = [GOOD | {"date": "2025-03-07"}, GOOD]
    ref = json.dumps(sorted(bars, key=lambda b: b["date"]), sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False)
    assert canonical_json(bars) == ref
    reordered = [{k: b[k] for k in reversed(list(b))} for b in reversed(bars)]
    assert snapshot_sha256(reordered) == snapshot_sha256(bars)
    assert len(snapshot_sha256(bars)) == 64 and snapshot_sha256(bars) == snapshot_sha256(bars).lower()


def test_hash_is_none_when_snapshot_cannot_be_serialized():
    assert snapshot_sha256([GOOD | {"close": float("nan")}]) is None


def test_history_keeps_latest_snapshot_authoritative_and_never_fabricates(tmp_path):
    h = HistoryStore(tmp_path, "s1")
    d1, d2, d3 = (GOOD | {"date": d} for d in ("2025-03-05", "2025-03-06", "2025-03-07"))
    h.merge([d1, d2])
    r = h.merge([d1, d2 | {"close": None}, d3])      # d2 malformed in the newer snapshot
    assert [b["date"] for b in h.ordered()] == ["2025-03-05", "2025-03-07"]
    assert r["removed_dates"] == ["2025-03-06"]
    r = h.merge([d2 | {"close": 122.5}, d3])         # repaired on the next release
    assert r["repaired_dates"] == [] and h.bars["2025-03-06"]["close"] == 122.5
    assert "2025-03-05" in h.bars                      # older valid history outside the window kept
    assert HistoryStore(tmp_path, "s1").bars == h.bars  # persisted


@pytest.mark.skipif(not REAL_CSV.exists(), reason="DVC data not pulled")
def test_development_csv_is_clean_and_matches_dvc_manifest():
    bars = load_csv(REAL_CSV)
    rep = validate_bars(bars)
    assert rep.ok and len(rep.valid) == len(bars) >= 1000
    manifest = json.loads((REAL_CSV.parents[1] / "evidence" / "data_manifest.json").read_text())
    versions = manifest["versions"] if "versions" in manifest else manifest
    shas = json.dumps(versions)
    assert snapshot_sha256(bars) in shas
