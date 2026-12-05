"""Chronological, leakage-safe design: features, labels, folds, holdout and training cutoff."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nvda import policy
from nvda.agent import baseline_probability
from nvda.features import FEATURE_COLUMNS, MIN_HISTORY, build_features, latest_feature_row
from nvda.model import baseline_probs, make_dataset


def test_features_at_t_do_not_change_when_the_future_changes(frame):
    t = 300
    base = build_features(frame).iloc[: t + 1]
    future = frame.copy()
    future.loc[t + 1:, ["open", "high", "low", "close"]] *= 3.0   # rewrite everything after t
    future.loc[t + 1:, "volume"] *= 7
    pd.testing.assert_frame_equal(build_features(future).iloc[: t + 1], base)


def test_features_are_scale_free(frame):
    scaled = frame.copy()
    scaled[["open", "high", "low", "close"]] *= 0.1   # e.g. a split-adjusted basis
    a, b = build_features(frame).dropna(), build_features(scaled).dropna()
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-9, atol=1e-12)


def test_latest_feature_row_needs_min_history(frame):
    assert latest_feature_row(frame.iloc[: MIN_HISTORY - 1]) is None
    row = latest_feature_row(frame.iloc[: MIN_HISTORY + 5])
    assert row is not None and list(row.columns) == FEATURE_COLUMNS


def test_dataset_never_trains_on_the_unlabeled_last_row(frame):
    ds = make_dataset(frame)
    last = frame["date"].iloc[-1]
    assert last not in set(ds.dates)                 # final visible row has no known target
    assert ds.last_date == last                      # but its close is the last label used
    assert ds.dates.is_monotonic_increasing and len(ds.X) == len(ds.y)
    # label of row t is close[t+1] > close[t]
    i = 50
    d = ds.dates.iloc[i]
    pos = frame.index[frame["date"] == d][0]
    assert ds.y.iloc[i] == float(frame["close"].iloc[pos + 1] > frame["close"].iloc[pos])


def test_baseline_uses_only_past_labels(frame):
    ds = make_dataset(frame)
    p = baseline_probs(ds.y, 200, 201)[0]
    past = ds.y.iloc[200 - policy.BASELINE_WINDOW:200].mean()
    assert p == np.clip(past, *policy.BASELINE_CLIP)


def test_live_baseline_matches_instructor_rule(frame):
    y = (frame["close"].shift(-1) > frame["close"]).astype(float).iloc[:-1].tail(60)
    assert baseline_probability(frame) == float(np.clip(y.mean(), 0.05, 0.95))


def test_training_cutoff_and_holdout_are_chronological(trained_registry, frame):
    m = trained_registry.current()
    assert m["trained_through"] == frame["date"].iloc[-1]          # <= as_of of the data used
    assert m["first_train_date"] < m["holdout"]["first_date"] <= m["holdout"]["last_date"]
    assert m["holdout"]["rows"] == policy.HOLDOUT_SIZE
    assert m["holdout"]["last_date"] < m["trained_through"]        # last labeled row is t-1
