"""FROZEN decision policy. Every threshold the system acts on lives here.

These values are part of the submitted source and are NOT read from the environment, so
runtime configuration cannot change them during replay. Rationale and the measurements
behind each number are in DECISIONS.md.
"""

# --------------------------------------------------------------------------- baseline
# Same rule as the instructor's scoring baseline: historical UP fraction over up to 60
# valid labeled transitions, clipped to [0.05, 0.95].
BASELINE_WINDOW = 60
BASELINE_CLIP = (0.05, 0.95)

# --------------------------------------------------------------------------- training
# Candidate families compared by walk-forward Brier on every training run (frozen set).
CANDIDATE_FAMILIES = ("logreg_c0.001", "logreg_c0.003", "logreg_c0.01", "rf_depth3")
SELECTION_FOLDS = 5          # expanding-window folds used for model selection
SELECTION_BLOCK = 60         # sessions per selection fold
HOLDOUT_SIZE = 120           # most recent labeled sessions held out for the quality gate
MIN_TRAIN_ROWS = 250         # labeled feature rows required before the holdout
PROBA_CLIP = (0.02, 0.98)    # safety clip on served probabilities
RANDOM_SEED = 42

# --------------------------------------------------------------------------- quality gate
# A candidate is promoted only if ALL checks pass; otherwise the incumbent keeps serving.
GATE_MAX_BRIER_VS_BASELINE = 1.01   # holdout Brier <= 1.01 x baseline holdout Brier
GATE_MAX_BRIER_VS_INCUMBENT = 0.005 # holdout Brier <= incumbent holdout Brier + 0.005
GATE_MAX_ABS_LOGIT = 3.0            # no holdout probability beyond ~[0.047, 0.953] (overconfidence)

# --------------------------------------------------------------------------- drift / bias
DRIFT_FEATURES = ("ret_1", "vol_20", "volume_z20", "range_pct")
DRIFT_REFERENCE_WINDOW = 250  # sessions of the serving model's training data used as reference
DRIFT_RECENT_WINDOW = 30      # most recent sessions compared against the reference
DRIFT_MIN_RECENT = 20         # minimum valid recent sessions before a data-drift verdict
PSI_BINS = 10
PSI_THRESHOLD = 0.25          # PSI > 0.25 on any drift feature = significant shift
# Performance / bias drift on MATURED labels only
PERF_MIN_MATURED = 20         # matured predictions required for a performance verdict
PERF_WINDOW = 30              # most recent matured predictions considered
PERF_BRIER_MARGIN = 0.03      # model Brier worse than baseline Brier by > 0.03 -> drift
BIAS_MAX_MEAN_ERROR = 0.20    # |mean(p - y)| above 0.20 on matured labels -> systematic bias
# After a drift-triggered retrain, the same alert is not re-actioned for this many events
RETRAIN_COOLDOWN_EVENTS = 5

# --------------------------------------------------------------------------- serving
# Minimum valid sessions needed to compute the latest feature row (features.MIN_HISTORY)
# plus the requirement that the as_of bar itself is valid; otherwise abstain.
MAX_RECENT_INVALID_FOR_PREDICTION = 0  # any invalid bar in the last 21 sessions -> INVALID_DATA
