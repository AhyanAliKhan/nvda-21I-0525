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
GATE_MIN_INCUMBENT_OOS = 30         # incumbent compared only on holdout rows it never saw (>= 30)

# --------------------------------------------------------------------------- drift / bias
# Data drift: two-sided CUSUM on standardized daily signals (calibrated on the development
# data, see evidence/drift_calibration.md). Recomputed from visible history every event, so it
# is deterministic and survives restarts.
DRIFT_SIGNALS = ("log_absret", "log_range", "log_volume")  # log|r|, log((H-L)/C), log1p(volume)
DRIFT_REFERENCE_WINDOW = 120  # last sessions the serving model was trained on (its regime)
DRIFT_MIN_REFERENCE = 60      # fewer visible reference rows -> rolling reference before recent window
DRIFT_RECENT_WINDOW = 15      # most recent sessions accumulated by the CUSUM
DRIFT_MIN_RECENT = 10         # minimum valid recent sessions before any data-drift verdict
CUSUM_K = 1.0                 # allowance, in reference standard deviations
CUSUM_H = 6.0                 # decision threshold on max(S+, S-) of any signal
# Performance / bias drift on MATURED labels only (outcome known from a later valid close)
PERF_MIN_MATURED = 15         # matured predictions required for a performance/bias verdict
PERF_WINDOW = 30              # most recent matured predictions considered
PERF_Z = 2.33                 # paired one-sided z (model Brier - baseline Brier) > 2.33 (1%) -> drift
BIAS_Z = 2.58                 # two-sided calibration-in-the-large z on mean(p - y) > 2.58 (1%) -> bias
# A detected alert is actionable only if no retrain was requested in the last N processed events
RETRAIN_COOLDOWN_EVENTS = 5

# --------------------------------------------------------------------------- serving
# Abstention policy (no abstention for ordinary uncertainty):
#   INVALID_DATA      the as_of bar is missing/invalid/duplicated in the authoritative snapshot
#   INSUFFICIENT_DATA fewer than features.MIN_HISTORY consecutive valid sessions to build features
#   MODEL_UNAVAILABLE no serving model passes its hash check (after fallback)
#   DRIFT_UNSAFE      a feature lies > DRIFT_UNSAFE_MAX_Z reference std devs from the reference
#                     mean: far outside anything the model was fitted on (e.g. a unit/scale error
#                     that still passes OHLC checks). A real +30% NVDA day is about 12 sd.
DRIFT_UNSAFE_MAX_Z = 20.0
