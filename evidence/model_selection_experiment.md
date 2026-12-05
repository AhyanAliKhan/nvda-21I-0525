# Model-selection experiment (2026-12-05)

Walk-forward, expanding window, refit before every test block, on data-v2 features
(1238 labeled rows with complete features). Baseline = instructor rule (UP fraction of the
previous ≤60 labels, clipped to [0.05, 0.95]). Skill = 1 − Brier / baseline Brier.

## Round 1 — last 600 rows, 10 blocks of 60

| Model | Brier | AUC | Accuracy | Probability range |
|---|---:|---:|---:|---|
| LogReg C=0.01 | 0.24870 | 0.497 | 0.533 | 0.41–0.94 |
| LogReg C=0.1 | 0.25148 | 0.502 | 0.523 | 0.37–0.97 |
| LogReg C=1 | 0.25330 | 0.500 | 0.523 | 0.35–0.97 |
| HistGradientBoosting (depth 2) | 0.25063 | 0.505 | 0.520 | 0.36–0.76 |
| RandomForest (depth 3) | 0.24837 | 0.502 | 0.527 | 0.42–0.67 |
| Baseline (60-label UP rate) | 0.24942 | 0.472 | 0.547 | 0.47–0.72 |
| Constant (expanding-window UP rate) | 0.24691 | 0.490 | 0.572 | 0.51–0.54 |

Finding: AUC ≈ 0.50 for every model — next-day NVDA direction has very little learnable
signal. Weakly regularized models are overconfident (p up to 0.97) and lose to the baseline.

## Round 2 — stronger regularization, recency weighting (half-life 500 sessions)

| Model | Brier (last 600) | Skill | Brier (last 300) | Skill |
|---|---:|---:|---:|---:|
| LogReg C=0.001 | 0.24686 | +1.03% | 0.24548 | +2.36% |
| LogReg C=0.003 | 0.24740 | +0.81% | 0.24495 | +2.58% |
| LogReg C=0.01 | 0.24870 | +0.29% | 0.24498 | +2.56% |
| LogReg C=0.003, recency-weighted | 0.24748 | +0.78% | 0.24521 | +2.47% |
| LogReg C=0.01, recency-weighted | 0.24899 | +0.17% | 0.24510 | +2.52% |
| RandomForest depth 3 | 0.24768 | +0.70% | 0.24666 | +1.90% |
| RandomForest, recency-weighted | 0.24914 | +0.11% | 0.24747 | +1.57% |
| Baseline | 0.24942 | 0 | 0.25142 | 0 |

## Decisions taken from this

- Candidate set frozen to LogReg C ∈ {0.001, 0.003, 0.01} + RandomForest depth 3; every
  training run picks one by walk-forward Brier (5 folds × 60 sessions before the holdout).
- Recency weighting dropped (no gain in either window).
- HistGradientBoosting dropped (worst Brier, overconfident).
- Gate tolerances sized to the noise: with 120 holdout sessions the Brier standard error is
  ≈ 0.005, so the gate requires "not materially worse" (≤ 1.01 × baseline, ≤ incumbent + 0.005)
  rather than a precise win that 120 samples cannot resolve.

## Resulting training runs (MLflow, see mlflow_runs.json)

| Run | Data | Selected family | Holdout Brier | Baseline | Incumbent | Decision |
|---|---|---|---:|---:|---:|---|
| nvda-v1 | data-v1 (through 2017-02-07) | rf_depth3 | 0.24565 | 0.25565 | — | promoted (bootstrap) |
| nvda-v2 | data-v2 (through 2018-02-07) | logreg_c0.003 | 0.24340 | 0.24830 | 0.24424 | promoted |
