# Drift-threshold calibration (2026-12-05)

Reproduce: `python scripts/drift_calibration.py --step 4` (uses the frozen `nvda.drift` code).

## Why the provisional PSI design was replaced

The provisional plan used PSI (10 bins, recent 30 vs reference 250, threshold 0.25).
Measured on the development data with no injected change:

| Design | Null alert rate |
|---|---:|
| PSI 10 bins, empty bins floored at 1e-4 | ~100% (each empty bin adds ~0.7) |
| PSI 10 bins, Laplace-smoothed | 98.5% at 0.25 |
| PSI 5 bins, per-feature thresholds | 16% |

PSI from only 30 recent sessions was too noisy at the planned threshold, and responded
slowly: with volatility doubled for the last 10 sessions it fired only 29% of the time,
because 10 drifted sessions are a minority of the 30-session window. A replay may contain only
10–20 events, so a detector this slow is of little use.

## Adopted: two-sided CUSUM on standardized daily signals

Signals: `log|return|`, `log((high-low)/close)`, `log1p(volume)`.
Reference = the last 120 visible sessions the serving model was trained on.
Recent window = 15 sessions. Allowance k = 1.0 sd. Threshold h = 6.0.
An alert is raised when any signal's max(S+, S-) exceeds h.

| Scenario (development data, 275 positions) | Alert rate |
|---|---:|
| null (no injection) | 0.102 |
| volatility x2, last 3 sessions | 0.182 |
| volatility x2, last 5 | 0.305 |
| volatility x2, last 8 | 0.513 |
| volatility x0.5, last 8 | 0.582 |
| volume x3, last 3 | 0.404 |
| volume x3, last 5 | 0.756 |
| volume x3, last 8 | 0.924 |

The 10% null rate is not pure noise. NVDA's volume roughly doubled and its volatility rose
between 2016 and 2018, so part of it is genuine regime change. An alert only triggers
retraining, and the quality gate prevents a worse model from being deployed, so a false alarm
costs compute, not prediction quality. A cooldown of 5 events stops one regime shift from
causing repeated retrains.

Alternatives tested and rejected:
- k = 0.5: 53% null alert rate.
- 250-session reference: 21% null alert rate. The stale reference flags slow trends.
- 30-session window: 32% null alert rate.

## Performance and bias, on matured labels only

- **Performance:** a paired z-test on the per-event Brier difference (model − causal
  baseline) over the last ≤30 matured predictions. Drift is declared when z > 2.33
  (one-sided 1%), with at least 15 matured predictions.
- **Bias:** calibration in the large. z = mean(p − y) / sqrt(mean p(1−p) / n), and bias is
  declared when |z| > 2.58 (two-sided 1%).
- Both thresholds scale with n, which avoids the high false-alarm rate a fixed margin
  (e.g. Brier + 0.03) has at small n: the per-event Brier difference has an sd of ~0.05.
