# Screenshots (2026-12-05, compose replay against the dev mock)

| File | Shows |
|---|---|
| `slack_alerts.png` | Real Alertmanager → Slack delivery in #nvda-alerts: `NVDADataValidationFailure` (data quality) and `NVDADriftDetected` firing (CUSUM 8.285 vs h = 6), then resolving. Cropped to the channel; workspace members and URLs removed |
| `grafana_overview_1.png` | Provisioned dashboard `nvda-overview`: agent READY, serving model nvda-v7, accepted predictions by status, drift statistic vs the frozen threshold h, with drift and model-change annotations |
| `grafana_overview_2.png` | Data validation failures, submission and evidence failures, model retrains by outcome (promoted), event-processing latency, matured-label Brier, latest probability_up |
| `grafana_overview_3.png` | Latency p50/p95/mean, matured-label Brier (model vs 60-label baseline), latest probability_up, training-in-progress vs service-up |

The run behind these images is described in `../compose_replay/README.md`, and its raw exports
(Alertmanager alerts and notification counters, Prometheus panel query results) are in the same folder.
