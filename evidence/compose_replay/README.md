# Docker Compose deployment: replay against the dev mock, Slack alerting, persistence (2026-12-05)

The full stack ran under `docker compose --profile dev up --build -d` with the app switched to
replay against the `mock-market` service through shell overrides (`DATA_MODE=replay`,
`MARKET_API_URL=http://mock-market:9000`, `SESSION_ID=mock-01`). The private `.env` was not
edited. The mock released 30 events with malformed bars at events 5 and 12 and with
volatility ×2.5 and volume ×3 from event 15. All files in this folder were exported from
the running containers and named volumes.

| Check | Result |
|---|---|
| Containers | app (healthy), mlflow, prometheus, alertmanager, grafana, mock-market (dev profile) |
| Fresh-volume start | No model existed, so the agent bootstrapped automatically (TRAIN → QUALITY_CHECK PASS → PROMOTE) and served without any manual command |
| Replay | 30/30 accepted. 28 PREDICTED and 2 ABSTAINED with INVALID_DATA (events 5 and 12). 171 agent-events accepted, 0 pending |
| Automatic adaptation | Warm-up retrain (the serving model was trained beyond the visible data), then 3 drift-triggered retrains, all promoted. Serving model at the end: nvda-v6 |
| Scoring by the mock (28 clean events) | Model Brier 0.2530 vs baseline 0.2686 (`mock_score.json`) |
| Prometheus | Targets nvda-app, prometheus and alertmanager all up. All 8 rules healthy. Panel query results in `prometheus_panel_queries.json` |
| **Alertmanager → Slack** | `NVDADataValidationFailure` (07:40:05Z) and `NVDADriftDetected` (07:41:20Z) fired. `alertmanager_notifications_total{integration="slack"} 2`, all failure counters 0 (`alertmanager_slack_notifications.txt`). The messages arrived in the private Slack channel #nvda-alerts |
| `make test` in the container | `docker compose exec app make test` → 72 passed |
| `make train` in the container | Promoted a new model. The running agent served it within one poll, without a restart ("serving model reloaded") |
| Persistence | After `docker compose down` and `up`, the agent reloaded nvda-v6 without retraining. 186 trace lines, 32 raw snapshots and all MLflow runs (with artifacts) were still in the named volumes |
| Secrets | The webhook is only in `.env` and in a 0600 file inside the alertmanager container. No token or webhook appears in the exported files |

## Bugs found during this deployment (each fixed in its own commit)

- In offline mode the agent took up to 30 s to serve a model promoted by `make train`. It now
  checks for model changes every poll.
- MLflow `data_version` showed `unversioned` or `dev-csv` instead of the DVC md5 or the replay
  window. Fixed in "fix(lineage)".
