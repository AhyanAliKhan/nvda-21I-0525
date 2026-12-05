# evidence/

Runtime evidence exported into the repository. Live logs, receipts, snapshots and models
are written to the persistent `evidence` volume (`/evidence` in the app container). The
evaluator can collect them there after replay.

| Path | What it shows | Rubric area |
|---|---|---|
| `data_manifest.json` | data-v1 and data-v2: rows, date range, SHA-256, DVC md5 | Data and versioning |
| `model_manifest.json` | Serving model path, version, hash, training cutoff, data hash and DVC version, MLflow run id, validation metrics, gate checks, promotion history | Model lifecycle |
| `mlflow_runs.json` | Export of the MLflow runs (params, metrics, data version, artifacts) | MLflow |
| `model_selection_experiment.md` | Walk-forward comparison of candidate families against the baseline | ML design |
| `drift_calibration.md` | Null and shifted alert rates behind the frozen drift thresholds | Monitoring and adaptation |
| `mock_replay/` | Local replay with faults, drift and a kill/restart: one decision per event, receipts, traces, a raw malformed snapshot | Agent, idempotence |
| `compose_replay/` | Full stack replay: 30/30 accepted, drift → retrain → promote, Alertmanager → Slack, Prometheus panel queries, persistence | Deployment, monitoring |
| `screenshots/` | Slack alerts and the Grafana dashboard | Monitoring |
| `service_endpoints.md` | Responses of the five student endpoints | REST API |
| `ci_cd.md` | GitHub Actions runs, test counts, published GHCR tags | CI/CD |
| `aws_deployment.md` | EC2 deployment, hardening, checks run against it | Deployment |

No file here contains a bearer token, a webhook URL or other credentials. The only
token that appears is the mock's development credential `dev-token`.
