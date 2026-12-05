# NVDA Market Intelligence — 21I-0525

This is a self-operating MLOps service. After each completed NVDA trading session it estimates
`probability_up`, the probability that the next session closes higher than this one. In replay
mode it submits exactly one prediction, or a justified abstention, per event to the instructor's
central API, and it sends lifecycle evidence for every action. It detects drift and bias,
retrains automatically, and promotes a new model only through a fixed quality gate.

> Simulated research service only. It is not investment advice, does not trade, and gives no
> guarantee of returns.

## Live deployment (AWS EC2, ap-southeast-2)

| What | Link |
|---|---|
| **Operator console** (connect a remote machine, data quality, drift and retraining demos) | **http://3.25.118.60:8000/** |
| Health / readiness | http://3.25.118.60:8000/health · http://3.25.118.60:8000/ready |
| Latest prediction | http://3.25.118.60:8000/prediction/latest |
| Agent status | http://3.25.118.60:8000/agent/status |
| Prometheus metrics | http://3.25.118.60:8000/metrics |
| Interactive API docs | http://3.25.118.60:8000/docs |
| Grafana dashboard (anonymous view) | http://3.25.118.60:3000 |

The same server is also reachable at `ec2-3-25-118-60.ap-southeast-2.compute.amazonaws.com`.
To connect your own machine, open the console, click **Connect remote machine**, paste your
public API base URL (without `/v1`), your API key and the console access key (given by the
owner), then click **Test connection** and **Connect**. Deployment details:
[evidence/aws_deployment.md](evidence/aws_deployment.md) and
[evidence/remote_console.md](evidence/remote_console.md).

| Document | Content |
|---|---|
| [PLAN.md](PLAN.md) | Initial plan and its evolution |
| [DECISIONS.md](DECISIONS.md) | Alternatives, measurements, policy rationale, debugging, risks |
| [challenge.md](challenge.md) | Individualized engineering exercise |
| [evidence/](evidence/) | Manifests, MLflow export, replay traces, receipts, alerts, CI and AWS evidence |
| [prompts.jsonl](prompts.jsonl) | AI interaction log |
| [submission.json](submission.json) | Identity and artifact locations |

## Start

```bash
cp .env.example .env            # set ROLL_NO; add SLACK_WEBHOOK_URL for alert delivery
docker compose up --build -d    # the same command for offline and replay
docker compose ps
curl localhost:8000/health
```

| Mode | `.env` | Behaviour |
|---|---|---|
| Offline (default) | `DATA_MODE=offline`, `DATASET_PATH=/data/nvda.csv` | Uses the DVC-versioned CSV only and never contacts the central API. No credentials needed |
| Replay | `DATA_MODE=replay` plus `MARKET_API_URL` (base URL without `/v1`), `MARKET_API_TOKEN`, `SESSION_ID` | The listener starts automatically on boot and polls `GET /v1/session`. Missing credentials stop it with a clear error |

Switching mode is a configuration change only. Edit `.env`, then run `docker compose up -d`.

| Service | Port | Purpose |
|---|---|---|
| app | 8000 | FastAPI service plus the agent thread |
| mlflow | 5000 | Tracking server, sqlite store, served artifacts |
| prometheus | 9090 | Scrapes `app:8000/metrics` every 5 s; 8 alert rules |
| alertmanager | 9093 | Routes alerts to Slack. The webhook is read from a 0600 file at start |
| grafana | 3000 | Provisioned dashboard "NVDA Market Intelligence (21I-0525)" (anonymous viewer) |
| mock-market | 9000 | Development mock of the instructor API, enabled only with `--profile dev` |

- **State:** kept in named volumes (`evidence`, `mlflow`, `prometheus`, `alertmanager`,
  `grafana`). `docker compose down` keeps them, so after `up` the agent resumes with the same
  model, receipts and decisions.
- **Prebuilt image:** set `IMAGE_TAG` to `latest`, `sha-<commit>` or `1.0.0` and run
  `docker compose up -d --no-build` to use the CI-published image
  `ghcr.io/ahyanalikhan/nvda-21i-0525:<tag>` instead of building.

### Endpoints (port 8000)

| Endpoint | Returns |
|---|---|
| `GET /health` | Liveness and roll number |
| `GET /ready` | Whether a verified serving model is loaded, and its version |
| `GET /prediction/latest` | Latest accepted envelope with its receipt, or the latest offline prediction |
| `GET /agent/status` | Phase, last action, serving model, drift statistic and threshold, matured-label statistics, pending evidence |
| `GET /metrics` | Prometheus metrics: the six required ones plus agent, drift and model gauges |

### Operator console and remote machine connection

Open `http://<host>:8000/` to use the console:

- **Status cards:** mode, agent state, serving model, drift, last event and probability.
- **Connect remote machine popup:**
  1. Paste the API base URL of your machine (it must serve `/v1/session` and `/v1/bars`).
  2. Paste the API key, if one is required.
  3. Optionally enter the session ID. If you leave it empty, it is taken from the remote `/v1/session`.
  4. Enter the console access key.
  5. Click **Test connection**. The cloud server calls your machine and reports **Connected** or
     **Failed** with the reason: authentication, 404, unreachable or session mismatch.
  6. Click **Connect**. The running agent switches to replay against your machine without a
     container restart.
- **After connecting:** the agent fetches, validates, checks drift, predicts or abstains,
  submits and sends evidence. The connection survives restarts. **Disconnect** returns to the
  `.env` configuration.
- **Data quality, data drift and training panels:**
  - The data-quality and drift demos run the frozen validation and CUSUM code on the dev data,
    with and without an injected shift. They change no state.
  - **Retrain now** runs TRAIN → QUALITY_CHECK → PROMOTE/REJECT.
  - The panels list the models and the recent lifecycle decisions.
- **Safety:**
  - Connection changes and retraining require `CONSOLE_ACCESS_KEY` from `.env`.
  - URLs that resolve to loopback, private or link-local addresses (including EC2 metadata) are
    refused. `localhost` cannot work, because the cloud server cannot reach your localhost.
  - For a laptop, expose the API with a public tunnel (for example `ngrok http 9000`) and paste
    the `https://…` URL it gives.
  - The token is never shown again and is kept only in a 0600 file on the evidence volume.

## Test

```bash
make test                          # locally (Python 3.12 venv: make install)
docker compose exec app make test  # inside the deployment
```

The suite has 92 pytest tests and runs in about 1.5 minutes. The tests cover:

- data-quality rules;
- date and label leakage;
- the prediction and evidence contract;
- duplicate and idempotent submissions and 409 handling;
- promotion, rejection, hash-check fallback and blocked training;
- drift and bias statistics;
- a full agent replay against the mock, with faults and a restart;
- the operator console: URL safety, access key, a real connect against the mock, restart resume and the demos.

The tests run on deterministic synthetic data, plus checks on the real CSV that run when it has been pulled. CI
runs them on every push.

## Train

```bash
make train                          # locally
docker compose exec app make train  # inside the deployment
```

Training runs in four steps:

1. Walk-forward model selection.
2. Holdout evaluation against the causal baseline and the incumbent.
3. The quality gate.
4. Promotion, or rejection with the incumbent kept serving.

Every run is logged to MLflow. In offline mode `make train` uses the development CSV; in replay
mode it uses the currently visible API history. The running agent picks up a newly promoted
model on its next poll, without a restart.

Other targets (`make help`):

| Target | What it does |
|---|---|
| `mock`, `mock-replay` | Run the local mock replay |
| `drift-calibration` | Reproduce the drift threshold measurements |
| `evidence` | Export MLflow runs and the model manifest into `evidence/` |
| `up`, `down`, `ps`, `logs` | Manage the compose stack |

**Data:** `data/nvda.csv` is tracked by DVC through the remote packaged in the repository
(`dvc-storage/`). Run `dvc pull`, or
`python scripts/materialize_data.py data/nvda.csv.dvc --storage dvc-storage --out data/nvda.csv`.

## Architecture

```
                      instructor API (replay only, bearer token)
                        GET /v1/session, /v1/bars   POST /v1/predictions, /v1/agent-events
                                       ^ polling (no inbound connections)
┌──────────────────────── app container (:8000) ───────────────────────────────────┐
│ FastAPI ── /health /ready /prediction/latest /agent/status /metrics             │
│ Agent thread (state machine, durable StateStore on the evidence volume):         │
│   FETCH → VALIDATE → DRIFT_CHECK → [RETRAIN_REQUESTED] → PREDICT|ABSTAIN → SUBMIT │
│   background: TRAIN → QUALITY_CHECK → PROMOTE|REJECT  (polling never stops)       │
│   evidence outbox → sender thread → POST /v1/agent-events                         │
│ Model registry: nvda-vN + SHA-256, serving pointer, rollback; MLflow client      │
└───────────┬──────────────────────────────┬───────────────────────────────────────┘
            │ runs and artifacts           │ /metrics (every 5 s)
         mlflow                        prometheus ──rules──> alertmanager ──> Slack #nvda-alerts
                                           └──> grafana dashboard
```

| Module (`src/nvda/`) | Responsibility |
|---|---|
| `data`, `ingest` | Loading, normalization, bar validation, canonical snapshot hash |
| `features` | 14 causal features (only rows ≤ t) |
| `model`, `train` | Candidates, walk-forward selection, gate, registry, MLflow logging, manifest |
| `drift` | CUSUM data drift; matured-label performance and bias z-tests |
| `policy` | **Frozen** thresholds (see DECISIONS.md) |
| `client` | Authenticated API client: retries within the deadline, byte-identical retries, server clock |
| `store` | Durable decisions, receipts and outbox; snapshot history and raw archive |
| `agent` | Decision policy and tools; replay and offline loops |
| `api`, `metrics` | FastAPI app and Prometheus metrics |
| `mock_server` | Development mock of the contract, with fault and drift injection |

**Delivery:**

- **CI:** GitHub Actions runs on every push and PR ([.github/workflows/ci.yml](.github/workflows/ci.yml)).
  It runs the tests, validates the compose file, builds the image and smoke-tests the container,
  including `make test` inside it.
- **Images:** pushes to `main` and release tags publish to GHCR as `sha-*`, `latest` and semver,
  using only `GITHUB_TOKEN`.
- **Hosting:** the stack runs on AWS EC2 in ap-southeast-2 ([evidence/aws_deployment.md](evidence/aws_deployment.md),
  [deploy/aws/](deploy/aws/)).

## Evidence produced at runtime

Everything is written to the `evidence` volume (`/evidence` in the app container), and copies
from development runs are exported to `evidence/`:

- `predictions.jsonl`: every envelope as sent;
- `agent_receipts.jsonl`: the server's receipts;
- `agent_events.jsonl`: every decision with its measured inputs;
- `snapshots/<session>/`: raw received snapshots, unchanged;
- `models/`: model versions with their hashes, the serving pointer and `promotion_history`;
- `model_manifest.json`;
- MLflow runs.

## Limitations

- Next-day direction carries very little signal (walk-forward AUC ≈ 0.5). Expect probabilities
  near the base rate and only a small Brier improvement over the baseline.
- Drift detection needs at least 10 recent valid sessions, and performance and bias verdicts
  need 15 matured labels. Shifts shorter than that are not distinguished from noise.
- Retraining after a shift is limited by the number of post-shift labels. Until enough exist, the
  previous model keeps serving.
- Single host with no high availability. Containers and the host restart automatically, and
  state persists in volumes.
- The service depends on timely, valid data from the instructor API. It abstains rather than
  fabricate observations.
