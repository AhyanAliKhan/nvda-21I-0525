# PLAN — NVDA Market Intelligence (roll 21I-0525)

This is the initial plan, committed before any implementation. Changes to the plan are
recorded in the **Plan evolution** section at the bottom (and in Git history), so this
file shows both the original intent and how it changed.

## 1. Goal

A self-operating service that, at the close of each NVDA trading session `t`, outputs
`probability_up = P(close[t+1] > close[t] | data through t)` and, in replay mode,
automatically submits exactly one prediction (or justified abstention) per event to the
instructor's central API, with full evidence, monitoring, drift detection and automatic
retraining behind a quality gate.

## 2. Inputs and facts established at the start

- Dataset: `all_stocks_5yr.csv` filtered to `Name == "NVDA"`, `Name` column dropped →
  `data/nvda.csv` with `date,open,high,low,close,volume`.
- 1259 sessions, 2013-02-08 → 2018-02-07, no nulls, no duplicate dates, no invalid OHLC.
- Historical UP rate ≈ 54.05% → a constant-rate predictor is a strong Brier baseline; the
  model must beat it out-of-sample, not just "be accurate".

## 3. Architecture (single repository, Docker Compose)

| Service | Role |
|---|---|
| `app` (FastAPI, port 8000) | `/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`; hosts the agent loop in a background thread |
| `mlflow` | Tracking server + artifact store (named volume) |
| `prometheus` | Scrapes `app:8000/metrics`; evaluates alert rules |
| `alertmanager` | Routes alerts to Slack (webhook from `.env`, never committed) |
| `grafana` | Provisioned dashboard: data quality, drift, submissions, latency, model lifecycle |
| `mock-market` (profile `dev`) | Student-built mock of the instructor contract for local replay tests |

Persistent named volumes: `evidence` (logs, snapshots, receipts, models), `mlflow`, `grafana`, `prometheus`.

Code layout (`src/nvda/`): `config`, `data` (load/normalize/validate/canonical hash),
`features`, `model` (train/evaluate/registry/promotion), `drift`, `client` (central API),
`store` (durable pending/receipt store), `agent` (policy + tools), `api` (FastAPI),
`metrics`, `mock_server`.

## 4. Data pipeline

- Normalize: lowercase columns, parse ISO dates, coerce numerics, sort ascending.
- Validate each bar against the README table: valid unique date, finite positive prices,
  `low ≤ min(open,close)`, `high ≥ max(open,close)`, `low ≤ high`, volume a nonnegative
  integer. Invalid rows are reported with reasons; **never repaired or fabricated**.
- Duplicate dates in a snapshot → whole snapshot flagged; latest API snapshot is
  authoritative for the dates it covers; the raw received snapshot is always archived.
- Canonical hash: `json.dumps(bars, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)` → SHA-256.
- DVC: snapshot v1 = history up to a cutoff (initial training), snapshot v2 = full CSV
  (changed snapshot); DVC remote = local directory committed to the repo (packaged
  cache) so `dvc pull` works for anyone who clones.

## 5. ML design

- Label: `y_t = 1 if close[t+1] > close[t] else 0` (ties DOWN); last row has no label and
  is never used in training.
- Features use only data ≤ t: lagged log returns (1,2,3,5,10), rolling volatility
  (5,20), range/close, close vs. 10/20-day mean, volume z-score (20), day-of-week.
- Candidates: logistic regression (L2, standardized) vs. histogram gradient boosting;
  pick by walk-forward (expanding window, time-ordered folds) mean Brier score.
- Baseline for every comparison: historical UP fraction over the last 60 labeled
  transitions, clipped to [0.05, 0.95] (same as the instructor's scoring baseline).
- Report: Brier, log loss, accuracy, balanced accuracy, ROC-AUC, coverage.
- Every training run is logged to MLflow (params, metrics, data hash, DVC revision,
  label cutoff, model artifact + SHA-256).

## 6. Model lifecycle and promotion gate (fixed in code)

- Candidate must have: finite probabilities in [0,1]; ≥ minimum labeled rows; holdout
  Brier ≤ baseline Brier; holdout Brier ≤ incumbent Brier + small tolerance on the same
  recent holdout. Pass → promoted and actually reloaded for serving; fail → rejected,
  incumbent keeps serving. Every decision written to `agent_events.jsonl` + MLflow.
- Model version `nvda-vN`, manifest records path, SHA-256, training cutoff, data hash,
  DVC revision, MLflow run ID, metrics. Previous models kept for fallback.

## 7. Drift / bias policy

- Data drift: PSI of key features (1-day return, 20-day volatility, volume z-score)
  over a recent window vs. the training reference window, with a minimum sample size.
- Performance drift: rolling Brier on **matured** labels vs. the baseline over a minimum
  number of matured predictions.
- Malformed data is a data-quality failure, not drift.
- Every new actionable alert → automatic retrain request; if safe labeled data is
  insufficient → record a blocked attempt and retry automatically later.

## 8. Agent (replay mode)

Polling loop driven by `GET /v1/session` phase:
WAITING → warm-up/load model; OPEN (new event) → FETCH → verify identity → VALIDATE →
DRIFT_CHECK → PREDICT or ABSTAIN → persist envelope → SUBMIT (retry transient errors
until the deadline, same payload) → persist receipt → send evidence; CLOSED → wait;
FINISHED → settle matured labels, flush evidence, stop predicting.
Idempotence: durable per-event store keyed by `(session_id, event_id)`; restart never
changes an accepted decision. Retraining runs in a background thread so polling never stops.

## 9. Testing

pytest: data quality rules, label/date leakage (features at t do not change when future
rows change), prediction contract (envelope schema, direction rule, hashes), duplicate
event handling/idempotent retry, promotion success and rejection/fallback, agent run
against the mock server.

## 10. DevOps

- `docker compose up --build -d` works in both modes; config-only switch via `DATA_MODE`.
- `make test`, `make train` (also runnable inside the container).
- GitHub Actions: tests + image build on every push; publish versioned image to GHCR on
  main using the built-in `GITHUB_TOKEN` (no registry secrets in source).
- Deployment: AWS EC2 (m7i-flex.large, ap-southeast-2) running the same Compose stack. t3.medium was planned, but the project's free plan does not allow it.

## 11. Task order (each task = several small commits)

1. Plan and repository scaffold
2. Data pipeline + validation + DVC snapshots
3. Features, training, evaluation, MLflow, manifest, promotion gate
4. Central API client, durable store, agent, drift, mock server
5. REST API + Prometheus metrics
6. Tests + Makefile
7. Docker Compose + Prometheus/Grafana/Alertmanager (Slack)
8. GitHub Actions CI/CD (GHCR)
9. AWS EC2 deployment
10. DECISIONS.md, README, prompts.jsonl, submission.json, evidence export
11. (Bonus) Kubernetes manifests

## 12. Risks

| Risk | Mitigation |
|---|---|
| Daily direction is close to a coin flip | Optimize Brier vs. baseline; keep probabilities calibrated near the base rate instead of overconfident |
| Malformed replay data | Strict validation, abstain with `INVALID_DATA`, never fabricate |
| Missed deadline during retraining | Retraining in a background thread; prediction path never waits for it |
| Duplicate/conflicting submissions | Persist envelope before sending; retry only the identical payload |
| Secret leakage | `.env` git-ignored; tokens never logged; Slack URL only at runtime |
| Restart mid-event | Durable store reloaded at start; accepted events are never re-decided |

## Plan evolution

- 2026-12-05 — initial plan committed.
- 2026-12-05 — Task 2 done. Snapshot split fixed: data-v1 = through 2017-02-07 (initial
  training), data-v2 = full history (changed snapshot; daily return std 0.0206 → 0.0259,
  mean volume 8.8M → 17.0M — a genuine shift usable for drift tests). DVC remote is the
  in-repo `dvc-storage/` (packaged cache). Pinned `pathspec==0.12.1` after `dvc init` crashed.
- 2026-12-05 — Task 3 done. Experiment changed the model plan: HistGradientBoosting and
  recency weighting dropped (no gain); candidate set = LogReg C∈{0.001,0.003,0.01} + RF
  depth 3, chosen per run by walk-forward Brier. Gate tolerances sized to holdout noise.
  Results: nvda-v1 (data-v1) promoted, nvda-v2 (data-v2) promoted over nvda-v1.
- 2026-12-05 — Task 4 done. Drift design changed after measuring it, see
  `evidence/drift_calibration.md`. Planned PSI over 30 sessions alerted on almost every
  undrifted development window and needed more than 10 drifted sessions to react.
  Replaced with a two-sided CUSUM (k=1, h=6) on log|return|, log range and log volume
  against the serving model's training regime: 10% null alert rate, volume ×3 caught
  within 5 sessions 76% of the time. Matured-label performance and bias now use z-tests
  rather than fixed margins. A mock replay found a gate bug: the incumbent was scored
  in-sample. Fixed so the incumbent is compared only on rows it never saw. Abstention
  policy: INVALID_DATA applies only when the as_of bar itself is unusable. Gaps earlier in
  the lookback do not cause an abstention, so clean events stay covered.
- 2026-12-05 — Task 5 done. FastAPI service starts the agent on startup; metrics use a
  per-app registry (keeps tests independent) with label values pre-initialized and the
  accepted-prediction counter re-seeded from durable state after restarts. Matured Brier is
  now reported from the first matured label (seen null in an API replay with 8 matured).
- 2026-12-05 — Task 6 done. 72 pytest tests, about 65 s, on deterministic synthetic data, so they
  do not depend on the DVC pull. Candidate rejection is demonstrated with a deliberately broken
  (overconfident) training run. The tests found a real bug: the paired Brier z-test returned 0
  on a zero-variance loss gap. `make train` now trains on visible replay history in replay
  mode, and the agent reloads any model promoted outside its process.
- 2026-12-05 — Task 7 done. The image rebuilds the dataset from the packaged DVC cache with an
  md5 check, so no DVC is needed at deploy time. The Slack webhook reaches only Alertmanager,
  through a 0600 `api_url_file`. A compose replay against the dev mock delivered real
  data-quality and drift alerts to Slack. `make test` and `make train` ran inside the container.
  Persistence across `down`/`up` was verified. Two bugs were found and fixed: slow offline
  model reload, and wrong MLflow data_version labels.
- 2026-12-05 — Task 8 done. GitHub Actions runs pytest on the DVC-materialized data, validates
  compose, smoke-tests the built container (including `make test` inside it) and publishes
  `ghcr.io/ahyanalikhan/nvda-21i-0525` with `sha-*`, `latest` and semver tags through
  `GITHUB_TOKEN`. The package is public. The first run warned about the Node 20 runtime, so the
  actions were moved to their Node 24 majors; the second run had no warnings.
- 2026-12-05 — Task 9 done. Deployed on EC2 in ap-southeast-2. The free plan rejected t3.medium,
  so the instance is m7i-flex.large (free-plan eligible, 2 vCPU, 8 GB). It requires IMDSv2,
  has an encrypted gp3 volume, and accepts inbound traffic on 22, 8000 and 3000 from the
  owner only. It runs the CI-published image `sha-43ebf04` from GHCR with the same compose
  file; the private `.env` was copied over SSH. Checked: endpoints reachable from outside,
  `make test` (72 passed) and `make train` (promoted) on the host, Prometheus targets up,
  and a Slack alert delivered from EC2. The owner's rotating public IP is handled with
  `deploy/aws/allow_my_ip.ps1`.
- 2026-12-05 — Task 10 done. DECISIONS.md, full README, submission.json, challenge.md template,
  evidence index and screenshots. The Slack screenshot was cropped to remove other workspace
  members. Claims in the documents were checked against code and evidence before committing.
  Release `v1.0.0` is tagged so CI publishes semver images.
