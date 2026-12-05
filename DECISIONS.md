# DECISIONS — NVDA Market Intelligence (21I-0525)

Every threshold the running system acts on is frozen in [`src/nvda/policy.py`](src/nvda/policy.py).
Runtime configuration cannot change any of them. This file records the alternatives
considered for each decision, the measurement that settled it, the risks, and the bugs found
while verifying the work. Evidence files are referenced by path.

## 1. Problem framing

| Decision | Chosen | Alternatives | Why |
|---|---|---|---|
| Target | `y_t = 1` if close[t+1] > close[t], ties = 0 (DOWN) | Return regression, multi-class | The contract asks for P(UP); ties are DOWN by the spec |
| Primary metric | Brier score vs the instructor's causal baseline (UP rate of the last ≤60 labels, clipped to [0.05, 0.95]) | Accuracy, AUC | Live scoring uses `1 − Brier/baseline`. With a ~54% UP base rate, accuracy rewards always saying UP |
| Abstention | Only for unsafe input (four reason codes, §6) | Abstain when p ≈ 0.5 | The spec forbids abstaining for ordinary uncertainty, and an abstention scores Brier 1 |

## 2. Data pipeline and versioning

- **Ingestion:** NVDA rows taken from `all_stocks_5yr.csv`, `Name` column dropped.
  - Result: 1259 sessions from 2013-02-08 to 2018-02-07.
  - The source data has no nulls, no duplicate dates and no invalid OHLC.
- **Validation:** each bar is checked against these rules (`src/nvda/data.py`):
  - the date is a valid ISO date and unique;
  - prices are finite and positive;
  - `low ≤ min(open, close)`, `high ≥ max(open, close)` and `low ≤ high`;
  - volume is a nonnegative integer.
- **Invalid bars:** each invalid bar is reported with its reasons. It is never repaired or
  filled in.
- **Snapshots:** the latest API snapshot is authoritative for the dates it covers. Each raw
  snapshot is archived unchanged with its canonical SHA-256
  (`snapshots/<session>/<tag>-<sha16>.json`), so a malformed bar that is repaired later is
  still preserved as it was received.
- **DVC:** the alternatives were an S3 or a Google Drive remote. Both need credentials the
  evaluator does not have. The remote is instead `dvc-storage/`, committed in the repository
  (a packaged cache). Anyone who clones can run `dvc pull`, and the Docker image and CI rebuild
  the CSV from it with an md5 check (`scripts/materialize_data.py`).
- **Two versioned snapshots** were produced:

| Version | Content | DVC md5 |
|---|---|---|
| data-v1 | Through 2017-02-07 (initial training) | `41d3fbba2def36ad6d636518432a9d82` |
| data-v2 | Full history through 2018-02-07 (changed snapshot) | `42b763422347afac23e5491c4f9b03a7` |

  The change is real: the daily return standard deviation rose from 0.0206 to 0.0259, and
  mean volume rose from 8.8M to 17.0M.

## 3. Features and leakage control

- **Features:** 14 features, each computed only from bars dated ≤ t:
  - returns: 1, 2, 3, 5 and 10-day log returns;
  - volatility: 5 and 20-day volatility and their ratio;
  - bar shape: range and body as a share of close, and the overnight gap;
  - distance from the 10 and 20-day means;
  - the 20-day volume z-score.
- **Excluded:** day-of-week, which was in the initial plan, is not used. Calendar effects are weak and unstable, so the slot went to bar-shape features (body, gap).
- **Tests:** `tests/test_leakage.py` checks that changing or removing future rows never changes
  past features or labels. The last row has no label and is never trained on. Selection, the
  holdout and the drift reference are all strictly time-ordered.
- **Minimum history:** 21 consecutive valid sessions (`MIN_HISTORY`).

## 4. Model selection (evidence/model_selection_experiment.md)

Walk-forward evaluation over an expanding window, refitting before every block:

- **No model has much signal.** AUC is about 0.50 for every model: next-day direction is close
  to a coin flip.
- **Weak regularization hurts.** Weakly regularized logistic regression is overconfident
  (p up to 0.97) and loses to the baseline.
- **Dropped:** HistGradientBoosting had the worst Brier score and was overconfident.
  Recency weighting gave no gain.
- **Frozen candidate set:** LogReg C ∈ {0.001, 0.003, 0.01} and a depth-3 RandomForest.
- **Selection rule:** each training run picks one candidate by walk-forward Brier
  (5 folds × 60 sessions before the holdout). The family can therefore change with the data
  regime without any manual step.
- **Results:**
  - nvda-v1 (data-v1): selected rf_depth3, holdout Brier 0.24565 vs baseline 0.25565.
  - nvda-v2 (data-v2): selected logreg C=0.003, holdout Brier 0.24340 vs baseline 0.24830 and
    incumbent 0.24424.
- **Served probabilities:** clipped to [0.02, 0.98] as a safety measure.

## 5. Promotion gate (model lifecycle)

A candidate is promoted only if **all** of these checks pass. If any fails, the incumbent keeps
serving and the rejection is recorded.

| Check | Threshold | Rationale |
|---|---|---|
| Labeled training rows | ≥ 250 before the 120-row holdout | Selection needs 5×60 fold rows plus a fitting history |
| Probabilities | finite, within [0, 1] | Contract validity |
| Artifact round-trip | Reloaded model reproduces the predictions exactly | The served model must be the evaluated model |
| Overconfidence | max \|logit\| ≤ 3.0 (p within ~[0.047, 0.953]) | The experiment showed overconfident models lose on Brier |
| vs baseline | holdout Brier ≤ 1.01 × baseline | 120 holdout rows give a Brier standard error of about 0.005, so the gate requires "not materially worse" |
| vs incumbent | holdout Brier ≤ incumbent + 0.005, measured **only on holdout rows the incumbent never trained on** (≥ 30, otherwise "not assessable") | Guards against regression. The in-sample bug is described in §9 |

- **Promotion:** writes a new `nvda-vN` with its SHA-256 and moves the serving pointer. The
  agent reloads the model, verifies the hash and records the old and new version and hash.
- **Fallback:** if the serving artifact is missing or its hash does not match, the registry
  rolls back to the previous intact model. With no intact model, the agent abstains with
  MODEL_UNAVAILABLE.
- **Tests:** both promotion and rejection are tested (`tests/test_lifecycle.py`). Rejection is
  demonstrated with a deliberately overconfident candidate.
- **Lineage:** every run is logged to MLflow with its parameters, metrics, data version, label
  cutoff and model artifact (`evidence/mlflow_runs.json`, `evidence/model_manifest.json`).

## 6. Serving and abstention policy

| Reason code | When |
|---|---|
| INVALID_DATA | The as_of bar is missing, invalid or duplicated in the authoritative snapshot. Invalid bars earlier in the lookback do **not** cause an abstention: features need only the last 21 consecutive valid sessions |
| INSUFFICIENT_DATA | Fewer than 21 consecutive valid sessions are available |
| MODEL_UNAVAILABLE | No intact model exists, or the only model was trained beyond the visible as_of date (that would leak future data) |
| DRIFT_UNSAFE | A feature lies more than 20 reference standard deviations from its reference mean. This catches unit or scale errors that still pass the OHLC checks. A real +30% NVDA day is about 12 sd |

Ordinary drift does **not** cause an abstention. The model keeps predicting while a retrain
runs in the background.

## 7. Drift and bias detection (evidence/drift_calibration.md)

| Decision | Chosen | Rejected (measured) |
|---|---|---|
| Data-drift statistic | Two-sided CUSUM on `log|r|`, `log((H−L)/C)` and `log1p(volume)`, k = 1.0 sd, h = 6.0 | PSI with 30 recent vs 250 reference sessions: ~100% null alert rate with floored bins and 98.5% with Laplace smoothing. With volatility doubled over 10 sessions it fired only 29% of the time |
| Reference | The last 120 sessions the serving model was trained on (its regime) | A 250-session reference gave a 21% null rate, because the stale reference flags slow trends |
| Recent window | 15 sessions, with at least 10 valid | A 30-session window gave a 32% null rate and reacted too slowly for a 10–20 event replay |
| Allowance k | 1.0 | k = 0.5 gave a 53% null rate |

- **Measured behaviour:**
  - null alert rate 10.2%;
  - volume ×3 detected within 5 sessions 75.6% of the time, and within 8 sessions 92.4%.
- **Why a 10% null rate is acceptable:** part of it is genuine 2016–2018 regime change. A false
  alarm costs only a retrain, and the gate stops a worse model from deploying.
- **Performance drift and bias** are measured on **matured** labels only, using the last ≤ 30
  and requiring at least 15:
  - **Performance:** a paired one-sided z-test on the per-event difference (model Brier −
    baseline Brier); drift when z > 2.33.
  - **Bias:** calibration in the large, z = mean(p − y) / sqrt(mean p(1−p)/n); bias when
    |z| > 2.58.
  - **Why z-tests:** a fixed margin such as "Brier + 0.03" has a high false-alarm rate at small
    n, since the per-event difference has an sd of about 0.05. The z-tests scale with n.
- **Malformed data** raises the data-quality metric and alert. It is excluded from the drift
  statistic, so it is never mistaken for drift.
- **Mandatory response:**
  - Every new actionable alert (drift or bias) automatically requests a retrain.
  - A cooldown of 5 events stops one regime shift from triggering a retrain on every event.
  - If labeled data is insufficient, the attempt is recorded as BLOCKED and retried
    automatically on later events.

## 8. Agent and integration

- **Agent:** a deterministic decision policy rather than an LLM. Its tool calls are traced:
  - per event: FETCH → VALIDATE → DRIFT_CHECK → [RETRAIN_REQUESTED] → PREDICT/ABSTAIN → SUBMIT;
  - in a background thread: TRAIN → QUALITY_CHECK → PROMOTE/REJECT.

  An LLM was not used. It would add latency, cost and non-determinism inside a deadline, and it
  needs an external call, which replay forbids.
- **Polling:** the agent keeps polling while training runs. A repeated poll for the same event
  is not a new decision.
- **Idempotence:** the envelope is persisted *before* the POST.
  - Retries send byte-identical bodies.
  - A 200 response restores the original receipt; a 409 is recorded, not overwritten.
  - After a restart, accepted decisions are reloaded, never decided again.
- **Retries:** for 429 (honouring Retry-After), 5xx and transport errors, only within the
  event deadline. 401, 403, 409, 413 and 422 are not retried blindly.
- **Clock:** deadlines use the server's clock, estimated from the HTTP `Date` header.
- **Central evidence:**
  - Every action becomes an outbox record. A separate sender thread delivers it with a unique
    `evidence_id`, so a slow evidence API never delays a prediction.
  - Each record carries the actual statistic, threshold, window, gate checks, versions and
    hashes.
- **Secrets:** the bearer token never appears in logs or `repr`. The Slack webhook is given only
  to Alertmanager, through a 0600 `api_url_file`, never to the app.

## 9. Debugging log (what went wrong and how it was found)

| Problem | Found by | Fix |
|---|---|---|
| `dvc init` crashed | Running it | Pinned `pathspec==0.12.1` |
| PSI unusable (~100% null alerts, slow) | `scripts/drift_calibration.py` | Replaced with calibrated CUSUM |
| Drift retrains always rejected (candidate 0.250 vs incumbent 0.237) | Mock replay | The incumbent was scored on holdout rows inside its own training window. Now compared out-of-sample only |
| Clean events abstained after one early bad bar | Mock replay | INVALID_DATA only when the as_of bar itself is unusable |
| Zero-variance Brier gap gave z = 0 | `tests/test_lifecycle.py` | Returns ±1e6, so a consistently worse model is still flagged |
| Matured Brier was null below 15 labels | API replay with 8 matured labels | Reported from the first matured label; the *verdict* still needs 15 |
| Model promoted by `make train` served up to 30 s late | Compose replay | The agent checks for model changes on every poll |
| MLflow `data_version` was `unversioned` or `dev-csv` | Inspecting MLflow runs | The image copies the `.dvc` file next to the data; replay runs are labelled by window |
| Node 20 deprecation in CI | GitHub Actions annotations | Moved to the Node 24 action majors |
| t3.medium rejected on the AWS free plan | `run-instances` error | Used m7i-flex.large (free-plan eligible) |
| SSH "error in libcrypto", then intermittent timeouts | Deploying | Key rewritten with LF line endings; both owner egress IPs allowed; `allow_my_ip.ps1` added |

## 10. Risks and limitations

| Risk | Mitigation or status |
|---|---|
| Little signal in next-day direction (AUC ≈ 0.5) | Calibrated probabilities near the base rate; the gate requires matching or beating the baseline. Expect small skill, not accuracy far from 54% |
| A regime shift makes the model worse | CUSUM plus matured-label z-tests trigger a retrain; the gate prevents regression; fallback to the previous model |
| Too few post-shift labels to retrain | BLOCKED attempt recorded and retried automatically; the incumbent keeps serving |
| Missed deadline | Retraining is off the prediction path; event processing takes about 1–2 s (p50–p95 in Grafana); retries stop at the deadline |
| Duplicate or conflicting submission | Persist first, byte-identical retries, receipts kept on the `evidence` volume |
| Secret leakage | `.env` is git-ignored and excluded by `.dockerignore`; no secrets in images, logs or dashboards; CI uses only `GITHUB_TOKEN` |
| Single EC2 host | No high availability. `restart: unless-stopped` and named volumes survive container and host restarts |
| The 10% CUSUM null rate causes extra retrains | Bounded by the 5-event cooldown; gated |

**Commercial limitations:** this is a simulated research service, not investment advice. It
does not trade and gives no guarantee of returns. Its probabilities are uncertain and close to
the base rate, and they depend on timely, valid data from the instructor API.
