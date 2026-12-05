# Service endpoints on port 8000 (2026-12-05, development run against the local mock)

Start: `python -m nvda.api`. Starting the service starts the agent; no manual command is
needed. Replay settings for this run: mock session `mock-01`, 10 events, a malformed bar at
event 5, volatility ×3 and volume ×4 drift from event 2, and 10% injected 503s.

## Before the first event (bootstrap still training)

```
GET /ready              503 {"ready":false,"model_version":null}
GET /prediction/latest  404 {"error_code":"NOT_FOUND","message":"no prediction attempted yet"}
GET /agent/status       200 {"roll_no":"21I-0525","last_event_id":null,"state":"BOOTSTRAPPING",...}
```

## After FINISHED

```
GET /agent/status  {"roll_no":"21I-0525","last_event_id":"evt-0010","state":"FINISHED",
                    "last_action":"DRIFT_CHECK","model_version":"nvda-v3","drift_detected":true,
                    "last_receipt_id":"9b12c02eed7b4e6bb1e4ff3ddb0f4d5f","phase":"FINISHED",
                    "events_processed":10,"drift_statistic":13.1922,"matured_predictions":8,...}
GET /prediction/latest {"schema_version":"1.0","roll_no":"21I-0525","session_id":"mock-01",
                    "event_id":"evt-0010","as_of":"2017-02-22","target_date":"2017-02-23",
                    "status":"PREDICTED","direction":"UP","probability_up":0.557768,
                    "model_version":"nvda-v3","trained_through":"2017-02-17","drift_detected":true,
                    "reason_code":"OK", ...}
```

Metrics after the run, excerpt from `GET /metrics`:

```
nvda_predictions_total{status="PREDICTED"} 9.0
nvda_predictions_total{status="ABSTAINED"} 1.0
nvda_data_validation_failures_total 1.0
nvda_drift_detected 1.0
nvda_model_retrains_total{outcome="promoted"} 3.0
nvda_model_retrains_total{outcome="rejected"} 0.0
nvda_model_retrains_total{outcome="failed"} 0.0
nvda_prediction_latency_seconds_count 10.0
nvda_submission_failures_total 1.0
nvda_evidence_delivery_failures_total 11.0
nvda_model_info{model_version="nvda-v3"} 1.0
nvda_agent_phase{phase="FINISHED"} 1.0
nvda_evidence_pending 0.0
nvda_drift_statistic 13.1922
nvda_drift_threshold 6.0
```

- **Retrains:** the 3 promotions are the bootstrap plus two drift-triggered retrains.
- **Failure counters:** they count individual failed attempts caused by the injected 503s.
  Each one was retried successfully: the mock accepted all 10 predictions, and no evidence
  was left pending.
- **Secrets:** the bearer token does not appear in the service log.

## State values (`/agent/status.state`)

| State | Meaning |
|---|---|
| STARTING | Loading the serving model from the registry |
| BOOTSTRAPPING | No model exists yet; training one from DATASET_PATH |
| WAITING | Replay warm-up; history is loaded and no prediction is made |
| LISTENING | Polling for the next OPEN event |
| PROCESSING | Fetch, validate and drift check for an event |
| SUBMITTING | Posting the persisted envelope |
| FINISHED | Replay ended; outcomes settled; evidence delivery continues until the cutoff |
| OFFLINE_IDLE | Offline mode: decided on the local CSV; waiting for the file to change |
| ERROR | The last loop iteration failed (see `last_error`); the agent keeps listening |

`last_action` is the last action from the agent enum (FETCH … ERROR).
