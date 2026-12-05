# Development replay against the local mock (2026-12-05)

Reproduce with `scripts/mock_replay.sh`. Only the local mock is used, never the central API.
The token in this run, `dev-token`, is the mock's development credential.

## Scenario

- **Agent:** bootstraps on data-v1 (sessions through 2017-02-07).
- **Mock:** releases 20 later sessions of data-v2 and injects:
  - malformed as_of bars at event 4 (null close), event 9 (duplicate date) and event 13
    (negative volume), each repaired in the next snapshot;
  - volatility ×2.5 and volume ×3 from event 8 onwards;
  - a 429 every 9th request and a 503 on 5% of requests.
- **Restart test:** the agent was killed 25 s in, after event 5, and restarted on the same
  evidence volume.

## Results (from the files in this folder)

| Check | Result |
|---|---|
| Accepted submissions | 20 of 20 events (201). Transient 503 ×4 and 429 ×2 were retried within the deadline |
| Decisions per event | Exactly 1 for every event across the kill and restart (`agent_events.jsonl`) |
| Malformed events 4, 9, 13 | `ABSTAINED / INVALID_DATA`. The raw malformed snapshot is preserved (`snapshots/evt-0004-*.json`, close = null) |
| Drift | Injected from event 8. CUSUM detected it at event 11 (log_volume 8.21 > 6.0), then log_range from event 12 |
| Automatic retraining | evt-0011: RETRAIN_REQUESTED → TRAIN → QUALITY_CHECK PASS → PROMOTE nvda-v1 → nvda-v2 (hash verified after reload). Cooldown 5 events, so the next retrain ran at evt-0016 → nvda-v3 |
| Central evidence | 114 agent-events accepted (FETCH, VALIDATE and DRIFT_CHECK ×21, PREDICT ×17, ABSTAIN ×3, SUBMIT ×20, RETRAIN_REQUESTED ×2, TRAIN, QUALITY_CHECK and PROMOTE ×3). Receipts are in `agent_receipts.jsonl` |
| Scoring (mock, 17 clean events) | Model Brier 0.2721 vs baseline 0.2814; coverage 100% |
| Secrets | No bearer token in any log |

## Bug found by this run

In the first run, both drift-triggered candidates were **rejected** (0.250 vs incumbent
0.237). The incumbent had been scored on holdout rows that were inside its own training
window. Fixed in commit "fix(gate): compare candidate with incumbent only on rows the
incumbent never saw". This run is the one after the fix.
