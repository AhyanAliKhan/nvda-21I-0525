#!/usr/bin/env bash
# Development replay against the local mock (never the central API).
# Agent bootstraps on data-v1 (through 2017-02-07); the mock releases 20 later sessions with
# malformed bars at events 4/9/13, volatility x2.5 + volume x3 drift from event 8, 429s and 503s.
# The agent is killed mid-replay and restarted to prove restart idempotence.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTHONPATH=src
mkdir -p runtime/dev && rm -rf runtime/mock-evidence
"$PY" - <<'PYEOF'
import csv, sys
sys.path.insert(0, "src")
from nvda.data import load_csv
rows = [r for r in load_csv("data/nvda.csv") if r["date"] <= "2017-02-07"]
with open("runtime/dev/nvda_v1.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["date", "open", "high", "low", "close", "volume"]); w.writeheader(); w.writerows(rows)
PYEOF
MOCK_DATASET=data/nvda.csv MOCK_WARMUP_ROWS=1007 MOCK_EVENTS=20 MOCK_WINDOW_SECONDS=30 MOCK_WAIT_SECONDS=4 \
MOCK_POLL_SECONDS=1 MOCK_MALFORMED="4:null_close,9:duplicate_date,13:negative_volume" MOCK_DRIFT_FROM=8 \
MOCK_DRIFT_VOL=2.5 MOCK_DRIFT_VOLUME=3 MOCK_RATE_LIMIT_EVERY=9 MOCK_FAIL_RATE=0.05 MOCK_EVIDENCE_GRACE_SECONDS=120 \
  "$PY" -m nvda.mock_server > runtime/dev/mock.log 2>&1 &
MOCK=$!
trap 'kill $MOCK 2>/dev/null || true' EXIT
sleep 3; curl -s localhost:9000/mock/state > /dev/null
export DATA_MODE=replay ROLL_NO=${ROLL_NO:-21I-0525} DATASET_PATH=runtime/dev/nvda_v1.csv \
  MARKET_API_URL=http://127.0.0.1:9000 MARKET_API_TOKEN=dev-token SESSION_ID=mock-01 \
  EVIDENCE_PATH=runtime/mock-evidence POLL_SECONDS=1
timeout 25 "$PY" -m nvda.agent > runtime/dev/agent1.log 2>&1 || echo "agent killed mid-replay (expected)"
"$PY" -m nvda.agent > runtime/dev/agent2.log 2>&1
curl -s localhost:9000/mock/score; echo
