# Operator console and remote machine connection (2026-12-05)

Deployed to EC2 by updating only the app container (`IMAGE_TAG=sha-273ddb4`, `docker compose up -d
--no-deps app`). MLflow, Prometheus, Alertmanager, Grafana and all named volumes were left as
they were. The console is at http://3.25.118.60:8000/.

## Checks against the live server

| Check | Result |
|---|---|
| `GET /` | Console page served |
| `POST /console/test` without the access key | 403 |
| `http://localhost:9000` | Refused: "localhost is not reachable from the cloud server; give a public URL…" |
| `http://169.254.169.254` (EC2 metadata) | Refused: resolves to a link-local address |
| `https://example.com` (public host without the API) | The cloud backend called it (16 ms) and reported FAILED: "Endpoint not found (HTTP 404)…" |
| Data-quality demo | Dev data 1259/1259 valid. Valid sample accepted; null close, negative volume, high < low, close > high, invalid date and both duplicate-date rows rejected, each with its reason |
| Drift demo (last 8 sessions: volatility ×2, volume ×3) | Clean data: OK, max CUSUM 5.24 < 6. Shifted copy: DETECTED, 18.63, on log_range and log_volume |
| Models and lifecycle panels | Serving nvda-v2. The registry, gate results and recent VALIDATE, DRIFT_CHECK, QUALITY_CHECK and PROMOTE records are listed |

## Successful connection

`tests/test_console.py::test_test_connect_disconnect_against_remote_machine` starts the mock
instructor API, then runs these steps:

1. **Test** a wrong token: FAILED (authentication). Test an unreachable host: FAILED.
2. **Test** the right token: CONNECTED, with the session ID read from the remote.
3. **Connect:** the running agent switches to replay and submits predictions to the remote API.
4. **Restart:** the connection is resumed automatically.
5. **Disconnect:** the agent returns to offline mode.

A live public tunnel to a development machine was not created from this environment, so the
successful-connect path is evidenced by this test. The live checks above cover the outbound
call and every failure mode.
