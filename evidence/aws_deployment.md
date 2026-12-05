# AWS deployment evidence (2026-12-05)

| Item | Value |
|---|---|
| Region | ap-southeast-2 (Sydney), availability zone ap-southeast-2b |
| Instance | i-0bce7ff93c5b15a22, m7i-flex.large (free-plan eligible; t3.medium is not allowed on the free plan) |
| AMI | ami-0447ae07d2969fb2e (Amazon Linux 2023, latest at launch) |
| Public endpoint | http://3.25.118.60:8000 (service) and :3000 (Grafana). Inbound is restricted to the owner's IPs |
| Image | `ghcr.io/ahyanalikhan/nvda-21i-0525:sha-43ebf04`, published by CI run for commit 43ebf04 and pulled from GHCR |
| Hardening | IMDSv2 required (token-less request → HTTP 401). Encrypted gp3 root volume. MLflow, Prometheus and Alertmanager not exposed. `.env` is mode 600 on the host and copied over SSH only |

## Checks run against the deployment

```
GET http://3.25.118.60:8000/health        {"status":"ok","roll_no":"21I-0525"}
GET http://3.25.118.60:8000/ready         {"ready":true,"model_version":"nvda-v1"}   (bootstrapped on a fresh volume)
GET http://3.25.118.60:8000/agent/status  {"state":"OFFLINE_IDLE","last_action":"PREDICT","model_version":"nvda-v1",...}
GET http://3.25.118.60:3000/api/health    {"database":"ok","version":"11.3.0",...}
GET http://3.25.118.60:9090/              blocked (connection refused by the security group)

docker compose ps   app (healthy, ghcr.io/ahyanalikhan/nvda-21i-0525:sha-43ebf04), mlflow, prometheus,
                    alertmanager, grafana: all Up
docker compose exec app make test    72 passed in 35.95s
docker compose exec app make train   promoted nvda-v2 (holdout Brier 0.24340 vs baseline 0.24830)
Prometheus targets                   3/3 up
Alertmanager -> Slack from EC2       alertmanager_notifications_total{integration="slack"} 1, 0 failed
                                     ("NVDADeploymentCheck" posted to #nvda-alerts)
```

## Issues during deployment

- **SSH key rejected** ("error in libcrypto"). PowerShell wrote the key with CRLF line endings.
  Fixed by converting it to LF. The runbook now says to save the key with LF line endings.
- **Intermittent SSH timeouts.** The owner's traffic leaves through two different public IPs (two
  egress paths), so the /32 rule matched only one of them. Both /32s are now allowed, and
  `deploy/aws/allow_my_ip.ps1` adds the current one when it changes.
