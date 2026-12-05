# AWS deployment runbook (EC2, ap-southeast-2)

The project is on the AWS **free plan**, where t3.medium (the planned type) is not allowed.
The deployment uses **m7i-flex.large** instead: free-plan eligible, 2 vCPU, 8 GB RAM, x86_64, the
same architecture as the GHCR image. The full stack uses well under 2 GB, so retraining has room.

| Resource | Setting |
|---|---|
| Region | ap-southeast-2 (the project's selected Region) |
| AMI | Latest Amazon Linux 2023, from SSM `/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64` |
| Instance | m7i-flex.large, tags `Name=nvda-21i-0525`, `project=nvda-21i-0525` |
| Metadata | IMDSv2 required (`HttpTokens=required`), hop limit 2 for containers. A token-less IMDSv1 request returns 401 |
| Disk | 30 GB gp3, encrypted, deleted on termination |
| Bootstrap | `userdata.sh` installs docker, compose v2.40.3, buildx, git and make |
| Security group | Inbound 22 (SSH), 8000 (service), 3000 (Grafana) from the owner's IP /32 only. MLflow 5000, Prometheus 9090 and Alertmanager 9093 are not exposed (use an SSH tunnel) |
| Access | Key pair `nvda-21i-0525` (ed25519). The private key stays in `~/.ssh` on the owner's PC |

## Launch (AWS CLI, profile `mlops`)

```powershell
$p = @("--profile","mlops","--region","ap-southeast-2")
aws ec2 create-key-pair @p --key-name nvda-21i-0525 --key-type ed25519 --query KeyMaterial --output text > ~/.ssh/nvda-21i-0525.pem   # save with LF line endings
aws ec2 create-security-group @p --group-name nvda-21i-0525-sg --description "..." --vpc-id <default-vpc>
powershell -File deploy/aws/allow_my_ip.ps1 -SecurityGroupId <sg-id>
$ami = aws ssm get-parameter @p --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 --query Parameter.Value --output text
aws ec2 run-instances @p --image-id $ami --instance-type m7i-flex.large --key-name nvda-21i-0525 `
  --security-group-ids <sg-id> --user-data file://deploy/aws/userdata.sh `
  --metadata-options "HttpTokens=required,HttpPutResponseHopLimit=2,HttpEndpoint=enabled" `
  --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":30,"VolumeType":"gp3","Encrypted":true}}]'
```

## Deploy or update the stack

```bash
ssh -i ~/.ssh/nvda-21i-0525.pem ec2-user@<public-ip> 'git clone https://github.com/AhyanAliKhan/nvda-21I-0525.git'
scp -i ~/.ssh/nvda-21i-0525.pem .env ec2-user@<public-ip>:nvda-21I-0525/.env   # private, chmod 600 on the host
ssh -i ~/.ssh/nvda-21i-0525.pem ec2-user@<public-ip> 'nvda-21I-0525/deploy/aws/deploy.sh sha-<commit>'
```

`docker compose up --build -d` also works on the host: it builds locally instead of pulling.

## Replay day: configuration only, no source change

Edit `.env` on the host:

```
DATA_MODE=replay
MARKET_API_URL=<instructor base URL, without /v1>
MARKET_API_TOKEN=<private token>
SESSION_ID=<session id>
```

Then run `docker compose up -d`. The agent starts listening automatically. To inspect:

- `docker compose logs -f app`;
- `curl localhost:8000/agent/status`;
- Grafana on :3000.

`docker compose down` keeps the named volumes (evidence, models, MLflow).

## Tunnels to the internal UIs

```bash
ssh -i ~/.ssh/nvda-21i-0525.pem -L 5000:localhost:5000 -L 9090:localhost:9090 -L 9093:localhost:9093 ec2-user@<public-ip>
```

## Cost and clean-up

- **Cost:** the instance is billed against the free-plan credits. Stop it when you are not using
  it (`aws ec2 stop-instances --instance-ids <id>`); a stopped instance only pays for EBS storage.
- **Clean-up after grading:**
  1. terminate the instance;
  2. delete security group `nvda-21i-0525-sg`;
  3. delete key pair `nvda-21i-0525`.
