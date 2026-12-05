#!/bin/bash
# NVDA 21I-0525: prepare Amazon Linux 2023 for the docker compose stack
set -euxo pipefail
dnf -y update
dnf -y install docker git make
systemctl enable --now docker
usermod -aG docker ec2-user
mkdir -p /usr/local/lib/docker/cli-plugins
curl -fsSL "https://github.com/docker/compose/releases/download/v2.40.3/docker-compose-linux-x86_64" \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
curl -fsSL "https://github.com/docker/buildx/releases/download/v0.29.1/buildx-v0.29.1.linux-amd64" \
  -o /usr/local/lib/docker/cli-plugins/docker-buildx
chmod +x /usr/local/lib/docker/cli-plugins/docker-buildx
docker compose version > /var/log/nvda-bootstrap.log
echo "bootstrap complete" >> /var/log/nvda-bootstrap.log
