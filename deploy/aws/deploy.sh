#!/usr/bin/env bash
# Run ON the EC2 host (as ec2-user) to deploy or update the stack from a published image.
#   ./deploy/aws/deploy.sh [IMAGE_TAG]      e.g. sha-43ebf04 (default: value in .env, else latest)
# Requires the private .env in the repo root (copied with scp, chmod 600; never committed).
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f .env ] || { echo "missing .env (copy it with scp first)"; exit 1; }
chmod 600 .env
git pull --ff-only -q
if [ -n "${1:-}" ]; then
  if grep -q '^IMAGE_TAG=' .env; then sed -i "s/^IMAGE_TAG=.*/IMAGE_TAG=$1/" .env; else echo "IMAGE_TAG=$1" >> .env; fi
fi
docker compose pull -q
docker compose up -d --no-build      # same compose file; the image comes from GHCR
for i in $(seq 1 60); do
  curl -fsS localhost:8000/ready > /dev/null 2>&1 && break
  sleep 3
done
docker compose ps
curl -fsS localhost:8000/health; echo
curl -fsS localhost:8000/ready; echo
