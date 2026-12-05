# NVDA Market Intelligence: single-command entry points.
# In the deployment:  docker compose exec app make test   |   docker compose exec app make train
# Without make (e.g. Windows): PYTHONPATH=src python -m pytest   |   PYTHONPATH=src python -m nvda.train

PYTHON ?= python
export PYTHONPATH := src

.PHONY: help install test train serve agent mock mock-replay drift-calibration evidence up down ps logs

help:  ## list targets
	@grep -E "^[a-z-]+:.*##" $(MAKEFILE_LIST) | sed "s/:.*##/\t/"

install:  ## install runtime + test dependencies
	$(PYTHON) -m pip install -r requirements-dev.txt

test:  ## run the test suite (data quality, leakage, contract, idempotence, lifecycle, agent replay)
	$(PYTHON) -m pytest

train:  ## train -> quality gate -> promote/reject (dev CSV offline; visible replay history in replay)
	$(PYTHON) -m nvda.train

serve:  ## start the service on :8000 (starts the agent automatically)
	$(PYTHON) -m nvda.api

agent:  ## run the agent without the HTTP service
	$(PYTHON) -m nvda.agent

mock:  ## run the local mock of the instructor API on :9000 (development only)
	$(PYTHON) -m nvda.mock_server

mock-replay:  ## scripted replay against the mock (faults, drift, mid-run restart)
	PY=$(PYTHON) bash scripts/mock_replay.sh

drift-calibration:  ## reproduce the drift-threshold calibration
	$(PYTHON) scripts/drift_calibration.py --step 4

evidence:  ## export MLflow runs + model manifest into evidence/
	$(PYTHON) -m nvda.evidence_export --out evidence

up:  ## build and start the stack
	docker compose up --build -d

down:  ## stop the stack (named volumes are kept)
	docker compose down

ps:
	docker compose ps

logs:
	docker compose logs --tail=200 -f app
