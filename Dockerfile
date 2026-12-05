# NVDA market-intelligence service: FastAPI on :8000 + autonomous agent (offline/replay).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    EVIDENCE_PATH=/evidence \
    DATASET_PATH=/data/nvda.csv

# make: `make test` / `make train` inside the deployment; curl: container healthcheck
RUN apt-get update \
    && apt-get install -y --no-install-recommends make curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt pytest==8.3.5 httpx==0.28.1
# mlflow probes for git (absent in the image); silence the startup warning
ENV GIT_PYTHON_REFRESH=quiet

# versioned development dataset, rebuilt from the packaged DVC cache with an md5 check
COPY scripts/materialize_data.py scripts/
COPY data/nvda.csv.dvc data/
COPY dvc-storage/files dvc-storage/files
RUN python scripts/materialize_data.py data/nvda.csv.dvc --storage dvc-storage --out /data/nvda.csv \
    && cp data/nvda.csv.dvc /data/nvda.csv.dvc \
    && ln -s /data/nvda.csv data/nvda.csv \
    && rm -rf dvc-storage

COPY pyproject.toml Makefile ./
COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY evidence/data_manifest.json evidence/

# non-root; the named evidence volume inherits this ownership on first use
RUN useradd --uid 10001 --create-home app \
    && mkdir -p /evidence \
    && chown app:app /evidence
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["python", "-m", "nvda.api"]
