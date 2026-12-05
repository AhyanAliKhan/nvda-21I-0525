"""Shared fixtures: deterministic synthetic OHLCV data, settings and an in-process mock API."""
from __future__ import annotations

import csv
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
REAL_CSV = REPO / "data" / "nvda.csv"
COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def make_bars(n: int = 520, seed: int = 0, start: str = "2020-01-01") -> list[dict]:
    """NVDA-like daily bars: weak momentum in returns (learnable signal), lognormal volume."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = 0.15 * r[i - 1] + rng.normal(0.0005, 0.02)
    close = 50 * np.exp(np.cumsum(r))
    bars = []
    for i in range(n):
        prev = close[i - 1] if i else close[0]
        o = prev * np.exp(rng.normal(0, 0.004))
        c = close[i]
        hi = max(o, c) * (1 + abs(rng.normal(0, 0.008)))
        lo = min(o, c) * (1 - abs(rng.normal(0, 0.008)))
        bars.append({"date": dates[i], "open": round(float(o), 4), "high": round(float(hi), 4),
                     "low": round(float(lo), 4), "close": round(float(c), 4),
                     "volume": int(1e7 * np.exp(rng.normal(0, 0.3)))})
    return bars


def write_csv(path: Path, bars: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(bars)
    return path


@pytest.fixture(scope="session")
def bars() -> list[dict]:
    return make_bars()


@pytest.fixture(scope="session")
def frame(bars):
    from nvda.data import to_frame, validate_bars
    return to_frame(validate_bars(bars).valid)


def env_for(tmp: Path, **extra: str) -> dict[str, str]:
    e = {"ROLL_NO": "21I-0525", "DATA_MODE": "offline", "DATASET_PATH": str(tmp / "dev.csv"),
         "EVIDENCE_PATH": str(tmp / "evidence"), "POLL_SECONDS": "0.2",
         "MLFLOW_TRACKING_URI": (tmp / "mlruns").resolve().as_uri()}
    e.update(extra)
    return e


@pytest.fixture
def settings_factory(tmp_path):
    from nvda.config import load_settings

    def make(**extra):
        return load_settings(env_for(tmp_path, **extra))
    return make


@pytest.fixture(scope="session")
def trained_registry(tmp_path_factory, frame):
    """A registry with one promoted bootstrap model (trained once per test session)."""
    from nvda.model import Registry, train_and_gate
    root = tmp_path_factory.mktemp("registry")
    reg = Registry(root / "models")
    out = train_and_gate(frame, reg, "0" * 64, "synthetic", trigger={"type": "test-bootstrap"},
                         mlflow_uri=(root / "mlruns").resolve().as_uri())
    assert out.decision == "promoted", out.reason
    return reg


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def mock_api(tmp_path):
    """Start the student mock of the instructor API in-process; yields (base_url, market)."""
    import uvicorn

    from nvda import mock_server

    servers = []

    def start(**env):
        csv_path = write_csv(tmp_path / "mock.csv", env.pop("bars", make_bars()))
        cfg = {"MOCK_DATASET": str(csv_path), "MOCK_TOKEN": "test-token", "MOCK_ROLL_NO": "21I-0525",
               "MOCK_SESSION_ID": "test-01", "MOCK_POLL_SECONDS": "0.2", "MOCK_WAIT_SECONDS": "1",
               "MOCK_GAP_SECONDS": "0.3", "MOCK_WINDOW_SECONDS": "20", "MOCK_FAST": "1"}
        cfg.update({k: str(v) for k, v in env.items()})
        market = mock_server.reset_market(cfg)
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(mock_server.app, host="127.0.0.1", port=port, log_level="warning"))
        threading.Thread(target=server.run, daemon=True).start()
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        servers.append(server)
        return f"http://127.0.0.1:{port}", market

    yield start
    for s in servers:
        s.should_exit = True
