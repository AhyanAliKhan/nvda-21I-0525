"""Runtime configuration from environment variables (connection/identity only).

Decision criteria (drift thresholds, quality gate) are NOT configurable: they live in
nvda.policy so runtime settings cannot override them during replay.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(RuntimeError):
    """Raised when the configuration is unusable (e.g. replay without credentials)."""


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    mlflow_tracking_uri: str

    @property
    def model_dir(self) -> Path:
        return self.evidence_path / "models"

    @property
    def replay(self) -> bool:
        return self.data_mode == "replay"

    def public(self) -> dict:
        """Settings safe to log or expose: never the token."""
        return {
            "roll_no": self.roll_no,
            "data_mode": self.data_mode,
            "dataset_path": str(self.dataset_path),
            "market_api_url": self.market_api_url,
            "session_id": self.session_id,
            "poll_seconds": self.poll_seconds,
            "bars_limit": self.bars_limit,
            "evidence_path": str(self.evidence_path),
            "token_configured": bool(self.market_api_token),
        }


def load_settings(env: dict | None = None) -> Settings:
    e = os.environ if env is None else env
    mode = (e.get("DATA_MODE") or "offline").strip().lower()
    if mode not in ("offline", "replay"):
        raise ConfigError(f"DATA_MODE must be 'offline' or 'replay', got {mode!r}")

    roll_no = (e.get("ROLL_NO") or "").strip()   # string: leading zeros preserved
    if not roll_no:
        raise ConfigError("ROLL_NO is required")

    try:
        poll = float(e.get("POLL_SECONDS") or 5)
        limit = int(e.get("BARS_LIMIT") or 750)
    except ValueError as exc:
        raise ConfigError(f"POLL_SECONDS/BARS_LIMIT must be numeric: {exc}") from exc
    if poll <= 0:
        raise ConfigError("POLL_SECONDS must be positive")
    if not 1 <= limit <= 1500:
        raise ConfigError("BARS_LIMIT must be an integer in 1..1500")

    evidence = Path(e.get("EVIDENCE_PATH") or "/evidence")
    s = Settings(
        roll_no=roll_no,
        data_mode=mode,
        dataset_path=Path(e.get("DATASET_PATH") or "/data/nvda.csv"),
        market_api_url=(e.get("MARKET_API_URL") or "").strip().rstrip("/"),
        market_api_token=(e.get("MARKET_API_TOKEN") or "").strip(),
        session_id=(e.get("SESSION_ID") or "").strip(),
        poll_seconds=poll,
        bars_limit=limit,
        evidence_path=evidence,
        mlflow_tracking_uri=e.get("MLFLOW_TRACKING_URI") or (evidence / "mlruns").resolve().as_uri(),
    )
    if s.replay:
        missing = [k for k, v in (("MARKET_API_URL", s.market_api_url),
                                  ("MARKET_API_TOKEN", s.market_api_token),
                                  ("SESSION_ID", s.session_id)) if not v]
        if missing:
            raise ConfigError(f"DATA_MODE=replay requires {', '.join(missing)}; refusing to start replay")
        if s.market_api_url.endswith("/v1"):
            raise ConfigError("MARKET_API_URL must be the base URL without /v1")
    return s
