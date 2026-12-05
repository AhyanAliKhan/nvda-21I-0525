"""Durable local evidence and agent state (survives container restarts via the evidence volume).

- JsonlLog: append-only UTF-8 JSON Lines, flushed + fsynced per record.
- StateStore: one JSON document per session, written atomically. Holds the pending/accepted
  prediction payloads and receipts keyed by event_id, the evidence outbox keyed by
  evidence_id, the matured-label ledger and retraining bookkeeping.
- HistoryStore: validated bars by date. The latest snapshot is authoritative for the dates
  it covers; earlier valid history outside that range is kept.
- archive_snapshot: immutable copy of the exact received response body.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

from nvda.data import validate_bars

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(s: str | None) -> str:
    return _SAFE.sub("_", s or "none")[:100]


class JsonlLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str)
        with self._lock, open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]


def _atomic_write(path: Path, doc: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, default=str)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class StateStore:
    """Per-session durable agent state. All mutations go through update()."""

    EMPTY: dict[str, Any] = {
        "submissions": {},      # event_id -> {payload, receipt, status, attempts, http_status, error}
        "evidence": {},         # evidence_id -> {payload, receipt, status, attempts}
        "evidence_seq": 0,
        "ledger": {},           # event_id -> prediction info awaiting / with matured outcome
        "events_processed": [], # event_ids in processing order
        "last_retrain_event_index": None,
        "pending_retrain": None,  # trigger awaiting sufficient data (blocked attempt)
        "drift_detected": False,
        "finished": False,
    }

    def __init__(self, root: Path, session_id: str):
        self.dir = Path(root) / "state"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"agent_state_{safe_name(session_id)}.json"
        self._lock = threading.RLock()
        with self._lock:
            self._doc = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
            for k, v in self.EMPTY.items():
                self._doc.setdefault(k, json.loads(json.dumps(v)))

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return json.loads(json.dumps(self._doc.get(key, default), default=str))

    def update(self, fn) -> Any:
        """Apply fn(doc) under the lock and persist atomically; returns fn's result."""
        with self._lock:
            result = fn(self._doc)
            _atomic_write(self.path, self._doc)
            return result

    def next_evidence_id(self, prefix: str) -> str:
        def bump(d):
            d["evidence_seq"] += 1
            return f"{prefix}-{d['evidence_seq']:05d}"[-128:]
        return self.update(bump)


class HistoryStore:
    """Validated bars keyed by date, persisted per session."""

    def __init__(self, root: Path, session_id: str):
        d = Path(root) / "state"
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"history_{safe_name(session_id)}.json"
        self._lock = threading.Lock()
        self.bars: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            self.bars = json.loads(self.path.read_text(encoding="utf-8"))

    def merge(self, snapshot_bars: list[Any]) -> dict[str, Any]:
        """Merge a snapshot: authoritative for dates in [min, max] of its own dates.

        Valid bars replace stored ones; dates in range that are invalid/absent in the snapshot
        are removed (never fabricated). Returns the validation report summary + merge stats.
        """
        report = validate_bars(snapshot_bars)
        dates = sorted({b.get("date") for b in snapshot_bars
                        if isinstance(b, dict) and isinstance(b.get("date"), str)})
        with self._lock:
            before = dict(self.bars)
            if dates:
                lo, hi = dates[0], dates[-1]
                self.bars = {d: b for d, b in self.bars.items() if not lo <= d <= hi}
            for b in report.valid:
                self.bars[b["date"]] = b
            repaired = sorted(d for d, b in self.bars.items() if d in before and before[d] != b)
            removed = sorted(d for d in before if d not in self.bars)
            _atomic_write(self.path, self.bars)
        return {"report": report, "repaired_dates": repaired, "removed_dates": removed,
                "history_rows": len(self.bars)}

    def ordered(self, until: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            return [self.bars[d] for d in sorted(self.bars) if until is None or d <= until]


def archive_snapshot(evidence: Path, session_id: str, tag: str, raw: bytes) -> str:
    """Store the exact received body immutably; returns the path relative to evidence."""
    digest = hashlib.sha256(raw).hexdigest()
    rel = Path("snapshots") / safe_name(session_id) / f"{safe_name(tag)}-{digest[:16]}.json"
    p = Path(evidence) / rel
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(p)
    return rel.as_posix()
