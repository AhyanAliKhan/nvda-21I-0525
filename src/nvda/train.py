"""Train -> quality gate -> promote/reject, with MLflow lineage.

    python -m nvda.train [--source auto|csv|replay] [--data PATH] [--data-version LABEL] [--export PATH]

`make train` runs this. Data source (--source auto):
  - DATA_MODE=offline: the development CSV at DATASET_PATH;
  - DATA_MODE=replay: the currently visible validated replay history of SESSION_ID
    (EVIDENCE_PATH/state/history_<session>.json), never an external source.
The manifest is exported to EVIDENCE_PATH/model_manifest.json unless --export is given.
A promoted model is picked up by the running agent at its next poll.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nvda.config import load_settings
from nvda.data import load_csv, snapshot_sha256, to_frame, validate_bars
from nvda.model import Registry, train_and_gate
from nvda.store import HistoryStore


def dvc_label(data_path: Path) -> str:
    """DVC revision label from the .dvc file next to the data (md5), if present."""
    dvc = Path(str(data_path) + ".dvc")
    if dvc.exists():
        for line in dvc.read_text().splitlines():
            if line.strip().startswith("- md5:"):
                return "dvc-md5:" + line.split(":", 1)[1].strip()
    return "unversioned"


def export_manifest(registry: Registry, out: Path) -> dict:
    """Write the serving-model manifest + full promotion history for the evidence folder."""
    snap = registry.snapshot()
    cur = snap["current"]
    doc = {
        "serving_model_version": cur,
        "serving_model": snap["models"].get(cur) if cur else None,
        "models": {v: {k: m.get(k) for k in ("model_version", "status", "model_path", "model_sha256", "family",
                                              "trained_through", "data_version", "data_sha256", "mlflow_run_id",
                                              "incumbent_version")}
                   | {"holdout_brier": m["validation_metrics"]["candidate"]["brier"],
                      "baseline_brier": m["validation_metrics"]["baseline"]["brier"],
                      "gate_passed": m["gate"]["passed"]}
                   for v, m in snap["models"].items()},
        "promotion_history": snap["history"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nvda.train")
    ap.add_argument("--source", choices=("auto", "csv", "replay"), default="auto")
    ap.add_argument("--data", default=None, help="CSV path (default: DATASET_PATH)")
    ap.add_argument("--data-version", default=None)
    ap.add_argument("--family", default=None, help="force a candidate family (development tests only)")
    ap.add_argument("--export", default=None, help="write model manifest JSON here")
    args = ap.parse_args(argv)

    s = load_settings()
    source = args.source if args.source != "auto" else ("replay" if s.replay and not args.data else "csv")
    if source == "replay":
        bars = HistoryStore(s.evidence_path, s.session_id).ordered()
        if not bars:
            print("no visible replay history yet (warm-up not fetched); nothing to train on")
            return 1
        data_path = Path(f"replay-history:{s.session_id}")
        default_version = f"replay:{s.session_id}:visible-through-{bars[-1]['date']}"
    else:
        data_path = Path(args.data) if args.data else s.dataset_path
        bars = load_csv(data_path)
        default_version = dvc_label(data_path)
    report = validate_bars(bars)
    if report.n_invalid:
        print(f"WARNING: {report.n_invalid} invalid rows excluded: {report.summary()['invalid_examples']}")
    df = to_frame(report.valid)

    registry = Registry(s.model_dir)
    outcome = train_and_gate(
        df, registry,
        data_sha256=snapshot_sha256(bars),
        data_version=args.data_version or default_version,
        trigger={"type": "manual", "command": "make train", "source": source, "data_path": data_path.as_posix()},
        family_override=args.family,
        mlflow_uri=s.mlflow_tracking_uri,
    )
    m = outcome.manifest or {}
    vm = m.get("validation_metrics", {})
    print(json.dumps({
        "decision": outcome.decision, "reason": outcome.reason,
        "candidate_version": outcome.model_version, "serving_version": outcome.serving_version,
        "family": m.get("family"), "trained_through": m.get("trained_through"),
        "holdout_brier": vm.get("candidate", {}).get("brier"),
        "baseline_brier": vm.get("baseline", {}).get("brier"),
        "incumbent_brier": (vm.get("incumbent") or {}).get("brier"),
        "mlflow_run_id": outcome.mlflow_run_id,
    }, indent=2))
    export_manifest(registry, Path(args.export) if args.export else s.evidence_path / "model_manifest.json")
    return 0 if outcome.decision in ("promoted", "rejected") else 1


if __name__ == "__main__":
    raise SystemExit(main())
