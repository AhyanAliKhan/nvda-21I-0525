"""Export MLflow runs and the model registry into the repository's evidence/ folder.

    python -m nvda.evidence_export [--out evidence]

Reads MLFLOW_TRACKING_URI / EVIDENCE_PATH like the service does. Exports run
params, metrics and lineage tags (no binaries, no secrets) plus the model manifest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nvda.config import load_settings
from nvda.model import Registry
from nvda.train import export_manifest


def export_mlflow_runs(uri: str, out: Path) -> list[dict]:
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name("nvda-direction")
    runs = []
    if exp:
        for r in client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"]):
            runs.append({
                "run_id": r.info.run_id,
                "run_name": r.info.run_name,
                "start_time_ms": r.info.start_time,
                "status": r.info.status,
                "params": r.data.params,
                "metrics": r.data.metrics,
                "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")},
                "artifacts": [a.path for a in client.list_artifacts(r.info.run_id)],
            })
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")
    return runs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nvda.evidence_export")
    ap.add_argument("--out", default="evidence")
    args = ap.parse_args(argv)
    s = load_settings()
    out = Path(args.out)
    runs = export_mlflow_runs(s.mlflow_tracking_uri, out / "mlflow_runs.json")
    doc = export_manifest(Registry(s.model_dir), out / "model_manifest.json")
    print(f"exported {len(runs)} MLflow runs; serving model {doc['serving_model_version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
