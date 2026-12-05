"""Reproducible creation and profiling of DVC data snapshots.

Build a snapshot from the instructor-provided multi-ticker file:
    python -m nvda.ingest build --source all_stocks_5yr.csv --out data/nvda.csv [--until 2017-02-07]
Profile a snapshot (row count, date range, validation, canonical hash):
    python -m nvda.ingest profile data/nvda.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nvda.data import extract_symbol, file_sha256, load_csv, make_labels, snapshot_sha256, to_frame, validate_bars


def profile(path: str | Path) -> dict:
    bars = load_csv(path)
    report = validate_bars(bars)
    df = to_frame(report.valid)
    labels = make_labels(df).dropna()
    return {
        "path": str(path),
        "rows": len(bars),
        "first_date": df["date"].iloc[0] if len(df) else None,
        "last_date": df["date"].iloc[-1] if len(df) else None,
        "labeled_rows": int(len(labels)),
        "up_fraction": round(float(labels.mean()), 4) if len(labels) else None,
        "validation": report.summary(),
        "file_sha256": file_sha256(path),
        "canonical_sha256": snapshot_sha256(bars),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="nvda.ingest")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="extract NVDA rows into a snapshot CSV")
    b.add_argument("--source", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--symbol", default="NVDA")
    b.add_argument("--until", default=None, help="inclusive last date (YYYY-MM-DD)")
    pr = sub.add_parser("profile", help="print snapshot profile as JSON")
    pr.add_argument("path")
    m = sub.add_parser("manifest", help="record a DVC data version in the data manifest")
    m.add_argument("path")
    m.add_argument("--version", required=True, help="e.g. data-v1")
    m.add_argument("--note", default="")
    m.add_argument("--out", default="evidence/data_manifest.json")
    args = p.parse_args(argv)

    if args.cmd == "manifest":
        entry = profile(args.path)
        dvc_file = Path(str(args.path) + ".dvc")
        if dvc_file.exists():
            for line in dvc_file.read_text().splitlines():
                if line.strip().startswith("- md5:"):
                    entry["dvc_md5"] = line.split(":", 1)[1].strip()
        entry.update({"version": args.version, "note": args.note, "dvc_file": str(dvc_file).replace("\\", "/")})
        entry["validation"] = {k: entry["validation"][k] for k in ("valid_rows", "invalid_rows", "duplicate_dates")}
        out = Path(args.out)
        doc = json.loads(out.read_text()) if out.exists() else {"symbol": "NVDA", "versions": []}
        doc["versions"] = [v for v in doc["versions"] if v["version"] != args.version] + [entry]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2) + "\n")
        print(json.dumps(entry, indent=2))
    elif args.cmd == "build":
        df = extract_symbol(args.source, args.symbol, args.until)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False, lineterminator="\n")
        print(json.dumps(profile(args.out), indent=2))
    else:
        print(json.dumps(profile(args.path), indent=2))


if __name__ == "__main__":
    main()
