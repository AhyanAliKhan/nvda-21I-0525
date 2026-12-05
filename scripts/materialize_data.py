"""Rebuild a DVC-tracked file from the packaged DVC cache without installing DVC.

    python scripts/materialize_data.py data/nvda.csv.dvc --storage dvc-storage --out /data/nvda.csv

Reads the md5 recorded in the .dvc file, copies dvc-storage/files/md5/<2>/<30>, and verifies
the md5 and size, so the image contains exactly the versioned dataset (same as `dvc pull`).
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dvc_file")
    ap.add_argument("--storage", default="dvc-storage")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    text = Path(a.dvc_file).read_text()
    md5 = re.search(r"md5:\s*([0-9a-f]{32})", text).group(1)
    size = int(re.search(r"size:\s*(\d+)", text).group(1))
    src = Path(a.storage) / "files" / "md5" / md5[:2] / md5[2:]
    data = src.read_bytes()
    if hashlib.md5(data).hexdigest() != md5 or len(data) != size:
        print(f"integrity check failed for {src}", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)
    print(f"materialized {out} md5={md5} size={size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
