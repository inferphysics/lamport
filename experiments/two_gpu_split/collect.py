"""Pack the study's raw results into files small enough to commit, and unpack them again.

    python collect.py pack RESULTS_DIR data/       # RESULTS_DIR holds block0 ... block3
    python collect.py unpack data/ RESULTS_DIR     # then run analysis.py on RESULTS_DIR

``runs.json`` has each run's summary and vLLM's counters. ``records.json.gz`` has every counted
request: prompt and output tokens, start, first text and end in seconds, tokens generated, error.
Times are rounded to 10 microseconds. Nothing else is changed.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

FIELDS = ("prompt_tokens", "output_tokens", "start_s", "first_s", "end_s", "generated", "error")


def pack(root: Path, out: Path) -> None:
    runs: dict[str, Any] = {}
    records: dict[str, Any] = {}
    for path in sorted(root.glob("block[0-3]/*-p*.json")):
        name = f"{path.parent.name}/{path.stem}"
        doc = json.loads(path.read_text("utf-8"))
        rows = doc.pop("records")
        records[name] = [[round(r[f], 5) if isinstance(r[f], float) else r[f] for f in FIELDS]
                         for r in rows]  # fmt: skip
        runs[name] = doc
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs.json").write_text(json.dumps(runs, indent=1) + "\n", "utf-8")
    raw = json.dumps({"fields": FIELDS, "runs": records}, separators=(",", ":")).encode()
    (out / "records.json.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    print(f"{len(runs)} runs, {sum(map(len, records.values()))} requests")


def unpack(data: Path, root: Path) -> None:
    runs = json.loads((data / "runs.json").read_text("utf-8"))
    packed = json.loads(gzip.decompress((data / "records.json.gz").read_bytes()))
    for name, doc in runs.items():
        path = root / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [dict(zip(packed["fields"], r, strict=True)) for r in packed["runs"][name]]
        path.write_text(json.dumps({**doc, "records": rows}) + "\n", "utf-8")


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
