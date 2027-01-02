"""Small go/no-go test: TP2 against DP2 on one two-GPU box, at each load, in both launch orders.

Every comparison is a stock ``lamport bench ab``. That command always runs its baseline first, so
the reversed runs pass DP2 as the baseline; :func:`tp2_as_baseline` then relabels the saved file.
In every file ``baseline`` is TP2 (the engine's default split) and ``plan`` is DP2, and a ratio
above 1 means the two copies were faster.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from lamport import bench
from launches import LOADS, OUTPUT, PROMPT

SEED = 2701


def tp2_as_baseline(result: Path, first: str) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(result.read_text("utf-8"))
    if first == "dp2":
        doc["baseline"], doc["plan"] = doc["plan"], doc["baseline"]
        doc["comparison"] = bench.compare(doc["baseline"], doc["plan"])
    doc["ran_first"] = first
    if (doc["baseline"]["launch"]["replicas"], doc["plan"]["launch"]["replicas"]) != (1, 2):
        raise ValueError(f"{result}: arms are mislabelled")
    result.write_text(json.dumps(bench.finite(doc), indent=2) + "\n", "utf-8")
    return doc


def one(
    model: str, launches: Path, out: Path, c: int, first: str, engine: str | None
) -> dict[str, Any]:
    second = "dp2" if first == "tp2" else "tp2"
    result = out / f"ab-c{c}-{first}-first.json"
    cmd = [sys.executable, "-m", "lamport.cli", "bench", "ab",
           str(launches / f"{second}-c{c}.vllm.json"), "--baseline",
           str(launches / f"{first}-c{c}.vllm.json"), "--model", model,
           "--prompt-tokens", str(PROMPT), "--output-tokens", str(OUTPUT), "--concurrency", str(c),
           "--seed", str(SEED), "--startup-timeout", "600", "-o", str(result)]  # fmt: skip
    if engine:
        cmd += ["--engine-bin", engine]
    t0 = time.monotonic()
    code = subprocess.run(cmd, check=False).returncode
    row: dict[str, Any] = {"users": c, "first": first, "seconds": round(time.monotonic() - t0)}
    if not result.exists():
        return {**row, "error": f"bench ab exited with status {code}"}
    cmp = tp2_as_baseline(result, first)["comparison"]
    tput = cmp["metrics"]["output_tok_s"]
    return {**row, "dp2_over_tp2": round(tput["ratio"], 3),
            "ci95": [round(x, 3) for x in tput["ci95"]], "warnings": cmp["warnings"]}  # fmt: skip


def run(model: str, launches: Path, out: Path, engine: str | None = None) -> list[dict[str, Any]]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for first in ("tp2", "dp2"):
        for c in LOADS:
            rows.append(one(model, launches, out, c, first, engine))
            print(json.dumps(rows[-1]), flush=True)
            (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", "utf-8")
            if "error" in rows[-1]:
                return rows  # the GPUs are billed by the second: stop, do not try the rest
    return rows


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:5])
