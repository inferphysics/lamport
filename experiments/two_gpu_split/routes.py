"""TP2 on NCCL's two copy routes, again. Added after the study (protocol change 8).

    python routes.py data/routes/again      # the comparison, from the saved results
    python routes.py results/routes         # the same for a new run of routes_modal.py

Modal starts some containers with NCCL_P2P_LEVEL=SYS, which turns direct copies on. In the study
that made ``tp2`` the same setup as ``tp2-direct``. Here the variable is removed first, both setups
run on one machine through study.py, and a server log that shows the wrong route stops the run.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
from pathlib import Path

import study

SETUPS = ("tp2", "tp2-direct")
SEEDS = {"tp2": 2821, "tp2-direct": 2822}  # by the setup that runs first
VARIABLE = "NCCL_P2P_LEVEL"


def route(log: str) -> str:
    seen = set(re.findall(r"isAllDirectP2p ([01])", log))
    return {"0": "host memory", "1": "direct"}[seen.pop()] if len(seen) == 1 else "unclear"


def run(first: str, model: str, out: Path, engine: str | None = None) -> None:
    given = {k: v for k, v in os.environ.items() if k.startswith(("NCCL", "UCX", "CUDA"))}
    (out / "environment.json").write_text(json.dumps(given, indent=1) + "\n", "utf-8")
    os.environ.pop(VARIABLE, None)
    for name in (first, *(s for s in SETUPS if s != first)):
        study.run_setup(name, model, out, study.EXTRA_POINTS, SEEDS[first], engine)
        took = route((out / f"{name}.0.log").read_text("utf-8", "replace"))
        print(json.dumps({"setup": name, "route": took}), flush=True)
        if took != ("direct" if name.endswith("-direct") else "host memory"):
            raise RuntimeError(f"{name} used the wrong copy route: {took}")


def table(data: Path) -> None:
    def text(path: Path) -> str:
        packed = path.with_name(path.name + ".gz")
        raw = gzip.decompress(packed.read_bytes()) if packed.exists() else path.read_bytes()
        return raw.decode("utf-8", "replace")

    print("| ran first | prompt | users | TP2, default route | TP2, direct | direct / default |")
    print("|---|---|---|---|---|---|")
    for first in SETUPS:
        for prompt, output, users in study.EXTRA_POINTS:
            name = f"p{prompt}-o{output}-c{users}.json"
            runs = [json.loads(text(data / f"{first}-first" / f"{s}-{name}")) for s in SETUPS]
            speed = [r["summary"]["output_tok_s"] for r in runs]
            print(f"| {first} | {prompt} | {users} | {speed[0]:.0f} | {speed[1]:.0f} | "
                  f"{speed[1] / speed[0]:.3f} |")  # fmt: skip
    for first in SETUPS:
        logs = {s: route(text(data / f"{first}-first" / f"{s}.0.log")) for s in SETUPS}
        given = json.loads((data / f"{first}-first" / "environment.json").read_text("utf-8"))
        print(f"{first} first: routes in the logs {logs}; the container came with {given}")


if __name__ == "__main__":
    table(Path(sys.argv[1]))
