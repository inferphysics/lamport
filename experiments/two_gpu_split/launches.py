"""Write the launch files: Lamport's plan for 2x L40S, and the TP2 and DP2 arms built from it.

Both arms keep every flag of the plan. Only the split, and the batch limit each server gets,
change: TP2 is one server with C slots, DP2 is two servers with C/2 slots each.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from lamport import serve

MACHINE, MODEL = "machines/l40sx2-pcie.yaml", "models/qwen3-4b"
PROMPT, OUTPUT = 1024, 256
LOADS = (32, 128)


def arm(plan: dict[str, Any], tp: int, replicas: int, slots: int) -> dict[str, Any]:
    args = list(plan["args"])
    for flag, value in (("--tensor-parallel-size", tp), ("--max-num-seqs", slots)):
        if flag in args:
            args[args.index(flag) + 1] = str(value)
        else:
            args += [flag, str(value)]
    launch = {**plan, "args": args, "replicas": replicas, "devices_per_replica": tp}
    serve.validate(launch)
    return launch


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for c in LOADS:
        subprocess.run(
            [sys.executable, "-m", "lamport.cli", "plan", "--model", MODEL, "--machine", MACHINE,
             "--concurrency", str(c), "--context", str(PROMPT + OUTPUT // 2), "--engine", "vllm",
             "-o", str(out / f"plan-c{c}.json")],
            check=True, stdout=subprocess.DEVNULL)  # fmt: skip
        plan = json.loads((out / f"plan-c{c}.vllm.json").read_text("utf-8"))
        for name, launch in (("tp2", arm(plan, 2, 1, c)), ("dp2", arm(plan, 1, 2, c // 2))):
            path = out / f"{name}-c{c}.vllm.json"
            path.write_text(json.dumps(launch, indent=2, sort_keys=True) + "\n", "utf-8")
        print(f"C={c}: plan replicas={plan['replicas']} {' '.join(plan['args'])}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
