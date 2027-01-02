"""The scored pair: Lamport's plan against the engine default on two H100, with the stock CLI.

python scored.py launches            # write h100/plan.json and the two launch files
python scored.py run MODEL OUT       # on the GPUs: scored pair, reversed pair, control
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from lamport import bench

HERE = Path(__file__).parent / "h100"
ROOT = Path(__file__).parents[2]
PROMPT, OUTPUT, USERS, SEED = 1024, 256, 128, 2901


def launches() -> None:
    subprocess.run(
        [sys.executable, "-m", "lamport.cli", "plan", "--model", str(ROOT / "models/qwen3-4b"),
         "--machine", str(HERE / "h100x2-nvlink.yaml"), "--concurrency", str(USERS), "--context",
         str(PROMPT + OUTPUT // 2), "--engine", "vllm", "--calibration",
         str(HERE / "calibrations/h100x2-nvlink.vllm.calib.yaml"), "-o", str(HERE / "plan.json")],
        check=True)  # fmt: skip
    plan = json.loads((HERE / "plan.vllm.json").read_text("utf-8"))
    default = bench.baseline_launch(plan)
    (HERE / "default.vllm.json").write_text(json.dumps(default, indent=2) + "\n", "utf-8")


def run(model: str, out: Path, engine: str | None = None) -> None:
    plan, default = str(HERE / "plan.vllm.json"), str(HERE / "default.vllm.json")
    for name, arm, base in (("ab", plan, None), ("ab-reversed", default, plan),
                            ("ab-control", default, None)):  # fmt: skip
        cmd = [sys.executable, "-m", "lamport.cli", "bench", "ab", arm, "--model", model,
               "--prompt-tokens", str(PROMPT), "--output-tokens", str(OUTPUT), "--concurrency",
               str(USERS), "--seed", str(SEED), "--startup-timeout", "600",
               "-o", str(out / f"{name}.json")]  # fmt: skip
        cmd += ["--baseline", base] if base else []
        cmd += ["--engine-bin", engine] if engine else []
        code = subprocess.run(cmd, check=False).returncode
        print(json.dumps({"pair": name, "exit": code}), flush=True)
        if not (out / f"{name}.json").exists():
            raise bench.BenchError(f"{name}: no result, exit status {code}")


if __name__ == "__main__":
    if sys.argv[1] == "launches":
        launches()
    else:
        run(sys.argv[2], Path(sys.argv[3]), *sys.argv[4:5])
