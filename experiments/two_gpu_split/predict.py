"""Lamport's predictions for every point of the study, written before the study runs.

Three predictors, all Lamport's own cost model on ``machines/l40sx2-pcie.yaml``:

* ``planner``: which split ``lamport plan`` chooses.
* ``simulator``: ``lamport.simulate`` with the study's own requests, closed loop.
* ``decode`` and ``decode_and_read``: tokens/s from one decode step alone, and with the time to
  read each prompt added. The first is what ranks splits today; the second is the proposed fix.

    python experiments/two_gpu_split/predict.py experiments/two_gpu_split/predictions.json
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import study
from lamport import _core
from lamport import simulate as sim

ROOT = Path(__file__).parents[2]
MACHINE, MODEL = ROOT / "machines/l40sx2-pcie.yaml", ROOT / "models/qwen3-4b"
CALIBRATIONS = {
    "uncalibrated": None,
    "sglang": str(ROOT / "calibrations/public/l40sx2-pcie.sglang.calib.yaml"),
}
SEED = 2801


def plan(tp: int, pp: int = 1) -> str:
    return json.dumps({"tp": tp, "dp": 1, "pp": pp, "weight_format": "bf16", "kv_format": "bf16"})


def cost(calibration: str) -> Any:
    model = _core.CostModel(f"{MODEL}/config.json", str(MACHINE), "{}", CALIBRATIONS[calibration])
    return lambda p, state: model.step_time(p, state, False)


def simulator(calibration: str, point: tuple[int, int, int], setup: str) -> dict[str, float]:
    slots, inst = study.SLOTS, sim.Instance
    instances = {
        "tp2": lambda: [inst("colocated", plan(2), slots, 8192, devices=2)],
        "dp2": lambda: [inst("colocated", plan(1), slots // 2, 8192, devices=1) for _ in "ab"],
        "pp2": lambda: [inst("colocated", plan(1, 2), slots, 8192, devices=2)],
        "pd": lambda: [inst("prefill", plan(1), slots, 8192, devices=1),
                       inst("decode", plan(1), slots, 8192, devices=1)],
    }[setup]()  # fmt: skip
    users = point[2]
    requests = [sim.Req(0.0, r.prompt_tokens, r.output_tokens)
                for r in study.requests(*point, seed=SEED)]  # fmt: skip
    sim.simulate(sim.cached(cost(calibration)), instances, requests, concurrency=users)
    counted = [r for r in requests[users:] if r.finish]
    span = max(r.finish for r in counted) - min(r.arrival for r in counted)
    ttft = statistics.median(r.first_token - r.arrival for r in counted)
    return {"output_tok_s": round(sum(r.output for r in counted) / span, 1),
            "ttft_p50_ms": round(1e3 * ttft, 1)}  # fmt: skip


def one_step(calibration: str, point: tuple[int, int, int], setup: str) -> dict[str, float]:
    """A server with ``n`` users finishes ``n`` requests every ``output`` decode steps plus ``n``
    prompt reads, because its decodes wait while it reads."""
    requests = study.requests(*point, seed=SEED)
    prompt = round(statistics.mean(r.prompt_tokens for r in requests))
    output = statistics.mean(r.output_tokens for r in requests)
    servers, tp = {"tp2": (1, 2), "dp2": (2, 1)}[setup]
    n, step = point[2] // servers, cost(calibration)
    batch = {"contexts": [prompt + output / 2] * n}
    decode = step(plan(tp), json.dumps(batch))
    both = step(plan(tp), json.dumps({**batch, "prefill_tokens": prompt, "prefill_context": 0}))
    read = both - decode
    return {"decode": round(servers * n / decode, 1),
            "decode_and_read": round(servers * n * output / (output * decode + n * read), 1),
            "decode_step_ms": round(1e3 * decode, 3), "read_ms": round(1e3 * read, 3)}  # fmt: skip


def planner(point: tuple[int, int, int]) -> dict[str, Any]:
    requests = study.requests(*point, seed=SEED)
    context = round(statistics.mean(r.prompt_tokens + r.output_tokens / 2 for r in requests))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp, "plan.json")
        done = subprocess.run(
            [sys.executable, "-m", "lamport.cli", "plan", "--model", str(MODEL), "--machine",
             str(MACHINE), "--concurrency", str(point[2]), "--context", str(context),
             "--engine", "vllm", "-o", str(out)],
            check=True, capture_output=True, text=True)  # fmt: skip
        launch = json.loads(out.with_suffix(".vllm.json").read_text("utf-8"))
    return {"choice": "tp2" if launch["replicas"] == 1 else "dp2", "context": context,
            "tie_reported": "ties (within" in done.stdout + done.stderr}  # fmt: skip


def job(args: tuple[str, str, tuple[int, int, int], str]) -> dict[str, Any]:
    what, calibration, point, setup = args
    head = {"predictor": what, "prompt": point[0], "output": point[1], "users": point[2]}
    if what == "planner":
        return {**head, **planner(point)}
    run = simulator if what == "simulator" else one_step
    return {**head, "calibration": calibration, "setup": setup, **run(calibration, point, setup)}


def main(out: Path) -> None:
    jobs = [("planner", "", p, "") for p in study.POINTS]
    for c in CALIBRATIONS:
        jobs += [("simulator", c, p, s) for p in study.POINTS for s in ("tp2", "dp2", "pd", "pp2")]
        jobs += [("one_step", c, p, s) for p in study.POINTS for s in ("tp2", "dp2")]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(job, jobs))
    out.write_text(json.dumps(rows, indent=1) + "\n", "utf-8")
    for c in CALIBRATIONS:
        print(f"{c}: DP2/TP2 (and P/D, PP2 over TP2 from the simulator)")
        for p in study.POINTS:
            r = {
                (x["predictor"], x["setup"]): x
                for x in rows
                if x.get("calibration") == c and (x["prompt"], x["output"], x["users"]) == p
            }
            s = {k: r["simulator", k]["output_tok_s"] / r["simulator", "tp2"]["output_tok_s"]
                 for k in ("dp2", "pd", "pp2")}  # fmt: skip
            q = {k: r["one_step", "dp2"][k] / r["one_step", "tp2"][k]
                 for k in ("decode", "decode_and_read")}  # fmt: skip
            print(f"  {p}: " + ", ".join(f"{k} {v:.2f}" for k, v in {**s, **q}.items()))
    print("planner:", [(x["prompt"], x["users"], x["choice"], x["tie_reported"])
                       for x in rows if x["predictor"] == "planner"])  # fmt: skip


if __name__ == "__main__":
    main(Path(sys.argv[1]))
