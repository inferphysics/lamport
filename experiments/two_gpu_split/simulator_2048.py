"""The simulator again, with the step budget vLLM really used. Added after seeing the results.

``predict.py`` gave every simulated server 8,192 tokens per step. The server logs of the study show
vLLM's own limit on these GPUs, 2,048. ``predictions.json`` stays as published; this repeats its
simulator rows with 2,048, and prices the KV copy of prefill/decode at the measured 11.6 GB/s.

    python experiments/two_gpu_split/simulator_2048.py data/analysis.json [OUT.json]
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import predict
import study
from lamport import simulate as sim

BUDGET, KV_BYTES, COPY = 2048, 147_456, 11.6e9
SETUPS = ("tp2", "dp2", "pp2", "pd-direct")
Point = tuple[int, int, int]


def simulated(job: tuple[str, Point, str]) -> float:
    calibration, point, setup = job
    slots, one = study.SLOTS, predict.plan(1)
    link = sim.Link(COPY, lambda prompt: sim.Wire(prompt * KV_BYTES))
    servers = {
        "tp2": [("colocated", predict.plan(2), slots, 2, None)],
        "dp2": [("colocated", one, slots // 2, 1, None)] * 2,
        "pp2": [("colocated", predict.plan(1, 2), slots, 2, None)],
        "pd-direct": [("prefill", one, slots, 1, link), ("decode", one, slots, 1, None)],
    }[setup]
    instances = [sim.Instance(kind, plan, n, BUDGET, devices=gpus, link=wire)
                 for kind, plan, n, gpus, wire in servers]  # fmt: skip
    requests = [sim.Req(0.0, r.prompt_tokens, r.output_tokens)
                for r in study.requests(*point, seed=predict.SEED)]  # fmt: skip
    sim.simulate(sim.cached(predict.cost(calibration)), instances, requests, concurrency=point[2])
    counted = [r for r in requests[point[2] :] if r.finish]
    span = max(r.finish for r in counted) - min(r.arrival for r in counted)
    return sum(r.output for r in counted) / span


def main(source: Path, out: Path | None) -> None:
    ratios = json.loads(source.read_text("utf-8"))["ratios"]
    real = {(r["setup"], tuple(r["point"])): r for r in ratios}
    jobs = [(c, p, s) for c in predict.CALIBRATIONS for p in study.POINTS for s in SETUPS]
    with ProcessPoolExecutor() as pool:
        speed = dict(zip(jobs, pool.map(simulated, jobs), strict=True))
    rows: list[dict[str, Any]] = []
    print("| calibration | prompt | users | TP2 tokens/s | DP2/TP2 | PP2/TP2 | P/D/TP2 |")
    print("|---|---|---|---|---|---|---|")
    for c in predict.CALIBRATIONS:
        for p in study.POINTS:
            row = {s: speed[c, p, s] / speed[c, p, "tp2"] for s in SETUPS[1:]}
            rows.append({"calibration": c, "point": p, "tp2_tok_s": round(speed[c, p, "tp2"]),
                         **{s: round(v, 4) for s, v in row.items()}})  # fmt: skip
            print(f"| {c} | {p[0] or 'mix'} | {p[2]} | {speed[c, p, 'tp2']:.0f} | "
                  + " | ".join(f"{v:.2f}" for v in row.values()) + " |")  # fmt: skip
    for c in predict.CALIBRATIONS:
        for s in SETUPS[1:]:
            at = [(r[s], real[s, r["point"]]) for r in rows if r["calibration"] == c]
            right = sum((x > 1) == (m["ratio"] > 1) or m["verdict"] == "about equal" for x, m in at)
            error = statistics.median(abs(math.log(x / m["ratio"])) for x, m in at)
            print(f"{c}, {s}/TP2: right or tied at {right} of {len(at)}, "
                  f"median error {math.exp(error) - 1:.1%}")  # fmt: skip
    if out:
        out.write_text(json.dumps(rows, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if sys.argv[2:] else None)
