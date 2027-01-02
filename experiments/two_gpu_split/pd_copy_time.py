"""Lamport's simulator for prefill/decode, with the KV copy priced. Added after seeing the results.

``predict.py`` left the KV copy between the two GPUs free. This gives the simulator a link with the
copy speed ``copytest.py`` measured for one prompt's KV: 11.6 GB/s for direct reads and 0.97 GB/s
for the default route. It compares P/D's speed and P/D over TP2 with the measurement.

    python experiments/two_gpu_split/pd_copy_time.py data/runs.json [OUT.json]
"""

from __future__ import annotations

import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import predict
import study
from lamport import simulate as sim

KV_BYTES = 147_456  # per prompt token, as vLLM counted them
BUDGET = 2048  # tokens per step, as the server logs show
RATES = {"tp2": None, "free": None, "pd-direct": 11.6e9, "pd": 0.97e9}
Point = tuple[int, int, int]


def simulated(job: tuple[str, Point, str]) -> float:
    calibration, point, route = job
    rate, slots = RATES[route], study.SLOTS
    link = sim.Link(rate, lambda prompt: sim.Wire(prompt * KV_BYTES)) if rate else None
    instances = [
        sim.Instance("prefill", predict.plan(1), slots, BUDGET, devices=1, link=link),
        sim.Instance("decode", predict.plan(1), slots, BUDGET, devices=1),
    ]
    if route == "tp2":  # the setup P/D is compared with
        instances = [sim.Instance("colocated", predict.plan(2), slots, BUDGET, devices=2)]
    requests = [sim.Req(0.0, r.prompt_tokens, r.output_tokens)
                for r in study.requests(*point, seed=predict.SEED)]  # fmt: skip
    step = sim.cached(predict.cost(calibration))
    sim.simulate(step, instances, requests, concurrency=point[2])
    counted = [r for r in requests[point[2] :] if r.finish]
    span = max(r.finish for r in counted) - min(r.arrival for r in counted)
    return sum(r.output for r in counted) / span


def main(source: Path, out: Path | None) -> None:
    runs = json.loads(source.read_text("utf-8"))

    def measured(setup: str, p: Point) -> float | None:
        names = [f"block{b}/{setup}-p{p[0]}-o{p[1]}-c{p[2]}" for b in range(4)]
        each = [runs[n]["summary"]["output_tok_s"] for n in names if n in runs]
        return statistics.mean(each) if each else None

    jobs = [(c, p, r) for c in predict.CALIBRATIONS for p in study.POINTS for r in RATES
            if r != "pd" or measured("pd", p)]  # fmt: skip
    with ProcessPoolExecutor() as pool:
        speeds = dict(zip(jobs, pool.map(simulated, jobs), strict=True))
    rows: list[dict[str, Any]] = []
    for (calibration, point, route), speed in speeds.items():
        if route == "tp2":
            continue
        tp2 = speeds[calibration, point, "tp2"]
        setup = "pd-direct" if route == "free" else route
        real, base = measured(setup, point), measured("tp2", point)
        assert real and base
        rows.append({"calibration": calibration, "point": point, "copy": route,
                     "simulated_tok_s": round(speed), "measured_tok_s": round(real),
                     "simulated_over_tp2": round(speed / tp2, 4),
                     "measured_over_tp2": round(real / base, 4)})  # fmt: skip
    print("| calibration | prompt | users | KV copy | P/D tokens/s, simulated | measured "
          "| P/D / TP2, simulated | measured |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['calibration']} | {r['point'][0] or 'mix'} | {r['point'][2]} | {r['copy']} | "
              f"{r['simulated_tok_s']} | {r['measured_tok_s']} | {r['simulated_over_tp2']:.2f} | "
              f"{r['measured_over_tp2']:.2f} |")  # fmt: skip
    if out:
        out.write_text(json.dumps(rows, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if sys.argv[2:] else None)
