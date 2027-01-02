"""PP2 with one batch in flight and with two. Added after seeing the results.

vLLM keeps one batch per pipeline stage moving, so PP2 has two batches of half the users. Lamport
prices PP2 with one batch of all users unless it is told otherwise (``--groups``, default 1). This
prices both with the same cost model and compares PP2/TP2 with the measured ratio.

    python experiments/two_gpu_split/pp_two_batches.py data/analysis.json [OUT.json]
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import predict
import study


def rate(step: Any, plan: str, users: int, prompt: int, output: float) -> float:
    """Output tokens/s of ``users`` requests in one batch: decode steps plus one read each."""
    batch = {"contexts": [prompt + output / 2] * users}
    decode = step(plan, json.dumps(batch))
    both = step(plan, json.dumps({**batch, "prefill_tokens": prompt, "prefill_context": 0}))
    return users * output / (output * decode + users * (both - decode))


def main(source: Path, out: Path | None) -> None:
    measured = {tuple(r["point"]): r["ratio"]
                for r in json.loads(source.read_text("utf-8"))["ratios"]
                if r["setup"] == "pp2"}  # fmt: skip
    rows: list[dict[str, Any]] = []
    for calibration in predict.CALIBRATIONS:
        step = predict.cost(calibration)
        for point in study.POINTS:
            requests = study.requests(*point, seed=predict.SEED)
            prompt = round(statistics.mean(r.prompt_tokens for r in requests))
            output = statistics.mean(r.output_tokens for r in requests)
            tp = rate(step, predict.plan(2), point[2], prompt, output)
            one = rate(step, predict.plan(1, 2), point[2], prompt, output)
            two = 2 * rate(step, predict.plan(1, 2), point[2] // 2, prompt, output)
            rows.append({"calibration": calibration, "point": point, "one_batch": one / tp,
                         "two_batches": two / tp, "measured": measured[point]})  # fmt: skip
    for calibration in predict.CALIBRATIONS:
        at = [r for r in rows if r["calibration"] == calibration]
        print(f"\n{calibration}\n| prompt | users | measured PP2/TP2 | one batch | two batches |")
        print("|---|---|---|---|---|")
        for r in at:
            print(f"| {r['point'][0] or 'mix'} | {r['point'][2]} | {r['measured']:.3f} | "
                  f"{r['one_batch']:.2f} | {r['two_batches']:.2f} |")  # fmt: skip
        for name in ("one_batch", "two_batches"):
            error = statistics.median(abs(math.log(r[name] / r["measured"])) for r in at)
            print(f"{name}: median error of the ratio {math.exp(error) - 1:.1%}")
    if out:
        out.write_text(json.dumps(rows, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if sys.argv[2:] else None)
