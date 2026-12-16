"""Replay published high-concurrency runs through Lamport's serving simulator.

Usage: ``python experiments/public_calibration/serving.py [--limit N]`` (after
``fetch_inferencemax.py``).

``lamport pd`` sizes capacity with the serving simulator (continuous batching, chunked prefill,
queueing). InferenceMAX measured that regime: ``vllm bench serve --max-concurrency C
--request-rate inf``, random lengths in [0.8L, L] with ``--ignore-eos``, 10*C measured
requests after any warm-up drains. We replay vLLM runs at concurrency >= 32 (nominal output
<= 1,024 tokens to bound run time) in a closed loop with the published model, TP and
formats, vLLM's default token budget, and the shipped public calibration (and the uncalibrated
model, for comparison). It compares, per run:

- median TTFT: never fitted at this concurrency (the prefill fit stops at 16), so out of sample;
- mean TPOT: the decode fit used these runs' TPOT, so in sample for the calibrated model;
- output tokens/s per GPU: never fitted.

Writes ``results/public_calibration/serving.json`` and prints a summary table.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from lamport import _core, machine, public
from lamport import simulate as sim

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations" / "public" / "corpus" / "inferencemax.yaml"
RESULTS = ROOT / "results" / "public_calibration"
BUDGET = 8192  # vLLM's default max-num-batched-tokens for online serving
MIN_CONCURRENCY = 32
MAX_OSL = 1024


def _nominal(x: int) -> int:
    return round(x / 0.9)


def run_seed(run_id: str) -> int:
    """The replay's seed for a run: a stable hash of its id. Python's ``hash()`` is randomised per
    process (``PYTHONHASHSEED``), which made every replay draw different lengths."""
    return zlib.crc32(run_id.encode("utf-8")) & 0xFFFF


def requests(isl: int, osl: int, n: int, seed: int) -> list[sim.Req]:
    """``n`` requests with lengths uniform in [0.8L, L] (``--random-range-ratio 0.8``)."""
    rng = random.Random(seed)
    li, lo = _nominal(isl), _nominal(osl)
    return [sim.Req(0.0, rng.randint(int(0.8 * li), li), max(1, rng.randint(int(0.8 * lo), lo)))
            for _ in range(n)]  # fmt: skip


def replay(p: public.Point, calibration: Path | None) -> dict[str, float]:
    """Simulate the run behind TPOT point ``p``: median TTFT, mean TPOT, output tok/s per GPU."""
    cfg = ROOT / "models" / p.model / "config.json"
    cm = _core.CostModel(str(cfg), str(ROOT / "machines" / f"{p.machine}.yaml"), "{}",
                         None if calibration is None else str(calibration))  # fmt: skip
    tier = public.space(machine.load(ROOT / "machines" / f"{p.machine}.yaml").data, ()).tier
    inst = sim.Instance("colocated", public._plan(p, tier), p.concurrency, BUDGET)
    c = p.concurrency
    reqs = requests(p.isl, p.osl, 12 * c, seed=run_seed(p.id))
    # InferenceX awaits every warm-up before starting its timer. Keep the same
    # seeded suffix, but let the first C measured requests compete for the full
    # prefill budget together. There is no persistent prefix cache in this model.
    measured = reqs[2 * c :]
    r = sim.simulate(sim.cached(cm.step_time), [inst], measured, concurrency=c)
    t0 = min(q.arrival for q in measured)
    t1 = max(q.finish or 0.0 for q in measured)
    out = sum(q.output for q in measured)
    return {"ttft": r.ttft["p50"], "tpot": r.tpot["mean"], "tput_per_gpu": out / (t1 - t0) / p.tp}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="at most this many runs per machine")
    args = ap.parse_args()
    pts = public.load_corpus(CORPUS)
    index = json.loads((ROOT / "calibrations" / "public" / "index.json").read_text("utf-8"))
    by_id = {p.id: p for p in pts}
    runs = [p for p in pts if p.engine == "vllm" and p.metric == "tpot"
            and p.concurrency >= MIN_CONCURRENCY and _nominal(p.osl) <= MAX_OSL]  # fmt: skip
    per_machine: dict[str, list[public.Point]] = defaultdict(list)
    for p in sorted(runs, key=lambda q: q.id):
        per_machine[p.machine].append(p)
    rows: list[dict[str, Any]] = []
    skipped: dict[str, int] = defaultdict(int)
    for name, mine in sorted(per_machine.items()):
        cal = ROOT / "calibrations" / "public" / f"{name}.vllm.calib.yaml"
        for p in mine[: args.limit or None]:
            ttft = by_id.get(f"{p.id}-ttft")
            tput = by_id.get(f"{p.id}-tput")
            if ttft is None or tput is None:
                continue
            try:
                got = {k: replay(p, c) for k, c in (("calibrated", cal), ("uncalibrated", None))}
            except ValueError:
                skipped[name] += 1  # the plan doesn't fit at this batch on Lamport's reserve
                continue
            want = {"ttft": ttft.value, "tpot": p.value, "tput_per_gpu": tput.value / p.tp}
            t0 = (index.get(f"{name}.vllm", {}).get("ttft") or {}).get("serving_overhead_s", 0.0)
            got["calibrated_plus_overhead"] = got["calibrated"] | {
                "ttft": got["calibrated"]["ttft"] + t0
            }
            rows.append({"machine": name, "id": p.id, "model": p.model, "tp": p.tp,
                         "concurrency": p.concurrency, "isl": _nominal(p.isl),
                         "osl": _nominal(p.osl), "published": want, **got})  # fmt: skip
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "serving.json").write_bytes(
        json.dumps({"rows": rows, "skipped": skipped}, indent=1).encode("utf-8")
    )
    print("| Machine | Runs | Median TTFT [uncal.] | TTFT + serving overhead | Mean TPOT [uncal.] "
          "| Output/GPU [uncal.] |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    for name in sorted({r["machine"] for r in rows}):
        mine_rows = [r for r in rows if r["machine"] == name]

        def err(kind: str, metric: str, rs: list[dict[str, Any]] = mine_rows) -> str:
            e = [r[kind][metric] / r["published"][metric] - 1 for r in rs]
            return f"{100 * np.median(np.abs(e)):.0f}% ({100 * np.median(e):+.0f}%)"

        cells = [f"{err('calibrated', m)} [{err('uncalibrated', m)}]"
                 for m in ("ttft", "tpot", "tput_per_gpu")]  # fmt: skip
        cells.insert(1, err("calibrated_plus_overhead", "ttft"))
        print(f"| {name} | {len(mine_rows)} | " + " | ".join(cells) + " |")
    print("cells: median |error| (median signed error) calibrated [uncalibrated]")
    if skipped:
        print(f"skipped (plan doesn't fit at the run's batch): {dict(skipped)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
