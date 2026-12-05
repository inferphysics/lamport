"""Q3-GPU runs (``docs/headroom-test.md`` §13): baseline vs Lamport on 4 x (1x H100 + host).

Usage: ``uv run python experiments/headroom/q3_gpu.py [--quick]``.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from common import RESULTS, ROOT, load_machine, load_model, provenance
from fast import RustStepper
from gpu_sim import BLOCK, Setup, load_trace, plan_for, simulate
from lamport.reference.costmodel import Calib, CostModel, State

N = 4
MODEL, MACHINE = "llama-3.1-8b", "h100-host"
TRACES = [
    "mooncake_conversation_trace.jsonl",
    "mooncake_toolagent_trace.jsonl",
    "AzureLLMInferenceTrace_conv.csv",
]
LOADS = (0.5, 0.9)


def make_setup(calib: Calib) -> Setup:
    model, _ = load_model(MODEL)
    machine, _ = load_machine(MACHINE)
    cm = CostModel(model, machine, calib)
    plan = plan_for(cm)
    rs = RustStepper(
        ROOT / "models" / MODEL / "config.json", ROOT / "machines" / f"{MACHINE}.yaml", calib
    )
    kv_tok = sum(layer.kv_elements_per_token for layer in model.layers) * 2.0  # BF16
    used, limit = cm._capacity(plan, State(contexts=np.zeros(1)), [list(model.layers)])
    hbm = cm.mv.tier_order[0]
    gpu_blocks = int((limit[hbm] - used[hbm]) // (BLOCK * kv_tok))
    host = next(t for t in machine["device"]["tiers"] if t["kind"] == "host")
    cpu_blocks = int(host["capacity_bytes"] // (BLOCK * kv_tok))
    pcie = float(
        next(p for p in machine["device"]["paths"] if p["id"] == "pcie")["read_bytes_per_s"]
    )

    def cycle(state: State) -> float:
        return rs.cycle(plan, state)

    @functools.lru_cache(maxsize=4096)
    def saving(pos: int) -> float:
        ctx = float(pos * BLOCK)
        base = State(contexts=np.array([ctx + 1]))
        recompute = cycle(
            dataclasses.replace(base, prefill_tokens=BLOCK, prefill_context=pos * BLOCK)
        ) - cycle(base)
        restore = BLOCK * kv_tok / pcie
        return max(recompute - restore, 1e-9)

    @functools.lru_cache(maxsize=4096)
    def unloaded_ttft(prompt: int) -> float:
        """Prefill of one prompt alone in 2,048-token chunks (prompt rounded up to 512)."""
        total, done = 0.0, 0
        p = -(-prompt // BLOCK) * BLOCK
        while done < p:
            chunk = min(2048, p - done)
            total += cycle(
                State(contexts=np.array([1.0]), prefill_tokens=chunk, prefill_context=done)
            )
            done += chunk
        return total

    return Setup(cycle, kv_tok, gpu_blocks, cpu_blocks, pcie, saving, unloaded_ttft)


def poisson(trace: list[Any], rate: float, seed: int = 0) -> list[Any]:
    """The trace's requests, in order, with Poisson arrivals at ``rate`` req/s (§13.1)."""
    gaps = np.random.default_rng(seed).exponential(1.0 / rate, size=len(trace))
    times = np.cumsum(gaps) - gaps[0]
    return [dataclasses.replace(r, arrival=float(t)) for r, t in zip(trace, times, strict=True)]


def capacity(trace: list[Any], setup: Setup, arm: str = "baseline") -> float:
    """§13.1: highest rate with >= 90% TPOT attainment and >= 99% of requests within the
    slowdown-based TTFT SLO (3 x unloaded TTFT + 0.5 s), on the baseline."""

    def ok(r: float) -> bool:
        m = simulate(poisson(trace, r), N, setup, arm)  # type: ignore[arg-type]
        return m["tpot_attainment"] >= 0.9 and m["ttft_attainment"] >= 0.99

    lo, hi = 0.05, 50.0
    if not ok(lo):
        return 0.0
    for _ in range(7):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def main(
    quick: bool = False, arms: tuple[str, ...] = ("baseline", "lamport"), tag: str = ""
) -> int:
    calib = Calib()
    setup = make_setup(calib)
    limit = 300 if quick else 2000
    rows = []
    t0 = time.time()
    for tname in TRACES[:1] if quick else TRACES:
        trace = load_trace(ROOT / "data" / "traces" / tname, limit)
        cap = capacity(trace, setup)
        for load in LOADS:
            if cap <= 0:
                rows.append(
                    {"trace": tname, "load": load, "result": "baseline never meets the rule"}
                )
                continue
            scaled = poisson(trace, load * cap)
            row: dict[str, Any] = {"trace": tname, "load": load, "capacity_req_s": cap}
            for arm in arms:
                row[arm] = simulate(scaled, N, setup, arm)  # type: ignore[arg-type]
            b, lm = row["baseline"]["goodput_tok_s"], row[arms[1]]["goodput_tok_s"]
            row["goodput_gain"] = lm / b if b else None
            rows.append(row)
        # §13.2 (primary): sustainable capacity of each arm under the same rule, as a ratio.
        if cap > 0:
            cap_l = capacity(trace, setup, arms[1])
            rows.append(
                {
                    "trace": tname,
                    "metric": "capacity",
                    "baseline_req_s": cap,
                    f"{arms[1]}_req_s": cap_l,
                    "capacity_ratio": cap_l / cap,
                }
            )
            print(
                f"[{time.time() - t0:5.0f}s] {tname} capacity baseline={cap:.3f}/s "
                f"{arms[1]}={cap_l:.3f}/s ratio={cap_l / cap:.3f}",
                flush=True,
            )
            print(
                f"[{time.time() - t0:5.0f}s] {tname} load={load} cap={cap:.2f}/s baseline={b:.0f} "
                f"lamport={lm:.0f} gain={row['goodput_gain']}",
                flush=True,
            )
    setup_info = {
        "gpu_kv_blocks": setup.gpu_kv_blocks,
        "cpu_kv_blocks": setup.cpu_kv_blocks,
        "pcie_bytes_per_s": setup.pcie_bytes_per_s,
        "instances": N,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {
        "rows": rows,
        "setup": setup_info,
        "provenance": provenance(calib, model=MODEL, machine=MACHINE, limit=limit),
    }
    (RESULTS / (("q3_gpu_quick" if quick else "q3_gpu") + tag + ".json")).write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    if "--prefix-routing" in sys.argv:  # exploratory variant, separate results file
        sys.exit(main("--quick" in sys.argv, ("baseline", "lamport-prefix"), "_prefix"))
    sys.exit(main(quick="--quick" in sys.argv))
