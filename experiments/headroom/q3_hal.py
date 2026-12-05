"""Q3-HAL runs (``docs/headroom-test.md`` §12): static B3 vs dynamic re-planning on traces.

Usage: ``uv run python experiments/headroom/q3_hal.py [--quick]``.
Writes ``results/headroom/q3_hal.json``.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from cells import FORMATS
from common import RESULTS, ROOT, load_machine, load_model, provenance
from contenders import b3, family
from fast import RustStepper
from lamport.reference.costmodel import Calib, CostModel, State, fmt_bytes
from sim import _placement, _stages, load_trace, simulate

TRACES = [
    "mooncake_conversation_trace.jsonl",
    "mooncake_toolagent_trace.jsonl",
    "AzureLLMInferenceTrace_conv.csv",
    "AzureLLMInferenceTrace_code.csv",
]
MACHINES = ["corsair-2card-bridged", "sn40l-16", "fractile-like"]
MODELS = ["llama-3.1-70b", "llama-3.1-8b"]  # per machine: the largest that B3 can serve at target
TPOT_TARGET = 0.050
MAX_BATCH = 64
LOADS = (0.5, 0.9)
ATTAINMENT = 0.90  # §12 amendment: p99 is unattainable at any load on long-tail traces
TTFT_P99_S = 5.0  # §12.1 second amendment: a stable queue (TPOT-only capacity saturated)


def kv_capacity_tokens(cm: CostModel, pl: Any) -> float:
    """Tokens of KV one instance can hold: KV-capable device tiers after weights, worst stage."""
    mv = cm.mv
    plan = pl.plan
    kvb = fmt_bytes(plan.kv_format)
    used, limit = cm._capacity(plan, State(contexts=np.zeros(1)), _stages(cm, plan))
    free = sum(
        limit[t] - used[t]
        for t in mv.tier_order
        if "kv" in mv.tiers[t]["uses"] and mv.tiers[t]["kind"] not in {"host", "nvme"}
    )
    per_token = max(
        sum(layer.kv_elements_per_token * kvb * cm._kv_share(layer, plan) for layer in stage)
        for stage in _stages(cm, plan)
    )
    return free / per_token


def capacity(
    cm: CostModel,
    plan: Any,
    trace: list[Any],
    span: float,
    kv_cap: float,
    guess: float,
    stepper: Any = None,
) -> float:
    """Highest arrival rate (req/s) at which static B3 keeps >= 90% of requests within the TPOT
    target and p99 TTFT <= 5 s (§12.1, as amended twice):
    geometric bisection over 6 static simulations, starting from a bracket around ``guess``."""
    rate = len(trace) / span

    def ok(r: float) -> bool:
        scaled = (
            poisson_arrivals(trace, r)
            if POISSON
            else [dataclasses.replace(q, arrival=q.arrival * rate / r) for q in trace]
        )
        m = simulate(
            cm,
            plan,
            scaled,
            "static",
            max_batch=MAX_BATCH,
            kv_capacity_tokens=kv_cap,
            stepper=stepper,
        ).metrics(TPOT_TARGET)
        return (
            m["completed"] == len(trace)
            and m["attainment"] >= ATTAINMENT
            and m["ttft_p99_s"] <= TTFT_P99_S
        )

    lo, hi = guess / 16, guess * 4
    while not ok(lo):
        if lo < guess / 4096:
            return 0.0  # B3 cannot serve this trace at target at any load
        lo /= 4
    for _ in range(6):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


POISSON = "--poisson" in sys.argv
"""§13.1 consequence: Poisson arrivals at the target rate, keeping request order (Mooncake
timestamps are burst-quantised, so time-scaling can't set load)."""


MOONCAKE_ONLY = "--mooncake-only" in sys.argv
"""Rerun only the Mooncake traces (the rows that time-scaling could not load)."""


def poisson_arrivals(trace: list[Any], rate: float, seed: int = 0) -> list[Any]:
    gaps = np.random.default_rng(seed).exponential(1.0 / rate, size=len(trace))
    times = np.cumsum(gaps) - gaps[0]
    return [dataclasses.replace(r, arrival=float(t)) for r, t in zip(trace, times, strict=True)]


def main(quick: bool = False) -> int:
    calib = Calib()
    out: list[dict[str, Any]] = []
    limit = 300 if quick else 600
    t0 = time.time()
    for mname in MACHINES[:1] if quick else MACHINES:
        machine, _ = load_machine(mname)
        base = FORMATS[family(machine)]
        traces = [t for t in TRACES if not MOONCAKE_ONLY or t.startswith("mooncake")]
        for tname in traces[:1] if quick else traces:
            trace = load_trace(ROOT / "data" / "traces" / tname, limit)
            mean_ctx = float(np.mean([r.prompt + r.output / 2 for r in trace]))
            mean_out = float(np.mean([r.output for r in trace]))
            mean_prompt = float(np.mean([r.prompt for r in trace]))
            # B3 at the trace's mean state, G = 1 (pre-registered: same split for both arms).
            best = None
            for model_name in MODELS:
                cm = CostModel(load_model(model_name)[0], machine, calib)
                for b in (8, 16, 32, MAX_BATCH):
                    st = State(contexts=np.full(b, mean_ctx))
                    r = b3(cm, base, st, groups=(1,))
                    if r and r[0].groups_in_flight == 1 and r[1].tpot <= TPOT_TARGET:
                        best = (b, r)
                if best is not None:
                    break
            if best is None:
                out.append({"machine": mname, "trace": tname, "result": "B3 misses the target"})
                continue
            b_star, (plan, step) = best
            plan = dataclasses.replace(plan, groups_in_flight=1)
            kv_cap = kv_capacity_tokens(cm, _placement(cm, plan, State(contexts=np.ones(1))))
            span = max(r.arrival for r in trace) or 1.0
            guess = b_star / ((mean_out + mean_prompt / 2048) * step.tpot)
            stepper = RustStepper(
                ROOT / "models" / model_name / "config.json",
                ROOT / "machines" / f"{mname}.yaml",
                calib,
            )
            cap_rate = capacity(cm, plan, trace, span, kv_cap, guess, stepper)
            if cap_rate <= 0:
                out.append(
                    {
                        "machine": mname,
                        "trace": tname,
                        "model": model_name,
                        "result": "B3 cannot reach 90% attainment with p99 TTFT <= 5 s at any load",
                    }
                )
                continue
            for load in LOADS:
                scale = (len(trace) / span) / (load * cap_rate)
                scaled = (
                    poisson_arrivals(trace, load * cap_rate)
                    if POISSON
                    else [dataclasses.replace(r, arrival=r.arrival * scale) for r in trace]
                )
                row: dict[str, Any] = {
                    "machine": mname,
                    "trace": tname,
                    "load": load,
                    "model": model_name,
                    "split": {"tp": plan.tp, "pp": plan.pp},
                    "b3_batch": b_star,
                    "capacity_req_s": cap_rate,
                }
                for arm in ("static", "dynamic"):
                    res = simulate(
                        cm,
                        plan,
                        scaled,
                        arm,
                        max_batch=MAX_BATCH,  # type: ignore[arg-type]
                        kv_capacity_tokens=kv_cap,
                        stepper=stepper,
                    )
                    row[arm] = res.metrics(TPOT_TARGET)
                s, d = row["static"]["goodput_tok_s"], row["dynamic"]["goodput_tok_s"]
                row["goodput_gain"] = d / s if s else None
                out.append(row)
                print(
                    f"[{time.time() - t0:5.0f}s] {mname} {tname} load={load} "
                    f"static={s:.0f} dynamic={d:.0f} gain={row['goodput_gain']}",
                    flush=True,
                )
    RESULTS.mkdir(parents=True, exist_ok=True)
    result = {
        "rows": out,
        "provenance": provenance(calib, models=MODELS, tpot_target=TPOT_TARGET, limit=limit),
    }
    name = ("q3_hal_quick" if quick else "q3_hal") + ("_poisson" if POISSON else "")
    (RESULTS / (name + ".json")).write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(quick="--quick" in sys.argv))
