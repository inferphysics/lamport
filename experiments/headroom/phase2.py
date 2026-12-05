"""Headroom Phase 2, fixed cells on GPUs (``docs/headroom-test.md`` §4-§5): M4-M6.

vLLM cannot decode from host-resident KV, so every contender keeps active KV in GPU memory and
may only offload weights (vLLM ``cpu_offload_gb``):

- B0: common vLLM practice - TP over all GPUs, everything in GPU memory; if the weights do not
  fit, the same split with weights offloaded fastest-first (generous: best of the two).
- B2: every split, weights filled fastest-first, KV pinned to GPU memory.
- B3: B0's split + a 10%-step sweep of the weight fraction kept in GPU memory.
- L-static: split search + placement MILP in engine mode (whole layers, no host KV).

Writes ``results/headroom/phase2_cells.csv`` and ``phase2_summary.json``.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import contextlib

from cells import CONCURRENCY, CONTEXTS, OUTPUT, SKEW, popularity, summarise
from common import RESULTS, load_machine, load_model, provenance
from contenders import Outcome, _best
from lamport.reference.costmodel import Calib, CostModel, Plan, State, fill_fastest_first
from lamport.reference.search import SplitSpace, candidates, group_state, search

MACHINES = ["h100-host", "rtx4090x4", "h100x8-nvlink"]
MODELS = ["llama-3.1-8b", "llama-3.1-70b", "qwen3-30b-a3b"]
BASE = Plan(weight_format="bf16", kv_format="bf16", compute_format="bf16")


def _pin_kv(cm: CostModel, plan: Plan) -> Plan:
    fast = cm.mv.tier_order[0]
    return dataclasses.replace(plan, placement={**plan.placement, "kv": {fast: 1.0}})


def _tp_all(cm: CostModel) -> int:
    n = int(cm.mv.m["device_count"])
    kvh = cm.model.layers[0].kv_heads or n
    return max(d for d in range(1, n + 1) if n % d == 0 and (kvh % d == 0 or d % kvh == 0))


def b0(cm: CostModel, base: Plan, state: State) -> Outcome:
    tp = _tp_all(cm)
    n = int(cm.mv.m["device_count"])
    plan = dataclasses.replace(base, tp=tp, pp=n // tp)
    fast = cm.mv.tier_order[0]
    plans = [
        dataclasses.replace(plan, default_placement={fast: 1.0}, placement={"kv": {fast: 1.0}})
    ]
    with contextlib.suppress(ValueError):
        plans.append(_pin_kv(cm, fill_fastest_first(cm.model, cm.mv.m, plan, state, cm.calib)))
    return _best(cm, plans, state)


def b2(cm: CostModel, base: Plan, state: State) -> Outcome:
    n = int(cm.mv.m["device_count"])
    plans = []
    for p in candidates(cm, base, SplitSpace(n, groups=(1, 2, 4)), state.batch):
        try:
            plans.append(
                _pin_kv(
                    cm, fill_fastest_first(cm.model, cm.mv.m, p, group_state(state, p), cm.calib)
                )
            )
        except ValueError:
            continue
    return _best(cm, plans, state)


def b3(cm: CostModel, base: Plan, state: State) -> Outcome:
    tp = _tp_all(cm)
    n = int(cm.mv.m["device_count"])
    split = dataclasses.replace(base, tp=tp, pp=n // tp)
    tiers = cm.mv.tier_order
    fast, slow = tiers[0], tiers[1]
    plans = []
    for w in range(11):
        wf = {fast: w / 10, slow: 1 - w / 10} if 0 < w < 10 else {fast if w else slow: 1.0}
        plans.append(
            dataclasses.replace(
                split,
                default_placement=wf,
                placement={"kv": {fast: 1.0}, "lm_head": {fast: 1.0}, "embedding": {slow: 1.0}},
            )
        )
    return _best(cm, plans, state)


def l_static(cm: CostModel, base: Plan, state: State) -> Outcome:
    n = int(cm.mv.m["device_count"])
    r = search(cm, base, state, SplitSpace(n, groups=(1, 2, 4)), mode="engine")
    return (r.best.plan, r.best.step) if r.best else None


CONTENDERS = {"B0": b0, "B2": b2, "B3": b3, "L-static": l_static}


def main() -> int:
    calib = Calib()
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for mname in MACHINES:
        machine, hprov = load_machine(mname)
        for model_name in MODELS:
            model, mprov = load_model(model_name)
            moe = next((layer.moe for layer in model.layers if layer.moe), None)
            cm = CostModel(model, machine, calib)
            for pop in ["uniform", "skewed"] if moe else ["dense"]:
                for c in CONTEXTS:
                    for b in CONCURRENCY:
                        exp_pop = (
                            popularity(moe.experts, moe.top_k, SKEW)
                            if (pop == "skewed" and moe)
                            else None
                        )
                        state = State(
                            contexts=np.full(b, float(c + OUTPUT)), expert_popularity=exp_pop
                        )
                        for name, fn in CONTENDERS.items():
                            out = fn(cm, BASE, state)
                            row: dict[str, Any] = {
                                "machine": mname,
                                "model": model_name,
                                "popularity": pop,
                                "context": c,
                                "concurrency": b,
                                "contender": name,
                                "feasible": out is not None,
                                "machine_sha256": hprov["machine_sha256"],
                                "config_sha256": mprov["config_sha256"],
                            }
                            if out is not None:
                                plan, r = out
                                row |= {
                                    "tp": plan.tp,
                                    "dp": plan.dp,
                                    "pp": plan.pp,
                                    "ep": plan.expert_parallel,
                                    "groups": plan.groups_in_flight,
                                    "tpot_ms": r.tpot * 1e3,
                                    "throughput": r.throughput,
                                }
                            rows.append(row)
                    print(
                        f"[{time.time() - t0:5.0f}s] {mname} {model_name} {pop} c={c}", flush=True
                    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(RESULTS / "phase2_cells.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # Q1 for GPUs compares L-static with the best of B0 and B2 (B0 plays B1's role, §5).
    for r in rows:
        if r["contender"] == "B0":
            r["contender"] = "B1"
    summary = summarise(rows)
    summary["provenance"] = provenance(calib, machines=MACHINES, models=MODELS)
    (RESULTS / "phase2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["gains"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
