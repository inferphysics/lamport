"""Placement solver: consistent with the cost model, never worse than uniform, optimal on a
brute-forced small case."""

from __future__ import annotations

import copy
import dataclasses
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import CostModel, Plan, State, fill_fastest_first
from lamport.reference.placement import solve
from lamport.reference.search import SplitSpace, candidates

ROOT = Path(__file__).resolve().parents[2]


def load(name: str) -> layers.ModelLayers:
    cfg = json.loads((ROOT / "models" / name / "config.json").read_text(encoding="utf-8"))
    return layers.from_config(name, cfg)


def mach(name: str) -> dict[str, Any]:
    return ref_machine.load(ROOT / "machines" / f"{name}.yaml")


CASES = [
    ("llama-3.1-8b", "h100-host", Plan(), 8, 4096),
    ("qwen3-30b-a3b", "h100-host", Plan(), 32, 4096),
    ("llama-3.1-70b", "corsair-2card-bridged",
     Plan(tp=8, pp=2, weight_format="mxint4", compute_format="mxint4", kv_format="fp8"), 8, 4096),
    ("llama-3.1-8b", "sn40l-16", Plan(tp=16), 1, 4096),
]  # fmt: skip


@pytest.mark.parametrize(("model", "machine", "plan", "b", "c"), CASES)
def test_solver_matches_model_and_beats_uniform(
    model: str, machine: str, plan: Plan, b: int, c: int
) -> None:
    m, mc = load(model), mach(machine)
    cm = CostModel(m, mc)
    st = State(contexts=np.full(b, float(c)))
    uniform = cm.step(fill_fastest_first(m, mc, plan, st), st)
    hal = solve(cm, plan, st, "hal")
    engine = solve(cm, plan, st, "engine")
    assert hal is not None and engine is not None
    for r in (hal, engine):
        assert r.step.feasible
        # The MILP objective is the cost model's step for the placed plan (minus host time).
        assert r.objective_s + r.step.t_cpu == pytest.approx(r.step.cycle, rel=1e-5)
    assert hal.step.tpot <= engine.step.tpot * (1 + 1e-6)
    if uniform.feasible:
        assert hal.step.tpot <= uniform.tpot * (1 + 1e-6)


def test_engine_mode_keeps_active_kv_off_the_host() -> None:
    m, mc = load("llama-3.1-8b"), mach("h100-host")
    cm = CostModel(m, mc)
    r = solve(cm, Plan(), State(contexts=np.full(16, 8192.0)), "engine")
    assert r is not None
    for lp in r.plan.layer_placement.values():
        assert set(lp["kv"]) == {"hbm"}


def test_optimal_against_brute_force_on_a_small_case() -> None:
    """4 layers, 2 tiers, HBM shrunk so weights and KV compete: the engine-mode MILP equals the
    best of all 2^4 whole-layer weight placements with KV on a 1% grid (KV per layer uniform)."""
    full = load("llama-3.1-8b")
    small = dataclasses.replace(full, layers=full.layers[:4])
    mc = copy.deepcopy(mach("h100-host"))
    mc["device"]["capabilities"] = {}
    mc["capabilities"]["decode_from_host"] = True
    for t in mc["device"]["tiers"]:
        if t["name"] == "hbm":
            t["capacity_bytes"] = 3.2e9 / 0.9  # usable 3.2 GB
    cm = CostModel(small, mc)
    st = State(contexts=np.full(8, 8192.0))
    plan = Plan()
    milp = solve(cm, plan, st, "engine")
    assert milp is not None
    best = np.inf
    for head, assign in itertools.product(
        ["hbm", "host"], itertools.product(["hbm", "host"], repeat=4)
    ):
        for k in range(101):
            kv = (
                {"hbm": k / 100, "host": 1 - k / 100}
                if 0 < k < 100
                else ({"hbm": 1.0} if k == 100 else {"host": 1.0})
            )
            lp = {}
            for layer, tier in zip(small.layers, assign, strict=True):
                classes = {t.cls for t in layer.tensors}
                lp[layer.index] = {**{c: {tier: 1.0} for c in classes}, "kv": kv}
            p = dataclasses.replace(
                plan,
                layer_placement=lp,
                placement={"lm_head": {head: 1.0}, "embedding": {"host": 1.0}},
            )
            r = cm.step(p, st)
            if r.feasible:
                best = min(best, r.tpot)
    # The MILP may also give each layer its own KV split, so it can only be at least as good as
    # the enumeration; that it is not optimistic is checked by the consistency test above.
    assert milp.step.tpot <= best * (1 + 1e-6)


def test_milp_solves_whenever_uniform_fits() -> None:
    """Regression: capacity rows in bytes (~1e12) next to time rows in microseconds made HiGHS
    fail with a solve error, which was treated as "infeasible" and silently dropped splits."""
    m, mc = load("deepseek-v3"), mach("sn40l-16")
    cm = CostModel(m, mc)
    w = 1.0 / np.arange(1, 257) ** 0.8
    p = np.minimum(8 * w / w.sum(), 1.0)
    st = State(contexts=np.full(1, 4608.0), expert_popularity=p * 8 / p.sum())
    for plan in candidates(cm, Plan(), SplitSpace(16), 1):
        uniform = cm.step(fill_fastest_first(m, mc, plan, st), st)
        if not uniform.feasible:
            continue
        r = solve(cm, plan, st, "hal")
        assert r is not None and r.step.feasible, plan
        assert r.step.tpot <= uniform.tpot * (1 + 1e-6), plan


def test_placement_with_shape_buckets_stays_consistent() -> None:
    """Coefficients at the compiled shape, evaluation on the real state: the objective still
    equals the evaluated cycle, and padding is reported."""
    m, mc = load("llama-3.1-8b"), copy.deepcopy(mach("corsair-2card-bridged"))
    mc["capabilities"]["shape_buckets"] = [{"batch": 8, "seq": 8192}, {"batch": 32, "seq": 8192}]
    cm = CostModel(m, mc)
    st = State(contexts=np.array([3000.0, 5000.0, 1200.0]))
    plan = Plan(tp=16, weight_format="mxint4", compute_format="mxint4", kv_format="fp8")
    r = solve(cm, plan, st, "hal")
    assert r is not None and r.step.feasible
    assert r.objective_s + r.step.t_cpu == pytest.approx(r.step.cycle, rel=1e-5)
    assert r.step.padding_waste == pytest.approx(1 - 9200 / (8 * 8192))
    assert r.step.throughput == pytest.approx(3 / r.step.tpot)
