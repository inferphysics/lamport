"""Split search: the bound is valid for every candidate, and pruning never changes the optimum
(trust check D, headroom-test.md §3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import CostModel, Plan, State
from lamport.reference.placement import solve
from lamport.reference.search import (
    SplitSpace,
    candidates,
    group_state,
    lp_bound,
    search,
    split_bound,
)

ROOT = Path(__file__).resolve().parents[2]


def load(name: str) -> layers.ModelLayers:
    cfg = json.loads((ROOT / "models" / name / "config.json").read_text(encoding="utf-8"))
    return layers.from_config(name, cfg)


def mach(name: str) -> dict[str, Any]:
    return ref_machine.load(ROOT / "machines" / f"{name}.yaml")


CASES = [
    ("llama-3.1-70b", "h100x8-nvlink", Plan(), 8, 4096, SplitSpace(8, groups=(1, 2))),
    ("qwen3-30b-a3b", "h100x8-nvlink", Plan(), 32, 4096, SplitSpace(8)),
    ("llama-3.1-70b", "corsair-2card-bridged",
     Plan(weight_format="mxint4", compute_format="mxint4", kv_format="fp8"), 8, 4096,
     SplitSpace(16, groups=(1, 2, 4))),
]  # fmt: skip


@pytest.mark.parametrize(("model", "machine", "base", "b", "c", "space"), CASES)
def test_bound_valid_and_pruning_exact(
    model: str, machine: str, base: Plan, b: int, c: int, space: SplitSpace
) -> None:
    cm = CostModel(load(model), mach(machine))
    st = State(contexts=np.full(b, float(c)))
    for plan in candidates(cm, base, space, b):
        r = solve(cm, plan, group_state(st, plan), "hal")
        if r is not None and r.step.feasible:
            assert split_bound(cm, plan, st) <= r.step.tpot * (1 + 1e-9), plan
            lp = lp_bound(cm, plan, st)
            assert lp is not None and lp <= r.step.tpot * (1 + 1e-6), plan
    pruned = search(cm, base, st, space)
    full = search(cm, base, st, space, prune=False)
    assert pruned.best is not None and full.best is not None
    assert pruned.best.step.tpot == pytest.approx(full.best.step.tpot, rel=1e-9)
    assert pruned.placed <= full.placed
