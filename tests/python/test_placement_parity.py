"""The Rust placement MILP reaches the reference MILP's optimum (objective within the MIP gap)
and its placed plan evaluates to the same TPOT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import CostModel, Plan, State
from lamport.reference.placement import solve
from lamport.reference.search import SplitSpace, search

ROOT = Path(__file__).resolve().parents[2]


def zipf(e: int, k: int, s: float) -> np.ndarray:
    w = 1.0 / np.arange(1, e + 1) ** s
    p = np.minimum(k * w / w.sum(), 1.0)
    return np.asarray(p * k / p.sum())


CASES: list[tuple[str, str, Plan, State]] = [
    ("llama-3.1-8b", "h100-host", Plan(), State(contexts=np.full(8, 4096.0))),
    ("qwen3-30b-a3b", "h100-host", Plan(), State(contexts=np.full(32, 4096.0))),
    ("llama-3.1-70b", "corsair-2card-bridged",
     Plan(tp=8, pp=2, weight_format="mxint4", compute_format="mxint4", kv_format="fp8"),
     State(contexts=np.full(8, 4096.0))),
    ("llama-3.1-8b", "sn40l-16", Plan(tp=16), State(contexts=np.full(1, 4096.0))),
    ("deepseek-v3", "sn40l-16", Plan(tp=16),
     State(contexts=np.full(1, 4608.0), expert_popularity=zipf(256, 8, 0.8))),
    ("qwen3-30b-a3b", "h100x8-nvlink", Plan(tp=2, dp=4, expert_parallel=True),
     State(contexts=np.full(32, 8192.0), expert_popularity=zipf(128, 8, 1.0))),
    ("llama-3.1-70b", "h100-host", Plan(weight_format="fp8", lora={"adapters": 32, "rank": 64}),
     State(contexts=np.full(16, 4096.0))),
]  # fmt: skip


@pytest.mark.parametrize("mode", ["hal", "engine"])
@pytest.mark.parametrize(("model", "machine", "plan", "state"), CASES)
def test_rust_milp_matches_reference(
    model: str, machine: str, plan: Plan, state: State, mode: str
) -> None:
    cfg_path = ROOT / "models" / model / "config.json"
    mach_path = ROOT / "machines" / f"{machine}.yaml"
    cm = CostModel(
        layers.from_config(model, json.loads(cfg_path.read_text(encoding="utf-8"))),
        ref_machine.load(mach_path),
    )
    ref = solve(cm, plan, state, mode)  # type: ignore[arg-type]
    out = _core.CostModel(str(cfg_path), str(mach_path)).place(
        plan.to_json(), state.to_json(), mode
    )
    if ref is None:
        assert out is None
        return
    assert out is not None
    rust: dict[str, Any] = json.loads(out)
    assert rust["objective_s"] == pytest.approx(ref.objective_s, rel=2e-6)
    assert rust["step"]["tpot"] == pytest.approx(ref.step.tpot, rel=2e-6)
    assert rust["step"]["feasible"] and ref.step.feasible
    # Decision 0017: both choose the same canonical placement, not just the same time.
    _same_fractions(rust["plan"], ref.plan, f"{model}@{machine} {mode}")


def _same_fractions(rust: dict[str, Any], ref: Plan, at: str) -> None:
    got = {str(k): v for k, v in rust["layer_placement"].items()}
    want = {str(k): v for k, v in ref.layer_placement.items()}
    assert got.keys() == want.keys(), at
    for layer, classes in want.items():
        for cls, fr in classes.items():
            assert got[layer][cls].keys() == fr.keys(), f"{at}: layer {layer} {cls}"
            for tier, f in fr.items():
                assert got[layer][cls][tier] == pytest.approx(f, abs=1e-9), (
                    f"{at}: layer {layer} {cls} on {tier}"
                )
    for key in ("lm_head", "embedding", "draft"):
        if key in ref.placement:
            assert rust["placement"][key] == pytest.approx(ref.placement[key], abs=1e-9), (
                f"{at}: {key}"
            )


SEARCH_CASES = [
    ("llama-3.1-70b", "h100x8-nvlink", Plan(), 8, 4096, 8, [1, 2]),
    ("qwen3-30b-a3b", "h100x8-nvlink", Plan(), 32, 4096, 8, [1]),
    ("llama-3.1-70b", "corsair-2card-bridged",
     Plan(weight_format="mxint4", compute_format="mxint4", kv_format="fp8"), 8, 4096, 16,
     [1, 2, 4]),
]  # fmt: skip


@pytest.mark.parametrize(("model", "machine", "base", "b", "c", "devices", "groups"), SEARCH_CASES)
def test_rust_search_matches_reference(
    model: str, machine: str, base: Plan, b: int, c: int, devices: int, groups: list[int]
) -> None:
    cfg_path = ROOT / "models" / model / "config.json"
    mach_path = ROOT / "machines" / f"{machine}.yaml"
    cm = CostModel(
        layers.from_config(model, json.loads(cfg_path.read_text(encoding="utf-8"))),
        ref_machine.load(mach_path),
    )
    state = State(contexts=np.full(b, float(c)))
    ref = search(cm, base, state, SplitSpace(devices, groups=tuple(groups)))
    rc = _core.CostModel(str(cfg_path), str(mach_path))
    pruned = json.loads(rc.search(base.to_json(), state.to_json(), devices, groups))
    full = json.loads(rc.search(base.to_json(), state.to_json(), devices, groups, "hal", False))
    assert ref.best is not None and pruned["best"] is not None
    assert pruned["best"]["step"]["tpot"] == pytest.approx(ref.best.step.tpot, rel=2e-6)
    assert full["best"]["step"]["tpot"] == pytest.approx(pruned["best"]["step"]["tpot"], rel=1e-9)
    assert pruned["candidates"] == ref.candidates
    assert pruned["placed"] <= full["placed"]
