"""Phase routing on the native and reference paths, including mixed steps."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from lamport import _core, public
from lamport.reference.costmodel import Plan, State
from test_marlin_moe import DEVICE, MODEL, POINT, assert_parity, reference


def prior() -> dict[str, list[float]]:
    point = replace(POINT, machine="h100x8-nvlink")
    plan = json.loads(public._plan(point, "hbm"))
    assert plan["marlin_moe"] is True
    routes: dict[str, list[float]] = plan["phase_routing"]
    for v in routes.values():
        assert len(v) == 128 and sorted(v) == v
        assert min(v) >= 0 and max(v) <= 1 and sum(v) == pytest.approx(4)
    return routes


@pytest.mark.parametrize("n,m", [(0, 97), (37, 0), (31, 31), (63, 7391), (1, 8191)])
def test_resolves_each_phase(n: int, m: int) -> None:
    p = prior()
    cm = reference()
    plan = Plan(tp=2, marlin_moe=True, expert_format="mxfp4", phase_routing=p)
    state = State(contexts=np.full(n, 100.0), prefill_tokens=m)
    pop = np.average([p["decode"], p["prefill"]], axis=0, weights=[n, m])
    explicit = replace(state, expert_popularity=pop)
    bare = replace(plan, phase_routing=None)
    assert "phase_routing" not in json.loads(bare.to_json())
    assert cm.step(plan, state).cycle == pytest.approx(cm.step(bare, explicit).cycle, rel=1e-12)
    assert state.expert_popularity is None
    assert_parity(cm, plan, state)
    native = _core.CostModel(str(MODEL), str(DEVICE))
    assert native.step_time(plan.to_json(), state.to_json()) == pytest.approx(
        native.step_time(bare.to_json(), explicit.to_json()), rel=1e-12
    )


@pytest.mark.parametrize("n,m,prompts", [(0, 1024, 2), (8, 0, 0), (3, 4096, 2), (63, 7391, 1)])
def test_routing_uses_all_queries_before_logit_selection(n: int, m: int, prompts: int) -> None:
    """Expert routing counts input tokens. Only the final projection uses sampled rows."""
    routes = prior()
    plan = Plan(tp=2, marlin_moe=True, expert_format="mxfp4", phase_routing=routes)
    state = State(contexts=np.full(n, 1024.0), prefill_tokens=m)
    pop = np.average([routes["decode"], routes["prefill"]], axis=0, weights=[n, m])
    explicit = replace(state, expert_popularity=pop)
    bare = replace(plan, phase_routing=None)
    ref = reference()
    expected = ref.sampled_step(bare, explicit, prompts)
    routed = ref.sampled_step(plan, state, prompts)
    assert routed.cycle == pytest.approx(expected.cycle, rel=1e-12)
    native = _core.CostModel(str(MODEL), str(DEVICE))
    got = json.loads(native.sampled_step(plan.to_json(), state.to_json(), prompts))
    direct = json.loads(native.sampled_step(bare.to_json(), explicit.to_json(), prompts))
    assert got["cycle"] == pytest.approx(expected.cycle, rel=1e-9)
    assert got["cycle"] == pytest.approx(direct["cycle"], rel=1e-12)
    assert got["feasible"] == expected.feasible
    assert got["layers"] == json.loads(native.step(plan.to_json(), state.to_json()))["layers"]
    assert state.expert_popularity is None


def test_state_overrides_both_phases() -> None:
    cm = reference()
    plan = Plan(tp=2, marlin_moe=True, expert_format="mxfp4", phase_routing=prior())
    state = State(
        contexts=np.full(64, 100.0),
        prefill_tokens=71,
        expert_popularity=np.array([1.0] * 4 + [0.0] * 124),
    )
    assert cm.step(plan, state).cycle == cm.step(replace(plan, phase_routing=None), state).cycle
    assert_parity(cm, plan, state)


@pytest.mark.parametrize(
    "change",
    [
        {"prefill": [1.0] * 4},
        {"decode": [0.0] * 128},
        {"prefill": [1.25, 0.75, 1.0, 1.0] + [0.0] * 124},
        {"decode": [-1.0] + [1.0] * 5 + [0.0] * 122},
    ],
)
def test_invalid_phase_including_unused_phase(change: dict[str, Any]) -> None:
    plan = Plan(tp=2, phase_routing=prior() | change)
    state = State(contexts=np.zeros(4))
    with pytest.raises(ValueError, match="phase_routing"):
        reference().step(plan, state)
    with pytest.raises(ValueError, match="phase_routing"):
        _core.CostModel(str(MODEL), str(DEVICE)).step(plan.to_json(), state.to_json())


def test_speculative_queries_count_towards_decode_share() -> None:
    routes = prior()
    plan = Plan(tp=2, marlin_moe=True, expert_format="mxfp4", phase_routing=routes)
    s = State(contexts=np.full(12, 128.0), prefill_tokens=36, spec_k=2, acceptance=(0.5, 0.25))
    # Each live sequence submits three queries, regardless of how many are accepted.
    explicit = replace(s, expert_popularity=np.mean(list(routes.values()), axis=0))
    draft = MODEL.parents[1] / "gpt-oss-20b" / "config.json"
    cm = reference(draft)
    assert cm.step(plan, s).cycle == pytest.approx(
        cm.step(replace(plan, phase_routing=None), explicit).cycle, rel=1e-12
    )
    assert_parity(cm, plan, s, draft=draft)


@pytest.mark.parametrize("change", [{"dp": 2}, {"expert_parallel": True}])
def test_rejects_non_tp_distribution(change: dict[str, Any]) -> None:
    plan = Plan(tp=2, phase_routing=prior(), **change)
    state = State(contexts=np.full(8, 128.0))
    with pytest.raises(ValueError, match="phase_routing"):
        reference().step(plan, state)
    with pytest.raises(ValueError, match="phase_routing"):
        _core.CostModel(str(MODEL), str(DEVICE)).step(plan.to_json(), state.to_json())
