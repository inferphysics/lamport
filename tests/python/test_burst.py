"""Burst recovery by session replay (#485): a plan whose cache holds its sessions comes back
after a burst; one that relies on hits its cache can't keep once the queue grows does not."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, burst, planner
from lamport import simulate as sim

ROOT = Path(__file__).resolve().parents[2]

# One template: ten turns, each prompt the session's growing prefix (256 blocks of 16 tokens,
# four more per turn), a second's think time between turns.
TEMPLATE = [[burst.Turn(prompt=16 * (256 + 4 * k), output=16, blocks=tuple(range(256 + 4 * k)),
                        think_s=1.0) for k in range(10)]]  # fmt: skip
KW: dict[str, Any] = {"burst": 40, "burst_at_s": 60.0, "horizon_s": 240.0, "window_s": 10.0,
                      "tau_s": 60.0, "seeds": (0, 1), "warmup_s": 20.0}  # fmt: skip


@pytest.fixture(scope="module")
def plan() -> tuple[sim.StepTime, str]:
    cm = _core.CostModel(str(ROOT / "models" / "llama-3.1-8b" / "config.json"),
                         str(ROOT / "machines" / "h100x8-nvlink.yaml"), "{}", None)  # fmt: skip
    r = planner.search_state(cm, {"weight_format": "bf16", "kv_format": "bf16"},
                             {"contexts": [4096.0] * 16}, 1)  # fmt: skip
    assert r is not None
    return sim.cached(cm.step_time), json.dumps(r["plan"])


def _make(pj: str, blocks: int) -> Callable[[], list[sim.Instance]]:
    return lambda: [sim.Instance("colocated", pj, 16, 2048, cache=sim.BlockCache(blocks, 16))]


def test_a_cache_that_holds_the_sessions_recovers(plan: tuple[sim.StepTime, str]) -> None:
    step, pj = plan
    out = burst.recovery(step, _make(pj, 20_000), TEMPLATE, rate=1.0, **KW)
    assert out["recovered_within_tau"] == 1.0
    assert all(t is not None and t <= 60.0 for t in out["recovery_s"])
    assert out["median_s"] is not None and out["range_s"] is not None


def test_a_plan_relying_on_hits_it_loses_does_not(plan: tuple[sim.StepTime, str]) -> None:
    """A smaller cache: before the burst it holds the sessions in flight; after, the queue
    stretches every session's turns, the cache holds fewer, and the queue doesn't drain."""
    step, pj = plan
    out = burst.recovery(step, _make(pj, 3_000), TEMPLATE, rate=1.0, **KW)
    assert out["recovery_s"] == [None, None]
    assert out["recovered_within_tau"] == 0.0 and out["median_s"] is None


def test_sessions_are_copies_with_their_own_blocks() -> None:
    reqs = burst.sessions(TEMPLATE, 0.5, 100.0, seed=3, burst=5, burst_at_s=50.0)
    by: dict[int, list[sim.Req]] = {}
    for r in reqs:
        by.setdefault(r.session or 0, []).append(r)
    assert all(len(v) == 10 for v in by.values())
    firsts = [v[0] for v in by.values()]
    assert sum(1 for r in firsts if r.arrival == 50.0) >= 5
    blocks = [set(v[-1].blocks or ()) for v in by.values()]
    assert all(a.isdisjoint(b) for i, a in enumerate(blocks) for b in blocks[i + 1 :])


def test_bad_inputs_are_refused(plan: tuple[sim.StepTime, str]) -> None:
    step, pj = plan
    with pytest.raises(ValueError, match="burst_at_s"):
        burst.recovery(step, _make(pj, 100), TEMPLATE, rate=1.0,
                       **{**KW, "burst_at_s": 300.0})  # fmt: skip
    with pytest.raises(ValueError, match="start the burst later"):
        burst.recovery(step, _make(pj, 100), TEMPLATE, rate=1.0,
                       **{**KW, "burst_at_s": 15.0})  # fmt: skip
    with pytest.raises(ValueError, match="template"):
        burst.sessions([], 1.0, 10.0, seed=0)
