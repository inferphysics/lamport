"""Closed-loop scheduling checks for low-load serving calibration."""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from lamport import simulate as sim


@pytest.fixture(scope="module")
def replay() -> ModuleType:
    source = Path(__file__).resolve().parents[2] / "experiments/public_calibration"
    with patch.object(sys, "path", [str(source), *sys.path]):
        return importlib.import_module("serving")


@pytest.mark.parametrize(("queued", "first"), [(False, 4.0), (True, 5.0)])
def test_busy_engine(queued: bool, first: float) -> None:
    # At 2 s the first client completes. The engine is decoding for client 2.
    # A replacement waits one or two steps, then needs one step to prefill.
    tasks = [sim.Req(0.0, 10, n) for n in (2, 6, 3)]
    group = sim.Instance("colocated", "{}", 2, 128)
    result = sim.simulate(lambda _p, _s: 1.0, [group], tasks, concurrency=2, lookahead=queued)
    assert result.completed == 3 and not result.rejected
    assert [x.arrival for x in tasks] == [0.0, 0.0, 2.0]
    assert [x.first_token for x in tasks] == [1.0, 1.0, first]
    assert [x.finish for x in tasks] == [2.0, 6.0, first + 2.0]
    assert group.load() == 0 and group.busy_until is None


@pytest.mark.parametrize("clients", [1, 2, 7])
def test_no_wait_without_outstanding_work(clients: int) -> None:
    reqs = [sim.Req(9.0, 10, 2) for _ in range(3 * clients)]
    run = sim.simulate(
        lambda _p, _s: 1.0,
        [sim.Instance("colocated", "{}", clients, 128)],
        reqs,
        concurrency=clients,
        lookahead=True,
    )
    assert run.completed == len(reqs)
    for j, q in enumerate(reqs):
        assert q.arrival == 2.0 * (j // clients)
        assert q.first_token == q.arrival + 1.0 and q.finish == q.arrival + 2.0


def test_invalid_lookahead_combinations() -> None:
    single = sim.Instance("colocated", "{}", 2, 128)
    for devices, limit in [
        ([single], None),
        ([single, single], 2),
        ([sim.Instance("prefill", "{}", 2, 128)], 2),
    ]:
        with pytest.raises(ValueError, match="colocated"):
            sim.simulate(
                lambda _p, _s: 1.0, devices, [sim.Req(0.0, 8, 3)], concurrency=limit, lookahead=True
            )


def test_queued_capacity_rejection_preserves_clients() -> None:
    tasks = [sim.Req(0.0, 10, 3) for _ in range(5)]
    result = sim.simulate(
        lambda _p, _s: None,
        [sim.Instance("colocated", "{}", 2, 128)],
        tasks,
        concurrency=2,
        lookahead=True,
    )
    assert result.rejected == len(tasks)
    assert all(q.rejected for q in tasks)


@pytest.mark.parametrize(
    ("mode", "prob"), [("ordinary", 0.0), ("half", 0.5), ("double", 1.0), ("ratio", 15 / 23)]
)
def test_mixture_averages_elapsed_time(replay: ModuleType, mode: str, prob: float) -> None:
    def measured(p: object, values: object, *, lookahead: bool = False) -> dict[str, float]:
        if lookahead:
            return dict(ttft=0.09, tpot=0.02, tput_per_gpu=50.0)
        return dict(ttft=0.05, tpot=0.01, tput_per_gpu=100.0)

    entry = {"serving_profile": {"scheduler": mode}}
    with patch.object(replay, "replay", side_effect=measured) as calls:
        pred = replay.scheduled_replay(SimpleNamespace(concurrency=16), {}, entry)
    assert calls.call_count == (1 if prob in (0.0, 1.0) else 2)
    assert pred == pytest.approx(
        dict(ttft=0.05 + 0.04 * prob, tpot=0.01 + 0.01 * prob, tput_per_gpu=100.0 / (1 + prob))
    )


def test_logit_interpolation_at_a_knot(replay: ModuleType) -> None:
    p = SimpleNamespace(
        weight_format="fp8",
        expert_format=None,
        kv_format="fp8",
        tp=4,
        expert_parallel=False,
        isl=1024,
    )
    nodes = [
        ("bw", "fp8/-/fp8/0", 0, 2),
        ("prefill", "fp8/-/fp8/0", 0, 2),
        ("bw", "fp8/mxfp4/fp8/0", 0, 2),
    ]
    field = dict(
        mode="context", kernel="shared", nodes=nodes, weights=[math.log(2), -math.log(2), 10.0]
    )
    assert replay.correction(p, field, "bw", 1 / 3) == pytest.approx(0.5)
    assert replay.correction(p, field, "prefill", 0.5) == pytest.approx(1 / 3)
    assert replay.correction(p, {}, "prefill", 0.25) == 0.25
    with pytest.raises(ValueError):
        replay.correction(p, field | dict(weights=[1.0]), "bw", 0.5)
