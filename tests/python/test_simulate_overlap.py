"""Hand-timed traces for the colocated scheduler. All costs are synthetic."""

from __future__ import annotations

import itertools
import json

import pytest
from lamport import simulate as sim


def _second(_plan: str, _state: str) -> float:
    return 1.0


def test_arrivals_miss_only_the_already_scheduled_batch() -> None:
    # A has five steps. B arrives during step 1, C during step 2. Their first
    # tokens come from steps 3 and 4, however long the intervening steps take.
    a, b, c = sim.Req(0, 4, 5), sim.Req(0.25, 3, 1), sim.Req(1.5, 2, 1)
    trace: list[tuple[int, list[float]]] = []

    def cost(_plan: str, state: str) -> float:
        st = json.loads(state)
        n = st.get("prefill_tokens", 0)
        trace.append((n, st["contexts"]))
        return {4: 1.0, 0: 2.0, 3: 5.0, 2: 1.0}[n]

    inst = sim.Instance("colocated", "{}", 3, 32, overlap=True)
    sim.simulate(cost, [inst], [a, b, c])
    assert trace == [(4, [1]), (0, [5]), (3, [6]), (2, [7]), (0, [8])]
    assert (a.first_token, a.finish) == (1, 11)
    assert b.first_token == b.finish == 8
    assert c.first_token == c.finish == 9


@pytest.mark.parametrize(("overlap", "depth"), [(True, 2), (False, 1)])
def test_closed_loop_replacement(overlap: bool, depth: int) -> None:
    # Two clients, three requests. When the first client becomes free, the
    # other has |x-y| steps left. At most "depth" of those are committed.
    for x, y, z in itertools.product(range(1, 5), repeat=3):
        a, b, new = sim.Req(0, 3, x), sim.Req(0, 2, y), sim.Req(0, 7, z)
        inst = sim.Instance("colocated", "{}", 2, 32, overlap=overlap)
        sim.simulate(_second, [inst], [a, b, new], concurrency=2)
        assert (a.finish, b.finish, new.arrival) == (x, y, min(x, y))
        start = min(x, y) + min(abs(x - y), depth)
        assert (new.first_token, new.finish) == (start + 1, start + z)
        assert inst.steps == max(x, y, start + z)


def test_slots_free_only_when_the_result_returns() -> None:
    # Both slots are occupied when step 3 is scheduled. A finishes at 2, so
    # only B runs in step 3. The waiting C can join B in step 4.
    a, b, c = sim.Req(0, 2, 2), sim.Req(0, 3, 4), sim.Req(0, 5, 1)
    inst = sim.Instance("colocated", "{}", 2, 32, overlap=True)
    sim.simulate(_second, [inst], [a, b, c])
    assert a.finish == 2
    assert c.first_token == c.finish == b.finish == 4


def test_drain_dispatches_waiting_work_without_a_dummy_step() -> None:
    reqs = [sim.Req(at, 1, 1) for at in (0.0, 0.25, 3.5)]
    inst = sim.Instance("colocated", "{}", 1, 8, overlap=True)
    sim.simulate(_second, [inst], reqs)
    assert [r.finish for r in reqs] == [1, 2, 4.5]
    assert inst.steps == 3


def test_last_decode_can_have_a_prefill_already_committed_behind_it() -> None:
    # Step 3 already contains B when C arrives. Even though A finishes in
    # step 2, the engine has work in flight and C cannot join B.
    a, b, c = sim.Req(0, 4, 2), sim.Req(0.5, 1, 1), sim.Req(1.5, 1, 1)
    inst = sim.Instance("colocated", "{}", 3, 8, overlap=True)
    sim.simulate(_second, [inst], [a, b, c])
    assert (a.finish, b.first_token, c.first_token) == (2, 3, 4)


def test_chunked_prefill_retries_keep_the_same_admissions() -> None:
    attempts: list[int] = []

    def limited(_plan: str, state: str) -> float | None:
        n = json.loads(state).get("prefill_tokens", 0)
        attempts.append(n)
        return 1.0 if n <= 3 else None

    a, b, c = sim.Req(0, 7, 2), sim.Req(0.5, 1, 1), sim.Req(1.5, 1, 1)
    inst = sim.Instance("colocated", "{}", 3, 8, overlap=True)
    sim.simulate(limited, [inst], [a, b, c])
    assert attempts == [7, 3, 4, 2, 3, 1]
    assert a.first_token == b.first_token == 3
    assert a.finish == c.first_token == 4
    assert (a.prefilled, b.prefilled, c.prefilled) == (7, 1, 1)
    assert inst.steps == 4


@pytest.mark.parametrize("version", ["0.17.0", "0.18.0", "0.21.0", "0.22.0"])
def test_release_defaults(version: str) -> None:
    for tag in (
        version,
        f"v{version}",
        f"vllm/vllm-openai:v{version}",
        f"vllm/vllm-openai-rocm:v{version}",
    ):
        assert sim.default_overlap("vllm", tag)
        assert not sim.default_overlap("sglang", tag)


@pytest.mark.parametrize(
    "tag", ["", "latest", "0.15.1", "v0.18.0rc1", "v0.18.0.1", "custom:v0.21.0", "v0.22.0+dev"]
)
def test_unverified_defaults_are_synchronous(tag: str) -> None:
    assert not sim.default_overlap("vllm", tag)
    assert not sim.Instance("colocated", "{}", 2, 32).overlap
