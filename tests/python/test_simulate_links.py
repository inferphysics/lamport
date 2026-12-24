"""KV links as queued resources in the simulator (decision 0018, step 7, #310): transfers share
the sending instance's lanes, the receiving instance's lanes and the link's fabric, max-min
fairly; a transfer alone takes the delay hand-off's time; a slow link queues as load rises."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, disagg, planner
from lamport import simulate as sim

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
SN40L8 = ROOT / "machines" / "sn40l-8.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"
LANE = 1e9  # bytes/s per device
BYTES_PER_TOKEN = 1e5
LOADS = (0.08, 0.4, 0.8)  # the decode machine's lanes' utilisation


@pytest.fixture(scope="module")
def setup() -> tuple[Any, str]:
    cm = _core.CostModel(str(LLAMA8 / "config.json"), str(H100X8), "{}", None)
    r = planner.search_state(cm, {"weight_format": "bf16", "kv_format": "bf16"},
                             {"contexts": [2048.0] * 64}, 1)  # fmt: skip
    assert r is not None
    return cm, json.dumps(r["plan"])


def _flow(*ports: sim._Port) -> sim._Flow:
    return sim._Flow(sim.Req(0.0, 1, 1), sim.Instance("decode", "{}", 1, 0), ports,
                     sim.Wire(1.0), 0.0)  # fmt: skip


def test_rates_are_max_min_fair() -> None:
    a, b, fabric = sim._Port(10.0), sim._Port(4.0), sim._Port(9.0)
    one, two, three = _flow(a, fabric), _flow(a, b, fabric), _flow(b)
    sim._max_min([one, two, three])
    # b (4) splits first: 2 each to two and three; one takes what the fabric has left (7).
    assert (one.rate, two.rate, three.rate) == pytest.approx((7.0, 2.0, 2.0))
    free = _flow(sim._Port(math.inf))
    sim._max_min([free])
    assert free.rate == math.inf


def _pd(setup: tuple[Any, str], link: sim.Link | None, *, prefills: int = 1, decodes: int = 1,
        devices: int = 1) -> list[sim.Instance]:  # fmt: skip
    _, pj = setup
    return ([sim.Instance("prefill", pj, 1, 16384, devices=devices, link=link)
             for _ in range(prefills)]
            + [sim.Instance("decode", pj, 64, 0, devices=devices)
               for _ in range(decodes)])  # fmt: skip


def _wire(prompt: int) -> sim.Wire:
    return sim.Wire(prompt * BYTES_PER_TOKEN, fixed_s=1e-3)


def _delay(prompt: int) -> float:
    return 1e-3 + prompt * BYTES_PER_TOKEN / LANE


def test_a_transfer_alone_takes_the_delay(setup: tuple[Any, str]) -> None:
    """Requests far apart never share the link: queued and delay hand-offs give the same
    times, request by request."""
    cm, _ = setup
    runs = []
    for link in (sim.Link(LANE, _wire), None):
        reqs = sim.arrivals(str(CODE), 0.05, 30, seed=1)
        sim.simulate(cm.step_time, _pd(setup, link), reqs, transfer_s=_delay)
        runs.append(reqs)
    queued, delay = runs
    for q, d in zip(queued, delay, strict=True):
        assert q.kv_arrival == pytest.approx(d.kv_arrival, rel=1e-9)
        assert q.finish == pytest.approx(d.finish, rel=1e-9)
        assert q.kv_arrival - q.prefill_done == pytest.approx(_delay(q.prompt), rel=1e-9)  # type: ignore[operator]


def test_transfers_in_flight_together_share_the_lanes(setup: tuple[Any, str]) -> None:
    """Two prompts finishing in one prefill step leave on one instance's lanes at half rate
    each; a fabric narrower than the lanes is shared the same way."""
    cm, _ = setup
    for fabric, devices in ((None, 1), (sim.Fabric(LANE), 4)):
        reqs = [sim.Req(0.0, 1000, 4), sim.Req(0.0, 1000, 4)]
        insts = _pd(setup, sim.Link(LANE, _wire, fabric), decodes=2, devices=devices)
        res = sim.simulate(cm.step_time, insts, reqs)
        assert res.completed == 2
        assert reqs[0].prefill_done == reqs[1].prefill_done
        both = 1e-3 + 2 * 1000 * BYTES_PER_TOKEN / LANE
        for r in reqs:
            assert r.kv_arrival - r.prefill_done == pytest.approx(both, rel=1e-9)  # type: ignore[operator]
        # Each went to its own decode instance, chosen when the prompt finished.
        assert all(i.steps > 0 for i in insts[1:])


def test_layerwise_credit_is_kept_alone() -> None:
    """A layer-wise hand-off alone exposes what ``Sizer.transfer_s`` gives; queued, it is a
    transfer of every byte with the same credit."""
    hs = disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, CODE, link=(10e-6, 25e9),
                            handoff=disagg.Handoff(layerwise=True, overhead_s=1e-3),
                            ttft_target_s=0.3, tpot_target_s=0.02)  # fmt: skip
    s = hs.prefill
    for pre_s in (None, 1e-3, 10.0):
        w = s.wire(4000, 1, 2, pre_s)
        bw = 25e9
        alone = w.fixed_s + max(w.bytes / bw - w.hidden_s, w.floor_s)
        assert alone == pytest.approx(s.transfer_s(4000, 1, 2, pre_s), rel=1e-12)


def test_a_slow_link_queues_as_load_rises() -> None:
    """On a paired layout over a slow link, the delay hand-off stays flat with load while the
    queued link's P99 hand-off grows: the link becomes the bottleneck. (The analytic rate
    ignores the link; at it the decode machine's lanes would carry four times their
    bandwidth, so these loads are fractions of it: 8%, 40% and 80% of the lanes.)"""
    hs = disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, CODE, link=(10e-6, 2e9),
                            ttft_target_s=2.0, tpot_target_s=0.05)  # fmt: skip
    lay = hs.paired(2, 2)
    assert lay is not None
    s = hs.prefill
    step = sim.cached(s.cm.step_time)
    lanes = lay.instances["decode"] * 2 * 2e9
    per_req = s.len.prompt_mean * s.kv_bytes_per_token + s.state_bytes
    rates = [u * lanes / per_req for u in LOADS]
    p99 = {}
    for queued in (False, True):
        for u, rate in zip(LOADS, rates, strict=True):
            insts, xfer = disagg.paired_instances(hs, lay, queued=queued)
            reqs = sim.arrivals(str(CODE), rate, 300, seed=4)
            res = sim.simulate(step, insts, reqs, transfer_s=xfer)
            assert res.handoff is not None
            p99[queued, u] = res.handoff["p99"]
    flat = [p99[False, u] for u in LOADS]
    assert max(flat) == pytest.approx(min(flat), rel=1e-9)
    lo, mid, hi = LOADS
    assert p99[True, lo] < 1.5 * p99[False, lo]
    assert p99[True, lo] < p99[True, mid] < p99[True, hi]
    assert p99[True, hi] > 3 * p99[False, hi]
