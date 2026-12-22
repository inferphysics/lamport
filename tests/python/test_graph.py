"""The outer solve over a deployment graph (decision 0018, step 6), through the binding.

The gate: on every shipped two-machine case the outer solve finds the same best paired layout as
``HeteroSizer``, which stays as the regression oracle."""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from lamport import disagg, graph

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
A100X8 = ROOT / "machines" / "a100x8-nvlink.yaml"
SN40L8 = ROOT / "machines" / "sn40l-8.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"
LINK = (10e-6, 50e9)
FP8 = {"weight_format": "fp8", "kv_format": "fp8"}
BF16 = {"weight_format": "bf16", "kv_format": "bf16"}


def _hs(decode: Path = SN40L8, **kw: Any) -> disagg.HeteroSizer:
    kw.setdefault("link", LINK)
    kw.setdefault("ttft_target_s", 0.3)
    kw.setdefault("tpot_target_s", 0.02)
    return disagg.HeteroSizer(LLAMA8, H100X8, decode, CODE, **kw)


@functools.cache
def _default() -> disagg.HeteroSizer:
    return _hs()


def _tight() -> disagg.HeteroSizer:
    """A link carrying half what the (2, 2) pair's pools could send, so it binds. Only the link
    capacity differs from the default case, and only ``link_capacity_for`` reads it, so the
    default case's sizers (and their memoised plans) are shared."""
    free = _default()
    lay = free.paired(2, 2)
    assert lay is not None
    tight = copy.copy(free)
    tight.link_capacity = 0.5 * lay.requests_per_s * free.kv_bytes_per_request()
    return tight


# The two-machine cases the HeteroSizer tests ship (test_disagg_hetero, _formats, _handoff,
# test_energy).
_BUILD: dict[str, Callable[[], disagg.HeteroSizer]] = {
    "h100-sn40l": _default,
    "tight-link": _tight,
    "kv-fp8-to-bf16": lambda: _hs(formats=FP8, decode_formats=BF16),
    "relayout-handoff": lambda: _hs(link=(10e-6, 25e9), handoff=disagg.Handoff(relayout=True)),
    "h100-a100": lambda: _hs(A100X8, ttft_target_s=0.5, tpot_target_s=0.03),
}
# Built once and shared by the tests below: sizing the pools is most of their time.
CASES = {k: functools.cache(v) for k, v in _BUILD.items()}


@pytest.mark.parametrize("case", sorted(CASES))
def test_same_best_paired_layout_as_hetero_sizer(case: str) -> None:
    hs = CASES[case]()
    want = hs.best_pair()
    got = graph.best_pair(hs)
    if want is None:
        assert got is None
        return
    assert got is not None
    assert got["prefill_devices"] == want.pools["prefill"].devices
    assert got["decode_devices"] == want.pools["decode"].devices
    assert got["requests_per_s"] == pytest.approx(want.requests_per_s, rel=1e-9)
    assert got["instances"] == want.instances
    assert got["devices_used"] == want.devices_used
    assert got["link_bound"] == want.link_bound
    if case == "tight-link":
        assert got["link_bound"]


@pytest.mark.parametrize("case", sorted(CASES))
def test_one_pinned_graph_finds_the_best_pair(case: str) -> None:
    """All pairs in one graph, each prefill size pinned to the decode size it was rated for:
    the solve's rate is ``HeteroSizer``'s best, and what it picks is a pair that reaches it."""
    hs = CASES[case]()
    want = hs.best_pair()
    g = graph.hetero_graph(hs)
    if want is None:
        assert g is None or graph.solve(g) is None
        return
    assert g is not None
    sol = graph.solve(g)
    assert sol is not None
    assert sol["pools_limited_to"] is None and sol["targets_limited_to"] is None
    assert sol["requests_per_s"] == pytest.approx(want.requests_per_s, rel=1e-9)
    used = [g["configs"][c["config"]] for c in sol["chosen"]]
    pre = [c for c in used if c["unit"] == 0]
    dec = [c for c in used if c["unit"] == 1]
    assert len(pre) == 1 and len(dec) == 1  # one machine each, so one configuration each
    assert g["configs"][pre[0]["to"][0]["config"]] is dec[0]
    lay = hs.paired(pre[0]["devices"], dec[0]["devices"])
    assert lay is not None
    assert lay.requests_per_s == pytest.approx(want.requests_per_s, rel=1e-9)


def test_every_pair_gives_hetero_sizers_rate() -> None:
    """Not only the best: each (prefill size, decode size) pair's rate matches ``paired``."""
    hs = _default()
    for p in hs.prefill.sizes():
        for d in hs.decode.sizes():
            lay, g = hs.paired(p, d), graph.pair_graph(hs, p, d)
            assert (lay is None) == (g is None)
            if lay is None or g is None:
                continue
            sol = graph.solve(g)
            assert sol is not None and sol["pools_limited_to"] is None
            assert sol["requests_per_s"] == pytest.approx(lay.requests_per_s, rel=1e-9)


TWO_POOLS: dict[str, Any] = {
    "pools": [
        {"machines": 4, "devices_per_machine": 8, "machine_cost": 10.0},
        {"machines": 4, "devices_per_machine": 8, "machine_cost": 6.0},
    ],
    "units": 2,
    "configs": [
        {"unit": 0, "pool": 0, "devices": 2, "rate": 3.0},
        {"unit": 1, "pool": 0, "devices": 4, "rate": 2.0},
        {"unit": 1, "pool": 1, "devices": 4, "rate": 1.0},
    ],
    "edges": [{"from": 0, "to": 1, "bytes_per_request": 1.0}],
    "links": [{"from_pool": 0, "to_pool": 1, "capacity_bytes_per_s": 100.0}],
}


def test_highest_rate_and_lowest_cost() -> None:
    top = graph.solve(TWO_POOLS)
    assert top is not None
    # Pool 0 holds prefill and some decode: 2 machines of prefill (2 x 4 x 3 = 24) leave 2 for
    # decode (2 x 2 x 2 = 8), plus pool 1's decode (4 x 2 x 1 = 8): 16.
    assert top["requests_per_s"] == pytest.approx(16.0)
    cheap = graph.solve(TWO_POOLS, target_requests_per_s=6.0)
    assert cheap is not None and cheap["requests_per_s"] == pytest.approx(6.0)
    # 1 prefill machine (10), then decode on one machine of each pool (10 + 6) beats three
    # of pool 1 (18) or two of pool 0 (20).
    assert cheap["cost"] == pytest.approx(26.0)
    assert cheap == graph.solve(TWO_POOLS, target_requests_per_s=6.0)  # deterministic
    assert graph.solve(TWO_POOLS, target_requests_per_s=1e6) is None


def test_colocated_units_and_pin_bytes() -> None:
    # Pool-1 machines serve whole requests at 2.5/s: all four (10), plus pool 0 on its own
    # (one prefill machine, 12, feeding three of decode, 12): 22.
    whole = {"unit": 0, "pool": 1, "devices": 8, "rate": 2.5, "colocated": [1]}
    top = graph.solve({**TWO_POOLS, "configs": [*TWO_POOLS["configs"], whole]})
    assert top is not None and top["requests_per_s"] == pytest.approx(22.0)
    # All prefill pinned to pool 1's decode over a 4 B/s link: 4/s at the edge's 1 B per
    # request, 8/s (pool 1's decode) at the pin's own 0.5 B.
    pre, *rest = TWO_POOLS["configs"]
    links = [{**TWO_POOLS["links"][0], "capacity_bytes_per_s": 4.0}]
    for pin, want in (({"edge": 0, "config": 2}, 4.0),
                      ({"edge": 0, "config": 2, "bytes_per_request": 0.5}, 8.0)):  # fmt: skip
        g = {**TWO_POOLS, "configs": [{**pre, "to": [pin]}, *rest], "links": links}
        sol = graph.solve(g)
        assert sol is not None and sol["requests_per_s"] == pytest.approx(want)


def test_bad_graphs_are_refused() -> None:
    bad = {**TWO_POOLS, "configs": [{"unit": 5, "pool": 0, "devices": 1, "rate": 1.0}]}
    with pytest.raises(ValueError, match="doesn't exist"):
        graph.solve(bad)
    with pytest.raises(ValueError, match="unknown field"):
        graph.solve({**TWO_POOLS, "extra": 1})
    with pytest.raises(ValueError, match="target rate"):
        graph.solve(TWO_POOLS, target_requests_per_s=0.0)
    with pytest.raises(ValueError, match="exact_pools"):
        graph.solve(TWO_POOLS, exact_pools=0)
    with pytest.raises(ValueError, match="exact_targets"):
        graph.solve(TWO_POOLS, exact_targets=0)
    first, *rest = TWO_POOLS["configs"]
    to_itself = {**first, "to": [{"edge": 0, "config": 0}]}  # config 0 is a prefill
    pinned = {**TWO_POOLS, "configs": [to_itself, *rest]}
    with pytest.raises(ValueError, match="target 0"):
        graph.solve(pinned)
