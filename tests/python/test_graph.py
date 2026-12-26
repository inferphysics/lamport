"""The outer solve over a deployment graph (decision 0018, step 6), through the binding.

The gate: on every shipped two-machine case the outer solve finds the same best paired layout as
``HeteroSizer``, which stays as the regression oracle."""

from __future__ import annotations

import copy
import functools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import _core, disagg, graph, sizing
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
A100X8 = ROOT / "machines" / "a100x8-nvlink.yaml"
SN40L8 = ROOT / "machines" / "sn40l-8.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
# Pre-0.5.0 lognormal azure-code (test fixture): the costs below were set on it.
CODE = ROOT / "tests" / "python" / "fixtures" / "azure-code-lognormal.yaml"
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


# --- Graph files (pd --deployment-graph) ---------------------------------------------------


def _graph_file(tmp: Path, pools: list[dict[str, Any]], links: list[dict[str, Any]]) -> Path:
    p = tmp / "graph.yaml"
    p.write_text(yaml.safe_dump({"schema": graph.SCHEMA, "pools": pools, "links": links}),
                 encoding="utf-8")  # fmt: skip
    return p


def _pair_file(tmp: Path, hs: disagg.HeteroSizer, count: int = 1) -> Path:
    """``hs``'s two machines as a graph file: prefill on one pool, decode on the other."""
    pools = [
        {"id": "pre", "machine": str(hs.prefill.machine_path), "count": count,
         "serves": ["prefill"]},
        {"id": "dec", "machine": str(hs.decode.machine_path), "count": 1, "serves": ["decode"],
         "formats": {"kv": hs.formats["decode"]["kv_format"],
                     "weights": hs.formats["decode"]["weight_format"]}},
    ]  # fmt: skip
    link = {"between": ["pre", "dec"], "device_bytes_per_s": hs.link[1],
            "latency_us": hs.link[0] * 1e6, "relayout": hs.handoff.relayout,
            "layerwise": hs.handoff.layerwise}  # fmt: skip
    if hs.link_capacity is not None:  # else the machines' own lanes, as hs has (#319)
        link["bytes_per_s"] = hs.link_capacity
    return _graph_file(tmp, pools, [link])


def _sizer(path: Path, hs: disagg.HeteroSizer, **share: disagg.Sizer) -> graph.GraphSizer:
    """A ``GraphSizer`` for ``path`` at ``hs``'s targets, its pools' sizers taken from ``share``
    (sized once by the cases above)."""
    gs = graph.GraphSizer(path, LLAMA8, CODE, formats=hs.formats["prefill"],
                          ttft_target_s=hs.prefill.ttft, tpot_target_s=hs.prefill.tpot)  # fmt: skip
    gs.sizers.update(share)
    gs.pair_up()
    return gs


@pytest.mark.parametrize("case", list(CASES))
def test_two_pool_file_gives_hetero_sizers_rate(case: str, tmp_path: Path) -> None:
    hs = CASES[case]()
    gs = _sizer(_pair_file(tmp_path, hs), hs, pre=hs.prefill_alone, dec=hs.decode)
    best = hs.best_pair()
    sol = gs.solve()
    assert best is not None and sol is not None
    assert sol["requests_per_s"] == pytest.approx(best.requests_per_s, rel=1e-9)
    kinds = sorted(r["kind"] for r in sol["runs"])
    assert kinds == ["decode", "prefill"]
    assert all(r["hands_off_to"]["pool"] == "dec" for r in sol["runs"] if r["kind"] == "prefill")


def test_splitting_a_pool_changes_nothing(tmp_path: Path) -> None:
    # Two H100 machines as one pool, or as two pools of one with a link each: three pools, the
    # same rate while no link is full.
    hs = _default()
    (tmp_path / "one").mkdir()
    one = _sizer(_pair_file(tmp_path / "one", hs, count=2), hs, pre=hs.prefill_alone,
                 dec=hs.decode)  # fmt: skip
    pools = [
        {"id": "h1", "machine": str(H100X8), "count": 1, "serves": ["prefill"]},
        {"id": "h2", "machine": str(H100X8), "count": 1, "serves": ["prefill"]},
        {"id": "sn", "machine": str(SN40L8), "count": 1, "serves": ["decode"]},
    ]
    link = {"device_bytes_per_s": hs.link[1]}  # the machines' own lanes, as in ``one``
    links = [{"between": ["h1", "sn"], **link}, {"between": ["h2", "sn"], **link}]
    three = _sizer(_graph_file(tmp_path, pools, links), hs, h1=hs.prefill_alone,
                   h2=hs.prefill_alone, sn=hs.decode)  # fmt: skip
    a, b = one.solve(), three.solve()
    assert a is not None and b is not None
    assert not any(x["full"] for x in a["links"] + b["links"])
    assert b["requests_per_s"] == pytest.approx(a["requests_per_s"], rel=1e-9)
    assert b["devices"] == a["devices"]


def test_a_solve_refines_to_the_machines_it_uses(tmp_path: Path) -> None:
    """#319: two prefill machines and one decode machine over a capacity-limited link. The
    first loads are at every machine; the solve then adds the loads at the counts it uses, so
    its rate reaches the best pairing at those counts, and its mean TTFT fits the target at
    the loads it plans."""
    hs = _tight()
    gs = _sizer(_pair_file(tmp_path, hs, count=2), hs, pre=hs.prefill_alone, dec=hs.decode)
    sol = gs.raw()
    assert sol is not None
    opts = gs.options()
    m_p = sum(c["machines"] for c in sol["chosen"] if opts[c["config"]].kind == "prefill")
    m_d = sum(c["machines"] for c in sol["chosen"] if opts[c["config"]].kind == "decode")
    want = max(x.requests_per_s for p in hs.prefill.sizes() for d in hs.decode.sizes()
               if (x := hs.paired(p, d, (m_p, m_d))) is not None)  # fmt: skip
    assert sol["requests_per_s"] >= want * (1 - 1e-9)
    budget = hs.prefill.ttft_budget * (1 + 1e-6)
    for c in sol["chosen"]:
        o = opts[c["config"]]
        if o.kind != "prefill" or o.to is None:
            continue
        # Every instance runs at most its configuration's rate, and the link carries at most
        # the solution's rate, so the TTFT at those loads bounds the real one.
        t = opts[o.to]
        ttft = hs.ttft_at(o.devices, t.devices, o.rate, t.rate, sol["requests_per_s"])[1]
        assert ttft <= budget


def _prices(tmp: Path, name: str, price: float, currency: str = "relative") -> str:
    p = tmp / f"{name}.yaml"
    p.write_text(f"schema: prices-v1\ndescription: test\ncurrency: {currency}\n"
                 f"per_device:\n  price: {price}\n"
                 "  source: {ref: test, confidence: assumed}\nprices: {}\n",
                 encoding="utf-8")  # fmt: skip
    return str(p)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str],
             monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    hs = _default()
    shared = {str(H100X8): hs.prefill_alone, str(SN40L8): hs.decode}
    monkeypatch.setattr(disagg, "Sizer", lambda model, path, *a, **kw: shared[str(path)])
    pa, pb = _prices(tmp_path, "a", 300), _prices(tmp_path, "b", 250)
    pools = [
        {"id": "h100", "machine": str(H100X8), "count": 8, "prices": pa},
        {"id": "sn40l", "machine": str(SN40L8), "count": 8,
         "prices": pb, "serves": ["decode"]},
    ]  # fmt: skip
    path = _graph_file(tmp_path, pools, [{"between": ["h100", "sn40l"], "bytes_per_s": "400GB/s",
                                          "device_bytes_per_s": "50GB/s"}])  # fmt: skip
    out = tmp_path / "out.json"
    base = ["pd", "--deployment-graph", str(path), "--model", str(LLAMA8), "--workload",
            str(CODE), "--ttft-target-ms", "300", "--tpot-target-ms", "20"]  # fmt: skip
    assert main([*base, "--target-rps", "5", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "deployment graph" in text and "highest rate:" in text and "cheapest at 5 req/s" in text
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["schema"] == "pd-graph-v1" and r["currency"] == "relative"
    sol = r["rows"][0]["solution"]
    assert sol["requests_per_s"] == pytest.approx(5.0)
    # No dearer than the cheapest pairing size_mix finds (one size per side; the graph may mix).
    cost_p = sizing.machine_cost(hs.prefill.m, sizing.load_prices(pa))
    cost_d = sizing.machine_cost(hs.decode.m, sizing.load_prices(pb))
    row = disagg.size_mix(hs, [5.0], prefill_cost=cost_p, decode_cost=cost_d)[0]
    options = [row[k]["cost"] for k in ("paired", "prefill_machine_only") if row[k]]
    assert sol["cost"] <= min(options) * (1 + 1e-9)
    # Refusals: flags the file replaces, a missing machine, unknown fields.
    assert main([*base, "--machine", str(H100X8)]) == 2
    assert "the graph file sets it" in capsys.readouterr().err
    assert main([*base, "--engine", "vllm"]) == 2
    assert "add --deployment FILE" in capsys.readouterr().err
    assert main([*base, "--tail", "--target-rps", "5"]) == 2
    assert "--tail with --deployment-graph" in capsys.readouterr().err
    assert main(["pd", "--model", str(LLAMA8), "--workload", str(CODE)]) == 2
    assert "--deployment-graph" in capsys.readouterr().err
    unpriced = _graph_file(tmp_path, [{**pools[0], "prices": None}, pools[1]], [])
    assert main([*base[:2], str(unpriced), *base[3:], "--target-rps", "5"]) == 2
    assert "prices on every pool" in capsys.readouterr().err


@pytest.mark.parametrize(("pools", "links", "error"), [
    ([{"id": "a", "machine": str(H100X8), "count": 1, "colour": 1}], [], "unknown field colour"),
    ([{"id": "a", "machine": str(H100X8), "count": 0}], [], "count"),
    ([{"id": "a", "machine": "nope.yaml", "count": 1}], [], "no file"),
    ([{"id": "a", "machine": str(H100X8), "count": 1, "serves": ["encode"]}], [], "serves"),
    ([{"id": "a", "machine": str(H100X8), "count": 1}] * 2, [], "ids must differ"),
    ([{"id": "a", "machine": str(H100X8), "count": 1}],
     [{"between": ["a", "b"], "bytes_per_s": 1e9, "device_bytes_per_s": 1e9}], "two pools"),
    ([{"id": "a", "machine": str(H100X8), "count": 1}],
     [{"between": ["a", "a"], "bytes_per_s": 0, "device_bytes_per_s": 1e9}], "positive"),
    ([{"id": "a", "machine": str(H100X8), "count": 1}],
     [{"between": ["a", "a"], "bytes_per_s": 1e9, "device_bytes_per_s": 1e9}] * 2, "one link"),
])  # fmt: skip
def test_bad_graph_files_are_refused(tmp_path: Path, pools: list[dict[str, Any]],
                                     links: list[dict[str, Any]], error: str) -> None:  # fmt: skip
    with pytest.raises(ValueError, match=error):
        graph.load(_graph_file(tmp_path, pools, links))
    bad = tmp_path / "schema.yaml"
    bad.write_text("schema: deployment-graph-v0\npools: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="schema must be"):
        graph.load(bad)


def test_shipped_example_loads() -> None:
    pools, links = graph.load(ROOT / "graphs" / "h100-a100-sn40l.yaml")
    assert [p.id for p in pools] == ["h100", "a100", "sn40l"]
    assert all(p.machine.is_file() and p.serves == graph.KINDS for p in pools)
    assert len(links) == 3 and all(x.bytes_per_s == 400e9 for x in links)


def test_parallel_sizing_gives_the_same_options(tmp_path: Path) -> None:
    # One H100 pool handing off between its own machines: every plan search the sizing needs,
    # run in turn and four at a time.
    pools = [{"id": "h", "machine": str(H100X8), "count": 2}]
    links = [{"between": ["h", "h"], "bytes_per_s": "400GB/s", "device_bytes_per_s": "50GB/s"}]
    path = _graph_file(tmp_path, pools, links)
    got = []
    for workers in (1, 4):
        gs = graph.GraphSizer(path, LLAMA8, CODE, ttft_target_s=0.3, tpot_target_s=0.02,
                              workers=workers)  # fmt: skip
        got.append(([(o.kind, o.devices, o.rate, o.to) for o in gs.options()], gs.solve()))
    assert got[0] == got[1]
    assert any(k == "prefill" for k, *_ in got[0][0])


# --- Deployment records from a graph (#308) ------------------------------------------------


@pytest.mark.parametrize("case", ["h100-sn40l", "kv-fp8-to-bf16", "relayout-handoff"])
def test_two_pool_record_matches_the_pairing(case: str, tmp_path: Path) -> None:
    hs = CASES[case]()
    gs = _sizer(_pair_file(tmp_path, hs), hs, pre=hs.prefill_alone, dec=hs.decode)
    rec = gs.deployment()
    best = hs.best_pair()
    assert rec is not None and best is not None
    assert rec["schema"] == "deployment-v2" and rec["kind"] == "graph"
    assert rec["prediction"]["requests_per_s"] == pytest.approx(best.requests_per_s, rel=1e-9)
    kinds = {r["name"]: r["kind"] for r in rec["roles"]}
    assert sorted(kinds.values()) == ["decode", "prefill"]
    [link] = rec["links"]
    assert kinds[link["from"]] == "prefill" and kinds[link["to"]] == "decode"
    # The same link figures as pd --decode-machine --deployment writes.
    paired = disagg.paired_deployment(hs, best, (), ())["links"][0]
    for key in ("carries", "bytes_per_s", "latency_s", "capacity_bytes_per_s", "relayout",
                "layerwise", "overhead_s", "kv_conversion"):  # fmt: skip
        assert link.get(key) == paired.get(key), key
    assert link["fabric"] == "pre->dec"
    assert {p["id"]: (p["count"], p["available"]) for p in rec["pools"]} == {
        "pre": (1, 1), "dec": (1, 1)}  # fmt: skip


def _three_pools(tmp_path: Path) -> tuple[graph.GraphSizer, dict[str, Any]]:
    hs = _default()
    pools = [
        {"id": "h1", "machine": str(H100X8), "count": 1, "serves": ["prefill"]},
        {"id": "h2", "machine": str(H100X8), "count": 1, "serves": ["prefill"]},
        {"id": "sn", "machine": str(SN40L8), "count": 2, "serves": ["decode", "colocated"]},
    ]
    link = {"device_bytes_per_s": hs.link[1]}  # the machines' own lanes, as in ``one``
    links = [{"between": ["h1", "sn"], **link}, {"between": ["h2", "sn"], **link}]
    gs = _sizer(_graph_file(tmp_path, pools, links), hs, h1=hs.prefill_alone,
                h2=hs.prefill_alone, sn=hs.decode)  # fmt: skip
    rec = gs.deployment()
    assert rec is not None
    return gs, rec


def test_three_pool_record_validates_and_refuses_bad_edits(tmp_path: Path) -> None:
    gs, rec = _three_pools(tmp_path)
    sol = gs.solve()
    assert sol is not None
    assert rec["prediction"]["requests_per_s"] == pytest.approx(sol["requests_per_s"])
    used = {p["id"] for p in sol["pools"] if p["machines_used"]}
    assert {p["id"] for p in rec["pools"]} == used
    assert all(p["count"] <= p["available"] for p in rec["pools"])
    prefill = [r for r in rec["roles"] if r["kind"] == "prefill"]
    assert prefill and all(any(x["from"] == r["name"] for x in rec["links"]) for r in prefill)
    counts = {disagg._machine_sha(gs.sizers["sn"]): 8, disagg._machine_sha(gs.sizers["h1"]): 8}

    def refused(edit: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _core.validate_deployment(json.dumps(edit), json.dumps(counts))

    lone = copy.deepcopy(rec)
    lone["links"] = [x for x in lone["links"] if x["from"] != prefill[0]["name"]]
    refused(lone, "needs a KV link")
    split = copy.deepcopy(rec)
    split["links"].append({**split["links"][0], "id": "kv-extra",
                           "capacity_bytes_per_s": 1.0})  # fmt: skip
    refused(split, "different capacities")
    odd = copy.deepcopy(rec)
    odd["roles"][0]["kind"] = "attention"
    refused(odd, "Graph needs roles")


def test_cli_writes_a_graph_record(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                   monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    hs = _default()
    shared = {str(H100X8): hs.prefill_alone, str(SN40L8): hs.decode}
    monkeypatch.setattr(disagg, "Sizer", lambda model, path, *a, **kw: shared[str(path)])
    pa, pb = _prices(tmp_path, "a", 300), _prices(tmp_path, "b", 250)
    pools = [
        {"id": "h100", "machine": str(H100X8), "count": 4, "prices": pa, "serves": ["prefill"]},
        {"id": "sn40l", "machine": str(SN40L8), "count": 4, "prices": pb, "serves": ["decode"]},
    ]
    path = _graph_file(tmp_path, pools, [{"between": ["h100", "sn40l"], "bytes_per_s": "400GB/s",
                                          "device_bytes_per_s": "50GB/s"}])  # fmt: skip
    out = tmp_path / "rec.json"
    base = ["pd", "--deployment-graph", str(path), "--model", str(LLAMA8), "--workload",
            str(CODE), "--ttft-target-ms", "300", "--tpot-target-ms", "20"]  # fmt: skip
    assert main([*base, "--target-rps", "5", "--deployment", str(out)]) == 0
    assert "kind graph" in capsys.readouterr().out
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["kind"] == "graph" and rec["cost"]["currency"] == "relative"
    assert rec["cost"]["total"] == pytest.approx(
        sum(p["count"] * p["machine_cost"] for p in rec["pools"])
    )
    assert main([*base, "--target-rps", "5,10", "--deployment", str(out)]) == 2
    assert "one --target-rps rate" in capsys.readouterr().err
    # Exporters say why they don't take it yet.
    assert main(["export", str(out), "--to", "dynamo", "--model", str(LLAMA8),
                 "-o", str(tmp_path / "dyn")]) == 2  # fmt: skip
    assert "graph record" in capsys.readouterr().err


# --- size_mix through the outer solve (#309) -------------------------------------------------


def test_mixed_option_never_dearer_and_wins_by_splitting_the_fleet() -> None:
    # 2,400 per H100 machine, 2,000 per SN40L machine. At 400 req/s the cheapest one-pair
    # option is three H100 machines colocated (7,200); two H100 machines colocated and one
    # SN40L machine on its own serve it for 6,800, which only the outer solve considers.
    hs = _default()
    rows = disagg.size_mix(hs, [5.0, 150.0, 400.0], prefill_cost=2400.0, decode_cost=2000.0)
    for row in rows:
        others = [row[k]["cost"] for k in ("paired", "prefill_machine_only",
                                            "decode_machine_only") if row[k]]  # fmt: skip
        m = row["mixed"]
        assert m is not None and m["cost"] <= min(others) * (1 + 1e-9)
        assert (row["cheapest"] == "mixed") == (m["cost"] < min(others) * (1 - 1e-9))
    last = rows[-1]
    assert last["cheapest"] == "mixed" and last["mixed"]["cost"] == pytest.approx(6800.0)
    assert last["mixed"]["machines"] == {"prefill": 2, "decode": 1}
    # Its record is a graph record at that cost.
    prices = {"prefill": disagg.Priced("a.yaml", 2400.0, "relative"),
              "decode": disagg.Priced("b.yaml", 2000.0, "relative")}  # fmt: skip
    rec = disagg.mixed_deployment(hs, last, prices)
    assert rec is not None and rec["kind"] == "graph"
    assert rec["cost"]["total"] == pytest.approx(6800.0)
    assert "available" not in rec["pools"][0]  # no availability given
    assert "mixed (outer solve): 6,800 relative" in disagg.mix_report(
        {"currency": "relative", "machine_cost": {"prefill": 2400.0, "decode": 2000.0},
         "rows": [last]})  # fmt: skip


def test_lane_links_grow_with_the_machines_in_use(tmp_path: Path) -> None:
    hs = _default()
    pools = [
        {"id": "pre", "machine": str(H100X8), "count": 3, "serves": ["prefill"]},
        {"id": "dec", "machine": str(SN40L8), "count": 2, "serves": ["decode"]},
    ]
    links = [{"between": ["pre", "dec"], "device_bytes_per_s": "1GB/s"}]  # no bytes_per_s
    gs = _sizer(_graph_file(tmp_path, pools, links), hs, pre=hs.prefill_alone, dec=hs.decode)
    [x] = gs.links
    assert x.bytes_per_s is None
    g = gs.graph()
    assert g["links"][0]["lane_bytes_per_s"] == 1e9
    assert g["links"][0]["capacity_bytes_per_s"] == 1e9 * min(3 * 8, 2 * 8)
    sol = gs.solve()
    assert sol is not None
    [used] = [x for x in sol["links"] if x["bytes_per_s"] > 0]
    machines = {p["id"]: p["machines_used"] for p in sol["pools"]}
    assert used["capacity_bytes_per_s"] == 1e9 * 8 * min(machines["pre"], machines["dec"])
    assert used["bytes_per_s"] <= used["capacity_bytes_per_s"] * (1 + 1e-9)


def test_a_singular_basis_retries_instead_of_panicking() -> None:
    """The outer problem of a two-pool H100/H200 graph (Llama-3.1-70B, TPOT 33.07 ms) whose
    near-parallel configurations drove HiGHS's dual simplex into a singular basis: the solver
    returned an error and the binding panicked (#384). It now retries on another solver path."""
    g = json.loads((ROOT / "tests" / "python" / "fixtures" / "graph-singular-basis.json")
                   .read_text(encoding="utf-8"))  # fmt: skip
    sol = graph.solve(g)
    assert sol is not None
    assert sol["devices"] == 32
    assert sol["requests_per_s"] == pytest.approx(61.0958, rel=1e-4)
    assert sol == graph.solve(g)  # deterministic on the retry path too
