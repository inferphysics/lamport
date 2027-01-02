"""The price map (#544) and entry price (#547): exact against brute force on random fleet sets,
and against point solves of the outer solve on a shipped two-machine case."""

from __future__ import annotations

import itertools
import json
import random
from collections.abc import Callable
from pathlib import Path

import pytest
from lamport import disagg, graph, pricemap
from lamport.cli import main
from lamport.pricemap import Fleet
from test_graph import CODE, H100X8, LLAMA8, SN40L8, _default, _graph_file, _prices


def _fleets(rng: random.Random, n: int) -> list[Fleet]:
    out: list[Fleet] = []
    seen: set[tuple[int, int]] = set()
    while len(out) < n:
        a, b = rng.randint(0, 12), rng.randint(0, 12)
        if (a, b) in seen or a + b == 0:
            continue
        seen.add((a, b))
        # The other pool's cost per machine is fixed; ``a`` machines of it, ``b`` of the pool.
        out.append(Fleet((("other", a), ("pool", b)), float(a) * rng.choice([3.0, 7.0, 10.0]),
                         b))  # fmt: skip
    return out


def _oracle(fleets: list[Fleet], rng: random.Random) -> Callable[[float], Fleet]:
    """A cheapest fleet at each price; among ties, any one (the solver's choice is arbitrary)."""

    def at(q: float) -> Fleet:
        best = min(f.cost(q) for f in fleets)
        tied = [f for f in fleets if abs(f.cost(q) - best) <= 1e-12 * max(1.0, best)]
        return rng.choice(tied)

    return at


@pytest.mark.parametrize("seed", range(40))
def test_envelope_matches_brute_force(seed: int) -> None:
    rng = random.Random(seed)
    fleets = _fleets(rng, rng.randint(1, 25))
    lo, hi = rng.choice([0.0, 1.0]), rng.choice([5.0, 20.0, 100.0])
    pieces, solves = pricemap.envelope(_oracle(fleets, rng), lo, hi)
    assert pieces[0].lo == lo and pieces[-1].hi == hi
    for a, b in itertools.pairwise(pieces):
        assert a.hi == b.lo and a.fleet.machines != b.fleet.machines
        assert a.fleet.count > b.fleet.count  # the pool's count falls as its price rises
    # At most two solves per piece, plus the two ends.
    assert solves <= 2 * len(pieces) + 1
    for _ in range(250):
        q = rng.uniform(lo, hi)
        piece = next(p for p in pieces if p.lo <= q <= p.hi)
        best = min(f.cost(q) for f in fleets)
        assert piece.fleet.cost(q) == pytest.approx(best, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("seed", range(40))
def test_entry_price_matches_brute_force(seed: int) -> None:
    rng = random.Random(seed)
    fleets = _fleets(rng, rng.randint(1, 25))
    # One pool-free fleet is the fallback; the brute-force entry price is the highest price at
    # which a fleet using the pool is no dearer than it.
    free = Fleet((("other", 9), ("pool", 0)), 9 * rng.choice([3.0, 7.0, 10.0]), 0)
    with_pool = [f for f in fleets if f.count > 0]
    allf = [*fleets, free]
    without = min(f.cost(0.0) for f in allf if f.count == 0)
    q, f, _ = pricemap.entry(_oracle(allf, rng), without)
    best = max(((without - g.rest) / g.count for g in with_pool), default=0.0)
    if best <= 0:
        assert q is None and f is None
        return
    assert q == pytest.approx(best, rel=1e-12)
    assert q is not None and f is not None and f.count > 0
    assert f.cost(q) == pytest.approx(without, rel=1e-12)


def test_bad_range_is_refused() -> None:
    with pytest.raises(ValueError, match="lo <= hi"):
        pricemap.envelope(lambda q: None, 2.0, 1.0)


def test_no_fleet_gives_an_empty_map() -> None:
    assert pricemap.envelope(lambda q: None, 0.0, 1.0) == ([], 1)


# 400 req/s on the default H100 / SN40L case: the cheapest fleet mixes the two (see
# ``test_graph.test_mixed_option_never_dearer_and_wins_by_splitting_the_fleet``).
RATE = 400.0
AVAIL = {"prefill": 4, "decode": 4}


def _mix() -> graph.GraphSizer:
    gs: graph.GraphSizer = disagg.mix_graph(_default(), prefill_cost=2400.0, decode_cost=2000.0,
                            available=AVAIL)  # fmt: skip
    return gs


def test_price_map_matches_point_solves() -> None:
    gs = _mix()
    got = pricemap.price_map(gs, RATE, "decode", 0.0, 6000.0)
    assert got["certified"]
    pieces = got["pieces"]
    assert pieces and pieces[0]["lo"] == 0.0 and pieces[-1]["hi"] == 6000.0
    counts = [p["machines"]["decode"] for p in pieces]
    assert counts == sorted(counts, reverse=True) and counts[-1] == 0
    # Every point solve on a grid costs what the map says, with the configurations the map
    # was certified on.
    for i in range(31):
        q = 6000.0 * i / 30
        gs.fixed_costs = ({"prefill": 2400.0, "decode": q}, "relative")
        sol = gs.solve(RATE)
        assert sol is not None
        p = next(p for p in pieces if p["lo"] <= q <= p["hi"])
        line = p["cost_at_price"] + (q - p["lo"]) * p["machines"]["decode"]
        assert sol["cost"] == pytest.approx(line, rel=1e-9)
    assert got["solves"] < 31


def test_entry_price_is_the_last_breakpoint() -> None:
    gs = _mix()
    m = pricemap.price_map(gs, RATE, "decode", 0.0, 6000.0)
    e = pricemap.entry_price(gs, RATE, "decode")
    assert e["certified"] and not e["required"]
    last_in = max(p["hi"] for p in m["pieces"] if p["machines"]["decode"] > 0)
    assert e["entry_price"] == pytest.approx(last_in, rel=1e-9)
    assert e["with"]["machines"]["decode"] > 0
    assert e["with"]["cost_at_price"] == pytest.approx(e["without"]["cost"], rel=1e-9)


def test_unknown_pool_is_refused() -> None:
    with pytest.raises(ValueError, match="no pool 'gpu'"):
        pricemap.price_map(_mix(), RATE, "gpu", 0.0, 1.0)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str],
             monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    hs = _default()
    shared = {str(H100X8): hs.prefill_alone, str(SN40L8): hs.decode}
    monkeypatch.setattr(disagg, "Sizer", lambda model, path, *a, **kw: shared[str(path)])
    pa, pb = _prices(tmp_path, "a", 300), _prices(tmp_path, "b", 250)
    pools = [
        {"id": "h100", "machine": str(H100X8), "count": 4, "prices": pa},
        {"id": "sn40l", "machine": str(SN40L8), "count": 4,
         "prices": pb, "serves": ["decode"]},
    ]  # fmt: skip
    path = _graph_file(tmp_path, pools, [{"between": ["h100", "sn40l"], "bytes_per_s": "400GB/s",
                                          "device_bytes_per_s": "50GB/s"}])  # fmt: skip
    out = tmp_path / "out.json"
    base = ["pd", "--deployment-graph", str(path), "--model", str(LLAMA8), "--workload",
            str(CODE), "--ttft-target-ms", "300", "--tpot-target-ms", "20"]  # fmt: skip
    assert main([*base, "--target-rps", "100", "--price-map", "sn40l=0:10000",
                 "--entry-price", "sn40l", "-o", str(out)]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "cheapest fleet by sn40l machine price" in text and "sn40l entry price" in text
    got = json.loads(out.read_text(encoding="utf-8"))
    m, e = got
    assert m["certified"] and e["certified"] and m["pieces"]
    inside = [p["hi"] for p in m["pieces"] if p["machines"]["sn40l"] > 0]
    if e["entry_price"] is not None and e["entry_price"] < 10000:
        assert e["entry_price"] == pytest.approx(max(inside), rel=1e-9)
    # Refusals.
    assert main([*base, "--price-map", "sn40l=0:1"]) == 2
    assert "one --target-rps rate" in capsys.readouterr().err
    assert main([*base, "--target-rps", "100", "--price-map", "sn40l:0:1"]) == 2
    assert "POOL=LO:HI" in capsys.readouterr().err
    assert main([*base, "--target-rps", "100", "--entry-price", "sn40l", "--deployment",
                 str(tmp_path / "d.json")]) == 2  # fmt: skip
    assert "answer on their own" in capsys.readouterr().err
    assert main([*base, "--target-rps", "100", "--entry-price", "gpu"]) == 2
    assert "no pool 'gpu'" in capsys.readouterr().err
