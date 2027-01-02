"""Reproduce the striped memory design's price and physical cross-checks."""

from __future__ import annotations

import hashlib
import itertools
import json
import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/parallel_ring/striped"
PRICE = HERE / "prices.yaml"


def script(name: str) -> dict[str, Any]:
    return runpy.run_path(str(HERE / (name + ".py")))


def test_wafer_conversion() -> None:
    search = script("conversion")
    independent = script("verify_sites")
    for radius, count in ((150000, 1252), (148000, 1223)):
        feasible, upper, xy = search["maximum"](radius=radius)
        assert upper == feasible == count
        assert independent["witness"](*xy, radius=radius) == count
        assert independent["column_bound"](radius=radius) == count
    assert search["proxy"](1252) == 5008
    # A tiny disk that admits exactly four squares when centered at a corner.
    assert search["maximum"](4, 4, 6)[:2] == (4, 4)


def test_reticle_and_assembly() -> None:
    check = script("expose")
    field = check["expose"]()
    assert field["sites"] == 3952 and field["priced"] == 3947
    assert field["full"] == 68 and field["partial"] == 40
    assert 101.3 < field["clearance_um"] < 101.4
    assert check["expose"](margin=150000)["sites"] == 3940
    assert check["cut"]() == (11500, 23300, 38600)
    incoming, vias, longest = script("contacts")["allocate"]()
    assert longest == pytest.approx(140.3) and len(incoming[0]) == 1253 and len(vias[1]) == 3431


def test_layout_and_parity() -> None:
    design = script("layout")
    assert design["check_addresses"]() == 22528
    assert design["check_bursts"]() == 31520
    # Recover the physical stripe by concatenating 256 bits and a check
    # four times, independently of the reader's lane permutation.
    original = iter(range(1024))
    physical = [next(original) if k % 257 != 256 else 1024 + k // 257 for k in range(1028)]
    for k, w in enumerate(physical):
        assert design["wire"](w, 31)[2] == k % 4
    plan = design["floorplan"]()
    assert plan["feed_capacity"] == 2640 and plan["feed_demand"] == 2416
    assert plan["body_spare"] == pytest.approx(16.589)
    t = design["timing"]
    assert 92 < t()["cycle_ns"] < 93
    assert t(extra=2)["margin_mV"] > 0 > t(c=4)["margin_mV"]


def test_commands_and_screen() -> None:
    commands = script("service")
    assert commands["check_addresses"]() == 3705
    a, b = commands["audit"](), commands["audit"](False)
    assert a["commands"] - b["commands"] == 1920
    assert a["busy_ns"] == 7_846_464
    assert 0.500 < a["far_fraction"] < 0.501
    assert a["dram_w"] == pytest.approx(14.04346201)
    test = script("screen")["budget"]()
    assert test["descending"] == 12
    assert test["pages_per_pass"] == 2_981_888 and test["holds"] == 2
    assert test["elapsed_s"] == pytest.approx(2.0930816)
    assert test["refresh_gap_ns"] == 5_166_080
    assert test["elapsed_s"] + test["probe_s"] < 14 / 8 * 6 * 16.64832 / 50


def test_discrete_network() -> None:
    pytest.importorskip("scipy")
    study = script("stress")
    mesh = study["Mesh"](1200)
    n = mesh.n
    # Assemble a dense reference from individual edge contributions.
    tangential = [0.7, 1.3]
    points = mesh.points([(123, 352), (2500, 5160), (901, 1900)])
    z = np.zeros((2 * n, 2 * n))
    for level, weight in enumerate(tangential):
        for j in range(n):
            p = level * n + j
            z[p, p] += 0.15 if level == 0 else 0
            for k, value in ((1, mesh.dy / mesh.dx), (mesh.nx, mesh.dx / mesh.dy)):
                if (k == 1 and j % mesh.nx == mesh.nx - 1) or j + k >= n:
                    continue
                for u in (p, p + k):
                    z[u, u] += weight * value
                z[p, p + k] = z[p + k, p] = -weight * value
    bridge = np.eye(n) * 0.45 + 1.2 * (points.T @ points).toarray()
    z += np.block([[bridge, -bridge], [-bridge, bridge]])
    rhs = np.linspace(0.1, 0.9, 2 * n)
    tapped = [(points, 1.2, np.array([1.0, -1.0]))]
    solved = mesh.solve(tangential, [0, 0.45], [0.15, 0], rhs, tapped=tapped)
    np.testing.assert_allclose(solved.ravel(), np.linalg.solve(z, rhs), rtol=1e-8)
    # Uniform logic heating, insulated back, independent one-dimensional answer.
    heat = np.zeros((4, n))
    heat[3] = 97 / n
    actual = mesh.temperature(heat, (), credit=0)
    assert actual == pytest.approx(17 + 97 * (3.8 + 30 / 120) / 16.64832, rel=1e-8)


def test_common_price() -> None:
    book = load_silicon(PRICE)
    m = machine.load(HERE / "machine.yaml").data
    ledger = script("ledger")
    plan = ledger["areas"]()
    assert plan["logic"] < plan["site"] == pytest.approx(16.64832)
    test = ledger["up"](ledger["test_floor"]())
    assert test == 0.16
    expected = ledger["dollars"](plan["site"], test)
    assert 51.28 < expected < 51.29 and book.cost(m) == pytest.approx(expected)
    study = dict(ledger["study"]())
    for values in study.values():
        assert values[2] < values[1] < values[0]
    assert 140 < ledger["limits"]()["wafer premium to erase savings"] < 141


def test_every_grid_point() -> None:
    # Re-evaluate the pruned points too. Neither the winner nor the grid
    # classification depends on trusting the committed sizing output.
    raw = json.loads((HERE / "sizing.json").read_bytes())
    assert raw["prices_sha256"] == hashlib.sha256(PRICE.read_bytes()).hexdigest()
    assert raw["grids"] == [[1, 2, 4, 8], [n * 8.192e12 for n in range(10, 18)]]
    saved = {tuple(p["values"]): p for p in raw["points"]}
    assert len(saved) == len(raw["points"]) == raw["evaluated"] == 11
    m = machine.load(HERE / "machine.yaml").data
    rates = load_silicon(PRICE)
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    request = json.dumps(dict(weight_format="fp8", kv_format="fp8", compute_format="fp8"))
    context = json.dumps({"contexts": [4096.0] * 32})
    valid = []
    for count, peak in itertools.product(*raw["grids"]):
        variant = sizing.vary(sizing.vary(m, "level.card.devices", int(count)), "peak.fp8", peak)
        cost, excluded = rates.cost(variant), rates.excluded(variant)
        engine = _core.CostModel.from_machine_json(model, json.dumps(variant))
        result = json.loads(engine.search(request, context, int(count), [1], "engine"))["best"]
        if (count, peak) in saved:
            row = saved[count, peak]
            assert row["cost"] == pytest.approx(cost)
            assert row["excluded"] == excluded
            if result is None:
                assert row["tpot_s"] is None
            else:
                assert row["tpot_s"] == pytest.approx(result["step"]["tpot"], rel=1e-9)
        if result and not excluded and result["step"]["tpot"] <= 0.010:
            assert result["step"]["feasible"] and result["step"]["realisable_engine"]
            valid.append((cost, count, peak, result["step"]["tpot"]))
    assert len(valid) == 1
    winner = raw["results"][0]["best"]
    assert valid[0][1:3] == (8, 114.688e12) == tuple(winner["values"])
    assert winner["tpot_s"] == pytest.approx(valid[0][3], rel=1e-9)
    assert winner["cost"] == pytest.approx(valid[0][0])


def test_receiver_and_refresh() -> None:
    replay = script("deadlines")
    b = replay["native_budget"]()
    trace = replay["bound"](b)
    counts = script("service")["audit"]()
    assert trace["commands"] == counts["commands"]
    assert trace["actions"] == {"open": 11200, "burst": 173802, "refresh": 7840}
    assert trace["check_ns"] == 9
    assert trace["max_body"] == 95090
    assert trace["slack"] == 920
    assert trace["stall"] == 774560
    assert trace["tpot_ms"] == pytest.approx(9.876074, abs=0.0000006)
    # Verify the phase bound by a different walk, labelling every refresh group.
    slots = replay["Raster"](120, 32, 24, 16)
    exchange = 14 * (75 + 380) + 96
    slots.block(exchange, 49, 0)
    per_layer = 27 + slots.body + 2 * exchange
    last: dict[int, int] = {}
    worst = 0
    cursor = 0
    for step in range(3):
        for layer in range(80):
            origin = step * 10_000_000 + layer * per_layer + 27
            for start in slots.refresh:
                for i in range(49):
                    now = origin + start + 120 * i
                    if cursor in last:
                        worst = max(worst, now - last[cursor])
                    last[cursor] = now
                    cursor = (cursor + 1) % 11648
    assert len(last) == 11648
    assert worst == 15568311 and trace["refresh_ms"] == worst / 1e6
    sparse = replay["bound"](b, count=37)
    assert sparse["commands"] == script("service")["audit"](False)["commands"]
    assert sparse["refresh_ms"] == 19.735635
    assert sparse["stall"] == 889760


def test_deadline_crossings() -> None:
    replay = script("deadlines")
    b = replay["native_budget"]()
    run = replay["bound"]
    assert run(b, hop=127)["tpot_ms"] < 10 < run(b, hop=128)["tpot_ms"]
    assert run(b, opening=140)["tpot_ms"] < 10 < run(b, opening=141)["tpot_ms"]
    assert run(b, opening=132, hop=100)["tpot_ms"] < 10 < run(b, opening=132, hop=110)["tpot_ms"]
    assert run(b, length=33)["tpot_ms"] > 10
    with pytest.raises(ValueError):
        run(b, banks=0)


def test_counter_sweeps() -> None:
    d = script("duplex")
    result = d["coverage"]()
    assert result == {"ordered_pairs": 65280, "events": 524288, "minimum": 1}
    # Every decomposition recovers the original cell pair and every
    # selected index occurs exactly once in the hardware burst order.
    for label in range(256):
        low, high = label & 15, label >> 4
        x = low ^ high
        bank = ((x << 1) & 15) | (x >> 3)
        assert d["code"](bank ^ low, bank) == label
    for p in range(16):
        for k in range(8):
            pivot = k % 4
            for side in (0, 1):
                banks = d["order"](p, k, side)
                assert len(set(banks)) == 8
                assert d["order"](p, k, side, True) == banks[::-1]
                for n in range(8):
                    bit = ((p >> pivot) & 1) ^ side ^ ((k >> 2) & n)
                    base = (n << 1) | bit
                    actual = ((base * 17) << pivot) >> 4
                    assert banks[n] == actual & 15
    # A disturbance that needs another *port* idle will never be
    # sensitized in the array phase, even if a bank on it is closed.
    for cut, side, *_ in d["moves"]():
        assert all(d["order"](p, cut, side) for p in range(16))


def test_raw_address_and_wires() -> None:
    raw = script("duplex")["raw"]
    for i in range(27):
        # Flip each in-range address bit, including the four port bits.
        v = 1 << i
        port, location, pair, beat = v >> 23, (v >> 9) & 16383, (v >> 5) & 15, v & 31
        tag = raw(port, location, pair, beat, 2, 0)
        assert all((tag >> shift) & 0xFFFFFFFF == v for shift in range(0, 1024, 32))
        assert tag >> 1024 == v & 15
        assert tag ^ raw(port, location, pair, beat, 2, 1) == (1 << 1028) - 1
    assert raw(0, 0, 0, 0, 1, 0) == int("a" * 257, 16)
    assert raw(0, 0, 0, 1, 1, 0) == int("5" * 257, 16)


def test_refresh_and_overlap_budget() -> None:
    d, book = script("duplex"), script("ledger")
    sched, prices = d["schedule"](), d["cost"]()
    assert sched["pages"] == 42 * 16 * 4 * 32 * 1456
    assert sched["half_passes"] == 84 and sched["trains"] == 255 and sched["holds"] == 2
    assert sched["array"] == 1_317_790_720 and sched["max_gap"] == 5_166_080
    assert sched["walk"] == 115_793_920 and sched["link"] == 127_940_800
    assert sched["link"] < prices["links"] * 1e9
    assert prices["hidden"] * 1e9 < sched["eligible"] < sched["array"]
    plan = book["areas"]()
    items = plan["breakdown"]
    ratio = (60.11334 * 0.114688 + items["vectors"]) / (plan["site"] - items["rim"] - items["pads"])
    assert d["partition"]() == pytest.approx(ratio)
    assert 0.62 < ratio < 0.63
    assert prices["hidden"] == pytest.approx(0.60 * prices["logic"])
    assert d["cost"](1)["hidden"] == pytest.approx(sched["eligible"] / 1e9)
    assert prices["elapsed"] == pytest.approx(2.7629551872)
    assert d["cost"](0)["price"] == 0.23
    assert d["cost"](reopen=True)["price"] == 0.18
    assert d["cost"](power_pause=0.43)["price"] == 0.19
    assert d["cost"](traffic=1200000000)["price"] == 0.18
    assert 0.38 < d["threshold"]()["credit for 18 cents"] < 0.39
    assert 0.23 < book["limits"]()["test price to tie 474"] < 0.24
    with pytest.raises(ValueError):
        d["cost"](-0.1)
