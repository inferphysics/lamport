"""Check whole-bank residency, wiring, transfer order and the unpruned Challenge 8 grid."""

from __future__ import annotations

import importlib.util
import json
import math
import runpy
import sys
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/cold_rows"
MODEL = ROOT / "models/llama-3.1-70b/config.json"
PRICES = ROOT / "silicon/n7-cold-rows.yaml"
_spec = importlib.util.spec_from_file_location("cold_rows", EXP / "layout.py")
assert _spec is not None and _spec.loader is not None
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)
REQ = json.dumps(dict(weight_format="fp8", kv_format="fp8", compute_format="bf16"))
STATE = json.dumps({"contexts": [4096.0] * 32})
PEAK = 51 * 32 * 64 * 2 * 1.05e9


def test_inventory() -> None:
    config = json.loads(MODEL.read_bytes())
    h = config["hidden_size"]
    assert (h, config["intermediate_size"], config["num_hidden_layers"]) == (8192, 28672, L.LAYERS)
    assert (config["num_attention_heads"], config["num_key_value_heads"]) == (64, 8)
    assert not config["tie_word_embeddings"]
    assert not config["attention_bias"] and not config["mlp_bias"]
    assert config["vocab_size"] // 4 * h // L.PAGE == L.VOC
    assert (h * (2 * h + 2048 + 3 * 28672) // 4) // 4096 == L.WEIGHTS
    assert (L.META, L.KV, L.SCALES) == (4 + 4 + 3 + 8 + 14 + 8, 16384, 32)
    assert L.END == 5620244 + 32 * 80
    assert L.COMMON - L.COLD == 55628
    assert divmod(L.TAIL, 57) == (97475, 9) and L.COLD - L.TAIL == 32 * 80
    assert L.LIMIT - L.END == 24300
    assert L.COLD + L.SCALES < L.COMMON < L.END
    assert L.END + 2 * (L.VOC - L.SCALES) > L.LIMIT  # two BF16 vocab tables fail
    assert L.COMMON == 57 * 27 * 3 * 1216 and len(L.LONG) == 9


def test_bank_and_via_footprints() -> None:
    # One band has six rows on each side of the via field. The three
    # bands are repeated on all planes. Count both halves of every pair.
    banks = set()
    for channel in range(L.PORTS):
        port, band = divmod(channel, 3)
        depth = L.boundary(port + 1) - L.boundary(port)
        assert depth == 27 + (channel in L.LONG)
        sides = []
        for pair in range(depth):
            for half in range(2):
                stripe, x, y = L.bank(channel, pair, half)
                assert stripe == band and x % 2 == half
                banks.add((stripe, x, y))
                sides.append(y // 6)
        assert len(set(sides[:28])) == len(set(sides[28:])) == 1
        assert sides[0] != sides[-1]
    assert banks == set(product(range(3), range(86), range(12)))
    assert 121.25 * 279 >= 36e6 * 2.5 / 2048 / 1.30
    assert L.side_um() == L.SIDE and L.SIDE % 4 == 0
    assert L.SIDE >= 86 * 121.25 and L.SIDE >= 19 * 130 * 4
    assert L.SIDE == 3 * (12 * 279 + 34 * 4)
    # One clear perimeter inside each 130 x 34 field. The 288 groups
    # are 7 x 2. Each has six signal sites and eight power/return sites.
    sites = {
        (1 + 7 * x + dx, 1 + 2 * y + dy)
        for x, y, dx, dy in product(range(18), range(16), range(7), range(2))
    }
    signals = 1024 + 128
    assert len(sites) == 2 * signals + (signals // 4) * 6 == 4032
    assert all(1 <= x <= 128 and 1 <= y <= 32 for x, y in sites)
    assert 128 * 32 - len(sites) == 64
    assert 13 * 4096 / (13 * 64 + 100) > 56  # even the smaller group, at full occupancy


def test_signal_group_remap() -> None:
    # Assign the ith signal to the ith surviving site. No selection
    # outside the three adjacent positions. No statement about rail faults.
    for failures in range(4):
        for bad in combinations(range(6), failures):
            wires = [i for i in range(6) if i not in bad][:4]
            assert (len(wires) == 4) == (failures <= 2)
            if len(wires) == 4:
                assert all(i <= wire <= i + 2 for i, wire in enumerate(wires))


def test_permutation_and_worst_kv_window() -> None:
    # Entire periods at both ends of both address spaces. layout.py
    # --all separately checks every page, including unallocated space.
    for lo, hi in ((0, L.COMMON), (L.COMMON, L.LIMIT)):
        for start in (lo, hi - 5000):
            for p in range(start, start + 5000):
                assert L.number(L.locate(p)) == p
    for bad in (-1, L.LIMIT):
        with pytest.raises(IndexError):
            L.locate(bad)
    with pytest.raises(IndexError):
        L.number(L.Slot(0, 0, 1216, 0))
    with pytest.raises(IndexError):
        L.number(L.Slot(0, 0, 0, 27))

    def peak(start: int) -> int:
        counts = Counter(L.locate(p).channel for p in range(start, start + L.KV))
        return max(counts.values())

    assert peak(0) == math.ceil(L.KV / L.PORTS) == 288
    assert peak(L.END - L.KV) == 1086  # deliberately place KV into the narrow suffix
    for layer in range(80):
        for start in (layer * L.KV + 8192 - 32, (layer + 1) * L.KV - 32, L.TAIL + 32 * layer):
            assert len({L.locate(p).channel for p in range(start, start + 32)}) == 32


def test_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "layout", L)
    t = runpy.run_path(str(EXP / "timing.py"))
    timing = t["Timing"]
    # First 51 panels, one transfer each. No contention. Wait 164 ns,
    # stream 64 cycles and drain the router and panels.
    # Cover all starting ports and all tile widths. Each band issues
    # consecutive columns after a cyclic shift, with at most one handoff.
    for start, width in product(range(57), range(1, 52)):
        dest = [t["panel"](start, width, i) for i in range(width)]
        assert sorted(dest) == list(range(width))
        assert sum(k % 3 != (start + i) % 3 for i, k in enumerate(dest)) <= 1
        assert all(pos // 3 == i // 3 for i, pos in enumerate(dest))
    fast = timing()
    assert fast.projection(0, 1, 51, False) == (math.ceil(164 * 1.05) + 64 + 6 + 7 + 31 + 63) * 20
    assert fast.ms() == pytest.approx(9.98730, abs=0.00001)
    assert timing(reread=True).ms() > 10
    assert timing(stream_head=False).ms() > 10


def test_tail_windows_and_streaming_head(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "layout", L)
    t = runpy.run_path(str(EXP / "timing.py"))
    # One request per page for each group of 16 positions. Both final
    # windows hold 8 such groups. Exactly one write per head and request.
    assert t["WINDOW"] % L.BATCH == 0
    assert (L.KV // 2) % t["WINDOW"] == 0 and t["WINDOW"] == 8 * L.BATCH
    scales = set(range(L.COLD, L.COLD + L.SCALES))
    assert len({L.locate(p).channel for p in scales}) == L.SCALES
    for page in range(L.COLD + L.SCALES, L.END, 2):
        assert L.locate(page).channel != L.locate(page + 1).channel
    columns = L.HEAD[1]
    tiles = math.ceil(columns / L.PANELS)
    widths = [(columns + i) // tiles for i in range(tiles)]
    assert widths == [50] * 9 + [51] and sum(widths) * 64 * 4 == 128256
    sent = 0
    for width in widths:
        size = width * L.PAGE
        assert t["gather_time"](size) < 128 * t["STEP"]
        received = [{rank} for rank in range(4)]
        sources = list(range(4))
        for _ in range(3):
            sources = sources[-1:] + sources[:-1]
            for rank, source in enumerate(sources):
                assert source not in received[rank]
                received[rank].add(source)
            sent += size
        assert all(parts == set(range(4)) for parts in received)
    assert sent == 3 * 32 * 32064 * 2


def test_scratch() -> None:
    usable = L.SRAM * 19 // 20
    common = 2 * 32 * 8192 * 2 + L.META * L.PAGE
    fifo = 57 * 4 * L.PAGE
    shift = 7 * 57 * 64
    accumulators = 2 * 51 * 32 * 64 * 4
    gate_up = 2 * 32 * 7168 * 2
    # Do not keep gate and up after activation. Reserve two chunks
    # of the hidden vector for in-place all-reduce after O or down.
    down_ring = gate_up // 2 + 2 * 32 * 8192 * 2 // 4
    # Two local plus two forwarding stripes. No full gather buffer.
    logits = 4 * 51 * L.PAGE
    projection = common + fifo + shift + accumulators + max(gate_up, down_ring, logits)
    # Two 1 MiB streams, Q and output, two FP32 score windows,
    # streaming softmax state and both sets of 32 last pages.
    attention = (
        common
        - 32 * 8192 * 2  # keep residual, drop normalized input after QKV
        + 2 * 256 * 4096
        + 2 * 32 * 2048 * 2
        + 2 * 32 * 8 * 128 * 4
        + 32 * 8 * 130 * 4
        + 2 * 32 * 4096
    )
    # One FP32 tile and a BF16 drain plus systolic skew delays fit
    # within the same two-tile allowance, with activations broadcast.
    skew = 51 * sum(range(64)) + 2 * sum(range(32))
    assert 51 * 32 * 64 * (4 + 2) + skew <= accumulators
    # During attention a local data path is needed. A full online
    # state read/update through shared SRAM on each window won't fit.
    state = 32 * 8 * 130 * 4
    assert 32 * 2048 * 2 + 32 * 8 * 128 * 4 + state < accumulators // 2
    assert 57 * 64 + 4000 * (1 + 2 * state / (256 * L.PAGE)) > 8000
    assert (projection, attention, usable) == (3929024, 3708928, 3984588)
    assert max(projection, attention) < usable < 4 * 32 * 32064 * 2
    # Ingress plus KV or dense weights. Add two full ring streams
    # for simultaneous send and receive during the vocabulary pass.
    assert 57 * 64 + max(4000, 51 * 64 * 1.05 + 2 * 163.8) < 8000 < 128 * 64 * 1.05
    assert 57 * 64 + 51 * 64 * 1.05 > 6000


def test_price_and_power() -> None:
    m = machine.load(EXP / "machine.yaml").data
    book = load_silicon(PRICES)
    planes, priced_bytes = book.stacked_layers(m)
    bank_bytes = 1280 * 2048
    installed = 2 * L.PAIRS * bank_bytes
    assert planes == 3 and installed <= priced_bytes < installed + bank_bytes
    assert book.area_mm2(m) == pytest.approx(
        dict(
            fixed=2 * (800 / 16 - 45.43),
            sram=4 * 2**20 * 0.274 / 1e6,
            compute=PEAK * 318.84 / 1e15,
            memory_interface=2 * 10.04,
            links=14 * 0.63,
        )
    )
    logic = sum(book.area_mm2(m).values())
    area = (L.SIDE / 1000) ** 2
    assert logic == pytest.approx(L.LOGIC)
    assert (L.side_um(guard=0) / 1000) ** 2 < logic < area
    assert priced_bytes == pytest.approx(installed)
    assert book.breakdown(m)["area_mm2"] == pytest.approx(area)
    assert book.power_w(m) == pytest.approx(
        15.03 + PEAK * 0.204e-12 + 8e-3 * (8000 * 0.219 + 3192 * 0.77 + 175.8 * 6.87)
    )
    sites, dollars = L.cost(area)
    assert sites == book.bonded_sites(area) == 521
    assert book.bonded_sites(logic) == 522
    assert book.cost(m) == pytest.approx(dollars)
    for alt in (L.side_um(1.25), L.side_um(dual=True), L.side_um(pitch=6), L.side_um(guard=2)):
        assert L.cost((alt / 1000) ** 2)[1] > dollars


def _core_for(m: dict[str, Any]) -> _core.CostModel:
    return _core.CostModel.from_machine_json(str(MODEL), json.dumps(m))


def _best(m: dict[str, Any]) -> dict[str, Any]:
    return dict(
        json.loads(_core_for(m).search(REQ, STATE, m["device_count"], [1], "engine"))["best"]
    )


def test_machine_and_all_grid_points() -> None:
    stock = machine.load(ROOT / "machines/fractile-like.yaml").data
    m = machine.load(EXP / "machine.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 4,
        "tier.sram.capacity_bytes": 4 * 2**20,
        "tier.sram.read_bytes_per_s": 8e12,
        "tier.stacked_dram.capacity_bytes": L.PAIRS * 2 * 2048 * 1280 * 3,
        "tier.stacked_dram.read_bytes_per_s": 57 * 56e9,
        "level.card.bytes_per_s": 13 * 12.6e9,
        "level.node.bytes_per_s": 12e9,
        "peak.bf16": PEAK,
    }.items():
        stock = sizing.vary(stock, key, value)
    (uplink,) = [p for p in stock["device"]["paths"] if p["id"] == "host_link"]
    uplink.update(read_bytes_per_s=12e9, write_bytes_per_s=12e9)
    del stock["device"]["compute"]["peak_flops_per_s"]["fp8"]
    for key in ("source", "name", "description"):
        stock[key] = m[key]
    assert m == stock
    grid = json.loads((EXP / "sizing.json").read_bytes())
    book = load_silicon(PRICES)
    assert grid["prices_sha256"] == book.sha256
    assert grid["params"] == ["level.card.devices", "peak.bf16"]
    assert grid["grids"] == [[2, 4, 8], [3 * j * 32 * 64 * 2 * 1.05e9 for j in range(15, 20)]]
    (target,) = grid["results"]
    choices = []
    for devices, peak in product(*grid["grids"]):
        d = sizing.vary(m, "level.card.devices", int(devices))
        d = sizing.vary(d, "peak.bf16", peak)
        step = _best(d)["step"]
        assert book.excluded(d) is None and step["realisable_engine"] and step["feasible"]
        if step["tpot"] <= 0.010:
            choices.append((book.cost(d), step["tpot"], devices, peak))
    winner = target["best"]
    assert target["tpot_target_s"] == 0.010 and winner["values"] == [4, PEAK]
    assert min(choices) == pytest.approx((winner["cost"], winner["tpot_s"], 4, PEAK))


def test_stack_only_and_derating() -> None:
    m = machine.load(EXP / "machine.yaml").data
    best = _best(m)
    plan = best["plan"]
    assert (plan["tp"], plan["pp"], plan["dp"], plan["groups_in_flight"]) == (4, 1, 1, 1)
    assert best["step"]["capacity_used"]["host"] == 0
    plan.update(default_placement={"stacked_dram": 1.0}, placement={}, layer_placement={})
    step = json.loads(_core_for(m).step(json.dumps(plan), STATE, False))
    assert step["feasible"] and step["realisable_engine"]
    assert step["capacity_used"] == {"stacked_dram": 23008116736, "sram": 0, "host": 0}
    assert step["tpot"] == pytest.approx(best["step"]["tpot"])
    for rate in (0.995, 0.99):
        trial = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 3192e9 * rate)
        trial = sizing.vary(trial, "level.card.bytes_per_s", 163.8e9 * rate)
        trial = sizing.vary(trial, "peak.bf16", PEAK * rate)
        assert (_best(trial)["step"]["tpot"] <= 0.010) == (rate == 0.995)
