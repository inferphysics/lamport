"""Verify the paired-plane card and its independent page placement."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import runpy
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/paired_planes"
PRICES = ROOT / "silicon/n7-paired-planes.yaml"
MODEL = ROOT / "models/llama-3.1-70b/config.json"
BANK = 1280 * 2048
PEAK = 6 * 96 * 112 * 2 * 1.05e9
WIDE = 6 * 96 * 128 * 2 * 1.05e9
AREA = 9.288**2


def _step(
    m: dict[str, Any], context: int = 4096, *, force_stack: bool = False, expected_dp: int = 1
) -> dict[str, Any]:
    engine = _core.CostModel.from_machine_json(str(MODEL), json.dumps(m))
    req = json.dumps(dict(weight_format="fp8", kv_format="fp8", compute_format="bf16"))
    state = json.dumps({"contexts": [float(context)] * 32})
    result = json.loads(engine.search(req, state, m["device_count"], [1], "engine"))["best"]
    p = result["plan"]
    assert (p["tp"], p["dp"], p["pp"]) == (m["device_count"] // expected_dp, expected_dp, 1)
    assert p["weight_format"] == p["kv_format"] == "fp8"
    assert p["compute_format"] == "bf16" and p["groups_in_flight"] == 1
    step = result["step"]
    if force_stack:
        p.update(default_placement={"stacked_dram": 1.0}, placement={}, layer_placement={})
        step = json.loads(engine.step(json.dumps(p), state))
    assert step["feasible"] and step["realisable_engine"]
    return dict(step)


def test_paired_plane_layout() -> None:
    m = machine.load(HERE / "machine.yaml").data
    old = machine.load(ROOT / "experiments/hackathon/ch8_n7_five_plane.yaml").data
    size = 30 * 2 * 78 * BANK
    ref = sizing.vary(old, "tier.stacked_dram.capacity_bytes", size)
    for k in ("device", "topology", "device_count", "capabilities", "shared_nodes"):
        assert m[k] == ref[k]

    # Minimize square side over integral bank widths at the decimal density bound.
    def dims(w: int) -> tuple[int, int]:
        h = math.ceil(8 * BANK / (590 * 9 * w))
        gap = math.ceil(3264 / (6 * w))
        return 36 * w, 5 * (13 * h + 3 * gap)

    assert dims(86) == (3096, 3095)
    assert min(max(dims(w)) for w in range(1, 87)) == 3096
    assert (87 * 36) > 3096
    assert 6 * 86 * 7 - 3 * 1024 == 540
    assert size == 2 * (24 + 24 + 30) * 30 * BANK
    assert pytest.approx((3096 * 0.003) ** 2) == AREA
    book = load_silicon(PRICES)
    assert book.stacked_layers(m) == pytest.approx((2, size / 2))
    for peak in (PEAK, WIDE):
        d = sizing.vary(m, "peak.bf16", peak)
        assert sum(book.area_mm2(d).values()) < AREA
        assert book.breakdown(d)["area_mm2"] == pytest.approx(AREA)
        assert book.static_w == math.ceil(AREA * 55 / 4) / 100
        assert not book.excluded(d)
    rates = {row["id"]: row["read_bytes_per_s"] for row in m["device"]["paths"]}
    assert rates["stack"] == 30 * 62.5e9 < 30 * 1024 * 0.5e9 / 8
    assert rates["sram"] > 6 * (96 + 128) * 2 * 1.05e9


def test_paired_plane_bill() -> None:
    m = machine.load(HERE / "machine.yaml").data
    price = load_silicon(PRICES)
    ratio = 145 / (9.288 + 0.2)
    sites = math.floor(math.pi * (ratio**2 - math.sqrt(2) * ratio))
    assert price.bonded_sites(AREA) == sites == 665
    good = (1 + 0.09 * AREA / 1000) ** -10 * (1 + 0.08 * AREA / 1000) ** -10
    good *= 0.975 * 0.95**2 * 0.99
    one = ((9500 + 2 * (5992 + 1000)) / sites + 10) / good + AREA * 0.025253
    assert price.cost(m) == pytest.approx(8 * one, abs=1e-8)
    assert round(8 * one, 2) == 499.04


def test_paired_plane_grid() -> None:
    saved = json.loads((HERE / "sizing.json").read_bytes())
    assert saved["prices_sha256"] == hashlib.sha256(PRICES.read_bytes()).hexdigest()
    assert saved["grids"] == [[2, 4, 8], [6 * 96 * j * 2 * 1.05e9 for j in (80, 96, 112, 128)]]
    m = machine.load(HERE / "machine.yaml").data
    price = load_silicon(PRICES)
    eligible = []
    for count, peak in itertools.product(*saved["grids"]):
        d = sizing.vary(sizing.vary(m, "level.card.devices", int(count)), "peak.bf16", peak)
        assert not price.excluded(d)
        step, cost = _step(d), price.cost(d)
        for row in saved["points"]:
            if row["values"] == [count, peak]:
                assert row["tpot_s"] == pytest.approx(step["tpot"], rel=1e-9)
                assert row["cost"] == pytest.approx(cost, rel=1e-9)
        if step["tpot"] <= 0.010:
            assert step["capacity_used"]["host"] == 0
            eligible.append((cost, step["tpot"], count, peak))
    assert len(eligible) == 2
    (target,) = saved["results"]
    assert target["tpot_target_s"] == pytest.approx(0.010)
    best = target["best"]
    assert best["values"] == [8, PEAK]
    # The two wider points tie on cost. The score objective does not minimize time.
    assert best["cost"] == pytest.approx(min(x[0] for x in eligible))
    (selected,) = [x for x in eligible if list(x[2:]) == best["values"]]
    assert selected[:2] == pytest.approx((best["cost"], best["tpot_s"]))
    assert eligible[0][0] == eligible[1][0] and eligible[1][1] < eligible[0][1]


def test_paired_plane_packing_and_margin() -> None:
    layout = runpy.run_path(str(HERE / "replay.py"))
    layout["verify_balance"]()
    for s, r in itertools.product(range(30), range(32)):
        page = layout["packed"](s, r)
        assert page // 32 == s
        assert layout["unpack"](page) == (s, r)
    assert layout["sensitivity"](590, 5992) == pytest.approx((3096, 665, 499.0384068))
    assert layout["sensitivity"](560.5, 5992)[2] > 531.39
    payload, scales, remaining = layout["budget"]()
    assert (payload, scales, remaining) == (2808768, 22102, 14570)
    assert layout["PAGES"] * 95 // 100 == payload + scales + remaining
    for row, plane, pair, c in itertools.product((0, 1279), range(2), range(39), range(30)):
        p = layout["encode"](c, plane, pair * 2 + 1, row)
        assert layout["decode"](p) == (c, plane, pair * 2, row)
    m = machine.load(HERE / "machine.yaml").data
    stack = _step(m, force_stack=True)
    assert stack["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": payload * 4096}
    assert stack["tpot"] == pytest.approx(_step(m)["tpot"], rel=1e-9)
    assert _step(m, 4337)["capacity_used"]["host"] == 0
    assert _step(m, 4338)["capacity_used"]["host"] > 0
    d = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 1.875e12 * 0.9)
    d = sizing.vary(d, "level.card.bytes_per_s", 112e9 * 0.9)
    assert _step(sizing.vary(d, "peak.bf16", 0.9 * PEAK))["tpot"] > 0.010
    assert _step(sizing.vary(d, "peak.bf16", 0.9 * WIDE))["tpot"] < 0.010


FOLD_PRICES = ROOT / "silicon/n7-folded-pairs.yaml"
FOLD_PEAK = 8 * 120 * 112 * 2 * 1.05e9


def test_folded_bijection() -> None:
    f = runpy.run_path(str(HERE / "fold.py"))
    assert sorted(f["FOLD"]) == sorted(f["TRANSPOSE"]) == list(range(78))
    assert f["worst_extra"](f["FOLD"]) == 1
    assert f["worst_extra"](f["TRANSPOSE"]) == 5
    # Exercise both row endpoints and all in-row coordinates, including the two spills.
    for row, c, i in itertools.product((0, 1279), range(60), range(78)):
        page = (c // 30) * 2995200 + (78 * row + i) * 30 + c % 30
        bus, z, bank, r = f["locate"](page)
        assert (bus, r) == (c, row)
        assert 0 <= z < 3 and 0 <= bank < 52 and bank % 2 == 0
        assert f["inverse"](c, z, bank, row) == f["inverse"](c, z, bank + 1, row) == page
    assert f["touches"](0, 30, 32) == (180, 360, 180)


def test_folded_cost() -> None:
    f = runpy.run_path(str(HERE / "fold.py"))
    assert f["layout"](590, fixed_grid=True) == (5292, 15, 88, 101, 10)
    assert f["layout"](590, pitch=3) == (3540, 15, 59, 67, 14)
    assert f["layout"](590, pitch=3, bands=2) == (3596, 15, 59, 67, 14)
    assert BANK * 8 <= 88 * 101 * 590 * 4
    assert 4 * 88 * 10 - 3 * 1024 == 448
    m = machine.load(HERE / "folded.yaml").data
    book = load_silicon(FOLD_PRICES)
    assert book.stacked_layers(m) == pytest.approx((3, 60 * (24 + 28) * BANK))
    paths = {row["id"]: row["read_bytes_per_s"] for row in m["device"]["paths"]}
    assert paths["stack"] == 60 * 62.5e9 < 60 * 1024 * 0.5e9 / 8
    assert paths["sram"] > 8 * (120 + 128) * 2 * 1.05e9
    assert paths["host_link"] == 12e9
    area = book.area_mm2(m)
    assert area["links"] == pytest.approx(13 * 0.63)
    assert area["memory_interface"] == pytest.approx(2 * 10.04)
    assert sum(area.values()) == pytest.approx(111.699999872)
    footprint = (5292 * 0.002) ** 2
    assert 0.321 < footprint - sum(area.values()) < 0.322
    assert book.static_w == math.ceil(footprint * 55 / 4) / 100
    for width in (112, 120, 128):
        d = sizing.vary(m, "peak.bf16", FOLD_PEAK * width / 112)
        actual = max(footprint, sum(book.area_mm2(d).values()))
        assert book.breakdown(d)["area_mm2"] == pytest.approx(actual)
        assert f["bill"](actual) == pytest.approx((book.bonded_sites(actual), book.cost(d)))
    assert f["bill"](footprint) == pytest.approx((508, 420.209867838))
    assert f["bill"](10.788**2, 4988, layers=4)[1] == pytest.approx(498.351143)
    assert f["bill"](10.788**2, 4988, layers=4, independent=True)[1] == pytest.approx(705.017974)
    assert f["layout"](531, fixed_grid=True)[0] == 5600
    assert f["bill"](footprint, independent=True)[1] == pytest.approx(525.472065781)


def test_two_way_ring_matches_engine() -> None:
    m = machine.load(HERE / "folded.yaml").data
    rounds, chunk, sent = runpy.run_path(str(HERE / "fold.py"))["ring_traffic"]()
    assert (rounds, chunk, sent) == (6, 65536, 786432)
    port = 6 * 12e9
    assert m["topology"][0]["bytes_per_s"] == 2 * port
    latency = m["topology"][0]["hop_ns"] * 1e-9
    one_reduce = rounds * (latency + chunk / port)
    assert one_reduce < latency + 3 * 32 * 8192 * 2 / (2 * port)
    layers = _step(m)["layers"]
    assert len(layers) == 80
    assert all(layer["t_sync"] == pytest.approx(2 * one_reduce, abs=1e-12) for layer in layers)


def test_folded_grid() -> None:
    saved = json.loads((HERE / "folded.json").read_bytes())
    assert saved["prices_sha256"] == hashlib.sha256(FOLD_PRICES.read_bytes()).hexdigest()
    assert saved["grids"] == [[2, 4, 8], [FOLD_PEAK * w / 112 for w in (96, 104, 112, 120, 128)]]
    m = machine.load(HERE / "folded.yaml").data
    book = load_silicon(FOLD_PRICES)
    measured = {}
    for count, peak in itertools.product(*saved["grids"]):
        d = sizing.vary(sizing.vary(m, "level.card.devices", int(count)), "peak.bf16", peak)
        assert not book.excluded(d)
        step = _step(d)
        assert (step["capacity_used"]["host"] > 0) == (count == 2)
        measured[count, peak] = book.cost(d), step["tpot"]
    assert len(measured) == 15
    for sample in saved["points"]:
        assert measured[tuple(sample["values"])] == pytest.approx(
            (sample["cost"], sample["tpot_s"]), rel=1e-9
        )
    (target,) = saved["results"]
    assert target["tpot_target_s"] == pytest.approx(0.010)
    eligible = [(cost, t, key) for key, (cost, t) in measured.items() if t <= 0.010]
    assert len(eligible) == 8
    cost, time, key = min(eligible)
    best = target["best"]
    assert best["values"] == list(key) == [4, FOLD_PEAK]
    assert (best["cost"], best["tpot_s"]) == pytest.approx((cost, time), rel=1e-9)


def test_folded_margin() -> None:
    m = machine.load(HERE / "folded.yaml").data
    pages = runpy.run_path(str(HERE / "fold.py"))["budget"]()
    assert pages == (5617216, 44044, 29620)
    assert sum(pages) * 4096 == 3 * 60 * 52 * BANK * 95 // 100
    stack = _step(m, force_stack=True)
    assert stack["capacity_used"] == {"stacked_dram": 4096 * pages[0], "host": 0, "sram": 0}
    assert stack["tpot"] == pytest.approx(_step(m)["tpot"], rel=1e-9)
    assert _step(m, 4326, force_stack=True)["capacity_used"]["host"] == 0
    assert _step(m, 4332)["capacity_used"]["host"] == 0
    assert _step(m, 4333)["capacity_used"]["host"] > 0

    # Stress realized rates on already purchased hardware. Do not reprice.
    def slow(width: int, factor: float) -> float:
        d = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 3.75e12 * factor)
        d = sizing.vary(d, "level.card.bytes_per_s", 144e9 * factor)
        d = sizing.vary(d, "peak.bf16", FOLD_PEAK * width / 112 * factor)
        return float(_step(d)["tpot"])

    for width, times in (
        (112, (9.96996, 10.74489)),
        (120, (9.44820, 10.17676)),
        (128, (8.99167, 9.67964)),
    ):
        assert [1000 * slow(width, v) for v in (0.98, 0.90)] == pytest.approx(times, abs=5e-5)
    assert slow(112, 0.976) > 0.010 > slow(112, 0.977)
    assert slow(120, 0.90) > 0.010 > slow(120, 0.95)
    assert slow(128, 0.85) > 0.010 > slow(128, 0.90)
