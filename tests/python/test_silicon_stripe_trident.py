"""Independent capacity, placement, price and issue-order checks for the 48-port card."""

from __future__ import annotations

import hashlib
import json
import math
import runpy
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "experiments/stripe_sram/trident"
TRACE = runpy.run_path(str(LAB / "replay.py"))
CFG = ROOT / "models/llama-3.1-70b/config.json"
FMT = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
AREA = 10.332**2
PEAK = 51 * 2 * 32 * 64 * 1.05e9
PAGE = 4096
ROWS = 1280 * 95 // 100
PORTS = 48
COMMON = 96 * PORTS * ROWS
EXTRA = 36 * ROWS
Row = dict[str, Any]


def _machine() -> Row:
    return machine.load(LAB / "machine.yaml").data


def _model(m: Row) -> _core.CostModel:
    return _core.CostModel.from_machine_json(str(CFG), json.dumps(m))


def _state(n: int = 4096) -> str:
    return json.dumps({"contexts": [float(n)] * 32})


def _best(m: Row) -> Row | None:
    row = json.loads(_model(m).search(FMT, _state(), m["device_count"], [1], "engine"))["best"]
    return dict(row) if row else None


def _cost(area: float, independent: bool = False, *, test_price: float = 10) -> float:
    r = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * (r**2 - math.sqrt(2) * r))
    dram = 0.975 * (1 + 0.00008 * area) ** -10
    good = (1 + 0.00009 * area) ** -10 * dram ** (3 if independent else 1) * 0.95**3 * 0.99
    return 4 * (((9500 + 3 * (5992 + 1000)) / sites + test_price) / good + area * 0.025253)


def _pack(pitch: int, gain: float) -> tuple[int, int, int, int, int]:
    """Whole micrometres, aspect at most 2. A spare signal per four working signals."""
    choices = []
    for w in range(140, 301):
        h = math.ceil(36e6 * 2.5 / (2048 * gain * w))
        if max(w, h) > 2 * min(w, h):
            continue
        for across in range(1, 289):
            down = math.ceil(288 / across)
            x = max(43 * w, 16 * (13 * across + 2) * pitch)
            y = 72 * h + 3 * (down + 2) * pitch
            choices.append((math.ceil(max(x, y) / pitch) * pitch, w, h, across, down))
    return min(choices)


def test_pitch_and_silicon_density() -> None:
    assert _pack(3, 1.30) == (10332, 240, 141, 16, 18)
    assert 43 * 240 == 16 * 215 * 3 <= 10332
    assert 3 * (24 * 141 + 20 * 3) == 10332
    assert 16 * 13 <= 215 - 2 and 18 == 20 - 2
    assert 16 * 18 * 4 == 1024 + 128
    required = 36e6 * 2.5 / (2048 * 240 * 141)
    assert 1.2986 < required < 1.2987
    for pitch, gain, side in [(4, 1.30, 10408), (3, 1.29, 10404), (3, 1.25, 10548)]:
        assert _pack(pitch, gain)[0] == side
    assert _pack(6, 1.30) == (10620, 245, 138, 8, 36)
    assert _cost(10.620**2) == pytest.approx(423.60, abs=0.005)
    assert _cost(10.548**2) == pytest.approx(417.55, abs=0.005)


def test_density_bound_depends_on_wafer_geometry_and_yield() -> None:
    # Micron states a strict >30% bits/wafer gain at the same die capacity.
    # For N sites, solve pi * (r^2 - sqrt(2) * r) >= N for r = 145 / pitch.
    p = load_silicon(LAB / "prices.yaml")
    assert p.bonded_sites(36) == 1614
    for lane, relative_yield, required, gain in (
        (0.2, 1.0, 2099, 1.30200),
        (0.2, 1.01, 2078, 1.28885),
        (0.0, 1.0, 2246, 1.29061),
    ):
        r = 145 / (6 + lane)
        old = math.floor(math.pi * (r**2 - math.sqrt(2) * r))
        assert (required - 1) * relative_yield <= 1.30 * old < required * relative_yield
        radius_in_sites = math.sqrt(0.5) + math.sqrt(0.5 + required / math.pi)
        area = (145 / radius_in_sites - lane) ** 2
        assert 36 / area == pytest.approx(gain, abs=5e-6)
        if lane == 0.2:
            assert p.bonded_sites(area - 1e-6) == required
            assert p.bonded_sites(area + 1e-6) == required - 1
    assert _pack(3, 1.27)[0] == 10476
    assert _cost(10.476**2) == pytest.approx(411.02, abs=0.005)


def test_stack_test_price_common_and_design_specific_risks() -> None:
    # #448 uses the same three-layer wafer and test inputs at a different side length.
    peer = 10.452**2
    assert _cost(peer) == pytest.approx(409.317471, abs=1e-6)
    for fee, saving in [(5, 10.05), (10, 10.17), (15, 10.29)]:
        delta = _cost(peer, test_price=fee) - _cost(AREA, test_price=fee)
        assert delta == pytest.approx(saving, abs=0.005)
    assert _cost(AREA, test_price=11) == pytest.approx(404.94, abs=0.005)
    assert _cost(AREA, test_price=11.75) < _cost(peer) < _cost(AREA, test_price=11.76)


def test_each_64k_row_uses_32_banks_on_one_plane() -> None:
    # On plane d, every fourth port starting at d takes a 33rd pair.
    banks: set[tuple[int, int, int, int]] = set()
    tails = Counter[int]()
    longest = 0.0
    for band, plane in product(range(3), range(3)):
        first = 0
        for port in range(16):
            count = 32 + int(port % 4 == plane)
            for pair in range(first, first + count):
                column, offset = divmod(pair, 12)
                side, depth = divmod(offset, 6)
                for cell in (0, 1):
                    row = 2 * depth + cell
                    banks.add((band, plane, column, 12 * side + row))
                    distance = abs((column + 0.5) * 240 - (port + 0.5) * 645)
                    longest = max(longest, distance + 30 + (row + 0.5) * 141)
            if count > 32:
                tails[band * 16 + port] += 1
            first += count
        assert first == 43 * 12
    assert banks == set(product(range(3), range(3), range(43), range(24)))
    assert longest < 2400
    assert len(tails) == 36 and set(tails.values()) == {1}
    assert 16 * PAGE == 32 * 2048
    # The common region is the Cartesian product of 48 ports, 6 groups and 1216 rows.
    assert divmod(COMMON - 1, 96 * 48) == (1215, 4607)
    # Check one full row of the address map. All 1,216 usable rows repeat
    # these pairs, with a different physical row coordinate in every bank.
    pages = set()
    for index in range(PORTS * 96 + 36):
        if index < PORTS * 96:
            stripe, port_id = divmod(index, PORTS)
            group, within = divmod(stripe, 16)
            plane_id, pair_id = group % 3, 16 * (group // 3) + within
            result = ((pair_id // 16 * 3 + plane_id) * 16 + pair_id % 16) * PORTS + port_id
        else:
            port_id = sorted(tails)[index - PORTS * 96]
            plane_id, pair_id = port_id % 4, 32
            result = PORTS * 96 + port_id // 4 * 3 + plane_id
        assert result == index
        pages.add((port_id, plane_id, pair_id))
    assert pages == {
        (port_id, plane_id, pair_id)
        for port_id, plane_id in product(range(PORTS), range(3))
        for pair_id in range(32 + int(port_id % 4 == plane_id))
    }
    assert COMMON + EXTRA == 3096 * 3 * ROWS // 2 == 5647104


def test_mapping_includes_scales_and_incremental_writes() -> None:
    # 64x64 tiles of QKV, O, gate+up and down, plus both KV heads on this rank.
    weights = (8192 * 2560 + 2048 * 8192 + 8192 * 14336 + 7168 * 8192) // PAGE
    assert weights == 52224
    kv = 32 * 4096 * 2 * 128 * 2 // PAGE
    stripes = math.ceil((weights + kv) / PORTS)
    assert (stripes, stripes * PORTS - weights - kv) == (1430, 32)
    assert 80 * stripes % 16 == 0
    head = 128256 * 8192 // 4 // PAGE
    assert head == 64128 and head % PORTS == 0
    # Per layer, BF16 norms, one FP32 scale per 128x128 block and per K/V head per request.
    assert 2 * 8192 * 2 + weights * PAGE // 128**2 * 4 + 32 * 2 * 2 * 4 < PORTS * PAGE
    assert 2 * math.ceil(32064 / 128) * 64 * 4 + 8192 * 2 <= 3 * PORTS * PAGE
    first = 80 * stripes * PORTS + head + (80 + 3) * PORTS
    common_input = head - EXTRA
    assert common_input == 20352 and first % 2 == common_input % 2 == 0
    # The lookup uses consecutive ports, including at each row boundary.
    ports = [i for i in range(48) if i % 4 < 3]
    for row in range(head // 2):
        a = row * 2
        if a < common_input:
            assert (first + a) % PORTS != (first + a + 1) % PORTS
        else:
            assert ports[(a - common_input) % 36] != ports[(a + 1 - common_input) % 36]
    # One stripe per layer per eight new positions. Each request writes its own page.
    assert PAGE == 8 * 2 * 128 * 2
    free = COMMON - first - common_input - 6 * PORTS * 80
    assert free == 624 < PORTS * 80


def test_engine_capacity_and_separate_sampled_path() -> None:
    m = _machine()
    model = _model(m)
    r = _best(m)
    assert r and r["step"]["realisable_engine"]
    assert r["plan"]["placement"] == {
        "embedding": {"stacked_dram": 1.0},
        "lm_head": {"stacked_dram": 1.0},
    }
    plan = json.dumps(r["plan"])
    for n in (4096, 4144, 4189, 4190):
        step = json.loads(model.step(plan, _state(n)))
        assert step["capacity_used"] == {
            "stacked_dram": (5617216 + 320 * (n - 4096)) * PAGE,
            "scratch": 0,
        }
        assert step["capacity_limit"]["stacked_dram"] == (COMMON + EXTRA) * PAGE
        assert step["feasible"] == (n < 4190)
    sampled = json.loads(model.sampled_step(plan, _state(), 0))
    assert not sampled["feasible"]
    assert sampled["capacity_used"]["stacked_dram"] - (COMMON + EXTRA) * PAGE == 402915328


def test_reprice_controllers_links_and_heat() -> None:
    m = _machine()
    p = load_silicon(LAB / "prices.yaml")
    assert p.stacked_layers(m) == pytest.approx((3, 3096 * 1280 * 2048))
    assert m["device_count"] == 4 and not m["capabilities"]["decode_from_host"]
    assert [path["read_bytes_per_s"] for path in m["device"]["paths"]] == [8e12, 2.85e12]
    assert [t["bytes_per_s"] for t in m["topology"]] == [214.2e9, 12e9]
    assert p.area_mm2(m) == pytest.approx(
        {
            "fixed": 2 * (800 / 16 - 45.43),
            "sram": 4 * 2**20 * 0.274e-6,
            "compute": PEAK * 318.84e-15,
            "memory_interface": 3 * 5,
            "links": 18 * 0.63,
        }
    )
    logic = sum(p.area_mm2(m).values())
    assert AREA - logic == pytest.approx(0.186364032)
    assert p.bonded_sites(AREA) == 534
    assert p.cost(m) == pytest.approx(_cost(AREA))
    assert logic + 0.04 < AREA
    assert _cost(logic + 2) == pytest.approx(406.20, abs=0.005)
    assert _cost(logic + 3) == pytest.approx(410.22, abs=0.005)
    assert _cost(logic + 2 * 10.04 - 15) == pytest.approx(418.54, abs=0.005)
    assert _cost(logic + 2 * (3.67 + 6.60 + 0.67)) == pytest.approx(489.01, abs=0.005)
    assert _cost(AREA, True) == pytest.approx(495.06, abs=0.005)
    static = math.ceil(AREA * 55 / 400 * 100) / 100
    energy = math.ceil(100 * 18 * 0.69 / (0.2262 * 8)) / 100
    watts = static + PEAK * 0.204e-12 + 8 * (2.85 * 0.77 + 8 * 0.219 + 0.2262 * energy)
    assert p.power_w(m) == pytest.approx(watts)
    assert watts < 106.75 == p.power_cap_w
    assert watts + 8 * 2.85 * (0.88 - 0.77) < p.power_cap_w
    assert watts + 8 * 2.85 * (0.88 - 0.77) + 2 * (0.73 + 0.38 + 0.48) > p.power_cap_w


def test_independent_step_and_slowdown() -> None:
    m = _machine()
    read = (52228 + 16384) * PAGE / 2.85e12 + 100e-9
    gemm = 2 * 32 * 52224 * PAGE / (PEAK * 0.70)
    attention = 4 * 32 * 4096 * 2048 / (PEAK * 0.60)
    ring = 6 * (200e-9 + 32 * 8192 * 2 / 4 / 214.2e9)
    head = max(64128 * PAGE / 2.85e12, 2 * 32 * 64128 * PAGE / (PEAK * 0.70))
    pred = 660e-6 + 80 * (max(read, gemm + attention) + 2 * ring + 5e-6) + head
    assert pred == pytest.approx(0.00984562124)
    for fraction, expected in [(1, pred), (0.99, 0.0099323447), (0.98, 0.010020838)]:
        d = deepcopy(m)
        d["device"]["compute"]["peak_flops_per_s"]["bf16"] *= fraction
        d["device"]["paths"][1]["read_bytes_per_s"] *= fraction
        d["topology"][0]["bytes_per_s"] *= fraction
        r = _best(d)
        assert r and r["step"]["tpot"] == pytest.approx(expected)


def test_nine_stripes_fit_during_projection_attention_and_gather() -> None:
    # In 4 KiB pages. Reuse the same nine FIFO slots in the three phases.
    fifo = PORTS * TRACE["SLOTS"]
    assert fifo == 432
    residual, normal, scratch = 128, 128, 51 * 32 * 64 * 4 // PAGE
    # Fused gate/up waves keep a single 7168-wide intermediate.
    projection = residual + normal + 32 * 7168 * 2 // PAGE + scratch + 22
    attention = residual + 32 + 64 + 24 * 16 * 128 * 4 // PAGE + 22
    gather = normal + scratch + 4 * 51 * 64 * 32 * 2 // PAGE + 36
    assert fifo + max(projection, attention, gather) <= 0.95 * 1024
    assert fifo + 4 * 32064 * 32 * 2 / PAGE > 0.95 * 1024
    # Four cohorts of 24 paths, one idle each tick. Three active every four cycles.
    assert 24 * 2 * 2 == 96 <= 2 * 51
    assert 172 // 4 * 3 >= 128
    fifo_rate = 72 * 64 * 1.05 + 48 * 64
    assert fifo_rate == pytest.approx(7910.4)
    # Only the two FIFO streams fit at that peak. Moving a full FP32 score
    # tile out and back during the 32-cycle switch would fail even by itself.
    scores = 24 * 16 * 128 * 4
    assert 2 * scores * 1.05 / 32 > 8000
    # Projection uses a common 32-element BF16 activation broadcast.
    assert (51 * 64 + 32 * 2) * 1.05 + 48 * 64 < 8000
    assert 22 * PAGE >= 32 * 16 * 2 * 4 + 2 * 8192 * 2 + 52224 + 512
    # With an unrestricted second intake, simultaneous FIFO reads and writes break 8 TB/s.
    assert 96 * 64 * 1.05 + 48 * 64 > 8000


def test_buffer_credit_and_row_crossings() -> None:
    for offset in range(16):
        # An unlimited reader pays the first activation and each group change exactly once.
        count = 37
        s = TRACE["Stream"](80, offset, count)
        expected = 100 + 64 * count + 80 * ((offset + count - 1) // 16)
        assert s.wait(PORTS * count) == expected
    s = TRACE["Stream"](80, 0, 1)
    assert s.wait(PORTS - 1) == 164
    s.release(200)
    assert not s.releases and s.wait(1) == 164
    s.release(300)
    assert s.wait(PORTS) == 364
    # The tail of QKV makes every 4-stripe KV half touch five physical stripes.
    assert 5120 % 48 == 32
    assert math.ceil((32 + 2 * 24 * 8) / 48) == 9
    assert 32 * 32 == 42 * 24 + 16
    for start in range(0, 32 * 32, 24):
        group = range(start, min(start + 24, 32 * 32))
        assert len({i % 32 for i in group}) == len(group)


def test_late_arrivals_pay_sram_latency_on_every_packet() -> None:
    # A 51-panel wave needs two stripes for its first step, three for its second.
    # Stripe three arrives at 292 ns, after the next SRAM read would have begun.
    stream = TRACE["Stream"](80, 0)
    TRACE["project"](stream, 0.0, 128, 51 * 64)
    assert stream.arrivals == [164, 228, 292]
    assert stream.releases == pytest.approx([228 + 70 / 1.05, 292 + 70 / 1.05])


def test_key_release_decides_whether_the_fifo_can_keep_up() -> None:
    replay = TRACE["replay"]
    assert replay() == pytest.approx(9.970379, abs=1e-6)
    assert replay(split=False) == pytest.approx(10.788390, abs=1e-6)
    assert replay(fifo=8) == pytest.approx(10.234715, abs=1e-6)
    assert replay(gap=85) == pytest.approx(9.998089, abs=1e-6)
    assert replay(gap=86) == pytest.approx(10.003686, abs=1e-6)
    assert replay(gap=100) == pytest.approx(10.083833, abs=1e-6)
    assert replay(switch=48) < 10 < replay(switch=64)
    # A full 100 ns gap cannot sustain the 95% service rate at 0.5 Gb/s per pin.
    assert 16 * PAGE / (16 * 64 + 100) < 59.375
    assert pytest.approx(79.76421) == 16 * PAGE / 59.375 - 16 * 64


def test_same_cost_with_a_lower_temperature_target() -> None:
    # DeepStack, pp. 5-6, R(m) in degrees C/W. Use the unscaled thermal fit
    # and an illustrative 25 degrees C ambient for both three-plane variants.
    resistance = 0.56 + 0.01 * 3
    p = load_silicon(LAB / "prices.yaml")
    m = _machine()
    assert 85 - resistance * p.power_w(m) == pytest.approx(23.97661, abs=1e-5)
    assert 25 + resistance * p.power_w(m) > 85
    # Change the design before layout. Charge every physical lane, including control.
    peak = 50 * 4096 * 1.05e9
    m["device"]["compute"]["peak_flops_per_s"]["bf16"] = peak
    m["device"]["tiers"][0]["capacity_bytes"] = 7 * 2**20
    m["topology"][0]["bytes_per_s"] = 15 * 12.6e9
    parts = p.area_mm2(m)
    parts["links"] = 16 * 0.63
    assert sum(parts.values()) == pytest.approx(104.794522368)
    assert AREA - sum(parts.values()) > 1.95
    assert p.cost(m) == pytest.approx(_cost(AREA))
    watts = 14.68 + peak * 0.204e-12 + 8 * (2.85 * 0.77 + 8 * 0.219) + 16 * 0.69
    assert 25 + resistance * watts == pytest.approx(84.6844944)
    assert 25 + resistance * (watts + 1) > 85
    # 50 panels still cover every ordinary wave. The output now takes 11.
    assert math.ceil(501 / 50) == 11
    assert 24 * PORTS + 492 <= 0.95 * 7 * 256
    for gap, engine_ms, queue_ms in [(85, 9.971037, 9.977109), (90, 9.999292, 10.007275)]:
        m["device"]["paths"][1]["read_bytes_per_s"] = PORTS * 16 * PAGE * 1e9 / (16 * 64 + gap)
        r = _best(m)
        assert r and r["step"]["tpot"] * 1000 == pytest.approx(engine_ms, abs=1e-6)
        elapsed = TRACE["replay"](gap, 64, fifo=24, cooler=True)
        assert elapsed == pytest.approx(queue_ms, abs=1e-6)


def test_slower_rows_with_a_wider_pitch_and_deeper_fifo() -> None:
    # Reuse all 48 ports and keep all three controllers in the area bill.
    # This is an off-grid stress case, not the submitted silicon score.
    m = _machine()
    p = load_silicon(LAB / "prices.yaml")
    m["device"]["tiers"][0]["capacity_bytes"] = 7 * 2**20
    logic = sum(p.area_mm2(m).values())
    assert logic == pytest.approx(107.42578944)
    side = max(_pack(4, 1.30)[0], 4 * math.ceil(1000 * math.sqrt(logic + 1) / 4))
    assert side == 10416
    area = (side / 1000) ** 2
    assert _cost(area) == pytest.approx(406.15, abs=0.005)
    # Bound power with the original (higher) rate and rescaled idle power.
    assert p.power_w(m) - 14.68 + math.ceil(area * 55 / 4) / 100 < 106.75
    m["device"]["paths"][1]["read_bytes_per_s"] = PORTS * 16 * PAGE * 1e9 / (16 * 64 + 100)
    r = _best(m)
    assert r and r["step"]["tpot"] == pytest.approx(0.0099902481)
    assert 24 * PORTS + 492 <= 0.95 * 7 * 256
    assert 20 * PORTS + 492 <= 0.95 * 6 * 256
    replay = TRACE["replay"]
    assert replay(100, 64, fifo=20) == pytest.approx(10.003265, abs=1e-6)
    assert replay(100, 64, fifo=24) == pytest.approx(9.978481, abs=1e-6)
    with pytest.raises(ValueError):
        replay(fifo=8, split=False)


def test_all_grid_points_including_unvisited_and_power_capped() -> None:
    p = load_silicon(LAB / "prices.yaml")
    m = _machine()
    grid = json.loads((LAB / "grid.json").read_text())
    assert hashlib.sha256((LAB / "prices.yaml").read_bytes()).hexdigest() == grid["prices_sha256"]
    assert grid["params"] == ["level.card.devices", "peak.bf16"]
    assert grid["grids"] == [[2, 4, 8], [n * 4096 * 1.05e9 for n in (45, 48, 51, 54, 57)]]
    seen = {tuple(r["values"]): r for r in grid["points"]}
    assert len(seen) == grid["evaluated"] == 9 and grid["grid_size"] == 15
    feasible = []
    for count, peak in product(*grid["grids"]):
        d = sizing.vary(sizing.vary(m, "level.card.devices", count), "peak.bf16", peak)
        reason = p.excluded(d)
        result = _best(d)
        assert (result is None) == (count == 2)
        assert bool(reason) == (peak > 54 * 4096 * 1.05e9)
        cost = p.cost(d)
        delay = result["step"]["tpot"] if result else None
        point = seen.pop((count, peak), None)
        if point is not None:
            assert point["cost"] == pytest.approx(cost)
            assert point["excluded"] == reason
            if delay is None:
                assert point["tpot_s"] is None
            else:
                assert point["tpot_s"] == pytest.approx(delay)
        if reason is None and delay is not None and delay <= 0.01:
            feasible.append((cost, delay, count, peak))
    assert not seen and len(feasible) == 6
    (target,) = grid["results"]
    best = target["best"]
    assert target["tpot_target_s"] == 0.01 and best["excluded"] is None
    assert min(feasible) == pytest.approx((best["cost"], best["tpot_s"], 4, PEAK))
    assert best["values"] == [4, PEAK] and best["bottleneck"] == "read:stack"
    assert best["split"] == {
        "tp": 4,
        "dp": 1,
        "pp": 1,
        "groups_in_flight": 1,
        "expert_parallel": False,
    }
