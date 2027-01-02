"""Check the physical address map, scheduled credit use, and every point of the TP4 search."""

from __future__ import annotations

import hashlib
import json
import math
import runpy
from bisect import bisect_left, bisect_right
from copy import deepcopy
from itertools import combinations_with_replacement, product
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "experiments/stripe_sram/quartet"
SIM = runpy.run_path(str(CASE / "replay.py"))
CONFIG = ROOT / "models/llama-3.1-70b/config.json"
FMT = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
SIDE = 8964
AREA = (SIDE / 1000) ** 2
PAGE = 4096
PANEL = 2 * 32 * 64 * 2e9
ROWS = 1280 * 95 // 100
COMMON = 96 * 48 * ROWS
TAILS = [i for i in range(48) if i % 8 < 4]
EXTRA = len(TAILS) * ROWS
LOGIC = 16.56 + 7 * 2**20 * 0.274e-6 + 27 * 1.375 + 15 + 15 * 0.63
Row = dict[str, Any]


def _price(
    area: float, *, wafer: float = 9500, test: float = 10.0, separate: bool = False
) -> float:
    radius = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * (radius**2 - math.sqrt(2) * radius))
    logic_yield = (1 + 0.00009 * area) ** -10
    dram_yield = 0.975 * (1 + 0.00008 * area) ** -10
    good = logic_yield * dram_yield ** (4 if separate else 1) * 0.95**4 * 0.99
    return 4 * (((wafer + 4 * (5992 + 1000)) / sites + test) / good + area * 0.025253)


def _state(n: int = 4096) -> str:
    return json.dumps({"contexts": [float(n)] * 32})


def _best(m: Row) -> Row | None:
    model = _core.CostModel.from_machine_json(str(CONFIG), json.dumps(m))
    row = json.loads(model.search(FMT, _state(), m["device_count"], [1], "engine"))["best"]
    return dict(row) if row else None


def _address(page: int) -> tuple[int, int, int, int]:
    """Port, plane, pair and row. Each pair holds two consecutive 2 KiB halves."""
    if not 0 <= page < COMMON + EXTRA:
        raise ValueError("Outside the 95% budget")
    if page >= COMMON:
        row, col = divmod(page - COMMON, 24)
        port = TAILS[col]
        return port, port % 8, 24, row
    stripe, port = divmod(page, 48)
    row, j = divmod(stripe, 96)
    plane, pair = divmod(j, 24)
    return port, plane, pair, row


def _inverse(port: int, plane: int, pair: int, row: int) -> int:
    if pair == 24:
        assert plane == port % 8
        return COMMON + row * 24 + port // 8 * 4 + plane
    return (row * 96 + plane * 24 + pair) * 48 + port


def test_mirrored_rows_own_every_bank_once() -> None:
    assert SIDE // 3 == 2 * (251 + 8 * 151) + 69 + 1 and SIDE % 9 == 0
    assert max(66 * 135, 40 * 224, 16 * 552) <= SIDE
    assert max(251 / 135, 224 / 151) < 2
    assert min(135 * 251, 224 * 151) >= 36e6 * 2.5 / (2048 * 1.30)
    assert 552 // 3 - 2 == 14 * 13 and 69 // 3 - 2 == 21
    assert 14 * 21 >= 288 and 288 * 4 == 1024 + 128
    cells = set()
    owners = set()
    longest = 0.0
    for plane, band in product(range(4), range(3)):
        paid = [0] * 16
        y = 69 / 2
        for depth in range(9):
            n, w, h = (66, 135, 251) if depth == 0 else (40, 224, 151)
            col = 0
            for i in range(16):
                x = (SIDE - 16 * 552) / 2 + (i + 0.5) * 552
                count = 4 + int(i % 8 == plane) if not depth else 2 + (i + depth) % 2
                for _ in range(count):
                    pair = paid[i]
                    if not depth and pair == 4:
                        pair = 24
                    else:
                        paid[i] += 1
                    owners.add((band * 16 + i, plane, pair))
                    dx = abs((SIDE - n * w) / 2 + (col + 0.5) * w - x)
                    longest = max(longest, dx + y + h / 2)
                    for side in (0, 1):
                        cells.add((plane, band, depth, side, col))
                    col += 1
            assert col == n
            y += h
        assert y * 2 + 1 == SIDE // 3 and paid == [24] * 16
    assert longest == 1750 and len(cells) == 2316 * 4 == len(owners) * 2
    expected = {_address(p)[:3] for p in range(96 * 48)}
    expected.update(_address(COMMON + p)[:3] for p in range(24))
    assert owners == expected


def test_minimum_side_for_two_repeated_rectangles() -> None:
    # Even unpadded payload plus one group of 8 appended positions needs 386 pairs.
    assert 385 * 3 * 4 * ROWS < 5617216 + 32 * 80 <= 386 * 3 * 4 * ROWS
    width = SIDE - 1
    assert (width // (3 * 16) - 2) // 13 == 14
    strip = (math.ceil(288 / 14) + 2) * 3
    assert strip == 69
    # Relax each homogeneous row independently. Its widest bank gives a height
    # lower bound, as does aspect <= 2. Include a last partially occupied row.
    area = 36e6 * 2.5 / (2048 * 1.30)
    rows = []
    for n in range(1, 387):
        w = width // n
        h = max(math.ceil(area / w), math.ceil(math.sqrt(area / 2)))
        if h <= 2 * w:
            rows.append((n, h))
    height = min(
        i * h + math.ceil((386 - i * a) / b) * k
        for (a, h), (b, k) in combinations_with_replacement(rows, 2)
        for i in range(386 // a + 1)
    )
    assert height == 1459 and 3 * math.ceil((2 * height + strip) / 3) * 3 == SIDE


@pytest.mark.parametrize(
    ("pitch", "gain", "die", "side", "usd"),
    [
        (3, 1.30, 36.00, 8964, 371.48),
        (4, 1.30, 36.00, 9132, 385.67),
        (6, 1.30, 36.00, 9558, 423.52),
        (3, 1.29, 36.00, 9072, 380.77),
        (3, 1.27, 36.00, 9189, 390.67),
        (3, 1.30, 37.47, 9360, 405.45),
    ],
)
def test_fixed_width_stretch(pitch: int, gain: float, die: float, side: int, usd: float) -> None:
    area = die * 1e6 * 2.5 / (2048 * gain)
    half = math.ceil(area / 135) + 8 * math.ceil(area / 224)
    across = (SIDE // (16 * pitch) - 2) // 13
    strip = (math.ceil(288 / across) + 2) * pitch
    assert 3 * math.ceil((2 * half + strip) / pitch) * pitch == side
    assert _price((side / 1000) ** 2) == pytest.approx(usd, abs=0.005)


def test_duplicating_connections_in_place() -> None:
    # Two identical fields within 182 usable columns and a common 1-site border.
    for per_copy, side, usd in [(3200, 9099, 382.94), (3456, 9117, 384.55)]:
        strip = 3 * (2 * math.ceil(per_copy / 182) + 2)
        assert 9 * math.ceil((2 * 1459 + strip) / 3) == side
        assert _price((side / 1000) ** 2) == pytest.approx(usd, abs=0.005)


def test_every_pair_and_row_stride() -> None:
    assert COMMON + EXTRA == 5632512 == 2316 * 4 * ROWS // 2
    # The two address spaces are affine in the physical row. Exhaust all pair
    # choices on both endpoints, and every physical row with the full replay.
    for r in (0, ROWS - 1):
        for first, n in ((0, 96 * 48), (COMMON, 24)):
            for page in range(first + r * n, first + (r + 1) * n):
                address = _address(page)
                assert address[-1] == r and _inverse(*address) == page
    for page in (-1, COMMON + EXTRA):
        with pytest.raises(ValueError):
            _address(page)


def test_payload_scales_and_forty_positions_of_whole_pages() -> None:
    weights = (8192 * 2560 + 2048 * 8192 + 8192 * 14336 + 7168 * 8192) // PAGE
    kv = 32 * 4096 * 2 * 128 * 2 // PAGE
    assert (weights, kv) == (52224, 16384)
    assert divmod(weights + kv, 48) == (1429, 16)
    meta = 2 * 8192 * 2 + weights * PAGE // 128**2 * 4 + 32 * 2 * 2 * 4
    assert meta == 85504 < 22 * PAGE and 16 + 22 <= 48
    head = 128256 * 8192 // 4 // PAGE
    assert head == 64128 and head % 48 == 0
    assert 2 * math.ceil(32064 / 128) * 64 * 4 + 8192 * 2 <= 3 * 48 * PAGE
    start = 80 * 1430
    scales = start + head // 48
    assert start % 24 == 16 and scales % 24 == 8
    embedding = (scales + 3) * 48
    cut = head - EXTRA
    assert cut == 34944 and cut % 48 == 0
    for page in range(0, head, 2):
        p = embedding + page if page < cut else COMMON + page - cut
        assert _address(p)[0] != _address(p + 1)[0]
    append = embedding + cut + 48
    assert append == 116468 * 48 and PAGE == 8 * 2 * 128 * 2
    for i in range(80 * 5):
        block = append + 32 * i
        assert block // (48 * 24) == (block + 31) // (48 * 24)
        assert len({_address(block + j)[0] for j in range(32)}) == 32
    assert COMMON - append - 5 * 80 * 32 == 64
    assert 48 + 64 < 32 * 80


def test_row_shape_on_lower_density_dram_can_change_the_order() -> None:
    # Redo the layout, this time with a larger Y52P proxy. Keep all 48 fields.
    required = 37.47e6 * 2.5 / (2048 * 1.30)
    assert min(166 * 212, 163 * 216) >= required
    assert max(55 * 166, 56 * 163) <= 9135 == 3 * (2 * (6 * 212 + 216) + 69)
    assert 2316 * required > 9126 * (9126 - 207)
    for plane in range(4):
        ports = [(plane + i // 2) % 8 + 8 * (i % 2) for i in range(50)]
        cursor = 0
        counts = [0] * 16
        for columns in [55] * 6 + [56]:
            extra = ports[cursor : cursor + columns - 48]
            assert len(set(extra)) == columns - 48
            for j in range(16):
                counts[j] += 3 + int(j in extra)
            cursor += len(extra)
        assert cursor == 50 and counts == [24 + int(p % 8 == plane) for p in range(16)]
    assert _price(9.135**2) == pytest.approx(386.178005258583)


def test_capacity_and_full_residency() -> None:
    m = machine.load(CASE / "machine.yaml").data
    model = _core.CostModel.from_machine_json(str(CONFIG), json.dumps(m))
    result = _best(m)
    assert (
        result and result["step"]["realisable_engine"] and not m["capabilities"]["decode_from_host"]
    )
    assert result["plan"]["placement"] == {
        k: {"stacked_dram": 1.0} for k in ("lm_head", "embedding")
    }
    plan = json.dumps(result["plan"])
    for n in (4096, 4136, 4143, 4144):
        step = json.loads(model.step(plan, _state(n)))
        assert step["capacity_limit"]["stacked_dram"] == (COMMON + EXTRA) * PAGE
        assert step["capacity_used"]["stacked_dram"] == (5617216 + 320 * (n - 4096)) * PAGE
        assert step["capacity_used"]["scratch"] == 0 and step["feasible"] == (n <= 4143)
    sampled = json.loads(model.sampled_step(plan, _state(), 0))
    assert not sampled["feasible"]
    assert sampled["capacity_used"]["stacked_dram"] - (COMMON + EXTRA) * PAGE == 462684160


def test_power_price_and_temperature_reversals() -> None:
    m = machine.load(CASE / "machine.yaml").data
    p = load_silicon(CASE / "prices.yaml")
    assert p.stacked_layers(m) == pytest.approx((4, 2316 * 1280 * 2048))
    assert [x["read_bytes_per_s"] for x in m["device"]["paths"]] == [10.24e12, 2.88e12]
    assert [x["bytes_per_s"] for x in m["topology"]] == [176.4e9, 12e9]
    assert p.bonded_sites(AREA) == 716 and p.bonded_sites(9.135**2) == 688
    assert sum(p.area_mm2(m).values()) == pytest.approx(LOGIC)
    assert pytest.approx(0.207127232) == AREA - LOGIC
    assert p.cost(m) == pytest.approx(_price(AREA))
    peer = _price(9.135**2)
    assert _price(AREA, test=12.52) < peer < _price(AREA, test=12.53)
    assert _price(AREA, separate=True) == pytest.approx(483.2478724)
    assert _price(AREA, separate=True) < _price(9.135**2, separate=True)
    idle = math.ceil(AREA * 55 / 400 * 100) / 100 + 0.73 + 3 * 0.38 + 0.48
    link = math.ceil(100 * 15 * 0.69 / (0.1884 * 8)) / 100
    watts = idle + 27 * PANEL * 0.204e-12 + 8 * (2.88 * 0.77 + 10.24 * 0.219 + 0.1884 * link)
    assert p.power_w(m) == pytest.approx(watts)
    assert p.power_cap_w == 108.33
    assert watts + 8 * 2.88 * 0.11 < p.power_cap_w < watts + 27 * PANEL * 0.091e-12
    assert 20 + 0.60 * watts < 85 < 25 + 0.60 * watts
    assert 20 + 0.60 * 100 / AREA * watts > 95
    # Independent direct-jet scenario. Reserve 10 K for hot spots.
    assert (85 - 25 - 10) * AREA / watts - 27 > 4 * 1.2 > (85 - 35 - 10) * AREA / watts - 27


def test_grid_against_all_points_including_pruned_choices() -> None:
    m = machine.load(CASE / "machine.yaml").data
    p = load_silicon(CASE / "prices.yaml")
    grid = json.loads((CASE / "grid.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((CASE / "prices.yaml").read_bytes()).hexdigest() == grid["prices_sha256"]
    assert grid["params"] == ["level.card.devices", "peak.bf16"]
    assert grid["grids"] == [[2, 4, 8], [n * PANEL for n in (22, 24, 25, 26, 27, 28, 29, 32)]]
    remaining = {tuple(r["values"]): r for r in grid["points"]}
    assert len(remaining) == grid["evaluated"] == 11 and grid["grid_size"] == 24
    hits = []
    for devices, peak in product(*grid["grids"]):
        v = sizing.vary(sizing.vary(m, "level.card.devices", devices), "peak.bf16", peak)
        best = _best(v)
        assert (best is None) == (devices == 2)
        reject, cost = p.excluded(v), p.cost(v)
        assert bool(reject) == (peak == 32 * PANEL)
        actual = LOGIC + (peak / PANEL - 27) * 1.375
        assert cost == pytest.approx(devices / 4 * _price(max(AREA, actual)))
        t = best["step"]["tpot"] if best else None
        point = remaining.pop((devices, peak), None)
        if point is not None:
            assert point["cost"] == pytest.approx(cost) and point["excluded"] == reject
            assert point["tpot_s"] == pytest.approx(t) if t is not None else point["tpot_s"] is None
        if t is not None and t <= 0.010 and not reject:
            hits.append((cost, t, devices, peak))
    assert not remaining and len(hits) == 10
    (target,) = grid["results"]
    win = target["best"]
    assert target["tpot_target_s"] == 0.01 and win["excluded"] is None
    assert min(hits) == pytest.approx((win["cost"], win["tpot_s"], 4, 27 * PANEL))
    assert win["values"] == [4, 27 * PANEL] and win["bottleneck"] == "read:stack"
    assert win["split"] == {
        "tp": 4,
        "dp": 1,
        "pp": 1,
        "groups_in_flight": 1,
        "expert_parallel": False,
    }


def test_service_rate_and_engine_independently() -> None:
    m = machine.load(CASE / "machine.yaml").data
    peak = 27 * PANEL
    for row, gap in ((24, 100), (24, 120), (24, 125), (24, 126), (16, 100), (8, 100)):
        v = deepcopy(m)
        # A 64 KiB opening covers 16 of 24 pairs. Pay again for the last eight.
        bw = min(2.88e12, 48 * 24 * PAGE * 1e9 / (24 * 64 + math.ceil(24 / row) * gap))
        v["device"]["paths"][1]["read_bytes_per_s"] = bw
        best = _best(v)
        assert best
        read = (52228 + 16384) * PAGE / bw + 100e-9
        projects = 2 * 32 * 52224 * PAGE / (peak * 0.70)
        attn = 4 * 32 * 4096 * 2048 / (peak * 0.60)
        ring = 6 * (200e-9 + 32 * 8192 * 2 / 4 / 176.4e9)
        head = max(64128 * PAGE / bw, 2 * 32 * 64128 * PAGE / (peak * 0.70))
        step = 660e-6 + 80 * (max(read, projects + attn) + 2 * ring + 5e-6) + head
        assert best["step"]["tpot"] == pytest.approx(step)
        assert (step <= 0.010) == (row == 24 and gap <= 125)
        if row == 16:
            assert step * 1000 == pytest.approx(10.35345129)
    for f in (1.95, 1.90):
        v = deepcopy(m)
        v["device"]["compute"]["peak_flops_per_s"]["bf16"] = 27 * 4096 * f * 1e9
        result = _best(v)
        assert result and (result["step"]["tpot"] <= 0.01) == (f == 1.95)


def test_joint_rate_and_link_controls() -> None:
    m = machine.load(CASE / "machine.yaml").data
    for lanes, scale, ms in (
        (13, 1.0, 9.94328494),
        (12, 1.0, 10.00730057),
        (14, 0.99, 9.97557010),
        (14, 0.98, 10.06450449),
    ):
        v = deepcopy(m)
        v["device"]["compute"]["peak_flops_per_s"]["bf16"] *= scale
        v["device"]["paths"][1]["read_bytes_per_s"] *= scale
        v["topology"][0]["bytes_per_s"] = lanes * 12.6e9 * scale
        result = _best(v)
        assert result and result["step"]["tpot"] * 1000 == pytest.approx(ms, abs=1e-7)


def test_packet_order_has_no_state_dependency_or_panel_collision() -> None:
    # Each 32x64 panel supplies four 8x64 paths.
    # A Q or probability vector feeds BOTH halves of a single 128-column output.
    keys: dict[tuple[int, int], int] = {}
    values: dict[tuple[int, int], int] = {}
    for t in range(131):
        packets = SIM["packets"](t)
        assert len(packets) * 8 <= 27
        for kind, i in packets:
            assert 0 <= i < 128
            for req in range(8 * (i % 4), 8 * (i % 4) + 8):
                store = keys if kind == "K" else values
                idx = req, i // 4
                assert idx not in store
                store[idx] = t
    assert set(keys) == set(values) == set(product(range(32), repeat=2))
    for (req, w), t in keys.items():
        assert values[req, w] == t + 2
        if w:
            assert values[req, w - 1] + 1 < t
    assert sum(len(SIM["packets"](t)) * 64 for t in range(131)) == 16384
    widths = SIM["widths"]
    assert widths(2560) == [20, 20]
    assert widths(8192) == [26, 26, 26, 25, 25]
    assert widths(14336) == [26] * 4 + [24] * 5
    assert sum(widths(32064)) == 501 and len(widths(32064)) == 19


def test_clock_crossings_vector_work_and_live_scratch() -> None:
    # Units here are 4 KiB pages. Early returns never free a partial stripe.
    fifo = 24 * 48
    assert fifo == 12 * 48 * 2
    maps = math.ceil((12 * 1430 + 1336) / PAGE)
    common = maps + 4 + 16  # one page per extra cohort, plus steering
    projection = 128 + 128 + 112 + 2 * 27 * 2 + 22
    attention = 128 + 32 + 64 + 2 * 16 + 2 * 8 + 2 * 16 + 2 + 22
    exchange = 128 + 128 + 128 + 2 * 32 + 22
    head = 128 + 2 * 27 * 2 + 36 + 2 * 27
    assert maps == 5 and fifo + common + max(projection, attention, exchange, head) == 1675
    assert 1675 <= 0.95 * 7 * 256 < 1675 + 48
    # The two 64 B banks of a dense read feed two consecutive 2 GHz cycles.
    # For attention inject one 64 B word each ns, advancing through bubbles.
    assert 48 * 64 + max(27 * 128, 2 * 32 * 64) + 3072 == 10240
    assert 8 + 128 + math.ceil((7 + 63) / 2) == 171 <= SIM["Card"]().tick
    assert 2 * 32 * 64 == 4096 and 27 * 128 == 3456
    # Score, PV, history read/write, probability write/read and the shared query.
    assert 4 * 512 + 3 * 256 + 256 == 3072
    assert 128 * 7 <= 960  # FP16-equivalent score ops issued each ns
    assert math.ceil(2 * 16384 / 240) == 137
    assert 137 + 32 <= 176
    assert 32 * 2048 * (4 + 2) == 128 * 3072
    assert 4 * 176.4 < 1024
    assert 27 * PAGE / 1024 <= 128
    assert 25 * 2048 * (4 + 2) <= 128 * 3072
    # Transpose the probabilities between consecutive ticks on alternate copies.
    for i in range(128):
        assert {(i + j) % 128 for j in range(128)} == set(range(128))
    # A 1 TB/s shared scratch path cannot even feed the two attention products.
    assert 2 * 64 * PAGE / 128 > 1024


def test_dense_scale_decode_and_window_merge_in_real_arithmetic() -> None:
    # E4M3FN normal and subnormal magnitudes, every allowed power-of-two scale.
    # BF16 has 7 stored fraction bits and normal exponents from -126 to 127.
    for code in range(127):
        e, mantissa = divmod(code, 8)
        value = (8 + mantissa) * 2.0 ** (e - 10) if e else mantissa * 2.0**-9
        if value:
            frac, power = math.frexp(value)
            assert (frac * 256).is_integer()
            assert -126 <= power - 1 - 32 <= power - 1 + 32 <= 127
    # Double-precision algorithm check on a synthetic high-dynamic-range sequence.
    # No accuracy claim about BF16 or the fixed FP8 scaling policy follows from this.
    scores = [(i * 71 % 193) - 123 + i / 128 for i in range(4096)]
    values = [(j % 17) - 8.0 for j in range(4096)]
    top = max(scores)
    weights = [math.exp(x - top) for x in scores]
    dense = math.fsum(a * b for a, b in zip(weights, values, strict=True)) / math.fsum(weights)
    high, den, num = -math.inf, 0.0, 0.0
    for i in range(0, 4096, 128):
        window = scores[i : i + 128]
        new = max(high, *window)
        prev = math.exp(high - new)
        local = [math.exp(x - new) for x in window]
        num = prev * num + sum(w * v for w, v in zip(local, values[i : i + 128], strict=True))
        den = prev * den + sum(local)
        high = new
    assert num / den == pytest.approx(dense, abs=1e-12)


@pytest.mark.parametrize(
    ("gap", "minimum", "maximum", "tail"), [(100, 166, 196, 73), (120, 126, 135, 103)]
)
def test_single_port_assignment_at_every_phase(
    gap: int, minimum: int, maximum: int, tail: int
) -> None:
    c = SIM["Card"](gap=gap)
    conflicts = []
    # Check the solution again by replaying reservations by bank number instead
    # of using the conflict graph that generated it.
    for phase in [*range(0, 24, 2), None]:
        if phase is not None:
            _, s = SIM["layer"](c, phase)
        else:
            s = SIM["Stream"](c, 16)
            SIM["project"](s, 0, 8192, 32064)
        mapping, n = SIM["assign"](s)
        conflicts.append(n)
        assert len(mapping) == (1430 if phase is not None else 1336)
        reads = [(a, b, i // 48, (j - 1) // 48 + 1) for a, b, i, j in s.reads]
        puts = [(end - 64, end, i, i + 1) for i, end in enumerate(s.arrived)]
        busy = [0] * 12
        held = [0] * 24
        for a, b, i, j in sorted(puts + reads):
            for stripe in range(i, j):
                group = mapping[stripe] // 2
                assert busy[group] <= a
                busy[group] = b
        for i, (start, end, _, _) in enumerate(puts):
            slot = mapping[i]
            assert held[slot] <= start
            release = s.released[i] if i < len(s.released) else s.reads[-1][1]
            assert release >= end + c.crossing
            held[slot] = release + c.crossing
            if i >= c.slots:
                assert start >= s.released[i - c.slots] + c.crossing
            opening = c.gap if (s.phase + i) % 24 == 0 else 0
            assert start >= (s.arrived[i - 1] + opening if i else 100)
    assert (min(conflicts[:-1]), max(conflicts[:-1]), conflicts[-1]) == (minimum, maximum, tail)


def test_replay_crosses_the_boundary_before_or_after_the_planner() -> None:
    replay = SIM["replay"]
    card = SIM["Card"]
    assert replay() == pytest.approx(9.917330, abs=1e-7)
    trials: list[tuple[dict[str, float], float]] = [
        ({"slots": 8}, 10.069031),
        ({"slots": 16}, 9.969866),
        ({"row": 16}, 10.329606),
        ({"row": 8}, 10.797906),
        ({"gap": 125}, 9.991216),
        ({"gap": 120}, 9.976050),
        ({"gap": 126}, 9.994526),
        ({"gap": 128}, 10.001388),
        ({"tick": 183}, 9.990690),
        ({"tick": 184}, 10.001170),
        ({"clock": 1.95}, 9.955392),
        ({"clock": 1.90, "tick": 180}, 10.035099),
        ({"clock": 1.75, "tick": 195}, 10.679912),
        ({"ring": 13}, 9.975113),
    ]
    for args, ms in trials:
        assert replay(card(**args)) == pytest.approx(ms, abs=1e-7)
    # Treat the new position as additional to the 4096 supplied to the engine.
    # Four masked cohorts read current K/V locally. Reserve a whole extra burst
    # and opening for a read-modify-write even if the append pages were empty.
    assert replay() + 80 * (4 * 176 + 164) / 1e6 == pytest.approx(9.986770)
    with pytest.raises(ValueError):
        card(tick=170)
    with pytest.raises(ValueError):
        card(clock=1.90, tick=179)
    with pytest.raises(ValueError):
        SIM["Stream"](card(), 0).wait(24 * 48 + 1)


def _release_ns(s: Any, i: int) -> int:
    end = s.released[i] if i < len(s.released) else s.reads[-1][1]
    assert isinstance(end, int)
    return end


def _common_slots(base: Any, extra: Any) -> list[int]:
    """Unite the two conflict graphs. Slot lifetimes stay on their own clocks."""
    streams = (base, extra)
    neighbors: list[set[int]] = [set() for _ in base.arrived]
    for s in streams:
        # Reads are serialized, as are writes. A write ending at t intersects
        # [a,b) exactly when a < t < b+64. It must be for a later stripe.
        for a, b, lo, hi in s.reads:
            reads = range(lo // 48, (hi - 1) // 48 + 1)
            writes = range(bisect_right(s.arrived, a), bisect_left(s.arrived, b + 64))
            for i in reads:
                neighbors[i].update(range(reads.start, i))
                for j in writes:
                    assert i < j
                    neighbors[j].add(i)
    owners = [-1] * 24
    mapping: list[int] = []
    for i, earlier in enumerate(neighbors):
        banned = {mapping[j] // 2 for j in earlier}
        free = [
            slot
            for slot, prev in enumerate(owners)
            if prev == -1
            or all(_release_ns(s, prev) + s.card.crossing <= s.arrived[i] - 64 for s in streams)
        ]
        # Prefer a fully free bank group, then its oldest sibling slot.
        choices = [j for j in free if j // 2 not in banned]
        slot = min(
            choices, key=lambda j: ((j ^ 1) not in free, owners[j ^ 1], j // 2, owners[j], j)
        )
        owners[slot] = i
        mapping.append(slot)
    return mapping


def _slot_faults(s: Any, mapping: list[int]) -> tuple[int, int]:
    """Check each assigned page and each single-port group by event time."""
    assert len(mapping) == len(s.arrived) and 0 <= min(mapping) <= max(mapping) < 24
    held = [0] * 24
    busy = [0] * 12
    early = overlaps = 0
    events = [(t - 64, t, i) for i, t in enumerate(s.arrived)]
    for a, _, i in events:
        slot = mapping[i]
        early += held[slot] > a
        held[slot] = _release_ns(s, i) + s.card.crossing
    for a, b, lo, hi in s.reads:
        for i in range(lo // 48, (hi - 1) // 48 + 1):
            assert s.arrived[i] + s.card.crossing <= a < b <= _release_ns(s, i)
            events.append((a, b, i))
    for a, b, i in sorted(events):
        group = mapping[i] // 2
        overlaps += busy[group] > a
        busy[group] = max(busy[group], b)
    return early, overlaps


def test_one_fifo_table_for_both_context_conventions() -> None:
    c = SIM["Card"]()
    project = SIM["project"]
    offsets = [i * 1430 % 24 for i in range(80)]
    table = bytearray()
    early = overlaps = elapsed = 0
    collective = c.collective(32, 6) + 64
    for phase in sorted(set(offsets)):
        duration, base = SIM["layer"](c, phase)
        extra = SIM["Stream"](c, phase)
        now = project(extra, 0, 8192, 2560)
        # Local K128 and K129 overlap V126 and V127. Extend the pipeline by
        # four ticks with no new FIFO reads, then charge one extra cold burst.
        now = SIM["attention"](extra, now) + 4 * c.tick
        now = project(extra, now, 2048, 8192) + collective
        now = project(extra, now, 8192, 14336)
        now = project(extra, now, 7168, 8192) + collective
        layer_ns = now + 5000 + 3 * 164
        assert layer_ns - duration == 4 * 176 + 164
        copies = offsets.count(phase)
        elapsed += copies * layer_ns
        old, _ = SIM["assign"](base)
        reuse, conflict = _slot_faults(extra, old)
        early += copies * reuse
        overlaps += copies * conflict
        slots = _common_slots(base, extra)
        assert _slot_faults(base, slots) == _slot_faults(extra, slots) == (0, 0)
        table.extend(slots)
    assert (early, overlaps) == (133, 54)
    head = SIM["Stream"](c, 16)
    elapsed += project(head, 0, 8192, 32064)
    slots, _ = SIM["assign"](head)
    assert _slot_faults(head, slots) == (0, 0)
    table.extend(slots)
    assert len(table) == 18496 <= 5 * PAGE
    elapsed += 660000 + 32 * 164 + c.collective(32, 6) + 128 + 100 + 3 * 64
    assert elapsed == 9_986_770
    assert 10_000_000 - elapsed == 13_230


def test_current_kv_per_cycle_with_one_unmasked_position_per_pair() -> None:
    # Four groups, eight requests per group, two local KV heads, 128 FP8 bytes per vector.
    spare = 3072 - 4 * 512 - 3 * 256
    assert spare == 256
    keys: set[int] = set()
    values: set[int] = set()
    issued: dict[tuple[int, int], tuple[int, int]] = {}
    merged = []
    peak = aligned = 0
    for tick in range(128, 135):
        group = tick - 128
        if group >= 3:
            merged.append(group - 3)
        for cycle in range(128):
            # K[g, d, j] feeds one scalar for each pair, routed to column 8j.
            k = 16 if group < 4 else 0
            if k:
                offset = (group * 128 + cycle) * 16
                keys.update(range(offset, offset + 16))
                if cycle == 0:
                    for j in range(16):
                        issued[group, j] = tick, 8 * j
            # V[g, j, d] supplies a vector only at the matching column two ticks later.
            v = 0
            if 2 <= group < 6:
                aligned = max(aligned, k + 16 * 128)
                if cycle % 8 == 0:
                    j = cycle // 8
                    assert issued.pop((group - 2, j)) == (tick - 2, cycle)
                    offset = ((group - 2) * 16 + j) * 128
                    v = 128
                    values.update(range(offset, offset + v))
            peak = max(peak, k + v)
    assert not issued and merged == [0, 1, 2, 3]
    assert keys == values == set(range(2 * PAGE))
    assert peak == 144 <= spare < aligned == 2064


def test_burst_power_at_both_ends_of_the_access_energy_range() -> None:
    m = machine.load(CASE / "machine.yaml").data
    p = load_silicon(CASE / "prices.yaml")
    prices = yaml.safe_load((CASE / "prices.yaml").read_bytes())
    dram = prices["power"]["pj_per_bit"]["stacked_dram"]
    assert dram["range"] == [0.66, 0.88] and dram["value"] == sum(dram["range"]) / 2
    rate = m["device"]["paths"][1]["read_bytes_per_s"] / 1e12
    burst = 48 * PAGE / 64 / 1000  # one 4 KiB page per port every 64 ns
    rest = p.power_w(m) - 8 * rate * dram["value"]
    low, high = dram["range"]
    energies = low, dram["value"], high
    assert rate == 2.88 and burst == 3.072
    steady = [rest + 8 * rate * e for e in energies]
    peak = [rest + 8 * burst * e for e in energies]
    assert steady == pytest.approx([102.02288, 104.55728, 107.09168])
    assert peak == pytest.approx([103.03664, 105.74, 108.44336])
    assert p.power_cap_w is not None
    assert max(steady[-1], peak[1]) < p.power_cap_w < peak[-1]
    # Cooling constraint only. No board supply rating or transient response in the model.
    assert p.power_cap_w == pytest.approx((85 - 20) / 0.60, abs=0.005)
    assert round(p.power_cap_w - steady[-1], 2) == 1.24
    assert round(peak[-1] - p.power_cap_w, 2) == 0.11


def test_lower_density_with_two_guarded_copies_per_port() -> None:
    side = 9270
    rows = [(50, 185, 192)] + [(48, 193, 184)] * 7
    floor = 36e6 * 1280 / (2**20 * (0.55 / (16 / 36)))
    assert all(n * w <= side and w * h >= floor for n, w, h in rows)
    assert min(w * h for _, w, h in rows) - floor == pytest.approx(0.64, abs=0.005)
    assert 3 * (2 * sum(h for _, _, h in rows) + 126 + 4) == side
    assert side >= 3 + 15 * 579 + 576
    assert (576 // 3 - 12) * ((126 // 3 - 2) // 2) >= 3 * (1024 + 128)
    longest = 0.0
    for plane in range(4):
        owned = [0] * 16
        y = 126 / 2
        for n, w, h in rows:
            x = (side - n * w) / 2
            for port in range(16):
                center = 3 + port * 579 + 576 / 2
                count = 3 + int(n == 50 and port % 8 == plane)
                owned[port] += count
                for _ in range(count):
                    longest = max(longest, abs(x + w / 2 - center) + y + h / 2)
                    x += w
            assert x == (side + n * w) / 2
            y += h
        assert owned == [24 + int(p % 8 == plane) for p in range(16)]
        assert sum(owned) * 2 * 3 == 2316
    assert longest == 1645.5


def test_matched_density_and_common_price_corners() -> None:
    # #455 at 4b95cb1, 3 by 20 groups. Height alone exceeds 9360 µm above 78 sites.
    bank = 36e6 * 1232 / (2**20 * (0.55 / (16 / 36)))
    sides = []
    for h in range(2, 79):
        w = math.ceil(bank / (9 * h))
        corridor = 12 + math.ceil(6400 / (2 * h - 2))
        sides.append(3 * max(3 * (20 * w + corridor), 20 * 2 * h))
    assert min(sides) == 9360
    ours, peer = 9.270**2, (min(sides) / 1000) ** 2
    p = load_silicon(CASE / "prices.yaml")
    assert (p.bonded_sites(ours), p.bonded_sites(peer)) == (668, 655)
    assert (_price(ours), _price(peer)) == pytest.approx((397.61, 405.45), abs=0.005)
    assert _price(9.135**2) < _price(ours)  # asymmetric density reverses the comparison
    gaps = [
        _price(peer, wafer=w, test=t) - _price(ours, wafer=w, test=t)
        for w, t in product((8100, 10900), (5, 15))
    ]
    assert (min(gaps), max(gaps)) == pytest.approx((7.48, 8.21), abs=0.005)
    assert _price(ours, test=11.33) < _price(peer) < _price(ours, test=11.34)
    # Change the area-dependent idle load as well, keeping the remaining terms fixed.
    fixed = math.ceil(ours * 55 / 400 * 100) / 100 + 2.35
    m = machine.load(CASE / "machine.yaml").data
    rest = p.power_w(m) - p.static_w - 8 * 2.88 * 0.77 + fixed
    assert fixed == pytest.approx(14.17)
    assert [rest + 8 * b * 0.88 for b in (2.88, 3.072)] == pytest.approx([107.86168, 109.21336])
