"""Audit the 28-port companion to the four-plane stripe study."""

from __future__ import annotations

import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "experiments/stripe_sram/burst"
CFG = ROOT / "models/llama-3.1-70b/config.json"
FORMATS = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
AREA = 8.470**2
PAGE = 4096
ROWS = 1216
PORTS = 28
BUS = 0.95 * 1e12 / 16
STACK = PORTS * BUS
LINK = 13 * 12.6e9
PEAK = 2 * 16 * 32 * 120 * 1.05e9
COMMON = 82 * PORTS * ROWS
TAIL = 14 * ROWS
Row = dict[str, Any]


def _machine() -> Row:
    return machine.load(LAB / "machine.yaml").data


def _model(m: Row) -> _core.CostModel:
    return _core.CostModel.from_machine_json(str(CFG), json.dumps(m))


def _state(n: int = 4096) -> str:
    return json.dumps({"contexts": [float(n)] * 32})


def _best(m: Row, n: int = 4096) -> Row | None:
    raw = json.loads(_model(m).search(FORMATS, _state(n), m["device_count"], [1], "engine"))
    return dict(raw["best"]) if raw["best"] else None


def _cost(area: float, wafer: float = 4988, *, independent: bool = False) -> float:
    r = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * (r**2 - math.sqrt(2) * r))
    logic = (1 + 0.00009 * area) ** -10
    dram = 0.975 * (1 + 0.00008 * area) ** -10
    success = logic * dram ** (3 if independent else 1) * 0.95**3 * 0.99
    return 8 * (((9500 + 3 * (wafer + 1000)) / sites + 10) / success + area * 0.025253)


def _pack(
    keep: float = 1, pitch: int = 6, sites: int = 3584, bank: float = 36e6 * 2.5 / 2048
) -> tuple[int, int, int, int, int]:
    """Whole micrometres. Reserve one row and column of via sites at each port."""
    choices = []
    for w in range(160, 321):
        h = math.ceil(bank / (keep * w))
        if max(h, w) > 2 * min(h, w):
            continue
        across = 5 * w // pitch - 1
        gap = (math.ceil(sites / across) + 1) * pitch
        choices.append((max(35 * w, 4 * (11 * h + gap)), w, h, gap, across * (gap // pitch - 1)))
    return min(choices)


def test_repack_and_price_frontier() -> None:
    assert _pack() == (8470, 242, 182, 114, 3600)
    assert 242 * 182 >= 36e6 * 2.5 / 2048
    assert 3600 >= 3 * 1024 + 128 + 384
    assert 4 * (11 * 182 + 114) == 8464 < 7 * 5 * 242 == 8470
    assert _pack(pitch=7)[0] == 8575 and _pack(sites=6400)[0] == 8645
    assert _pack(bank=20e6 / 446.67)[0] == 8552
    assert _cost(8.552**2) == pytest.approx(505.57, abs=0.005)
    for keep, side, prices in [
        (1.00, 8470, (455.66, 496.56, 537.45)),
        (0.95, 8684, (476.64, 519.94, 563.25)),
        (0.90, 8925, (501.41, 547.57, 593.72)),
        (0.85, 9170, (527.51, 576.67, 625.82)),
    ]:
        assert _pack(keep)[0] == side
        row = [_cost((side / 1000) ** 2, w) for w in (3984, 4988, 5992)]
        assert row == pytest.approx(prices, abs=0.005)
    comparison = _cost(8.91**2)
    assert comparison == pytest.approx(545.531943)
    assert _cost(AREA, 6190) < comparison < _cost(AREA, 6191)
    assert _cost(AREA, independent=True) == pytest.approx(583.090299)


def _banks(port: int, ordinal: int) -> tuple[int, int, int, int]:
    """Tile pair, plane and two local bank numbers (0..109). Row zero faces the seam."""
    group, side = divmod(port, 2)
    if ordinal >= 81:
        return group, side if ordinal == 81 else 2, 2, 57
    plane, pair = divmod(ordinal, 27)
    if pair < 22:
        row, edge = divmod(pair, 2)
        left = side * 55 + 5 * row + 3 * edge
        return group, plane, left, left + 1
    left = side * 55 + 5 * (1 + 2 * (pair - 22)) + 2
    return group, plane, left, left + 5


def test_bijection_and_wiring() -> None:
    # Each physical pair occurs exactly once. Rows are a separate Cartesian factor.
    seen = set()
    longest = 0
    for port in range(PORTS):
        for ordinal in range(82 + int(port % 2 == 0)):
            group, plane, a, b = _banks(port, ordinal)
            for bank in (a, b):
                seen.add((group, plane, bank))
                side, tile_bank = divmod(bank, 55)
                row, col = divmod(tile_bank, 5)
                y = 91 + 182 * row + (114 if row >= 5 else 0)
                dy = abs(967 - y) if side == port % 2 else 967 + y
                longest = max(longest, 242 * abs(col - 2) + dy)
    assert seen == set(product(range(14), range(3), range(110)))
    assert longest == 1542
    assert ROWS == 1280 * 95 // 100
    assert COMMON == 2791936 and TAIL == 17024
    assert COMMON + TAIL == 1540 * 3 * ROWS // 2
    # Bulk page p: port p%28, ordinal (p//28)%82, row p//(28*82).
    # Extra page q: port 2*(q%14), ordinal 82, row q//14.
    assert divmod(COMMON - 1, 28 * 82) == (1215, 2295)
    assert divmod(TAIL - 1, 14) == (1215, 13)


def test_whole_pages_and_the_next_token() -> None:
    m = _machine()
    r = _best(m)
    assert r and r["step"]["feasible"] and r["step"]["realisable_engine"]
    assert r["plan"]["placement"] == {
        "embedding": {"stacked_dram": 1.0},
        "lm_head": {"stacked_dram": 1.0},
    }
    table = 128256 * 8192 // 8 // PAGE
    assert table == 32064 and table - TAIL == 15040
    used = r["step"]["capacity_used"]
    assert used == {"scratch": 0, "stacked_dram": 2808768 * PAGE}
    assert COMMON - (used["stacked_dram"] // PAGE - TAIL) == 192
    model, plan = _model(m), json.dumps(r["plan"])
    for n in (4096, 4097, 4098):
        fixed = json.loads(model.step(plan, _state(n)))
        spare = fixed["capacity_limit"]["stacked_dram"] - fixed["capacity_used"]["stacked_dram"]
        assert spare == (192 - (n - 4096) * 160) * PAGE
        assert fixed["feasible"] == (n < 4098)
    # One token per request packs into two pages per layer, but separate new pages do not fit.
    assert 80 * 32 * 256 == 160 * PAGE < 192 * PAGE < 80 * 32 * PAGE
    overflow = _best(m, 4098)
    assert overflow and (overflow["plan"]["tp"], overflow["plan"]["pp"]) == (4, 2)
    assert overflow["step"]["tpot"] > 0.016
    scale_bytes = 80 * (26112 * PAGE // (128 * 128)) * 4
    assert scale_bytes == 510 * PAGE > (COMMON + TAIL) * PAGE - used["stacked_dram"]
    sampled = json.loads(model.sampled_step(plan, _state(), 0))
    assert not sampled["feasible"]
    excess = sampled["capacity_used"]["stacked_dram"] - (COMMON + TAIL) * PAGE
    assert excess == (2 * table - 192) * PAGE == 261881856


def test_trade_eight_columns_for_sixteen_more_positions() -> None:
    # Fixed FP8 plan, no capacity from the scratchpad. Put 1216 whole embedding rows in SRAM.
    m = _machine()
    original = _best(m)
    assert original is not None
    plan = original["plan"]
    m = sizing.vary(m, "peak.bf16", 2 * 16 * 32 * 112 * 1.05e9)
    scratch = m["device"]["tiers"][0]
    m["device"]["tiers"].insert(
        0, {**scratch, "name": "sram", "uses": ["weights"], "capacity_bytes": 10 * 2**20}
    )
    p = load_silicon(LAB / "prices.yaml")
    assert sum(p.area_mm2(m).values()) == pytest.approx(70.377816)
    assert p.cost(m) == pytest.approx(_cost(AREA)) and p.excluded(m) is None
    model = _model(m)
    # Release the last 1216 rows of the common part only, keeping the cold tail intact.
    first = 655360 + 2121344 + (32064 - TAIL - 2432)
    block = {first + layer * 32 + request for layer in range(80) for request in range(32)}
    assert min(block) == 2789312 and max(block) == COMMON - 65 and len(block) == 2560
    assert 2 * len(block) - (COMMON - first) == 2496
    share = 2432 / 32064
    plan["placement"]["embedding"] = {"stacked_dram": 1 - share, "sram": share}
    for n in (4096, 4112, 4113):
        fixed = json.loads(model.step(json.dumps(plan), _state(n)))
        assert fixed["capacity_used"]["sram"] == 2432 * PAGE == fixed["capacity_limit"]["sram"]
        assert fixed["capacity_used"]["scratch"] == 0
        free = fixed["capacity_limit"]["stacked_dram"] - fixed["capacity_used"]["stacked_dram"]
        assert free == (2624 - 160 * (n - 4096)) * PAGE
        assert fixed["feasible"] == (n <= 4112)
        if n == 4112:
            assert fixed["realisable_engine"] and fixed["tpot"] == pytest.approx(0.00959696464)


def _loss(batch: int, kv_pages: int = 256) -> float:
    """Excess port service over uniform byte time, in microseconds, for contiguous pages."""
    # Two norms, Q and O, K and V, three MLP matrices per layer and one output table.
    reads = Counter({2: 160, 2048: 160, 256: 160, 7168: 240, 32064: 1})
    for first in range(0, 32, batch):
        reads[kv_pages * min(32 - first, batch)] += 80
    assert sum(p * count for p, count in reads.items()) == 2121344 + 80 * 32 * kv_pages
    extra = 0
    for pages, count in reads.items():
        sweeps, tail = divmod(pages, PORTS)
        for start in range(PORTS):
            loads = Counter((start + i) % PORTS for i in range(tail))
            peak = sweeps + max(loads.values(), default=0)
            assert peak == math.ceil(pages / PORTS)
        extra += (PORTS * math.ceil(pages / PORTS) - pages) * count
    return extra * PAGE / STACK * 1e6


def test_seven_requests_fill_the_bus_without_an_eighth() -> None:
    # A 256-page span contains nine sweeps plus four pages. Any seam is a legal start.
    for first in range(PORTS):
        tails = Counter((first + 256 * i + j) % PORTS for i in range(7) for j in range(4))
        assert tails == dict.fromkeys(range(PORTS), 1)
    # Best sum of maxima over all partitions into consecutive whole-request groups.
    for limit in range(1, 33):
        best = [0]
        for size in range(1, 33):
            best.append(
                min(
                    best[size - k] + math.ceil(k * 256 / PORTS)
                    for k in range(1, min(size, limit) + 1)
                )
            )
        assert (best[-1] == 293) == (limit >= 7)
    assert (7 * 256) // PORTS < COMMON // (PORTS * ROWS)
    assert _loss(1) == pytest.approx(180.603419)
    assert _loss(4) == pytest.approx(48.151714)
    assert _loss(7) == _loss(32) == pytest.approx(31.595251)
    # A common starting phase, e.g. independently aligned request buffers, defeats pooling.
    assert 32 * math.ceil(256 / PORTS) == 320 > math.ceil(8192 / PORTS)


def _timing(factor: float = 1.0, bw: float = STACK) -> tuple[float, float]:
    m = sizing.vary(_machine(), "tier.stacked_dram.read_bytes_per_s", bw * factor)
    m = sizing.vary(m, "level.card.bytes_per_s", LINK * factor)
    m = sizing.vary(m, "peak.bf16", PEAK * factor)
    r = _best(m)
    assert r and r["plan"]["tp"] == 8
    step = r["step"]
    reduce = 14 * (200e-9 + 65536 / (LINK * factor))
    gather = 7 * (200e-9 + 1026048 / (LINK * factor))
    assert sum(layer["t_sync"] for layer in step["layers"]) == pytest.approx(160 * reduce)
    assert step["t_cpu"] == pytest.approx(0.000660)
    return step["tpot"] * 1000, (step["tpot"] + reduce + gather) * 1000


def test_rate_and_access_controls() -> None:
    assert _timing() == pytest.approx((9.267417, 9.321067))
    assert _timing(0.95) == pytest.approx((9.675386, 9.731638))
    assert _timing(0.90) == pytest.approx((10.128686, 10.187829))
    assert _timing(bw=STACK * 165 / (2 * 83))[0] == pytest.approx(9.308400)
    assert _timing(bw=12.77e9 * AREA)[0] == pytest.approx(14.826793)
    assert _timing(bw=1500e9)[0] < 10 < _timing(bw=1500e9)[1]
    for f, pooled, separate in [(1.0, 9.360277, 9.509285), (0.95, 9.772744, 9.929595)]:
        lookup = 32 * (100e-9 + 8192 / (BUS * f))
        base = _timing(f)[1] + 1000 * lookup
        assert base + _loss(7) / (1000 * f) == pytest.approx(pooled)
        assert base + _loss(1) / (1000 * f) == pytest.approx(separate)


def _separate_ms(step: Row, peak: float, n: int) -> float:
    """Keep one stack latency per layer but forbid prefetch between the two phases."""
    matrix = (2 * 2048 + 2 * 256 + 3 * 7168) * PAGE
    weights = (matrix + 4 * PAGE) / STACK
    kv = 32 * n * 256 / STACK
    gemm = 2 * 32 * matrix / (peak * 0.70)
    attention = 4 * 32 * n * 8192 / (8 * peak * 0.60)
    split = max(weights, gemm) + max(kv, attention) + 100e-9
    assert len(step["layers"]) == 80
    delta = 0.0
    for layer in step["layers"]:
        assert layer["t_comp"] == pytest.approx(gemm + attention)
        assert layer["t_read"] == pytest.approx(weights + kv + 100e-9)
        delta += split - max(layer["t_comp"], layer["t_read"])
    lookup = 32 * (100e-9 + 8192 / BUS)
    communication = (14 * 65536 + 7 * 1026048) / LINK + 21 * 200e-9
    return float(1000 * (step["tpot"] + delta + communication + lookup))


def test_separate_projection_and_attention_phases() -> None:
    p = load_silicon(LAB / "prices.yaml")
    for cols, cost, pooled, separate in [
        (120, 496.558333, 10.275988, 10.424996),
        (136, 521.839355, 9.551722, 9.700730),
    ]:
        peak = 2 * 16 * 32 * cols * 1.05e9
        m = sizing.vary(_machine(), "peak.bf16", peak)
        r = _best(m)
        assert r and r["plan"]["tp"] == 8 and p.cost(m) == pytest.approx(cost)
        base = _separate_ms(r["step"], peak, 4096)
        assert base + _loss(7) / 1000 == pytest.approx(pooled)
        assert base + _loss(1) / 1000 == pytest.approx(separate)


def test_combined_stress_with_block_scales() -> None:
    # A separate, off-grid sensitivity. Preallocate 257 consecutive KV pages per request.
    m = _machine()
    original = _best(m)
    assert original is not None
    plan = original["plan"]
    peak = 2 * 16 * 32 * 132 * 1.05e9
    m = sizing.vary(m, "peak.bf16", peak)
    tiers = m["device"]["tiers"]
    tiers.insert(0, {**tiers[0], "name": "sram", "uses": ["weights"], "capacity_bytes": 12 * 2**20})
    moved = 2 * math.floor(0.95 * 12 * 2**20 / 8192)
    plan["placement"]["embedding"] = {"stacked_dram": 1 - moved / 32064, "sram": moved / 32064}
    step = json.loads(_model(m).step(json.dumps(plan), _state(4112)))
    assert step["feasible"] and step["realisable_engine"]
    assert step["capacity_used"]["sram"] == moved * PAGE and moved == 2918
    assert step["tpot"] == pytest.approx(0.009265264)
    common = 80 * 32 * 257 + 2121344 + (15040 - moved)
    assert step["capacity_used"]["stacked_dram"] == (common + TAIL) * PAGE
    # The model does not account for these scale bytes. Add traffic and storage here.
    per_layer = 106954752 // (128 * 128) * 4
    assert COMMON - common - 80 * per_layer // PAGE == 40
    for i in range(80):
        pages = math.ceil((i + 1) * per_layer / PAGE) - i * per_layer // PAGE
        assert 1 <= pages <= min(8, PORTS)
    scale_ms = 80 * (100e-9 + PAGE / BUS) * 1000
    total = _separate_ms(step, peak, 4112) + _loss(1, 257) / 1000 + scale_ms
    assert total == pytest.approx(9.878855)
    p = load_silicon(LAB / "prices.yaml")
    logic = sum(p.area_mm2(m).values())
    side = math.ceil(math.sqrt(logic + 1) * 100) / 100
    assert p.cost(m) == pytest.approx(535.333826) and p.excluded(m) is None
    assert side == 8.88 and _cost(side**2) == pytest.approx(542.080497)
    static = math.ceil(side**2 * 55 / 400 * 100) / 100
    assert p.power_w(m) - 9.87 + static < side**2


def test_capacity_power_and_footprint() -> None:
    m, p = _machine(), load_silicon(LAB / "prices.yaml")
    scratch, dram = m["device"]["tiers"]
    assert scratch["kind"] == "sram" and scratch["uses"] == ["scratch"]
    assert scratch["capacity_bytes"] == 4 * 2**20
    assert dram["kind"] == "stacked_dram" and set(dram["uses"]) == {"kv", "weights"}
    assert dram["capacity_bytes"] == 1540 * 3 * 1280 * 2048
    assert p.stacked_layers(m) == pytest.approx((3, 1540 * 1280 * 2048))
    assert not m["capabilities"]["decode_from_host"] and not m.get("shared_nodes")
    assert [t["read_bytes_per_s"] for t in m["device"]["paths"]] == [4e12, STACK]
    assert [t["bytes_per_s"] for t in m["topology"]] == [LINK, 12e9]
    assert m["device"]["compute"]["peak_flops_per_s"] == {"bf16": PEAK}
    assert p.area_mm2(m) == pytest.approx(
        {
            "fixed": 2 * (800 / 16 - 45.43),
            "sram": 4 * 2**20 * 0.274e-6,
            "compute": PEAK * 318.84e-15,
            "memory_interface": 10,
            "links": 14 * 0.63,
        }
    )
    logic = sum(p.area_mm2(m).values())
    assert AREA - logic == pytest.approx(1.493648544)
    assert _cost(logic + 9) < _cost(8.91**2) < _cost(logic + 10)
    assert p.bonded_sites(AREA) == 804 and p.breakdown(m)["chiplets"] == 1
    assert p.cost(m) == pytest.approx(_cost(AREA))
    static = math.ceil(AREA * 55 / 400 * 100) / 100
    energy = math.ceil(100 * 14 * 0.69 / (0.1758 * 8)) / 100
    watts = static + PEAK * 0.204e-12 + 8 * (1.6625 * 0.77 + 4 * 0.219 + 0.1758 * energy)
    assert p.power_w(m) == pytest.approx(watts)
    assert p.power_cap_w == 71.74
    assert watts < p.power_cap_w
    width = 16 * 120
    edge, psum = width + 2 * 32 * 2, 32 * width * 4
    assert width * 1.05e9 * 0.70 < STACK
    assert 2 * (edge + psum / 1024) * 1.05e9 * 0.70 < 4e12
    residual, shard = 32 * 8192 * 2, 32 * 128256 * 2 // 8
    tiles = 2 * (128 * edge + psum) + residual + 2 * 65536 + 32 * 8192
    assert max(tiles, 2 * shard + residual) < 0.95 * scratch["capacity_bytes"] < 8 * shard


def test_grid_including_skipped_points() -> None:
    m, p = _machine(), load_silicon(LAB / "prices.yaml")
    grid = json.loads((LAB / "grid.json").read_bytes())
    assert grid["prices_sha256"] == p.sha256 and not grid["warnings"]
    assert grid["params"] == ["level.card.devices", "peak.bf16"]
    assert grid["grids"] == [[2, 4, 8], [2 * 16 * 32 * w * 1.05e9 for w in range(72, 153, 16)]]
    visited = {tuple(t["values"]): t for t in grid["points"]}
    assert len(visited) == grid["evaluated"] == len(grid["points"]) == 9
    winning = visited[(8, PEAK)]
    assert grid["grid_size"] == 18
    feasible = []
    for count, peak in product(*grid["grids"]):
        d = sizing.vary(sizing.vary(m, "level.card.devices", count), "peak.bf16", peak)
        assert p.excluded(d) is None
        res = _best(d)
        assert (res is not None) == (count == 8)
        cost = p.cost(d)
        t = res["step"]["tpot"] if res else None
        point = visited.pop((count, peak), None)
        if point:
            assert point["cost"] == pytest.approx(cost) and point["excluded"] is None
            if t is None:
                assert point["tpot_s"] is None
            else:
                assert point["tpot_s"] == pytest.approx(t)
        if t is not None and t <= 0.010:
            feasible.append((cost, t, count, peak))
    assert not visited and len(feasible) == 3
    (target,) = grid["results"]
    best = target["best"]
    assert target["tpot_target_s"] == 0.010 and best["excluded"] is None
    assert best == winning and best["values"] == [8, PEAK]
    assert best["bottleneck"] == "read:stack"
    assert best["split"] == {
        "tp": 8,
        "dp": 1,
        "pp": 1,
        "groups_in_flight": 1,
        "expert_parallel": False,
    }
    assert min(feasible) == pytest.approx((best["cost"], best["tpot_s"], 8, PEAK))
    assert best["cost"] == pytest.approx(_cost(AREA))
