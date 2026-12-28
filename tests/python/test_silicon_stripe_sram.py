"""Replay the four-plane SRAM trade-off, including placements outside the sizing grid."""

from __future__ import annotations

import json
import math
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "experiments/stripe_sram"
BOOK = LAB / "prices.yaml"
CFG = ROOT / "models/llama-3.1-70b/config.json"
PAGE = 4096
BANK = 1280 * 2048
AREA = 9.072**2
PEAK = 2 * 16 * 32 * 112 * 1.05e9
LINK = 15 * 12.6e9
STACK = 1590e9
FORMATS = json.dumps({"weight_format": "fp8", "compute_format": "bf16", "kv_format": "fp8"})
Row = dict[str, Any]


def _machine() -> Row:
    return machine.load(LAB / "machine.yaml").data


def _model(m: Row) -> _core.CostModel:
    return _core.CostModel.from_machine_json(str(CFG), json.dumps(m))


def _state(n: int) -> str:
    return json.dumps({"contexts": [float(n)] * 32})


def _best(m: Row, n: int = 4096) -> Row | None:
    raw = json.loads(_model(m).search(FORMATS, _state(n), m["device_count"], [1], "engine"))
    return dict(raw["best"]) if raw["best"] else None


def _resident(m: Row, n: int = 4096) -> Row:
    r = _best(m, n)
    assert r and r["step"]["feasible"] and r["step"]["realisable_engine"]
    plan = r["plan"]
    assert (plan["tp"], plan["dp"], plan["pp"], plan["groups_in_flight"]) == (8, 1, 1, 1)
    assert plan["placement"] == {
        "embedding": {"stacked_dram": 1.0},
        "lm_head": {"stacked_dram": 1.0},
    }
    assert set(r["step"]["capacity_used"]) == {"sram", "stacked_dram", "scratch"}
    assert r["step"]["capacity_used"]["scratch"] == 0
    return r


def _cost(area: float, layers: int = 4, wafer: float = 3275.23, independent: bool = False) -> float:
    radius = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * (radius**2 - math.sqrt(2) * radius))
    logic = (1 + 0.00009 * area) ** -10
    dram = 0.975 * (1 + 0.000058 * area) ** -10
    success = logic * dram ** (layers if independent else 1) * 0.95**layers * 0.99
    return 8 * (((9500 + layers * (wafer + 1000)) / sites + 10) / success + area * 0.025253)


def _pack(
    density: float = 0.299,
    via: int = 6,
    sites: int = 6400,
    shape: tuple[int, int, int, int, int] = (3, 3, 16, 8, 3),
) -> tuple[int, int, int, int, int]:
    """Minimize square side in micrometres within one fixed group arrangement."""
    nx, ny, cols, rows, ports = shape
    candidates = []
    for w in range(32, 193):
        h = math.ceil(2.5e6 / (128 * density * 9 * w))
        if max(w, h) > 2 * min(w, h):
            continue
        across = cols * w * 3 // (ports * via) - 1
        gap = math.ceil((math.ceil(sites / across) + 1) * via / 3)
        available = across * (gap * 3 // via - 1)
        assert available >= sites
        side = max(nx * cols * w, ny * (rows * h + gap)) * 3
        candidates.append((side, w, h, gap, available))
    return min(candidates)


def test_geometry_and_repacking() -> None:
    assert _pack() == (9072, 63, 116, 80, 6513)
    assert 63 * 116 * 9 >= 2.5e6 / (128 * 0.299)
    assert 16 * 63 == 8 * 116 + 80 == 1008
    assert (336 // 2 - 1) * (80 // 2 - 1) == 6513 >= 2 * (1024 + 128 + 2048)
    assert _pack(via=7)[0] == 9216
    assert _pack(sites=7680)[0] == 9198
    assert _pack(shape=(3, 8, 12, 4, 1)) == (9072, 84, 87, 28, 6539)
    assert _pack(shape=(5, 6, 10, 4, 1))[0] == 9300
    assert _pack(shape=(4, 8, 9, 4, 1))[0] == 9180
    assert _cost(9.300**2) == pytest.approx(596.19148)
    assert _cost(9.180**2) == pytest.approx(581.67639)


def test_density_and_yield_controls() -> None:
    def cost_at(density: float) -> float:
        return _cost((_pack(density)[0] / 1000) ** 2)

    host, five = _cost(8.784**2, 5), _cost(81, 5)
    assert (host, five) == pytest.approx((632.39363, 661.99638))
    assert cost_at(0.296) == pytest.approx(577.72791)
    assert cost_at(16 / 61.20) == pytest.approx(640.41769)
    assert cost_at(0.247) == pytest.approx(678.38223)
    assert cost_at(0.268) < host < cost_at(0.267)
    assert cost_at(0.252) < five < cost_at(0.251)
    assert _cost(AREA, wafer=4232) < host < _cost(AREA, wafer=4233)
    assert _cost(AREA, wafer=4682) < five < _cost(AREA, wafer=4683)
    assert _cost(AREA, independent=True) == pytest.approx(704.57469)


def _pairs() -> list[int]:
    """Map each group's physical pairs to three ports, in plane and pair order."""
    ports = []
    seen = set()
    longest = 0.0
    for q in range(256):
        plane, index = divmod(q, 64)
        port = q % 3
        # Consecutive columns of adjacent horizontal pairs assigned to each port.
        offset = 21 * port + int(plane % 3 < port)
        col, row = divmod(offset + index // 3, 8)
        assert 0 <= col < 8
        seen.add((plane, col, row))
        ports.append(port)
        for bank in (2 * col, 2 * col + 1):
            dx = abs((bank + 0.5) * 63 - (port + 0.5) * 336)
            dy = abs((row + 0.5) * 116 + (80 if row >= 4 else 0) - 504)
            longest = max(longest, (dx + dy) * 3)
    assert len(seen) == 256 and longest == 1999.5
    return ports


def _address(i: int) -> tuple[int, int]:
    """Port and pair ordinal for one of the 2304 page slots in a row."""
    heavy = i * 86 // 256
    if (i + 1) * 86 // 256 > heavy:
        return 3 * (heavy % 9), heavy // 9
    light = i - heavy
    return 3 * (light % 9) + 1 + (light // 9) % 2, light // 18


def _peak_load(sequence: list[int], pages: int) -> int:
    """Largest load on any port, over every start position of a contiguous read."""
    turns, rest = divmod(pages, len(sequence))
    load = Counter({k: turns * n for k, n in Counter(sequence).items()})
    load.update(sequence[:rest])
    high = max(load.values())
    for i, old in enumerate(sequence):
        new = sequence[(i + rest) % len(sequence)]
        load[old] -= 1
        load[new] += 1
        high = max(high, load[new])
    return high


def test_finite_reads_and_skew() -> None:
    balanced = [_address(i)[0] for i in range(2304)]
    cyclic = [3 * (i % 9) + (i // 9) % 3 for i in range(2304)]
    assert Counter(balanced) == Counter(cyclic)
    assert _peak_load(cyclic, 256) == 11
    assert _peak_load(balanced, 256) == 10
    # Per rank: two norms, Q and O, K and V, three MLP matrices per layer and one head.
    weights = Counter({2: 160, 2048: 160, 256: 160, 7168: 240, 32064: 1})
    pooled = weights + Counter({8192: 78, 6656: 1})
    separate = weights + Counter({256: 78 * 32, 208: 32})

    def delay(order: list[int], reads: Counter[int]) -> float:
        # One input table is stored but its row lookups are treated separately.
        assert sum(n * count for n, count in reads.items()) + 32064 == 2799040
        seconds = 0.0
        for n, count in reads.items():
            high = _peak_load(order, n)
            if order == balanced:
                assert high == math.ceil(n * 86 / 2304)
            seconds += count * PAGE * max(0, high / 59.375e9 - n / STACK)
        return seconds * 1e6

    assert delay(cyclic, pooled) == pytest.approx(59.728656)
    assert delay(cyclic, separate) == pytest.approx(304.557355)
    assert delay(balanced, pooled) == pytest.approx(26.753700)
    penalty = delay(balanced, separate)
    assert penalty == pytest.approx(102.568504)
    lookup = 32 * (100e-9 + 8192 / 59.375e9) * 1e6
    m = _machine()
    assert 1000 * _times(m)[1] + penalty + lookup < 10000
    slow = _derate(m, 0.95)
    assert 1000 * _times(slow)[1] + penalty / 0.95 > 10000


def test_balanced_stripes_and_last_page() -> None:
    ports = _pairs()
    assert Counter(ports) == {0: 86, 1: 85, 2: 85}
    for plane in range(4):
        counts = Counter(ports[64 * plane : 64 * (plane + 1)])
        assert counts[plane % 3] == 22 and sorted(counts.values()) == [21, 21, 22]
    assert {_address(i) for i in range(2304)} == {
        (3 * g + port, pair)
        for g in range(9)
        for port, count in Counter(ports).items()
        for pair in range(count)
    }
    assert _address(2303) == (24, 85)

    def loads(pages: int) -> Counter[int]:
        rows, tail = divmod(pages, 9 * 256)
        used: Counter[int] = Counter()
        for i in range(9 * 256):
            used[_address(i)[0]] += rows + int(i < tail)
        return used

    limit = loads(9 * 256 * 1216)
    assert Counter(limit.values()) == {104576: 9, 103360: 18}
    used = loads(2799040)
    assert Counter(used.values()) == {104478: 9, 103264: 4, 103263: 14}
    assert used <= loads(2801600) <= limit
    assert not loads(2801665) <= limit
    per_port = 0.95 * 1e12 / 16
    assert STACK <= 9 * 256 / max(Counter(ports).values()) * per_port < STACK + 1e9
    assert 104 < 21 * PAGE * (1e9 / per_port - 1 / 64) < 105


def test_bill_and_scratch() -> None:
    p, m = load_silicon(BOOK), _machine()
    assert p.stacked_layers(m) == pytest.approx((4, 1152 * BANK))
    assert [t["capacity_bytes"] for t in m["device"]["tiers"]] == [
        40 * 2**20,
        4 * 2**20,
        4608 * BANK,
    ]
    assert [t["kind"] for t in m["device"]["tiers"]] == ["sram", "sram", "stacked_dram"]
    assert not m.get("shared_nodes") and not m["capabilities"]["decode_from_host"]
    assert [t["read_bytes_per_s"] for t in m["device"]["paths"]] == [4e12, STACK]
    assert [t["bytes_per_s"] for t in m["topology"]] == [LINK, 12e9]
    assert m["device"]["compute"]["peak_flops_per_s"] == {"bf16": PEAK}
    assert p.area_mm2(m) == pytest.approx(
        {
            "fixed": 2 * (800 / 16 - 45.43),
            "sram": 44 * 2**20 * 0.274e-6,
            "compute": PEAK * 318.84e-15,
            "memory_interface": 2 * 5,
            "links": 16 * 0.63,
        }
    )
    assert AREA - sum(p.area_mm2(m).values()) == pytest.approx(2.044073728)
    assert p.bonded_sites(AREA) == 698
    assert p.cost(m) == pytest.approx(_cost(AREA))
    assert p.excluded(m) is None and p.breakdown(m)["chiplets"] == 1
    static = math.ceil(AREA * 55 / 400 * 100) / 100
    link_energy = math.ceil(100 * 16 * 0.69 / (0.201 * 8)) / 100
    watts = static + PEAK * 0.204e-12 + 8 * (1.59 * 0.77 + 4 * 0.219 + 0.201 * link_energy)
    assert p.power_w(m) == pytest.approx(watts)
    assert p.power_cap_w == 82.30 and watts < p.power_cap_w
    assert 25 + watts * 60 / AREA < 85
    width = 16 * 112
    edge, psum = width + 2 * 32 * 2, 32 * width * 4
    assert width * 1.05e9 * 0.70 < STACK
    assert 2 * (edge + psum / 1024) * 1.05e9 * 0.70 < 4e12
    residual, shard = 32 * 8192 * 2, 32 * 128256 * 2 // 8
    tiles = 2 * (128 * edge + psum) + residual + 2 * 65536 + 32 * 8192
    assert max(tiles, 2 * shard + residual) < 0.95 * 4 * 2**20 < 8 * shard


def test_logic_overhead_at_fixed_service_rates() -> None:
    parts = load_silicon(BOOK).area_mm2(_machine())
    logic = sum(parts.values())

    def total(extra: float) -> float:
        return _cost(max(AREA, logic + extra))

    assert total(2) == pytest.approx(_cost(AREA))
    assert total(3) == pytest.approx(575.42594)
    assert total(0.20 * parts["sram"]) == pytest.approx(572.38860)
    assert total(11) < _cost(8.784**2, 5) < total(12)


def test_grid_including_pruned_points() -> None:
    grid = json.loads((LAB / "grid.json").read_bytes())
    m, book = _machine(), load_silicon(BOOK)
    assert not grid["warnings"] and grid["prices_sha256"] == book.sha256
    assert grid["params"] == ["level.card.devices", "peak.bf16"]
    assert grid["grids"] == [[2, 4, 8], [2 * 16 * 32 * w * 1.05e9 for w in range(80, 129, 8)]]
    visited = {tuple(p["values"]): p for p in grid["points"]}
    assert grid["grid_size"] == 21 and len(visited) == grid["evaluated"] == len(grid["points"])
    feasible = []
    for count, peak in product(*grid["grids"]):
        d = sizing.vary(sizing.vary(m, "level.card.devices", count), "peak.bf16", peak)
        assert book.excluded(d) is None
        cost = book.cost(d)
        result = _best(d)
        assert (result is not None) == (count == 8)
        time = result["step"]["tpot"] if result else None
        point = visited.pop((count, peak), None)
        if point:
            assert point["cost"] == pytest.approx(cost) and point["excluded"] is None
            if time is None:
                assert point["tpot_s"] is None
            else:
                assert point["tpot_s"] == pytest.approx(time)
        if time is not None and time <= 0.010:
            feasible.append((cost, time, count, peak))
    assert not visited and len(feasible) == 3
    (target,) = grid["results"]
    best = target["best"]
    assert target["tpot_target_s"] == 0.010
    assert best["excluded"] is None and best["values"] == [8, PEAK]
    assert min(feasible) == pytest.approx((best["cost"], best["tpot_s"], 8, PEAK))
    assert best["cost"] == pytest.approx(_cost(AREA))
    assert best["tpot_s"] == pytest.approx(_resident(m)["step"]["tpot"])


def test_round_kv_to_whole_pages() -> None:
    m = _machine()
    model = _model(m)
    auto = _resident(m)
    used = auto["step"]["capacity_used"]
    assert sum(used.values()) == pytest.approx(11504713728)
    assert 2801664 - math.ceil(used["stacked_dram"] / PAGE) == 2623
    for n in (4096, 4112, 4113, 4128):
        plan = deepcopy(auto["plan"])
        for layer, tokens in enumerate((4096, 768)):
            fraction = tokens / n
            plan["layer_placement"][str(layer)]["kv"] = (
                {"sram": 1.0} if fraction == 1 else {"sram": fraction, "stacked_dram": 1 - fraction}
            )
        raw = json.dumps(plan)
        fixed = json.loads(model.step(raw, _state(n)))
        assert fixed["capacity_used"]["sram"] == 9728 * PAGE
        assert fixed["capacity_limit"]["stacked_dram"] == 2801664 * PAGE
        spare = 2801664 - fixed["capacity_used"]["stacked_dram"] / PAGE
        assert spare == 2624 - (n - 4096) * 160
        assert fixed["feasible"] == (n <= 4112)
        if n == 4096:
            assert fixed["tpot"] == pytest.approx(auto["step"]["tpot"])
            sampled = json.loads(model.sampled_step(raw, _state(n), 0))
            short = sampled["capacity_used"]["stacked_dram"] - 2801664 * PAGE
            assert not sampled["feasible"] and short == 2 * 128256 * 8192 / 8 - 2624 * PAGE
    assert _resident(m, 4112)["step"]["tpot"] < 0.010
    overflow = _best(m, 4113)
    assert overflow and overflow["plan"]["tp"] == 4 and overflow["step"]["tpot"] > 0.010
    assert _best(m, 4114) is None
    assert _best(sizing.vary(m, "tier.sram.capacity_bytes", 28 * 2**20)) is None
    slow = _best(sizing.vary(m, "tier.sram.capacity_bytes", 29 * 2**20))
    assert slow and slow["step"]["tpot"] > 0.010
    assert _resident(sizing.vary(m, "tier.sram.capacity_bytes", 30 * 2**20))["step"]["tpot"] < 0.010


def _times(m: Row) -> tuple[float, float]:
    r = _resident(m)
    step = r["step"]
    link = m["topology"][0]["bytes_per_s"]
    hop = m["topology"][0]["hop_ns"] * 1e-9
    assert hop == pytest.approx(200e-9)
    assert step["t_cpu"] == pytest.approx(0.0005 + 32 * 0.000005)
    reduce = 14 * (hop + 32 * 8192 * 2 / 8 / link)
    assert sum(layer["t_sync"] for layer in step["layers"]) == pytest.approx(160 * reduce)
    # step uses FP8 tables. Add only the vocabulary collectives from vocab_sync.
    gather = 7 * (hop + 32 * 128256 * 2 / 8 / link)
    return step["tpot"] * 1000, (step["tpot"] + reduce + gather) * 1000


def test_two_wider_layouts_and_a_narrow_miss() -> None:
    m = _machine()
    # These are timing controls. Price the complete controllers and lanes separately.
    first = sizing.vary(m, "tier.sram.capacity_bytes", 32 * 2**20)
    first = sizing.vary(first, "tier.stacked_dram.read_bytes_per_s", 24 * 59.375e9)
    first = sizing.vary(first, "peak.bf16", 2 * 16 * 32 * 104 * 1.05e9)
    first = sizing.vary(first, "level.card.bytes_per_s", 24 * 12.6e9)
    assert _times(first) == pytest.approx((9.975620, 10.006605))
    alternative = sizing.vary(first, "level.card.bytes_per_s", 26 * 12.6e9)
    assert _times(alternative) == pytest.approx((9.938278, 9.967203))
    narrow_logic = 9.14 + 10 + 36 * 2**20 * 0.274e-6 + 111.8208e12 * 318.84e-15
    assert 0 < AREA - narrow_logic - 27 * 0.63 < 0.16
    for ports, banks, mib in ((30, 40, 8), (32, 36, 40)):
        wider = sizing.vary(m, "tier.stacked_dram.capacity_bytes", ports * banks * 4 * BANK)
        wider = sizing.vary(wider, "tier.sram.capacity_bytes", mib * 2**20)
        wider = sizing.vary(wider, "tier.stacked_dram.read_bytes_per_s", ports * 59.375e9)
        assert _times(wider) == pytest.approx((9.475147, 9.522203))


def _derate(m: Row, factor: float) -> Row:
    d = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", STACK * factor)
    d = sizing.vary(d, "level.card.bytes_per_s", LINK * factor)
    return sizing.vary(d, "peak.bf16", PEAK * factor)


def test_rate_and_placement_limits() -> None:
    m = _machine()
    assert _times(m) == pytest.approx((9.475147, 9.522203))
    fixed = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 1550e9)
    assert _times(fixed) == pytest.approx((9.619662, 9.666718))
    below = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 1475e9)
    assert _times(below) == pytest.approx((9.987148, 10.034204))
    assert _times(sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 1500e9))[1] < 10
    weak = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 12.77e9 * AREA)
    assert _times(weak)[0] == pytest.approx(13.076437)
    for f, expected in [(0.95, (9.894470, 9.943782)), (0.90, (10.360385, 10.412203))]:
        assert _times(_derate(m, f)) == pytest.approx(expected)
    m["device"]["compute"]["efficiency"]["decode"] = 0.65
    assert _times(m) == pytest.approx((9.982531, 10.029587))
