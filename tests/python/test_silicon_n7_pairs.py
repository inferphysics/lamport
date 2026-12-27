"""Independent geometry, cost and engine checks for the paired-channel experiment."""

from __future__ import annotations

import json
import math
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "experiments/paired_banks"
BOOK = ROOT / "silicon/n7-pairs.yaml"
GRID = LAB / "grid.json"
RING_GRID = LAB / "ring-grid.json"
RING_BOOK = LAB / "ring-prices.yaml"
RING_MACHINE = LAB / "ring-memory.yaml"
RING_AREA = 660 * 800 / 8192
CONFIG = ROOT / "models/llama-3.1-70b/config.json"
BANK = 1280 * 2048
PAGE = 4096
PORTS, DEPTH = 28, 165
FOOTPRINT = 770 * 800 / 8192
FORMATS = json.dumps(dict(weight_format="fp8", kv_format="fp8", compute_format="bf16"))
Row = dict[str, Any]


def _grid(path: Path = GRID) -> Row:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _point(values: list[float] | tuple[float, ...], *, ring: bool = False) -> Row:
    m = machine.load(RING_MACHINE if ring else LAB / "fixed-memory.yaml").data
    for key, value in zip(_grid(RING_GRID if ring else GRID)["params"], values, strict=True):
        m = sizing.vary(m, key, value)
    return m


def _winner() -> Row:
    return _point(_grid()["results"][0]["best"]["values"])


def _step(m: Row, context: int = 4096) -> Row | None:
    cm = _core.CostModel.from_machine_json(str(CONFIG), json.dumps(m))
    env = json.dumps({"contexts": [float(context)] * 32})
    best = json.loads(cm.search(FORMATS, env, m["device_count"], [1], "engine"))["best"]
    if not best:
        return None
    step = best["step"]
    assert step["feasible"] and step["realisable_engine"]
    return dict(step)


def _physical(port: int, bank: int) -> tuple[int, int, int]:
    """Within each tile the two ports count inwards from opposite corners."""
    pair, side = divmod(port, 2)
    slab, offset = divmod(bank, 55)
    first = 28 - side
    odd = int(offset >= first)
    within = offset - odd * first
    cell = within if side == 0 else 54 - within
    return (slab * 2 + odd, pair % 7 * 5 + cell % 5, pair // 7 * 11 + cell // 5)


def _logical(layer: int, x: int, y: int) -> tuple[int, int]:
    cell = (y % 11) * 5 + x % 5
    side = int(cell >= 28 - layer % 2)
    index = cell if side == 0 else 54 - cell
    return 2 * (y // 11 * 7 + x // 5) + side, layer // 2 * 55 + layer % 2 * (28 - side) + index


def test_bank_pairs_cover_the_whole_stack() -> None:
    cells = set()
    for port, bank in product(range(PORTS), range(DEPTH)):
        site = _physical(port, bank)
        assert _logical(*site) == (port, bank)
        cells.add(site)
    assert cells == set(product(range(6), range(35), range(22)))
    assert PORTS * DEPTH * BANK == 12_111_052_800


def test_page_stripes_stop_before_reserved_rows() -> None:
    # A stripe is one pair of physical rows in each bank. Only the last
    # stripe of the scored plan is partial. Check both ends of every bank.
    stripe = PORTS * DEPTH
    pairs = BANK // PAGE
    usable = pairs * 95 // 100
    assert (pairs, usable) == (640, 608)
    pages = 11_504_713_728 // PAGE
    full, tail = divmod(pages, stripe)
    assert (full, tail) == (607, stripe - 192)
    counts = [0] * PORTS
    for offset in range(stripe):
        bank, port = divmod(offset, PORTS)
        site = _physical(port, bank)
        owner, index = _logical(*site)
        count = full + int(offset < tail)
        counts[owner] += count
        for pair in (0, count - 1, count):
            page = (pair * DEPTH + index) * PORTS + owner
            assert page == pair * stripe + offset
            assert (page < pages) == (pair < count)
        assert 2 * count <= 2 * usable < 1280
    assert counts == [100_314] * 4 + [100_313] * 24


def test_reserve_and_spill() -> None:
    m = _winner()
    hit, one, two = (_step(m, n) for n in (4096, 4097, 4098))
    assert hit and one and two
    assert hit["capacity_used"] == {"sram": 0, "host": 0, "stacked_dram": 11_504_713_728}
    assert one["capacity_used"]["host"] == 0
    assert two["capacity_used"]["host"] == 131_334_144
    pages = math.ceil(hit["capacity_used"]["stacked_dram"] / PAGE)
    reserved = DEPTH * (BANK // PAGE) * 95 // 100
    assert reserved * PORTS - pages == 192
    used, extra = divmod(pages, PORTS)
    assert (reserved - used, extra) == (7, 4)
    assert 32 * 80 * 2 * 8 * 128 // 8 == 655_360
    assert one["capacity_used"]["stacked_dram"] - 11_504_713_728 == 655_360
    assert (PORTS * DEPTH - 1) * (BANK // PAGE) * 95 // 100 - pages == -416


def _cost(area: float, layers: int, bond: float = 0.95, independent: bool = False) -> float:
    pitch = math.sqrt(area) + 0.2
    sites = math.floor(math.pi * ((145 / pitch) ** 2 - 290 / (math.sqrt(2) * pitch)))
    logic = (1 + 0.00009 * area) ** -10
    dram = 0.975 * (1 + 0.000058 * area) ** -10
    good = logic * dram ** (layers if independent else 1) * bond**layers * 0.99
    attempted = (9500 + layers * (3275.23 + 1000)) / sites + 10
    return 8 * (attempted / good + area * 0.025253)


def test_die_and_cost() -> None:
    m = _winner()
    price = load_silicon(BOOK)
    assert m["device_count"] == 8 and price.breakdown(m)["chiplets"] == 1
    paths = {p["id"]: p["read_bytes_per_s"] for p in m["device"]["paths"]}
    assert paths["stack"] == PORTS / 16 * 1e12 * 0.95
    assert [level["bytes_per_s"] for level in m["topology"]] == [10 * 14e9 * 0.9, 64e9]
    assert paths["host_link"] == 64e9 < 6 * 14e9
    assert price.area_mm2(m) == pytest.approx(
        dict(
            fixed=2 * (800 / 16 - 45.43),
            compute=120.4224 * 0.31884,
            sram=2**22 * 0.274 / 1e6,
            memory_interface=2 * 5,
            links=26 * 0.63,
        )
    )
    assert FOOTPRINT - sum(price.area_mm2(m).values()) == pytest.approx(0.130595188)
    assert price.stacked_layers(m) == pytest.approx((6, 770 * BANK))
    assert price.bonded_sites(FOOTPRINT) == 766
    assert price.cost(m) == pytest.approx(_cost(FOOTPRINT, 6))


@pytest.mark.parametrize("ring", [False, True], ids=["six", "seven"])
def test_replay_including_pruned_designs(ring: bool) -> None:
    doc = _grid(RING_GRID if ring else GRID)
    price = load_silicon(RING_BOOK if ring else BOOK)
    assert doc["prices_sha256"] == price.sha256 and not doc["warnings"]
    assert doc["params"] == ["level.card.devices", "peak.bf16"]
    assert doc["grids"] == [[2, 4, 8], [16 * 32 * w * 2 * 1.05e9 for w in range(80, 129, 8)]]
    (result,) = doc["results"]
    assert result["tpot_target_s"] == 0.010
    best = result["best"]
    assert best["excluded"] is None and best["values"] == [8, 120.4224e12]
    assert (best["split"]["tp"], best["split"]["dp"], best["split"]["pp"]) == (8, 1, 1)
    visited = {tuple(pt["values"]): pt for pt in doc["points"]}
    assert len(visited) == len(doc["points"]) == doc["evaluated"]
    hits = []
    for values in product(*doc["grids"]):
        m = _point(values, ring=ring)
        cost = price.cost(m)
        step = _step(m)
        assert step
        if values in visited:
            point = visited.pop(values)
            assert cost == pytest.approx(point["cost"])
            assert price.excluded(m) == point["excluded"]
            assert step["tpot"] == pytest.approx(point["tpot_s"])
        if step["tpot"] <= 0.010 and price.excluded(m) is None:
            assert step["capacity_used"]["host"] == 0
            hits.append((cost, step["tpot"], values))
    assert not visited and len(hits) == 2
    cost, delay, chosen = min(hits)
    assert (cost, delay) == pytest.approx((best["cost"], best["tpot_s"]))
    assert list(chosen) == best["values"]


def test_steady_state_feed_and_scratch() -> None:
    m = _winner()
    tiers = {t["name"]: t for t in m["device"]["tiers"]}
    assert tiers["stacked_dram"]["capacity_bytes"] == PORTS * DEPTH * BANK
    assert tiers["sram"]["uses"] == ["scratch"]
    assert tiers["sram"]["capacity_bytes"] == 4 * 2**20
    paths = {p["id"]: p["read_bytes_per_s"] for p in m["device"]["paths"]}
    assert paths["sram"] == 4e12
    compute = m["device"]["compute"]
    width = 16 * 112
    model = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert model["intermediate_size"] // 8 == 2 * width
    assert model["hidden_size"] // 8 == 1024
    assert compute["peak_flops_per_s"] == {"bf16": 2 * 32 * width * 1.05e9}
    assert compute["efficiency"]["decode"] == 0.70
    # Stream FP8 weights and multicast one BF16 column of activations per cluster.
    edge = width + 2 * 32 * 2
    result = 32 * width * 4
    assert 2 * (512 * edge + result) == 2_424_832 < tiers["sram"]["capacity_bytes"]
    ticks = 1.05e9 * 0.70
    assert width * ticks < paths["stack"] < width * 1.05e9
    # One store and one load for each operand and FP32 result over a K=1024 tile.
    assert 2 * (edge + result / 1024) * ticks == 3.15168e12 < paths["sram"]
    assert 2 * (edge + result / 1024) * 1.05e9 > paths["sram"]


def test_power_and_cooling() -> None:
    price = load_silicon(BOOK)
    static = math.ceil(FOOTPRINT * 55 / 400 * 100) / 100
    assert price.static_w == static
    io = math.ceil(26 * 0.69 / (0.19 * 8) * 100) / 100
    power = static + 120.4224 * 0.204 + 8 * (1.6625 * 0.77 + 4 * 0.219 + 0.19 * io)
    assert price.power_w(_winner()) == pytest.approx(power)
    resistance = (0.56 + 0.01 * 6) * 100 / FOOTPRINT
    assert price.power_cap_w == math.floor(60 / resistance * 100) / 100
    assert 25 + power * resistance < 85 < 25 + 1.05 * power * resistance


@pytest.mark.parametrize(
    ("ring", "dram", "eff", "ms"),
    [
        (1, 1, 0.70, 9.747000),
        (0.90, 0.95, 0.70, 9.863508),
        (0.90, 0.90, 0.70, 9.918604),
        (0.85, 0.85, 0.70, 10.407010),
        (0.90, 0.95, 0.68, 10.057508),
    ],
)
def test_outside_the_rate_budget(ring: float, dram: float, eff: float, ms: float) -> None:
    m = sizing.vary(_winner(), "level.card.bytes_per_s", 140e9 * ring)
    m = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 1.75e12 * dram)
    m["device"]["compute"]["efficiency"]["decode"] = eff
    step = _step(m)
    assert step and step["capacity_used"]["host"] == 0
    assert 1000 * step["tpot"] == pytest.approx(ms, abs=1e-6)


def test_cost_crossovers() -> None:
    four = 1144 * 800 / 8192
    equal = 780 * 800 / 8192
    assert _cost(FOOTPRINT, 6) < _cost(equal, 6) < _cost(four, 4)
    assert _cost(FOOTPRINT, 6, bond=0.948) > _cost(equal, 6)
    assert _cost(FOOTPRINT, 6, 0.90) > _cost(four, 4, 0.90)
    assert _cost(FOOTPRINT, 6, independent=True) > _cost(four, 4, independent=True)
    assert _cost(784 * 800 / 8192, 6) > _cost(equal, 6)
    # Keep the capacity fixed. The seventh layer cannot shrink the logic.
    logic = sum(load_silicon(BOOK).area_mm2(_winner()).values())
    costs = {}
    independent = {}
    for layers in range(3, 8):
        banks, remainder = divmod(PORTS * DEPTH, layers)
        assert not remainder
        area = max(logic, banks * 800 / 8192)
        costs[layers] = _cost(area, layers)
        independent[layers] = _cost(area, layers, independent=True)
    assert min(costs, key=lambda k: costs[k]) == 6
    assert min(independent, key=lambda k: independent[k]) == 5
    assert independent[5] == pytest.approx(996.29, abs=0.005)


def test_one_spare_per_pair() -> None:
    # Each 3 by 37 strip contains two 55-cell groups and one extra cell.
    # Across six layers the extra cell alternates between the two pairs.
    cells = {
        (layer, strip, offset) for layer, strip, offset in product(range(6), range(7), range(110))
    }
    spares: set[tuple[int, int, int]] = set()
    for pair in range(14):
        strip, parity = divmod(pair, 2)
        for slab in range(3):
            site = (2 * slab + parity, strip, 110)
            (cells if slab < 2 else spares).add(site)
    assert not cells & spares
    assert len(cells) == PORTS * 166 and len(spares) == 14
    assert len(cells | spares) == 6 * 777
    # Price the spares too, but never offer them to the planner.
    assert _cost(777 * 800 / 8192, 6) == pytest.approx(725.469681)
    m = sizing.vary(_winner(), "tier.stacked_dram.capacity_bytes", len(cells) * BANK)
    for length in (4096, 4160, 4203, 4204):
        step = _step(m, length)
        assert step and step["tpot"] < 0.010
        assert step["capacity_used"]["host"] == (0 if length < 4204 else 131_334_144)


def _ring() -> Row:
    return machine.load(RING_MACHINE).data


def test_ring_plan_keeps_the_same_pages() -> None:
    m = _ring()
    assert m == _point(_grid(RING_GRID)["results"][0]["best"]["values"], ring=True)
    tiers = {t["name"]: t for t in m["device"]["tiers"]}
    assert tiers["sram"]["uses"] == ["scratch"]
    assert tiers["stacked_dram"]["capacity_bytes"] == 7 * 660 * BANK == PORTS * DEPTH * BANK
    # Five by three pairs. Two columns of eleven banks belong to each port.
    cells = set()
    counts = [0] * 30
    for depth, port in product(range(154), range(30)):
        pair, side = divmod(port, 2)
        bank, layer = divmod(depth, 7)
        x = 4 * (pair % 5) + side * 2 + bank % 2
        y = 11 * (pair // 5) + bank // 2
        cells.add((x, y, layer))
        assert 2 * (5 * (y // 11) + x // 4) + x % 4 // 2 == port
        assert 7 * (2 * (y % 11) + x % 2) + layer == depth
        # Stripe across ports first and depth second. Check the end of each bank.
        offset = depth * 30 + port
        filled = 607 + int(offset < 4428)
        counts[port] += filled
        assert (filled - 1) * 4620 + offset < 2808768 <= filled * 4620 + offset
        assert filled <= 608
    assert cells == set(product(range(20), range(33), range(7)))
    assert counts == [93626] * 18 + [93625] * 12
    for n in (4096, 4097, 4098):
        step = _step(m, n)
        original = _step(_winner(), n)
        assert step and original and step["capacity_used"] == original["capacity_used"]
        assert step["capacity_used"]["host"] == (0 if n <= 4097 else 131334144)


def test_ring_each_chunk_visits_every_rank() -> None:
    # The bits identify the contributing ranks. Read every send before any receive.
    chunks = [[1 << rank] * 8 for rank in range(8)]
    for phase in ("reduce", "gather"):
        for tick in range(7):
            sending = [(rank + int(phase == "gather") - tick) % 8 for rank in range(8)]
            assert sorted(sending) == list(range(8))
            packets = [chunks[rank][index] for rank, index in enumerate(sending)]
            for rank, (index, packet) in enumerate(zip(sending, packets, strict=True)):
                dst = chunks[(rank + 1) % 8]
                if phase == "reduce":
                    assert (packet & dst[index]) == 0
                    dst[index] |= packet
                else:
                    assert packet == 255
                    dst[index] = packet
    assert chunks == [[255] * 8 for _ in range(8)]


def test_ring_link_budget_and_unscored_gather() -> None:
    m = _ring()
    model = json.loads(CONFIG.read_text(encoding="utf-8"))
    card, host = m["topology"]
    assert (card["devices"], host["devices"]) == (8, 1)
    assert card["bytes_per_s"] == 9 * 14e9 * 0.95
    assert host["bytes_per_s"] == 12e9
    assert card["hop_ns"] == 200
    alpha = card["hop_ns"] * 1e-9
    chunk = 32 * model["hidden_size"] * 2 // 8
    assert chunk == 65536
    # 512 data bytes and eight overhead bytes, then 64b/66b and nine-way striping.
    blocks = (chunk // 512) * (520 // 8)
    payload = chunk * 8 / (math.ceil(blocks / 9) * 9 * 66)
    assert 0.95 < payload < 0.96
    for rate, ms, padded in [(0.95, 9.924829, 9.996696), (0.90, 9.992962, 10.06859)]:
        beta = 9 * 14e9 * rate
        step = _step(sizing.vary(m, "level.card.bytes_per_s", beta))
        assert step and len(step["layers"]) == model["num_hidden_layers"] == 80
        ring_s = 14 * (alpha + chunk / beta)
        assert ring_s < alpha + 7 * 8 * chunk / beta
        assert sum(x["t_sync"] for x in step["layers"]) == pytest.approx(160 * ring_s)
        assert step["tpot"] * 1000 == pytest.approx(ms, abs=1e-6)
        # Add only communication here. The sampled path also changes storage.
        gather_s = 7 * (alpha + 32 * model["vocab_size"] * 2 / 8 / beta)
        elapsed_ms = (step["tpot"] + ring_s + gather_s) * 1000
        assert elapsed_ms == pytest.approx(padded, abs=1e-5)
        assert (elapsed_ms <= 10) == (rate == 0.95)


@pytest.mark.parametrize("ring", [False, True], ids=["six", "seven"])
def test_ring_sampled_vocabulary_exceeds_capacity(ring: bool) -> None:
    m = _ring() if ring else _winner()
    cm = _core.CostModel.from_machine_json(str(CONFIG), json.dumps(m))
    state = json.dumps({"contexts": [4096.0] * 32})
    best = json.loads(cm.search(FORMATS, state, m["device_count"], [1], "engine"))["best"]
    plan, scored = best["plan"], best["step"]
    assert (plan["tp"], plan["weight_format"], plan["act_format"]) == (8, "fp8", "bf16")
    assert scored["feasible"] and scored["capacity_used"]["host"] == 0
    used = scored["capacity_used"]["stacked_dram"]
    limit = scored["capacity_limit"]["stacked_dram"]
    assert limit - used == 192 * PAGE

    # Sampling stores two untied tables at one extra byte per element per TP shard.
    model = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert not model["tie_word_embeddings"]
    extra = 2 * model["vocab_size"] * model["hidden_size"] // plan["tp"]
    sampled = json.loads(cm.sampled_step(json.dumps(plan), state, 0))
    assert not sampled["feasible"] and sampled["capacity_used"]["host"] == 0
    assert sampled["capacity_limit"]["stacked_dram"] == limit
    required = sampled["capacity_used"]["stacked_dram"]
    assert required - used == extra == 262_668_288
    assert required - limit == 261_881_856


@pytest.mark.parametrize("ring", [False, True], ids=["six", "seven"])
def test_ring_sampled_continuation_with_extra_banks(ring: bool) -> None:
    # Add one bank per port per layer, leaving rates and the TP8 plan fixed.
    m = _ring() if ring else _winner()
    layers, ports, original = (7, 30, 660) if ring else (6, 28, 770)
    banks = original + ports
    if ring:
        assert banks == 30 * 23
    else:
        assert banks == 14 * (28 + 29)
    cost = _cost(banks * 800 / 8192, layers)
    assert cost == pytest.approx(747.81 if ring else 743.88, abs=0.005)
    base = _core.CostModel.from_machine_json(str(CONFIG), json.dumps(m))
    states = [json.dumps({"contexts": [float(n)] * 32}) for n in range(4096, 4161)]
    plan = json.loads(base.search(FORMATS, states[0], 8, [1], "engine"))["best"]["plan"]
    assert plan["tp"] == 8
    larger = sizing.vary(m, "tier.stacked_dram.capacity_bytes", layers * banks * BANK)
    cm = _core.CostModel.from_machine_json(str(CONFIG), json.dumps(larger))
    times = []
    for offset, state in enumerate(states):
        result = json.loads(cm.sampled_step(json.dumps(plan), state, 0))
        assert result["feasible"] and result["capacity_used"]["host"] == 0
        assert result["capacity_used"]["stacked_dram"] == 11_767_382_016 + offset * 655_360
        assert result["capacity_limit"]["stacked_dram"] == layers * banks * 608 * PAGE
        times.append(result["tpot"] * 1000)
    assert min(times) == pytest.approx(10.044446 if ring else 9.990276, abs=1e-6)
    assert max(times) == pytest.approx(10.053734 if ring else 9.999564, abs=1e-6)
    assert all((t > 10) == ring for t in times)


def test_ring_scratch_and_power() -> None:
    m = _ring()
    price = load_silicon(RING_BOOK)
    tiers = {t["name"]: t for t in m["device"]["tiers"]}
    paths = {p["id"]: p for p in m["device"]["paths"]}
    assert paths["stack"]["read_bytes_per_s"] == 30 * 62.5e9 * 0.95
    assert paths["sram"]["read_bytes_per_s"] == 4e12
    assert paths["host_link"]["read_bytes_per_s"] == paths["host_link"]["write_bytes_per_s"] == 12e9
    assert tiers["sram"]["capacity_bytes"] == 2 * 2**20
    width = 16 * 112
    data = 2 * (128 * (width + 2 * 32 * 2) + 32 * width * 4)
    buffers = data + 32 * 8192 * 2 + 2 * 65536
    assert buffers == 1605632 < 0.95 * tiers["sram"]["capacity_bytes"]
    assert price.area_mm2(m) == pytest.approx(
        dict(
            fixed=9.14,
            sram=0.274 * 2**21 / 1e6,
            compute=120.4224 * 0.31884,
            memory_interface=10,
            links=10 * 0.63,
        )
    )
    assert RING_AREA - sum(price.area_mm2(m).values()) == pytest.approx(0.043027336)
    assert price.static_w == math.ceil(RING_AREA * 55 / 400 * 100) / 100
    io = math.ceil(10 * 0.69 / (0.1317 * 8) * 100) / 100
    watts = price.static_w + 120.4224 * 0.204 + 8 * (1.78125 * 0.77 + 4 * 0.219 + 0.1317 * io)
    assert price.power_w(m) == pytest.approx(watts)
    resistance = (0.56 + 0.01 * 7) * 100 / RING_AREA
    assert price.power_cap_w == math.floor(60 / resistance * 100) / 100
    assert 25 + watts * resistance * 1.05 < 85 < 25 + watts * resistance * 1.06


def test_ring_cost_reversals() -> None:
    m = _ring()
    price = load_silicon(RING_BOOK)
    assert price.stacked_layers(m) == pytest.approx((7, 660 * BANK))
    assert price.bonded_sites(RING_AREA) == 897
    assert price.breakdown(m)["chiplets"] == 1
    assert price.cost(m) == pytest.approx(_cost(RING_AREA, 7))
    assert price.cost(m) < 718.41 < _cost(FOOTPRINT, 6)
    assert _cost(RING_AREA, 7, 0.9497) > 718.41 > _cost(RING_AREA, 7, 0.9498)
    assert _cost(RING_AREA, 7, 0.94) > _cost(FOOTPRINT, 6, 0.94)
    assert _cost(RING_AREA, 7, independent=True) > _cost(FOOTPRINT, 6, independent=True)
    logic = sum(price.area_mm2(m).values())
    assert _cost(logic + 0.15, 7) > 718.41
    assert _cost(logic + 9 * 0.63, 7) > _cost(FOOTPRINT, 6)
    assert _cost(max(FOOTPRINT, logic), 6) == _cost(FOOTPRINT, 6)
    assert _cost(max(RING_AREA, sum(load_silicon(BOOK).area_mm2(_winner()).values())), 7) > 829


def test_ring_rate_breaks() -> None:
    m = _ring()
    step = _step(sizing.vary(m, "level.card.bytes_per_s", 9 * 14e9 * 0.85))
    assert step and step["tpot"] * 1000 == pytest.approx(10.069111, abs=1e-6)
    m["device"]["compute"]["efficiency"]["decode"] = 0.69
    step = _step(m)
    assert step and step["tpot"] * 1000 == pytest.approx(10.020423, abs=1e-6)
