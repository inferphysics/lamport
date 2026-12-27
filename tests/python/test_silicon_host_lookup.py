"""Replay the chip score, then challenge the unpriced host path separately."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from itertools import product
from pathlib import Path
from statistics import median
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "experiments/host_lookup"
CONFIG = ROOT / "models/llama-3.1-70b/config.json"
BOOK = LAB / "prices.yaml"
FORMATS = json.dumps(dict(weight_format="fp8", compute_format="bf16", kv_format="fp8"))
BANK, PAGE = 1280 * 2048, 4096
AREA = 8.784**2
LINK = 176.4e9
SHARD = 128_256 * 8192 // 8
Row = dict[str, Any]


def _machine() -> Row:
    return machine.load(LAB / "machine.yaml").data


def _core_for(m: Row) -> _core.CostModel:
    return _core.CostModel.from_machine_json(str(CONFIG), json.dumps(m))


def _state(n: int) -> str:
    return json.dumps({"contexts": [float(n)] * 32})


def _best(m: Row, n: int = 4096) -> Row | None:
    result = json.loads(_core_for(m).search(FORMATS, _state(n), m["device_count"], [1], "engine"))
    return dict(result["best"]) if result["best"] else None


def _rounded(m: Row, n: int, *, sampled: bool = False) -> Row:
    """Keep 152 full pages per request of the first layer's KV in SRAM."""
    base = _best(_machine())
    assert base
    plan = base["plan"]
    f = 152 * 16 / n
    plan["layer_placement"]["0"]["kv"] = {"sram": f, "stacked_dram": 1 - f}
    cm, p = _core_for(m), json.dumps(plan)
    if sampled:
        return dict(json.loads(cm.sampled_step(p, _state(n), 0)))
    return dict(json.loads(cm.step(p, _state(n))))


def test_embedding_alone_uses_host() -> None:
    m = _machine()
    best = _best(m)
    assert best
    plan, step = best["plan"], best["step"]
    assert (plan["tp"], plan["dp"], plan["pp"], plan["groups_in_flight"]) == (8, 1, 1, 1)
    assert plan["placement"] == {"embedding": {"host": 1.0}, "lm_head": {"stacked_dram": 1.0}}
    assert set(plan["layer_placement"]) == {str(i) for i in range(80)}
    for layer in plan["layer_placement"].values():
        assert all("host" not in placement for placement in layer.values())
    assert step["feasible"] and step["realisable_engine"]
    assert step["capacity_used"]["host"] == SHARD
    assert step["capacity_used"]["scratch"] == 0
    assert 19_922_944 - step["capacity_used"]["sram"] == pytest.approx(19.922944)
    pages = math.ceil(step["capacity_used"]["stacked_dram"] / PAGE)
    assert pages == 2_771_841 and 4560 * 608 - pages == 639
    assert sum(step["capacity_used"].values()) == pytest.approx(11_504_713_728, abs=0.001)
    assert step["tpot"] == pytest.approx(0.0095306270165)
    assert not json.loads(CONFIG.read_text(encoding="utf8"))["tie_word_embeddings"]
    # Make the host 100 times slower. The missing lookup does not slow this engine step.
    slow = sizing.vary(m, "tier.host.read_bytes_per_s", 0.12e9)
    other = _best(slow)
    assert other and other["step"]["capacity_used"]["host"] == SHARD
    assert other["step"]["tpot"] == pytest.approx(step["tpot"])
    assert 0.010 - step["tpot"] < 32 * 8192 / 0.12e9


def test_no_host_counterfactual() -> None:
    m = _machine()
    m["device"]["tiers"] = [t for t in m["device"]["tiers"] if t["kind"] != "host"]
    short = _best(m, 3899)
    assert short and short["step"]["tpot"] < 0.010
    pipeline = _best(m, 3900)
    assert pipeline and pipeline["step"]["feasible"]
    assert (pipeline["plan"]["tp"], pipeline["plan"]["pp"]) == (4, 2)
    assert pipeline["step"]["tpot"] == pytest.approx(0.01679562011)
    assert _best(m, 3901) is None and _best(m) is None
    # Capacity-only controls. For an actual 12 by 20 tile control see the layout search.
    price = load_silicon(BOOK)
    assert _best(sizing.vary(m, "tier.stacked_dram.capacity_bytes", 922 * 5 * BANK)) is None
    for banks, dollars in [(923, 639.501515), (924, 640.280476), (960, 663.732662)]:
        larger = sizing.vary(m, "tier.stacked_dram.capacity_bytes", banks * 5 * BANK)
        full = _best(larger)
        assert full and full["step"]["tpot"] == pytest.approx(0.0095306270165)
        assert price.cost(larger) == pytest.approx(dollars)


def _layout(
    die: float = 61.2, via: int = 6, contacts: int = 6400, rows: int = 19
) -> tuple[int, int, int, int, int, int]:
    """Minimize the square side in µm over even tile heights on a 3 µm grid."""
    # A reference bank uses a proportional share of a whole 16 Gib die.
    area = die * 1e6 * 2.5 / 2048
    plans = []
    for h in range(2, 400, 2):
        bank_w = math.ceil(area / (9 * (h // 2)))
        usable = h * 3 // via - 1  # one row and one column reserved per corridor
        if usable <= 0:
            continue
        columns = math.ceil(contacts / (7 * usable)) + 1
        gap = math.ceil(columns * via / 3)
        w = 2 * bank_w + gap
        sites = 7 * usable * (gap * 3 // via - 1)
        plans.append((3 * max(12 * w, rows * h), w, h, bank_w, gap, sites))
    winner = min(plans)
    assert 400 * 3 * rows > winner[0]  # all remaining heights lose by height alone
    return winner


def test_tile_pitch_and_vertical_alignment() -> None:
    side, w, h, bank_w, gap, sites = _layout()
    assert (side, w, h, bank_w, gap, sites) == (8784, 244, 154, 108, 28, 6916)
    assert 12 * w * 3 == side and 19 * h * 3 == side - 6
    assert 2 * bank_w + gap == w
    target_um2 = 61.2e6 * 2.5 / 2048
    assert (bank_w - 1) * 77 * 9 < target_um2 <= bank_w * 77 * 9
    assert gap * h == 4312  # 3 µm bond positions per tile
    assert sites == 7 * (14 - 1) * (77 - 1)
    assert sites >= 2 * (1024 + 128 + 1024 + 1024)
    assert 7 * (13 - 1) * (77 - 1) < 6400
    assert _layout(via=7)[0] == 9006
    assert _layout(die=68.34)[0] == 9234
    assert _layout(contacts=7680)[0] == 8892
    assert _layout(rows=20)[0] == 9000


def test_bank_map_and_whole_pages() -> None:
    # Each of six bands is two tile columns by nineteen rows. The permanent
    # corridors stay over the same port. Three tiles use short, in-plane links.
    flexible = (7, 18, 30)
    fixed = [i for i in range(38) if i not in flexible]
    sites: set[tuple[int, int, int]] = set()
    for group, slot in product(range(6), range(5)):
        permanent = fixed[7 * slot : 7 * (slot + 1)]
        count = 0
        for layer in range(5):
            extra = [t for j, t in enumerate(flexible) if (5 * j + layer) // 3 == slot]
            tiles = permanent + extra
            assert len(tiles) in (7, 8)
            assert max(tiles) // 2 - min(tiles) // 2 <= 5
            for t in tiles:
                sites.add((layer, 2 * group + t % 2, t // 2))
            count += len(tiles)
        assert count == 38
    assert sites == set(product(range(5), range(12), range(19)))
    assert len(sites) * 4 == 4560
    # p % 30 picks the port, then one of 76 adjacent bank pairs, then
    # a row out of the 1,216 usable rows. Each bank contributes 2 KiB.
    pages, remainder = divmod(11_353_456_640, PAGE)
    assert remainder == 0
    assert pages + 640 == 30 * 76 * 1216
    counts = []
    for port in range(30):
        used = 0
        for pair in range(76):
            start = 30 * pair + port
            n = (pages - 1 - start) // 2280 + 1
            assert 0 < n <= 1216
            assert start + (n - 1) * 2280 < pages <= start + n * 2280
            used += n
        counts.append(used)
    assert counts == [92_395] * 20 + [92_394] * 10


def test_granularity_changes_the_last_position() -> None:
    m = _machine()
    # At 4,100 the search keeps about 20 B of SRAM unused. The fixed split can fill it.
    last, over = _best(m, 4099), _best(m, 4100)
    assert last and last["step"]["capacity_used"]["host"] == SHARD
    assert over and over["step"]["capacity_used"]["host"] > SHARD
    assert over["step"]["tpot"] > 0.010
    for n in (4096, 4099, 4100, 4101):
        step = _rounded(m, n)
        assert step["feasible"] == (n <= 4100)
        assert step["capacity_used"]["sram"] == 152 * 32 * PAGE
        assert step["capacity_used"]["host"] == SHARD
        used = step["capacity_used"]["stacked_dram"]
        assert used == 11_353_456_640 + (n - 4096) * 655_360
        assert step["capacity_limit"]["stacked_dram"] - used == (4100 - n) * 655_360
    assert _rounded(m, 4096)["tpot"] == pytest.approx(0.0095306270165)
    # A full new 16-token page for each sequence and layer cannot fit at 912.
    assert not _rounded(m, 4112)["feasible"]
    balanced = sizing.vary(m, "tier.stacked_dram.capacity_bytes", 918 * 5 * BANK)
    assert _rounded(balanced, 4208)["feasible"]
    assert not _rounded(balanced, 4224)["feasible"]
    assert load_silicon(BOOK).cost(balanced) == pytest.approx(636.311580)


def test_bf16_tables_change_the_capacity_verdict() -> None:
    m = _machine()
    sampled = _rounded(m, 4096, sampled=True)
    assert not sampled["feasible"] and sampled["capacity_used"]["host"] == 2 * SHARD
    assert sampled["capacity_used"]["stacked_dram"] - 4560 * 608 * PAGE == 128_712_704
    for banks, limit in [(924, 4127), (930, 4241)]:
        larger = sizing.vary(m, "tier.stacked_dram.capacity_bytes", banks * 5 * BANK)
        fit = _rounded(larger, limit, sampled=True)
        assert fit["feasible"] and fit["tpot"] < 0.010
        assert not _rounded(larger, limit + 1, sampled=True)["feasible"]
    assert load_silicon(BOOK).cost(larger) == pytest.approx(644.301368)


def _bill(
    area: float, layers: int = 5, *, independent: bool = False, wafer: float = 3275.23
) -> float:
    """Eight packages, one test per diced stack. Keep all other prices fixed."""
    pitch = math.sqrt(area) + 0.2
    sites = math.floor(math.pi * ((145 / pitch) ** 2 - 290 / (math.sqrt(2) * pitch)))
    logic = (1 + 0.00009 * area) ** -10
    dram = 0.975 * (1 + 0.000058 * area) ** -10
    good = logic * dram ** (layers if independent else 1) * 0.95**layers * 0.99
    attempted = (9500 + layers * (wafer + 1000)) / sites + 10
    return 8 * (attempted / good + area * 0.025253)


def test_silicon_and_outside_costs() -> None:
    m, price = _machine(), load_silicon(BOOK)
    assert price.area_mm2(m) == pytest.approx(
        dict(
            fixed=2 * (800 / 16 - 45.43),
            compute=2 * 16 * 32 * 112 * 1.05 * 0.00031884,
            sram=24 * 2**20 * 0.274 / 1e6,
            memory_interface=2 * 5,
            links=15 * 0.63,
        )
    )
    logic = sum(price.area_mm2(m).values())
    assert AREA - logic == pytest.approx(3.277742208)
    assert price.bonded_sites(AREA) == 746
    assert price.stacked_layers(m) == pytest.approx((5, 912 * BANK))
    assert price.breakdown(m)["chiplets"] == 1 and price.excluded(m) is None
    cost = price.cost(m)
    assert cost == pytest.approx(_bill(AREA))
    # A 12 x 20 control with eight tiles on every port has the footprint of #414.
    other = _bill((_layout(rows=20)[0] / 1000) ** 2)
    assert other == pytest.approx(661.996375)
    assert _bill(760 * 800 / 8192, 6) == pytest.approx(710.638313)
    assert _bill(766 * 800 / 8192, 6) == pytest.approx(715.800923)
    assert _bill(912 * 800 / 8192) == pytest.approx(725.762572)
    assert _bill(AREA, independent=True) == pytest.approx(831.603992)
    assert _bill(AREA, wafer=3643) < other < _bill(AREA, wafer=3644)
    assert _bill(AREA, wafer=3275.23 * 1.1) == pytest.approx(658.741880)
    assert _bill((_layout(via=7)[0] / 1000) ** 2) == pytest.approx(662.861289)
    assert _bill((_layout(die=68.34)[0] / 1000) ** 2) == pytest.approx(695.962895)
    assert _bill((_layout(contacts=7680)[0] / 1000) ** 2) == pytest.approx(646.831472)
    ring = json.loads((LAB.parent / "paired_banks/ring-grid.json").read_text(encoding="utf8"))
    first = ring["results"][0]["best"]["cost"]
    table_gib = SHARD * 8 / 2**30
    assert table_gib == 0.978515625
    assert (other - cost) / table_gib == pytest.approx(30.2527)
    assert (first - cost) / table_gib == pytest.approx(86.74955)
    assert cost + 30 * table_gib < other < cost + 31 * table_gib
    balanced = _bill(AREA * 924 / 912)
    assert (balanced - cost) / table_gib == pytest.approx(8.06)
    assert cost + 8 * table_gib < balanced < cost + 9 * table_gib
    assert _bill(logic + 14 * 0.63) > other
    assert [_bill(max(logic, AREA * 5 / k), k) for k in (4, 5, 6)] == pytest.approx(
        [663.001473, 632.393634, 707.303474]
    )


def test_bandwidth_density_can_reverse_the_result() -> None:
    # The published two-layer part is an external stress, not a model of this stack.
    for rate, ms in [(12.77e9 * AREA, 13.870858), (1.5e12, 9.929331), (1.6e12, 9.530627)]:
        m = sizing.vary(_machine(), "tier.stacked_dram.read_bytes_per_s", rate)
        best = _best(m)
        assert best and best["step"]["tpot"] * 1000 == pytest.approx(ms)
    for banks, slack_ns in [(28, 69.794), (32, 79.764)]:
        row = banks * 2048
        assert (row / 59.375e9 - row / 64e9) * 1e9 == pytest.approx(slack_ns, abs=0.01)


def test_ports_scratch_and_heat() -> None:
    m, price = _machine(), load_silicon(BOOK)
    rate = {x["id"]: x["read_bytes_per_s"] for x in m["device"]["paths"]}
    assert rate == {"local": 4e12, "stack": 30 * 62.5e9 * 0.95, "host_link": 12e9}
    assert [level["bytes_per_s"] for level in m["topology"]] == [14 * 14e9 * 0.9, 12e9]
    assert m["device"]["compute"]["peak_flops_per_s"] == {"bf16": 2 * 16 * 32 * 112 * 1.05e9}
    scratch = next(t for t in m["device"]["tiers"] if t["name"] == "scratch")
    assert scratch["uses"] == ["scratch"] and scratch["capacity_bytes"] == 4 * 2**20
    width = 16 * 112
    edge, result = width + 2 * 32 * 2, 32 * width * 4
    tiles = 2 * (128 * edge + result)
    residual, chunk = 32 * 8192 * 2, 65536
    first = tiles + residual + 2 * chunk + residual // 2
    output = 2 * (32 * 128256 * 2 // 8) + residual
    assert max(first, output) < 0.95 * scratch["capacity_bytes"] < 32 * 128256 * 2
    ticks = 1.05e9 * 0.70
    assert width * ticks < rate["stack"] < width * 1.05e9
    assert 2 * (edge + result / 1024) * ticks < rate["local"]
    static = math.ceil(100 * AREA * 55 / 400) / 100
    io = math.ceil(100 * 15 * 0.69 / (0.1884 * 8)) / 100
    watts = static + 120.4224 * 0.204 + 8 * (1.78125 * 0.77 + 4 * 0.219 + 0.1884 * io)
    assert price.static_w == static
    assert price.power_w(m) == pytest.approx(watts)
    resistance = 0.61 * 100 / AREA
    assert price.power_cap_w == math.floor(60 / resistance * 100) / 100
    assert 25 + watts * resistance * 1.19 < 85 < 25 + watts * resistance * 1.20


def _transfer_samples(*, pilot: bool = False) -> list[int]:
    data = json.loads((LAB / "timings.json").read_text(encoding="utf8"))
    assert data["schema"] == "host-rows-v2" and data["warmup"] == 64
    assert [x["seed"] for x in data["runs"]] == list(range(183, 189))
    samples: list[int] = []
    for run in data["runs"][:3] if pilot else data["runs"][3:]:
        assert run["verified"] is True and len(run["elapsed_ns"]) == 256
        samples.extend(run["elapsed_ns"])
    assert all(type(x) is int and x > 0 for x in samples)
    return sorted(samples)


def test_whole_host_packet_and_output_budget() -> None:
    best = _best(_machine())
    assert best
    step = best["step"]
    chunk, packet, logits = 32 * 8192 * 2 // 8, 32 * 8192, 32 * 128256 * 2 // 8
    # The same directed ring as #404. Seven hops reach every other rank once.
    ring = 14 * (200e-9 + chunk / LINK)
    assert ring < 200e-9 + 7 * 8 * chunk / LINK
    assert sum(x["t_sync"] for x in step["layers"]) == pytest.approx(160 * ring)
    broadcast = 7 * (200e-9 + packet / LINK)
    gather = 7 * (200e-9 + logits / LINK)
    remaining = 0.010 - step["tpot"] - broadcast - gather
    assert remaining * 1e6 == pytest.approx(415.454, abs=0.001)
    assert (1e-6 + packet / 12e9) * 1e6 == pytest.approx(22.845, abs=0.001)
    # The trace includes the first transfer. Never subtract it a second time.
    samples = _transfer_samples(pilot=True)
    assert median(samples) == 91900
    assert [samples[math.ceil(q * len(samples)) - 1] for q in (0.95, 0.99, 1)] == [
        178900,
        346100,
        904500,
    ]
    assert sum(x > remaining * 1e9 for x in samples) == 4
    repeat = _transfer_samples()
    assert median(repeat) == 91400
    assert [repeat[math.ceil(q * len(repeat)) - 1] for q in (0.95, 0.99, 1)] == [
        180100,
        304100,
        646400,
    ]
    assert [sum(x > remaining * 1e9 - us * 1000 for x in repeat) for us in (0, 50, 100, 200)] == [
        3,
        4,
        6,
        23,
    ]
    output = subprocess.check_output([sys.executable, str(LAB / "host_rows.py")], text=True)
    assert (
        "pilot n=768 median=91.900 p95=178.900 p99=346.100 max=904.500 us over budget=4" in output
    )
    assert "confirmation n=768 median=91.400 p95=180.100 p99=304.100 max=646.400" in output
    assert "Step + two ring transfers + p95: 9764.646 us" in output


def test_earlier_twelve_lane_design() -> None:
    # Keep the exploratory comparison. The second block was collected after the choice.
    beta = 12 * 14e9 * 0.9
    m = sizing.vary(_machine(), "level.card.bytes_per_s", beta)
    m = sizing.vary(m, "tier.sram.capacity_bytes", 24 * 2**20)
    plan = _best(m)
    assert plan
    assert plan["step"]["tpot"] == pytest.approx(0.00966932755)
    allowance = 0.010 - plan["step"]["tpot"] - 7 * (400e-9 + (262144 + 1026048) / beta)
    assert allowance * 1e6 == pytest.approx(268.234, abs=0.001)
    for pilot in (True, False):
        assert sum(v > allowance * 1e9 for v in _transfer_samples(pilot=pilot)) == 13


def test_extra_work_turns_a_hit_into_a_miss() -> None:
    samples = _transfer_samples()
    extra = 7 * (2 * 200e-9 + (262144 + 1026048) / LINK)
    p95 = samples[math.ceil(0.95 * len(samples)) - 1] * 1e-9
    for efficiency, engine, combined in [
        (0.70, True, True),
        (0.68, True, True),
        (0.67, True, False),
        (0.65, False, False),
    ]:
        m = _machine()
        m["device"]["compute"]["efficiency"]["decode"] = efficiency
        best = _best(m)
        assert best and best["step"]["capacity_used"]["host"] == SHARD
        time = best["step"]["tpot"]
        assert (time <= 0.010) == engine
        assert (time + extra + p95 <= 0.010) == combined


def test_all_price_points_and_scored_grid() -> None:
    grid = json.loads((LAB / "grid.json").read_text(encoding="utf8"))
    book = load_silicon(BOOK)
    assert grid["prices_sha256"] == book.sha256 and not grid["warnings"]
    assert grid["params"] == ["level.card.devices", "peak.bf16"]
    assert grid["grids"] == [[2, 4, 8], [2 * 16 * 32 * w * 1.05e9 for w in range(80, 129, 8)]]
    assert grid["grid_size"] == 21
    (result,) = grid["results"]
    assert result["tpot_target_s"] == 0.010
    best = result["best"]
    assert best["values"] == [8, 120.4224e12] and best["excluded"] is None
    points = {tuple(p["values"]): p for p in grid["points"]}
    assert len(points) == len(grid["points"]) == grid["evaluated"]
    hits = []
    base = _machine()
    for values in product(*grid["grids"]):
        m = base
        for field, value in zip(grid["params"], values, strict=True):
            m = sizing.vary(m, field, value)
        if list(values) == best["values"]:
            assert m == base
        cost = book.cost(m)
        plan = _best(m)
        assert plan
        step = plan["step"]
        assert step["feasible"] and step["realisable_engine"]
        if values in points:
            point = points.pop(values)
            assert point["cost"] == pytest.approx(cost)
            assert point["tpot_s"] == pytest.approx(step["tpot"])
            assert point["excluded"] == book.excluded(m)
        if step["tpot"] <= 0.010 and book.excluded(m) is None:
            assert step["capacity_used"]["host"] == SHARD
            hits.append((cost, step["tpot"], values))
    assert not points and len(hits) == 3
    # Two adjacent widths cost exactly the same. Keep the engine's smaller
    # width and its smaller placement risk, without changing the score.
    floor = min(cost for cost, _, _ in hits)
    ties = {values: delay for cost, delay, values in hits if cost == floor}
    assert ties == pytest.approx(
        {(8, 120.4224e12): 0.0095306270165, (8, 129.024e12): 0.0090512654271}
    )
    assert best["cost"] == pytest.approx(floor)
    assert ties[tuple(best["values"])] == pytest.approx(best["tpot_s"])
    wide = sizing.vary(base, "peak.bf16", 129.024e12)
    assert AREA - sum(book.area_mm2(wide).values()) == pytest.approx(0.535208064)
    assert book.power_w(wide) == pytest.approx(65.26586)
