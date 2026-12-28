"""Hold the #414 workload and logical machine fixed while changing DRAM geometry."""

import hashlib
import itertools
import json
import math
from pathlib import Path

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/hackathon"
MACHINE = EXP / "ch8_n7_five_plane.yaml"
PRICES = ROOT / "silicon/n7-quad-strips.yaml"
GRID = EXP / "ch8_n7_quad_strips_sizing.json"
BANK_BYTES = 1280 * 2048
AREA = 9.36**2
PEAK = 6 * 96 * 112 * 2 * 1.05e9


def _spare_sites(k: int, gb_per_mm2: float) -> int:
    """Unoccupied bond-pitch sites per eight-bank strip before reserving any for power."""
    width, height = 3 * k, 4 * k
    bank_um2 = (20 / 1024) * 1e6 / gb_per_mm2
    return 8 * width * (height - math.ceil(bank_um2 / (9 * width)))


def test_four_layer_geometry() -> None:
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    assert _spare_sites(25, 0.299) == 1800 < 3 * 1024
    assert _spare_sites(26, 0.299) == 6240 >= 3 * 1024
    assert _spare_sites(26, 0.296) == 6240
    assert _spare_sites(26, 16 / 61.20) < 0
    assert _spare_sites(27, 16 / 61.20) == 3240
    assert 5 * 8 * 78 * 3 == 6 * 5 * 104 * 3 == 9360  # micrometres per side
    layer = 30 * 5 * 8 * BANK_BYTES
    assert 4 * layer == 12000 * 2**20
    assert book.stacked_layers(m) == pytest.approx((4, layer))
    assert book.breakdown(m)["area_mm2"] == pytest.approx(AREA)
    stack = next(p for p in m["device"]["paths"] if p["id"] == "stack")
    assert stack["read_bytes_per_s"] == 30 * 1e12 / 16 <= 30 * 1024 * 0.5e9 / 8

    # Keep #414's channel and 64 KiB stripe. Map its old layer to a strip
    # and its four eight-bank groups to four layers. Each page stays on one die.
    for channel, strip, slot in itertools.product(range(30), range(5), range(16)):
        plane, pair = divmod(slot, 4)
        bank = 8 * strip + 2 * pair
        assert 0 <= plane < 4 and 0 <= bank < bank + 1 < 40
        for row in (0, 1279):
            page = ((row * 5 + strip) * 30 + channel) * 16 + slot
            assert 0 <= page < 4 * layer // 4096
            offset, col = divmod(page, 16)
            height, ch = divmod(offset, 30)
            line, group = divmod(height, 5)
            die, local = divmod(col, 4)
            assert (line, ch, die, 8 * group + 2 * local) == (row, channel, plane, bank)


def _system_cost(k: int) -> float:
    side = 40 * 3 * k * 3 / 1000
    area = side**2
    r = 145 / (side + 0.2)
    sites = math.floor(math.pi * (r**2 - math.sqrt(2) * r))
    logic = (1 + 0.09 * area / 1000) ** -10
    dram = 0.975 * (1 + 0.058 * area / 1000) ** -10
    stack = ((9500 + 4 * (3275.23 + 1000)) / sites + 10) / (logic * dram * 0.95**4 * 0.99)
    return 8 * (stack + area * 0.025253)


def test_four_layer_cost_and_crossover() -> None:
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    old = load_silicon(ROOT / "silicon/n7-five-plane.yaml")
    assert book.bonded_sites(AREA) == 655
    assert book.static_w == math.ceil(AREA * 55 / 4) / 100
    assert book.cost(m) == pytest.approx(_system_cost(26), rel=1e-12)
    assert _system_cost(26) < _system_cost(27) < old.cost(m) < _system_cost(28)
    assert sum(book.area_mm2(m).values()) < AREA
    assert book.area_mm2(m) == old.area_mm2(m)


def test_four_layer_grid_and_tie() -> None:
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    data = json.loads(GRID.read_bytes())
    assert data["prices_sha256"] == hashlib.sha256(PRICES.read_bytes()).hexdigest()
    assert data["params"] == ["level.card.devices", "peak.bf16"]
    assert data["grids"] == [[2, 4, 8], [6 * 96 * i * 2 * 1.05e9 for i in range(80, 145, 16)]]
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    req = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [4096.0] * 32})
    feasible = []
    for count, peak in itertools.product(*data["grids"]):
        d = sizing.vary(m, "level.card.devices", int(count))
        d = sizing.vary(d, "peak.bf16", peak)
        assert book.excluded(d) is None
        core = _core.CostModel.from_machine_json(model, json.dumps(d))
        best = json.loads(core.search(req, state, d["device_count"], [1], "engine"))["best"]
        step = best["step"]
        assert step["feasible"] and step["realisable_engine"]
        if step["tpot"] <= 0.010:
            feasible.append(
                (book.cost(d), count, peak, step["tpot"], step["capacity_used"]["host"])
            )

    (target,) = data["results"]
    assert target["tpot_target_s"] == pytest.approx(0.010)
    billed = target["best"]
    assert billed["values"] == [8, PEAK] and billed["excluded"] is None
    # Inverse search resolves a cost tie in grid order, which favours the smaller array.
    first, second, third = sorted(feasible)
    assert first == pytest.approx((billed["cost"], 8, PEAK, billed["tpot_s"], 0))
    assert second[:3] == pytest.approx((first[0], 8, 6 * 96 * 128 * 2 * 1.05e9))
    assert second[3] < first[3] and second[4] == 0 and third[0] > first[0]

    # The tie matters when all three peaks drop by 10%. Do not reprice under derating.
    stressed = []
    for width in (112, 128):
        peak = 6 * 96 * width * 2 * 1.05e9
        d = sizing.vary(m, "peak.bf16", peak * 0.9)
        d = sizing.vary(d, "level.card.bytes_per_s", 112e9 * 0.9)
        d = sizing.vary(d, "tier.stacked_dram.read_bytes_per_s", 1.875e12 * 0.9)
        core = _core.CostModel.from_machine_json(model, json.dumps(d))
        step = json.loads(core.search(req, state, 8, [1], "engine"))["best"]["step"]
        assert step["capacity_used"]["host"] == 0
        stressed.append(step["tpot"])
    assert stressed[1] < 0.010 < stressed[0]
