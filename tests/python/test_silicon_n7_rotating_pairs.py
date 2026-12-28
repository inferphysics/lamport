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
PRICES = ROOT / "silicon/n7-rotating-pairs.yaml"
GRID = EXP / "ch8_n7_rotating_pairs_sizing.json"
BANK_BYTES = 1280 * 2048
AREA = 8.91**2
PEAK = 6 * 96 * 112 * 2 * 1.05e9


def test_rotating_pages() -> None:
    """Each channel uses 80 of the 81 pairs. The spare rotates by channel."""
    spare = [0, 0, 0]
    for ch in range(30):
        used = set()
        for group in range(5):
            widths = [0, 0, 0]
            for slot in range(16):
                if slot < 15:
                    layer, pair = slot % 3, group * 5 + slot // 3
                else:
                    layer, pair = (ch + group) % 3, 25 + group // 3
                assert 0 <= pair < 27
                used.add((layer, pair))
                widths[layer] += 1
                if pair < 25:
                    strip, col = divmod(pair, 5)
                    pos = 3 * col + layer
                else:
                    strip, pos = 3 * (pair - 25) + (layer - ch) % 3, 15
                assert (strip, pos) == (group, slot)
            assert sorted(widths) == [5, 5, 6]
        all_pairs = set(itertools.product(range(3), range(27)))
        assert all_pairs - used == {((ch + 2) % 3, 26)}
        spare[(ch + 2) % 3] += 1
    assert spare == [10, 10, 10]


def test_three_layer_geometry_and_price() -> None:
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    # Pitch units. Round bank height and each routing band up independently.
    cols = 495 // 6
    rows = math.ceil(20e6 / (446.67 * 9 * cols))
    band = math.ceil(3 * 1024 / (6 * cols))
    assert (cols, rows, band) == (82, 61, 7)
    assert 9 * rows + 6 * band <= 594
    assert 6 * 495 * 3 == 5 * 594 * 3 == 8910
    layer = (30 * 54 - 10 * 2) * BANK_BYTES
    assert 3 * layer == 12000 * 2**20
    assert book.stacked_layers(m) == pytest.approx((3, layer))
    assert sum(book.area_mm2(m).values()) < AREA
    assert book.breakdown(m)["area_mm2"] == pytest.approx(AREA)
    assert book.static_w == math.ceil(AREA * 55 / 4) / 100
    # Compute the reference bill independently of the sizer.
    r = 145 / (8.91 + 0.2)
    sites = math.floor(math.pi * (r**2 - math.sqrt(2) * r))
    assert book.bonded_sites(AREA) == sites == 725
    logic = (1 + 0.09 * AREA / 1000) ** -10
    dram = 0.975 * (1 + 0.08 * AREA / 1000) ** -10
    wafer = (3984 + 5992) / 2
    stack = ((9500 + 3 * (wafer + 1000)) / sites + 10) / (logic * dram * 0.95**3 * 0.99)
    assert book.cost(m) == pytest.approx(8 * (stack + AREA * 0.025253))


def test_three_layer_grid() -> None:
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
    first, second, third = sorted(feasible)
    assert first == pytest.approx((billed["cost"], 8, PEAK, billed["tpot_s"], 0))
    assert first[0] < second[0] < third[0]
    assert third[3] < second[3] < first[3]
    assert second[4] == third[4] == 0
    # Change delivered rates only. The installed hardware remains the same.
    for fraction, meets in ((0.85, True), (0.8, False)):
        d = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", 1.875e12 * fraction)
        core = _core.CostModel.from_machine_json(model, json.dumps(d))
        step = json.loads(core.search(req, state, 8, [1], "engine"))["best"]["step"]
        assert step["capacity_used"]["host"] == 0
        assert (step["tpot"] <= 0.010) is meets
