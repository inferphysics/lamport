"""Independent accounting and scheduling checks for the equal-depth card."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import runpy
from collections import Counter
from pathlib import Path

import pytest
from lamport import machine, silicon, sizing

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "experiments/equal_ports"
BOOK = ROOT / "silicon/n7-equal-ports.yaml"
MACHINE = LAB / "machine.yaml"
MODEL = ROOT / "models/llama-3.1-70b"
PLAN = runpy.run_path(str(LAB / "layout.py"))
SIM = runpy.run_path(str(LAB / "replay.py"))


def test_complete_stack_and_decoder() -> None:
    model = json.loads((MODEL / "config.json").read_bytes())
    h, d, f = (
        model["hidden_size"],
        model["hidden_size"] // model["num_attention_heads"],
        model["intermediate_size"],
    )
    q, kv = model["num_attention_heads"] // 4, model["num_key_value_heads"] // 4
    n, vocab = model["num_hidden_layers"], model["vocab_size"]
    assert (n, h, q, kv, d) == (80, 8192, 16, 2, 128)
    assert not model["tie_word_embeddings"]
    dense = (h * (q + 2 * kv) * d, q * d * h, 2 * h * f // 4, h * f // 4)
    assert tuple(x // 4096 for x in dense) == SIM["DENSE"]
    # Two BF16 norm vectors per layer. The output head pads each local strip to 16.
    pages = n * (sum(dense) + 4 * h) // 4096
    pages += (vocab // 4 + math.ceil(vocab / (4 * 16 * 16)) * 16 * 16) * h // 4096
    assert pages == SIM["KV"] == 4307200
    # One FP32 scale for each local output channel, aligned per region.
    per_region = ((q + 2 * kv) * d + 2 * h + 2 * f // 4) // 16
    assert math.ceil(per_region * 4 / 4096) == 3
    for columns, spare in [(516, 7868), (519, 188), (520, -2372)]:
        length = columns * 8
        kv_bytes = 32 * length * 2 * kv * d
        scale_pages = math.ceil(2 * length * 2 * kv * 2 / 4096)
        scales = 16 * n * (3 + scale_pages) + 2 * math.ceil(vocab / 4 / 1024) + 4
        used = pages + n * kv_bytes // 4096 + scales
        if columns == SIM["STRIDE"]:
            assert used == SIM["END"]
        assert 16 * 194 * 3 * 1216 // 2 - used == spare


def test_address_inverse_and_openings() -> None:
    PLAN["check_map"]()
    offsets: list[int] = list(SIM["PHASES"])
    assert sorted(offsets) == list(range(0, 48 * 32, 32))

    # Independently enumerate every start, including non-aligned ones, by
    # detecting a change in the physical group of 16 mirrored pairs.
    def group(page: int) -> int:
        col, port = divmod(page, 48)
        row, pair = divmod(col + offsets[port], 97)
        return 7 * row + pair // 16

    counts = []
    for first in range(48 * 97):
        ids = [i % 16 for i in range(first, first + 48) if group(i - 48) != group(i)]
        assert len(ids) == len(set(ids))
        counts.append(len(ids))
    assert (max(counts[::16]), max(counts), 1) == PLAN["boundaries"](offsets) == (4, 5, 1)
    assert PLAN["boundaries"]([0] * 48) == (48, 48, 3)
    assert sum(counts[::48]) == 7 * 48


def test_spare_positions_and_area() -> None:
    side, w, h = PLAN["tile"]()
    assert side == 2604 and 18 * w <= side and 11 * h <= side
    assert w * h * 0.99 >= 36e6 * 20 / 16384 / 1.3
    # Per port: 65 groups of 54 sites, one group unused, two control signals duplicated.
    assert 13 * 5 == 65 and (16 + 2 + 4 + 32) == 6 * 9
    max_pitch = min((2 * w - 24) / (13 * 6), (2 * h - 24) / (15 * 9))
    assert 3.2 < max_pitch < 3.33
    assert PLAN["tile"](pitch=4)[0] > side
    for bad in itertools.combinations(range(18), 2):
        remap = [x for x in range(18) if x not in bad]
        assert len(remap) == 16 and all(i <= r <= i + 2 for i, r in enumerate(remap))
    assert len(set(range(18)) - {1, 4, 12}) < 16
    price = PLAN["price"]
    assert price(ppm=300) < price(109.244304) < price(ppm=400)
    assert price((PLAN["tile"](loss=0.01)[0] / 250) ** 2) > price(109.244304)


def test_price_and_energy() -> None:
    m = machine.load(MACHINE).data
    book = silicon.load_silicon(BOOK)
    cost = book.breakdown(m)
    assert m["source"]["confidence"] == "assumed"
    assert cost["area_mm2"] == pytest.approx((2604 * 4 / 1000) ** 2)
    assert sum(book.area_mm2(m).values()) == pytest.approx(PLAN["LOGIC"])
    assert book.bonded_sites(cost["area_mm2"]) == 525
    assert book.cost(m) == pytest.approx(PLAN["price"]())
    peak = 16 * 13 * 32 * 16 * 2 * 1.05e9
    assert m["device"]["compute"]["peak_flops_per_s"]["bf16"] == peak
    base = 55 * cost["area_mm2"] / 400 + 32 * 0.0532
    fifo = 8 * 0.219 * 48 * (67.5 + 192 * 1.05) / 1000
    fixed = math.ceil(100 * (base + fifo)) / 100
    watts = fixed + 0.204 * peak / 1e12 + 8 * (0.77 * 2.88 + 0.219 * 6) + 15 * 0.69
    assert cost["power_w"] == pytest.approx(watts)
    assert watts < 175
    # Even before the first output, a single shared 6 TB/s pipe cannot
    # carry every fill, consume and broadcast plus the CPU allowance.
    per_layer = 2 * (213909504 + 67108864) + 76800 * 2624
    assert 80 * per_layer / 6e12 + 0.00066 > 0.010


def test_all_sizing_points() -> None:
    saved = json.loads((LAB / "sizing.json").read_text())
    assert saved["prices_sha256"] == hashlib.sha256(BOOK.read_bytes()).hexdigest()
    assert saved["params"] == ["level.card.devices", "peak.bf16"]
    assert saved["grids"] == [[2, 4, 8], [16 * i * 32 * 16 * 2 * 1050000000 for i in range(11, 16)]]
    measured = {tuple(x["values"]): x for x in saved["points"]}
    assert len(measured) == saved["evaluated"] == 9 and saved["grid_size"] == 15
    book = silicon.load_silicon(BOOK)
    feasible = []
    for coords in itertools.product(*saved["grids"]):
        axes = {k: [v] for k, v in zip(saved["params"], coords, strict=True)}
        (point,) = sizing.cheapest(
            MODEL,
            MACHINE,
            axes,
            book,
            [0.01],
            concurrency=32,
            context=4096,
            weight_format="fp8",
            kv_format="fp8",
            compute_format="bf16",
            mode="engine",
            workers=1,
        ).points
        if coords in measured:
            orig = measured.pop(coords)
            assert point.split == orig["split"]
            assert (point.tpot_s, point.cost) == pytest.approx(
                (orig["tpot_s"], orig["cost"]), rel=1e-9
            )
        assert point.tpot_s is not None
        if point.tpot_s <= 0.010:
            feasible.append(point)
    assert not measured
    chosen = min(feasible, key=lambda p: p.cost)
    best = saved["results"][0]["best"]
    assert list(chosen.values) == best["values"] == [4, 223641600000000]
    assert chosen.split == best["split"]
    assert (chosen.tpot_s, chosen.cost) == pytest.approx((best["tpot_s"], best["cost"]), rel=1e-9)


@pytest.mark.parametrize("start", [0, 16, 32, 47, 4321, 5651696])
def test_cold_page_schedule(start: int) -> None:
    # Absolute address history, not offset-based queue indices. No releases
    # are necessary on this first 18-deep burst. Check issue slots directly.
    clock = SIM["Clock"]()
    history: dict[int, tuple[int, int, int]] = {}
    issued: dict[int, set[int]] = {}
    for offset in range(864):
        col, port = divmod(start + offset, 48)
        bank_row, pair = divmod(col + SIM["PHASES"][port], 97)
        row = 7 * bank_row + pair // 16
        prev, ready, buffer = history.get(port, (-1, 0, 0))
        if prev != row:
            while len(issued.get(ready, set())) >= 4 or port % 16 in issued.get(ready, set()):
                ready += 1
            issued.setdefault(ready, set()).add(port % 16)
            ready += 105
        done = ready + 64
        staged = max(buffer, ready) + 69
        history[port] = row, done, staged
        assert clock.page(start, offset) == max(done, staged)
    assert len(history) == 48
    assert {i: len(a) for i, a in issued.items()} == {
        i: b.bit_count() for i, b in clock.issues.items()
    }
    assert clock.transfer("reduce", 11) == 6 * (226 + math.ceil(11 * 4096 / 168))
    assert clock.transfer("gather", 13) == 3 * (226 + math.ceil(13 * 16384 / 168))


def test_attention_and_buffer_lifetime() -> None:
    # Each request gets four K and four V pages per 64 positions, interleaved
    # by region. For the 32-position tail, halve the count for both.
    for window in range(3):
        pages = [SIM["KV"] + window * 256 + j for j in range(256)]
        assert len(set(pages)) == 256
        for region in range(16):
            local = pages[region::16]
            assert len(local) == 16 and all(x % 16 == region for x in local)
            for phase in (local[:8], local[8:]):
                assert max(Counter(x % 48 for x in phase).values()) == 3
    step = SIM["resident"]()
    assert step["feasible"] and step["realisable_engine"]
    assert step["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": 5617216 * 4096}
    assert step["capacity_limit"]["stacked_dram"] == 5661696 * 4096
    assert max(SIM["scratch"]().values()) == 6928896 < step["capacity_limit"]["sram"]
    clk = SIM["Clock"]
    with pytest.raises(ValueError):
        clk(act=0)
    with pytest.raises(ValueError):
        clk(slots=10)
    # Exercise all 80 layers, including queue wrap, embedding and final gather.
    assert 1000 * step["tpot"] == pytest.approx(9.887221, abs=1e-6)
    assert SIM["replay"](step, clk()) == pytest.approx(9.914792, abs=1e-6)
    assert SIM["replay"](step, clk(rate=64)) > 10
    assert SIM["replay"](step, clk(), overlap=False) > 10
