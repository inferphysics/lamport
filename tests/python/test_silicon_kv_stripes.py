"""Independent checks of the three-plane card, the page mapping and all sizing points."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import runpy
from collections import Counter
from pathlib import Path

import pytest
import yaml
from lamport import machine, silicon, sizing

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "experiments/kv_stripes"
MACHINE = LAB / "machine.yaml"
BOOK = ROOT / "silicon/n7-kv-stripes.yaml"
MODEL = ROOT / "models/llama-3.1-70b"
REPLAY = runpy.run_path(str(LAB / "replay.py"))
PEAKS = [8 * 128 * n * 2 * 1_050_000_000 for n in range(88, 121, 8)]


def test_card_from_stock() -> None:
    m = machine.load(ROOT / "machines/fractile-like.yaml").data
    q = machine.load(MACHINE).data
    assert q["source"]["confidence"] == "assumed"
    for name in ("name", "description", "source", "vendor_rules"):
        m[name] = q[name]
    m["device_count"] = 4
    m["topology"][0]["bytes_per_s"] = 12 * 112e9 / 8 * 0.9
    m["topology"][1].update(devices=1, bytes_per_s=12e9)
    d = m["device"]
    d["paths"][0]["read_bytes_per_s"] = 6e12
    d["paths"][1]["read_bytes_per_s"] = 58 * 1024 * 0.5e9 / 8 * 0.875
    d["paths"][2].update(read_bytes_per_s=12e9, write_bytes_per_s=12e9)
    d["tiers"][0]["capacity_bytes"] = 4 * 2**20
    d["tiers"][1]["capacity_bytes"] = 58 * 54 * 3 * 1280 * 2048
    d["compute"]["peak_flops_per_s"] = {"bf16": PEAKS[2]}
    assert m == q
    assert d["paths"][0]["read_bytes_per_s"] > 8 * (128 + 104) * 2 * 1.05e9


def test_port_geometry() -> None:
    # Two 9 x 3 fields either side of a 120 x 360 um strip. One percent margin.
    assert 285 * 120 * 0.99 >= 36e6 * 2.5 / 2048 / 1.30 > 282 * 120 * 0.99
    assert 2 * (2 * 9 * 285 + 120) == 29 * 3 * 120 + 60 == 10500
    required = 64 * 17 + 2 * 128 + 2 * 1024
    assert (40 - 8) * (120 - 8) == 3584 >= required == 3392

    # A 100k/mm^2 square TSV grid with 12 um clearance no longer fits.
    def sites(guard: int) -> int:
        return math.floor((120 - 2 * guard) / math.sqrt(10)) * math.floor(
            (360 - 2 * guard) / math.sqrt(10)
        )

    assert sites(12) == 3180 < required < sites(9) == 3456
    layout = REPLAY["layout"]
    assert layout(0) == (3500, 95, 40, 40)
    assert layout(0, math.sqrt(10)) == (3508, 95, 40, 44)
    assert layout(0, 6) == (3616, 93, 41, 134)
    assert layout(0.02) == (3568, 95, 41, 40)
    a = machine.load(MACHINE).data
    book = silicon.load_silicon(BOOK)
    cost = book.breakdown(a)
    assert sum(book.area_mm2(a).values()) == pytest.approx(REPLAY["LOGIC"])
    assert cost["area_mm2"] == pytest.approx(10.5**2)
    assert book.bonded_sites(cost["area_mm2"]) == 516
    assert book.cost(a) == pytest.approx(REPLAY["price"](cost["area_mm2"]))
    power = 15.16 + 0.204 * PEAKS[2] / 1e12 + 13 * 0.69 + 8 * (0.77 * 3.248 + 0.219 * 6)
    assert cost["power_w"] == pytest.approx(power)
    assert power < 175


def test_sites_and_repair_limits() -> None:
    # One spare per block. Remap across the union of bad positions along the stack.
    for failed in range(17):
        remap = [wire + (wire >= failed) for wire in range(16)]
        assert sorted([failed, *remap]) == list(range(17))
    assert len(set(range(17)) - {1, 12}) < 16  # two distinct positions fail

    sites = REPLAY["wafer_sites"]
    for x, y in itertools.product((0, 0.5), repeat=2):
        assert sites(1, x, y) < sites(1.285, x, y) < sites(1.30, x, y)
    price = REPLAY["price"]
    area = REPLAY["AREA"]
    assert price(area) < price(112.021056) < price(REPLAY["PEER"])
    assert price(area, independent=True) == pytest.approx(515.53, abs=0.01)
    assert price(area, wafer=6193) < price(112.021056) < price(area, wafer=6194)

    def with_faults(ppm: int) -> float:
        package = 4 * area * 0.025253
        return float((price(area) - package) / REPLAY["repair_yield"](ppm / 1e6) + package)

    assert REPLAY["repair_yield"](0) == 1.0
    assert with_faults(60) < price(112.021056) < with_faults(61)


def _extended(path: Path) -> silicon.SiliconBook:
    # No side-by-side chiplets or off-package DRAM. Put all eight unused
    # rates back and check that none affects the choice on *any* machine.
    extra = yaml.safe_load((ROOT / "silicon/n7-five-plane.yaml").read_text(encoding="utf-8"))
    current = yaml.safe_load(BOOK.read_text(encoding="utf-8"))
    for k in ("memory", "chiplets"):
        current[k] = extra[k]
    for a, b in (("area", "memory_interface"), ("power", "pj_per_bit")):
        for tier in ("hbm", "lpddr"):
            current[a][b][tier] = extra[a][b][tier]
    path.write_text(yaml.safe_dump(current), encoding="utf-8")
    return silicon.load_silicon(path)


def _single(book: silicon.SiliconBook, grid: dict[str, list[float]]) -> sizing.InverseResult:
    return sizing.cheapest(
        MODEL,
        MACHINE,
        grid,
        book,
        [0.01],
        concurrency=32,
        context=4096,
        weight_format="fp8",
        kv_format="fp8",
        compute_format="bf16",
        mode="engine",
        workers=1,
    )


def test_replay_even_the_pruned_points(tmp_path: Path) -> None:
    doc = json.loads((LAB / "sizing.json").read_bytes())
    assert doc["prices_sha256"] == hashlib.sha256(BOOK.read_bytes()).hexdigest()
    assert doc["params"] == ["level.card.devices", "peak.bf16"]
    assert doc["grids"] == [[2, 4, 8], PEAKS]
    assert doc["grid_size"] == 15
    assert doc["results"][0]["tpot_target_s"] == 0.01
    recorded = {tuple(row["values"]): row for row in doc["points"]}
    assert len(recorded) == doc["evaluated"]
    original = silicon.load_silicon(BOOK)
    extended = _extended(tmp_path / "extended.yaml")
    hits = []
    reviewed = set()
    for devices, peak in itertools.product(*doc["grids"]):
        axes = {"level.card.devices": [devices], "peak.bf16": [peak]}
        m = machine.load(MACHINE).data
        for key, values in axes.items():
            m = sizing.vary(m, key, values[0])
        assert original.breakdown(m) == extended.breakdown(m)
        assert original.breakdown(m)["chiplets"] == 1

        a, b = _single(original, axes), _single(extended, axes)
        assert a.points == b.points and a.results == b.results
        (point,) = a.points
        assert point.tpot_s is not None and not point.excluded
        assert point.cost == pytest.approx(original.cost(m))
        if point.values in recorded:
            reviewed.add(point.values)
            row = recorded[point.values]
            assert (point.cost, point.tpot_s) == pytest.approx((row["cost"], row["tpot_s"]))
            assert point.split == row["split"]
        if point.tpot_s <= 0.01:
            hits.append(point)
    assert reviewed == set(recorded)
    assert [p.values for p in hits] == [(4, peak) for peak in PEAKS[2:]] + [
        (8, peak) for peak in PEAKS
    ]
    best = doc["results"][0]["best"]
    winner = min(hits, key=lambda x: x.cost)
    assert list(winner.values) == best["values"] and winner.split == best["split"]
    assert (winner.cost, winner.tpot_s) == pytest.approx((best["cost"], best["tpot_s"]))


def test_physical_placement_and_reserve() -> None:
    REPLAY["check_pages"]()
    step = REPLAY["resident"]
    full = step()
    assert full["feasible"] and full["realisable_engine"]
    assert full["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": 5_617_216 * 4096}
    assert full["capacity_limit"]["stacked_dram"] == 58 * 27 * 3 * 1216 * 4096
    assert full["tpot"] == pytest.approx(
        json.loads((LAB / "sizing.json").read_bytes())["results"][0]["best"]["tpot_s"]
    )
    assert step(context=4394)["feasible"] and not step(context=4395)["feasible"]
    assert not step(pairs=26)["feasible"]
    assert REPLAY["CAPACITY"] - REPLAY["ALLOCATED"] == 48_604
    # The 64-element weight scaling control alone fails, even omitting norms.
    weights = 80 * (5120 + 4096 + 28672 + 14336) + 2 * 64128
    assert REPLAY["CAPACITY"] - REPLAY["USED"] - weights // 32 == -39_016
    minimum = math.ceil((REPLAY["ALLOCATED"] - 58 * 26 * 3 * 1216) / (3 * 1216))
    assert minimum == 45
    assert REPLAY["ALLOCATED"] // 58 > 26 * 3 * 1216  # a short port would overflow


def test_addresses_do_not_alias() -> None:
    # Count from tensor dimensions. Include both vocabulary tables, the nine
    # growth columns in every layer, all scales and the physical BF16 norms.
    sizes = (4, 5120, 4096, 4, 28672, 14336)
    tables = 80 * sum(sizes)
    table = 8192 * (128256 // 4) // 4096
    assert tuple(REPLAY["WEIGHTS"]) == sizes
    assert REPLAY["TABLE"] == table
    assert REPLAY["KV_START"] == tables + 2 * table
    scales = REPLAY["SCALE_START"]
    assert scales == 5_640_576
    ranges = [(tables, table), (tables + table, table)]
    for layer in range(80):
        ranges.append((layer * sum(sizes), sum(sizes)))
        first = REPLAY["KV_START"] + layer * 32 * 521
        ranges.extend([(first, 32 * 512), (first + 32 * 512, 32 * 9)])
        s = scales + layer * REPLAY["SCALE_STRIDE"]
        ranges.extend([(s, 33), (s + 33, math.ceil(521 / 2))])
    end = REPLAY["ALLOCATED"]
    ranges.extend([(end - 68, 32), (end - 36, 32), (end - 4, 4)])
    cursor = 0
    for start, length in sorted(ranges):
        assert start == cursor
        cursor += length
    assert cursor == end <= REPLAY["CAPACITY"]

    def footprint(columns: int) -> int:
        return tables + 2 * table + 80 * (columns * 32 + 33 + math.ceil(columns / 2)) + 68

    assert footprint(521) == end
    assert footprint(539) <= REPLAY["CAPACITY"] < footprint(540)


def test_stripes_and_misalignment() -> None:
    page = REPLAY["kv_page"]
    # One 58-column period and a second one suffice for *all* start phases.
    for r in range(32):
        seq = [page(0, r, k) % 58 for k in range(116)]
        assert sorted(seq[:58]) == list(range(58)) and seq[:58] == seq[58:]
    for i in range(80):
        for k in range(521):
            batch = sorted(page(i, r, k) for r in range(32))
            first = REPLAY["KV_START"] + (521 * i + k) * 32
            assert batch == list(range(first, first + 32))
    # A deliberately staggered batch can still collide on one port.
    offsets = [next(k for k in range(58) if page(0, r, k) % 58 == 0) for r in range(32)]
    assert len(set(offsets)) == 32
    assert len(REPLAY["touches"](page(0, r, k) for r, k in enumerate(offsets))) == 1
    disjoint = Counter(page(0, r, k) % 58 for r in range(32) for k in (0, 29, 58))
    assert max(disjoint.values()) == 3 > math.ceil(96 / 58)
    # Positions 7 and 8 span two columns. A ragged prefix need not attain the bound.
    cross = Counter(page(79, r, t // 8) % 58 for t in (7, 8) for r in range(32))
    assert max(cross.values()) == 2
    ragged = Counter(page(0, r, c) % 58 for r in range(32) for c in range(512 - r))
    assert max(ragged.values()) == 275 > math.ceil(sum(ragged.values()) / 58) == 274


def test_closed_rows_and_service_rate() -> None:
    for start, count in ((0, 32), (57, 2), (811, 59), (1565, 117), (4095, 512), (12_001, 16_384)):
        assert sorted(REPLAY["span"](start, count)) == sorted(
            REPLAY["touches"](range(start, start + count))
        )
    assert [REPLAY["group"](s) for s in (0, 13, 14, 26, 27, 40, 41)] == [0, 0, 1, 1, 2, 2, 3]
    prefix = REPLAY["prefix"]
    assert prefix(32, 32, "flip") == (18, 1452)
    assert prefix(32, 32, "padded") == (32, 4248)
    assert prefix(1, 58, "flip") == (1, 164)
    assert prefix(1, 58, "transpose") == (2, 328)
    assert 27 * 4096 / (27 * 64 + 2 * 100) > 56


@pytest.mark.parametrize(
    "width,split",
    [
        (64, False),
        (1024, False),
        (1024, True),
        (1536, True),
        (2112, False),
        (2560, False),
        (3328, False),
    ],
)
def test_page_groups_against_port_histories(width: int, split: bool) -> None:
    # Independent trace in ns, using absolute addresses and a release history for
    # each FIFO. The replay rotates ports and reuses slots on an integer clock.
    panel = REPLAY["panel_ns"]
    for first, slots, rate in ((0, 1, 64), (811, 2, 56), (1565, 4, 64), (4697, 4, 56)):
        k = 64 * 24
        port_ready = [0.0] * 58
        last = [-1] * 58
        release: list[list[float]] = [[] for _ in range(58)]
        stripes = 2 if split else 1
        groups = stripes * width // 64
        cycles = 0
        for group in range(k // (64 * stripes)):
            start = first + group * groups
            used = set()
            for address in range(start, start + groups):
                row, port = divmod(address, 58)
                logical = row // 27 * 2 + int(row % 27 >= 14)
                assert port not in used
                used.add(port)
                times = release[port]
                available = times[-slots] if len(times) >= slots else 0.0
                ready = max(available, port_ready[port]) + 4096 / rate
                if logical != last[port]:
                    ready += 100
                last[port] = logical
                port_ready[port] = ready
                cycles = max(cycles, math.ceil(1.05 * ready - 1e-9))
            cycles += 64
            for p in used:
                release[p].append(cycles / 1.05)
        elapsed = panel(first, k, width, rate, 100, slots, split=split)
        assert elapsed == pytest.approx((cycles + 6 + 31 + 103) / 1.05)
        assert elapsed >= REPLAY["busy"](REPLAY["span"](first, k * width // 4096), rate, 100)


def test_split_k_coverage() -> None:
    # Each of the two 16-panel halves accepts an entire 64-row stripe of a tail.
    # Alternate stripes between halves, then add the two FP32 partial tiles.
    total = 0
    for shape in (*REPLAY["PROJECTIONS"], REPLAY["OUTPUT"]):
        if not shape:
            continue
        k, n = shape
        seen = set()
        for start in range(0, n, 3328):
            width = min(3328, n - start)
            parts = 2 if width <= 1664 else 1
            assert parts * math.ceil(width / 104) <= 32
            assert parts * width // 64 <= 58
            if parts == 2:
                total += width
                assert k % 128 == 0
            for half in range(parts):
                for row in range(half, k // 64, parts):
                    for col in range(start // 64, (start + width) // 64):
                        assert (row, col) not in seen
                        seen.add((row, col))
        assert len(seen) == k * n // 4096
    assert total == 1536 + 1024 + 1536


def test_tile_bounds_and_staging() -> None:
    residuals = 2 * 32 * 8192 * 2
    partials = 2 * 32 * 3328 * 4
    ingress = 58 * (4 * 4096 + 6 * 64)
    # The layer scales stay in scratch. Reuse the rest across the three phases.
    attn = 32 * 2560 * 2 + 16 * 32 * 130 * 4 + 64 * 4096
    ffn = 32 * 14336 * 2
    head = 2 * 32 * 3328 * 2 + 32 * 4096
    step = REPLAY["resident"]()
    used = residuals + partials + ingress + max(33 * 4096 + max(attn, ffn), head)
    assert used == 3_925_760 < step["capacity_limit"]["sram"]
    stream = REPLAY["stream_ms"]
    assert stream(step, 100, 64) == pytest.approx(9.924094, abs=1e-6)
    assert stream(step, 100, 64, split_tails=False) > 10
    assert stream(step, 100, 64, slots=2) > 10
    assert stream(step, 100, 64, shared=True) > 10
    assert stream(step, 100, 56) > 10
