"""Independent checks of the four-plane card, the page mapping and all sizing points."""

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
PEAKS = [8 * 128 * n * 2 * 1_050_000_000 for n in range(80, 145, 16)]


def test_card_from_stock() -> None:
    m = machine.load(ROOT / "machines/fractile-like.yaml").data
    q = machine.load(MACHINE).data
    assert q["source"]["confidence"] == "assumed"
    for name in ("name", "description", "source", "vendor_rules"):
        m[name] = q[name]
    m["device_count"] = 4
    m["topology"][0]["bytes_per_s"] = 10 * 112e9 / 8 * 0.9
    m["topology"][1].update(devices=1, bytes_per_s=12e9)
    d = m["device"]
    d["paths"][0]["read_bytes_per_s"] = 6e12
    d["paths"][1]["read_bytes_per_s"] = 58 * 1024 * 0.5e9 / 8 * 0.9
    d["paths"][2].update(read_bytes_per_s=12e9, write_bytes_per_s=12e9)
    d["tiers"][0]["capacity_bytes"] = 8 * 2**20
    d["tiers"][1]["capacity_bytes"] = 58 * 40 * 4 * 1280 * 2048
    d["compute"]["peak_flops_per_s"] = {"bf16": PEAKS[2]}
    assert m == q
    assert d["paths"][0]["read_bytes_per_s"] > 8 * (128 + 112) * 2 * 1.05e9


def test_port_geometry() -> None:
    # Two flanks of ten banks by two. The vertical corridor is common to all four dies.
    assert 79 * 62 * 9 >= 36e6 * 2.5 / 2048 > 78 * 62 * 9
    assert 2 * (2 * 10 * 79 + 218) == 29 * 2 * 62 == 3596
    required = 2 * (3 * 1024 + 128)
    assert (218 // 2 - 1) * (124 // 2 - 1) == 6588 >= required
    assert required <= (218 // 2 - 2) * (124 // 2 - 2)
    assert required > (210 // 2 - 1) * (124 // 2 - 1)
    layout = REPLAY["layout"]
    assert layout(0, 1) == (3596, 79, 62, 212)
    assert layout(0.02, 4) == (3654, 80, 63, 226)
    assert layout(0.05, 4) == (3712, 81, 64, 222)
    a = machine.load(MACHINE).data
    book = silicon.load_silicon(BOOK)
    cost = book.breakdown(a)
    assert sum(book.area_mm2(a).values()) == pytest.approx(REPLAY["LOGIC"])
    assert cost["area_mm2"] == pytest.approx((3596 * 0.003) ** 2)
    assert book.bonded_sites(cost["area_mm2"]) == 488
    assert book.cost(a) == pytest.approx(REPLAY["price"](cost["area_mm2"]))
    power = 16.01 + 0.204 * PEAKS[2] / 1e12 + 11 * 0.69 + 8 * (0.77 * 3.3408 + 0.219 * 6)
    assert cost["power_w"] == pytest.approx(power)
    assert power < 175


def test_square_lower_bound_and_yield_reversal() -> None:
    # For an equal number of ports per controller, one corridor per port.
    # At least 80**2 usable sites, then a spare row and column by AM-GM.
    price = REPLAY["price"]
    for ports in range(52, 65, 2):
        pairs = math.ceil(REPLAY["USED"] / (1216 * 4 * ports))
        area = ports * (2 * pairs * REPLAY["BANK"] + 81**2 * 36e-6)
        assert (area <= REPLAY["AREA"]) == (ports == 58)
    # One pitch less on each side would force a 123 by 1797 port.
    width = (math.ceil(6400 / (123 // 2 - 1)) + 1) * 2
    assert (1797 - width) * 123 * 9e-6 < 40 * REPLAY["BANK"]
    for planes in (2, 3, 5):
        banks = 2 * math.ceil(REPLAY["USED"] / (1216 * planes))
        optimistic = max(REPLAY["LOGIC"], banks * REPLAY["BANK"] + 52 * 6400 * 36e-6)
        assert price(optimistic, planes) > price(REPLAY["AREA"])
    assert price(REPLAY["AREA"]) < price(149.0841, 3)
    assert price(REPLAY["AREA"], independent=True) > price(149.0841, 3, independent=True)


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
    assert doc["grids"] == [[2, 4], PEAKS]
    assert doc["grid_size"] == 10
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
    assert [p.values for p in hits] == [(4, peak) for peak in PEAKS[2:]]
    best = doc["results"][0]["best"]
    winner = min(hits, key=lambda x: x.cost)
    assert list(winner.values) == best["values"] and winner.split == best["split"]
    assert (winner.cost, winner.tpot_s) == pytest.approx((best["cost"], best["tpot_s"]))


def test_physical_placement_and_reserve() -> None:
    REPLAY["check_pages"]()
    step = REPLAY["resident"]
    full = step()
    assert full["feasible"] and full["realisable_engine"]
    assert full["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": REPLAY["USED"] * 4096}
    assert full["capacity_limit"]["stacked_dram"] == 58 * 20 * 4 * 1216 * 4096
    assert full["tpot"] == pytest.approx(
        json.loads((LAB / "sizing.json").read_bytes())["results"][0]["best"]["tpot_s"]
    )
    assert step(context=4174)["feasible"] and not step(context=4175)["feasible"]
    assert REPLAY["KV_START"] + 80 * 32 * 521 <= 58 * 20 * 4 * 1216
    assert REPLAY["KV_START"] + 80 * 32 * 522 > 58 * 20 * 4 * 1216
    assert not step(ports=72, pairs=16)["feasible"]
    assert step(ports=74, pairs=16)["feasible"]
    assert step(ports=50, pairs=24)["tpot"] > 0.01


def test_stripes_and_misalignment() -> None:
    page = REPLAY["kv_page"]
    # One 58-column period and a second one suffice for *all* start phases.
    for r in range(32):
        seq = [page(0, r, k) % 58 for k in range(116)]
        assert sorted(seq[:58]) == list(range(58)) and seq[:58] == seq[58:]
    for i in range(80):
        for k in (0, 1, 28, 29, 57, 58, 511, 512, 520):
            batch = sorted(page(i, r, k) for r in range(32))
            first = REPLAY["KV_START"] + (521 * i + k) * 32
            assert batch == list(range(first, first + 32))
    # A deliberately staggered batch can still collide on one port.
    offsets = [next(k for k in range(58) if page(0, r, k) % 58 == 0) for r in range(32)]
    assert len(set(offsets)) == 32
    assert len(REPLAY["touches"](page(0, r, k) for r, k in enumerate(offsets))) == 1
    disjoint = Counter(page(0, r, k) % 58 for r in range(32) for k in (0, 29, 58))
    assert max(disjoint.values()) == 3 > math.ceil(96 / 58)


def test_closed_rows_and_service_rate() -> None:
    for start, count in ((0, 32), (57, 2), (1159, 59), (4095, 512), (12_001, 16_384)):
        assert sorted(REPLAY["span"](start, count)) == sorted(
            REPLAY["touches"](range(start, start + count))
        )
    prefix = REPLAY["prefix"]
    assert prefix(32, 32, "flip") == (18, 1352)
    assert prefix(32, 32, "padded") == (32, 3548)
    assert prefix(1, 58, "flip") == (1, 164)
    assert prefix(1, 58, "transpose") == (2, 328)
    stream = REPLAY["stream_ms"]
    step = REPLAY["resident"]
    assert stream(step(), 150, 57.6, 126) < 10 < stream(step(), 175, 57.6, 126)
    slow = step(scale=0.95)
    assert slow["tpot"] < 0.01
    assert stream(slow, 100, 57.6 * 0.95, 126 * 0.95) > 10


@pytest.mark.parametrize("width", [64, 1024, 2560, 3392, 3584])
def test_page_groups_against_port_histories(width: int) -> None:
    # Independent trace in ns, using absolute addresses and a release history for
    # each FIFO. The replay rotates ports and reuses slots on an integer clock.
    panel = REPLAY["panel_ns"]
    for first, slots, rate in ((0, 1, 64), (1159, 2, 57.6), (4637, 4, 64)):
        k = 64 * 24
        port_ready = [0.0] * 58
        last = [-1] * 58
        release: list[list[float]] = [[] for _ in range(58)]
        groups = width // 64
        cycles = 0
        for group in range(k // 64):
            start = first + group * groups
            used = set()
            for address in range(start, start + groups):
                row, port = divmod(address, 58)
                logical = row // 20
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
        elapsed = panel(first, k, width, rate, 100, slots)
        assert elapsed == pytest.approx((cycles + 6 + 31 + 111) / 1.05)
        assert elapsed >= REPLAY["busy"](REPLAY["span"](first, k * width // 4096), rate, 100)


def test_tile_bounds_and_staging() -> None:
    # Only the 512-byte activation broadcast and local output use scratch in
    # the direct path. Reserve the port queues and rotation registers too.
    residuals = 2 * 32 * 8192 * 2
    partials = 2 * 32 * 3584 * 4
    layer = 32 * 2 * (14336 + 2560) + 16 * 32 * 130 * 4
    head = 2 * 32 * 32064 * 2
    ingress = 58 * (4 * 4096 + 6 * 64)
    step = REPLAY["resident"]()
    assert residuals + partials + max(layer, head) + ingress < step["capacity_limit"]["sram"]
    stream = REPLAY["stream_ms"]
    assert stream(step, 100, 64, 126, slots=4) == pytest.approx(9.913210, abs=1e-6)
    assert stream(step, 100, 64, 126, slots=2) > 10
    assert stream(step, 100, 64, 126, slots=4, shared=True) > 10
    assert stream(step, 125, 64, 126, slots=4) > 10
