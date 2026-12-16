"""Silicon cost model (``silicon-v1``): the model, the strict loader, exact search with design
rules."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import _core, machine, sizing
from lamport.silicon import SiliconBook, load_silicon

ROOT = Path(__file__).resolve().parents[2]
FRACTILE = ROOT / "machines" / "fractile-like.yaml"
MODEL = ROOT / "models" / "llama-3.1-8b"
SRC = {"ref": "test figure", "confidence": "assumed"}

DOC: dict[str, Any] = {
    "schema": "silicon-v1",
    "description": "test",
    "currency": "USD",
    "wafer": {
        "price": {"value": 20000, "source": SRC},
        "diameter_mm": 300,
        "edge_exclusion_mm": 3,
        "defect_density_per_cm2": {"value": 0.1, "source": SRC},
        "yield_alpha": {"value": 3, "source": SRC},
        "reticle_mm2": {"value": 800, "source": SRC},
    },
    "area": {
        "fixed": {"mm2": 60, "source": SRC},
        "sram": {"mm2": 0.25, "per": "1MB", "source": SRC},
        "compute": {"format": "bf16", "mm2": 200, "per": 1e15, "source": SRC},
        "memory_interface": {"stacked_dram": {"mm2": 30, "per": "1TB/s", "source": SRC}},
        "links": {"mm2": 10, "per": "1TB/s", "source": SRC},
    },
    "memory": {"stacked_dram": {"price": 10, "per": "1GB", "source": SRC}},
    "packaging": {"per_device": {"price": 150, "source": SRC},
                  "per_mm2": {"price": 0.5, "source": SRC}},
    "power": {
        "static_w": {"value": 40, "source": SRC},
        "pj_per_flop": {"format": "bf16", "value": 0.3, "source": SRC},
        "pj_per_bit": {"stacked_dram": {"value": 1.0, "source": SRC},
                       "sram": {"value": 0.1, "source": SRC}},
    },
}  # fmt: skip


def _write(tmp_path: Path, doc: dict[str, Any]) -> Path:
    p = tmp_path / "si.yaml"
    p.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return p


def test_die_cost_follows_the_textbook_formulas(tmp_path: Path) -> None:
    book = load_silicon(_write(tmp_path, DOC))
    a = 400.0
    d = 294.0
    assert book.dies_per_wafer(a) == pytest.approx(math.pi * (d / 2) ** 2 / a
                                                   - math.pi * d / math.sqrt(2 * a))  # fmt: skip
    assert book.yield_(a) == pytest.approx((1 + 4.0 * 0.1 / 3) ** -3)
    m = machine.load(FRACTILE).data
    b = book.breakdown(m)
    assert b["area_sram_mm2"] == pytest.approx(256e6 / 1e6 * 0.25)
    assert b["area_compute_mm2"] == pytest.approx(500e12 / 1e15 * 200)
    assert b["area_memory_interface_mm2"] == pytest.approx(16 * 30)
    assert b["die"] == pytest.approx(20000 / (b["dies_per_wafer"] * b["yield"]))
    assert b["memory"] == pytest.approx(32 * 10)  # host memory is not a device cost
    assert book.cost(m) == pytest.approx(m["device_count"] * b["total"])


def test_cost_grows_with_every_resource(tmp_path: Path) -> None:
    book = load_silicon(_write(tmp_path, DOC))
    m = machine.load(FRACTILE).data
    c0 = book.per_device(m)
    for param, v in [("tier.sram.capacity_bytes", 512e6), ("tier.stacked_dram.capacity_bytes",
                     64e9), ("tier.stacked_dram.read_bytes_per_s", 32e12),
                     ("peak.bf16", 1e15), ("level.card.bytes_per_s", 400e9)]:  # fmt: skip
        assert book.per_device(sizing.vary(m, param, v)) > c0, param


def test_design_rules_exclude(tmp_path: Path) -> None:
    doc = json.loads(json.dumps(DOC))
    doc["power"]["cap_w"] = {"value": 400, "source": SRC}
    book = load_silicon(_write(tmp_path, doc))
    m = machine.load(FRACTILE).data
    assert book.excluded(m) is None
    big = sizing.vary(m, "tier.sram.capacity_bytes", 4e9)  # 1000 mm² of SRAM
    assert "reticle" in (book.excluded(big) or "")
    hot = sizing.vary(m, "peak.bf16", 0.7e15)  # 747 mm², but 429 W
    assert "power" in (book.excluded(hot) or "")


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("wafer", "price", "source"), None, "needs a source"),
        (("area", "sram", "source", "confidence"), "rumour", "confidence"),
        (("area", "colour"), {"mm2": 1, "source": SRC}, "unknown keys"),
        (("memory", "sram"), {"price": 1, "per": "1GB", "source": SRC}, "off-die"),
        (("power", "pj_per_flop", "format"), "fp8", "compute format"),
        (("wafer", "edge_exclusion_mm"), 200, "no usable area"),
    ],
)
def test_loader_is_strict(tmp_path: Path, path: tuple[str, ...], value: object,
                          match: str) -> None:  # fmt: skip
    doc = json.loads(json.dumps(DOC))
    node = doc
    for k in path[:-1]:
        node = node[k]
    if value is None:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        load_silicon(_write(tmp_path, doc))


def test_unpriced_memory_kind_is_refused(tmp_path: Path) -> None:
    doc = json.loads(json.dumps(DOC))
    del doc["memory"]["stacked_dram"]
    book = load_silicon(_write(tmp_path, doc))
    with pytest.raises(ValueError, match="doesn't price"):
        book.check(machine.load(FRACTILE).data)


GRID = {
    "tier.sram.capacity_bytes": [256e6, 1e9, 2e9],
    "tier.stacked_dram.read_bytes_per_s": [2e12, 8e12, 16e12],
}
KW = {"concurrency": 8, "context": 2048.0, "weight_format": "fp8", "kv_format": "fp8"}


def test_search_matches_brute_force_with_exclusions(tmp_path: Path) -> None:
    """The cheapest machine meeting each target that breaks no design rule, by exhaustive
    planning, equals the search's answer; the reticle rules out the largest SRAM."""
    doc = json.loads(json.dumps(DOC))
    doc["wafer"]["reticle_mm2"]["value"] = 600  # 16 TB/s of interface (480 mm²) won't fit
    book = sizing.load_prices(_write(tmp_path, doc))
    base = machine.load(FRACTILE).data
    plan = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": None})
    state = json.dumps({"contexts": [2048.0] * 8})
    rows = []
    excluded = 0
    for values in itertools.product(*GRID.values()):
        m = base
        for p, v in zip(GRID, values, strict=True):
            m = sizing.vary(m, p, v)
        cm = _core.CostModel.from_machine_json(str(MODEL / "config.json"), json.dumps(m))
        best = json.loads(cm.search(plan, state, int(m["device_count"]), [1], "hal"))["best"]
        tpot = math.inf if best is None else best["step"]["tpot"]
        bad = book.excluded(m) if isinstance(book, SiliconBook) else None
        excluded += bad is not None
        rows.append((sizing.machine_cost(m, book), values, tpot, bad))
    assert excluded > 0
    tpots = sorted({r[2] for r in rows if math.isfinite(r[2])})
    targets = [tpots[0] * 1.0001, tpots[len(tpots) // 2], tpots[-1] * 1.5]
    r = sizing.cheapest(MODEL, FRACTILE, GRID, book, targets, workers=1, **KW)  # type: ignore[arg-type]
    assert r.warnings == []
    for c in r.results:
        ok = sorted((cost, v) for cost, v, tp, bad in rows if tp <= c.tpot_target_s and bad is None)
        if not ok:
            assert c.best is None
            continue
        assert c.best is not None
        assert c.best.cost == pytest.approx(ok[0][0], rel=1e-12)
        assert c.best.excluded is None
    # The fastest machine needs the most interface bandwidth, which the reticle rules out: the
    # rule changes the answer.
    fastest = min(rows, key=lambda x: (x[2], x[0]))
    assert fastest[3] is not None


def test_load_prices_dispatches_on_schema(tmp_path: Path) -> None:
    assert isinstance(sizing.load_prices(_write(tmp_path, DOC)), SiliconBook)
    assert isinstance(sizing.load_prices(ROOT / "prices" / "illustrative-relative.yaml"),
                      sizing.PriceBook)  # fmt: skip


def _chiplet_doc(n: int) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(json.dumps(DOC))
    doc["chiplets"] = {"max": n, "overhead_mm2": {"mm2": 20, "source": SRC},
                       "assembly": {"price": 40, "source": SRC}}  # fmt: skip
    return doc


def test_chiplets_take_the_cheapest_split_that_fits(tmp_path: Path) -> None:
    book = load_silicon(_write(tmp_path, _chiplet_doc(4)))
    mono = load_silicon(_write(tmp_path, DOC))
    for area in (100.0, 500.0, 780.0, 1500.0, 3000.0):
        n, a, c = book.split(area)
        options = [(1, area, mono.die_cost(area))] if area <= 800 else []
        options += [(k, area / k + 20, k * mono.die_cost(area / k + 20) + 40 * k)
                    for k in range(2, 5) if area / k + 20 <= 800]  # fmt: skip
        want = min(options, key=lambda o: o[2])
        assert n == want[0]
        assert a == pytest.approx(want[1])
        assert c == pytest.approx(want[2])
    assert book.split(100.0)[0] == 1  # a small die: splitting only adds overhead
    assert book.split(3000.0)[0] == 4  # over the reticle as 1-3 dies


def test_chiplets_make_an_oversize_design_buildable(tmp_path: Path) -> None:
    m = sizing.vary(machine.load(FRACTILE).data, "tier.sram.capacity_bytes", 4e9)
    mono = load_silicon(_write(tmp_path, DOC))
    assert "reticle" in (mono.excluded(m) or "")
    book = load_silicon(_write(tmp_path, _chiplet_doc(4)))
    assert book.excluded(m) is None
    b = book.breakdown(m)
    assert b["chiplets"] >= 2 and b["chiplet_area_mm2"] <= 800
    assert b["area_mm2"] == pytest.approx(b["chiplets"] * b["chiplet_area_mm2"])


def test_chiplet_cost_grows_with_every_resource(tmp_path: Path) -> None:
    """The cheapest split's cost is a minimum of increasing functions: never decreasing."""
    book = load_silicon(_write(tmp_path, _chiplet_doc(8)))
    m = machine.load(FRACTILE).data
    costs = [book.per_device(sizing.vary(m, "tier.sram.capacity_bytes", v * 1e9))
             for v in (0.25, 0.5, 1, 2, 3, 4, 6, 8, 12)]  # fmt: skip
    assert all(b > a for a, b in itertools.pairwise(costs))


def test_chiplets_bad_max(tmp_path: Path) -> None:
    doc = _chiplet_doc(4)
    doc["chiplets"]["max"] = 0
    with pytest.raises(ValueError, match=r"chiplets\.max"):
        load_silicon(_write(tmp_path, doc))


def test_a_published_range_is_taken_at_its_midpoint(tmp_path: Path) -> None:
    """Issue #68: ``range: [lo, hi]`` pins the value to its midpoint, in figures and rates."""
    doc = json.loads(json.dumps(DOC))
    doc["wafer"]["price"] = {"value": 21000, "range": [20000, 22000], "source": SRC}
    doc["memory"]["stacked_dram"] = {"price": 12, "range": [10, 14], "per": "1GB", "source": SRC}
    book = load_silicon(_write(tmp_path, doc))
    assert book.wafer_price == 21000

    for bad, match in [
        ({"value": 20000, "range": [20000, 22000]}, "midpoint: 21000"),  # the low end
        ({"value": 22000, "range": [20000, 22000]}, "midpoint: 21000"),  # the high end
        ({"value": 21000, "range": [22000, 20000]}, "lo < hi"),
        ({"value": 21000, "range": [21000]}, r"\[lo, hi\]"),
    ]:
        doc["wafer"]["price"] = {**bad, "source": SRC}
        with pytest.raises(ValueError, match=match):
            load_silicon(_write(tmp_path, doc))
    doc["wafer"]["price"] = {"value": 21000, "range": [20000, 22000], "source": SRC}
    doc["memory"]["stacked_dram"] = {"price": 10, "range": [10, 14], "per": "1GB", "source": SRC}
    with pytest.raises(ValueError, match=r"memory\.stacked_dram\.price"):
        load_silicon(_write(tmp_path, doc))
