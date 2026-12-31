"""Small CPU-only audit checks. Run explicitly from this directory."""

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from growth_design import (
    BLOCKS,
    GRID,
    HERE,
    PERM,
    STEPS,
    inputs,
    order,
    pairs,
    read,
)
from growth_replay import aggregate, grid, load, spec, validate


@pytest.mark.parametrize("split", GRID)
def test_balance(split):
    arms = PERM[split][0]
    width = len(arms)
    places = Counter()
    perms = Counter()
    for i in range(BLOCKS):
        rows = list(order(split, i))
        assert len(rows) == 6 * width
        for j in range(6):
            group = rows[j * width : (j + 1) * width]
            (key,) = {r[:2] for r in group}
            places[key, j] += 1
            perms[key, "".join(r[2] for r in group)] += 1
    for key in pairs(split):
        assert [places[key, j] for j in range(6)] == [2] * 6
        for perm in PERM[split]:
            assert perms[key, perm] == BLOCKS // len(PERM[split])


def test_prefix():
    w, x, r = (inputs(7, 12, 768, arm) for arm in "WXR")
    assert len(w) == len(x) == 12 and r == x
    assert w == [row[:-1] for row in x] and len(w[0]) == 768 - STEPS - 8
    assert inputs(8, 12, 768, "X") != x


def test_grid():
    fit, test = ([spec(split, *k) for k in grid(split)] for split in GRID)
    assert len(fit) == len(test) == 12
    for field in ("isl", "concurrency"):
        assert {p[field] for p in fit}.isdisjoint(p[field] for p in test)
    assert len({(p["model"], p["tp"], p["concurrency"]) for p in test}) == 3
    with pytest.raises(AssertionError):
        spec("test", 12, 768, "R")


def test_block_med():
    # Keep an outlier in the arithmetic mean within a block.
    rows = [{"ns": [1] * 63 + [1 + 64 * i]} for i in range(BLOCKS)]
    assert aggregate(rows) == pytest.approx(6.5e-9, abs=1e-15)
    assert aggregate(rows, omit=11) == pytest.approx(6e-9, abs=1e-15)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("ns", [1] * 63),
        ("ns", [True] * 64),
        ("ns", [0] * 64),
        ("capacity", [512, 512, 768]),
        ("prompt_sha256", "0" * 64),
        ("live", 449),
        ("tokens_sha256", "bad"),
        ("arm", "R"),
    ],
)
def test_reject_mutation(field, bad):
    row = read(HERE / "fit/block-00.json")["cells"][0]
    key = next(order("fit", 0))
    validate(row, key, 0)
    with pytest.raises(AssertionError):
        validate({**row, field: bad}, key, 0)


def test_fit_archive():
    samples, _, _ = load(HERE, "fit")
    assert set(samples) == set(grid("fit"))


def test_paired():
    from growth_report import paired

    a = [1000000] * STEPS
    b = [1000000] * (STEPS - 1) + [65000000]
    assert paired(b, a) == (0, 64, 1)
    assert paired(a, b) == (0, -64, -1)
    with pytest.raises(AssertionError):
        paired(a[:-1], b)


def test_time_shift():
    from growth_replay import grid, spec

    for split in GRID:
        points = [spec(split, *k) for k in grid(split)]
        for w, x in zip(points[::2], points[1::2], strict=True):
            assert w["concurrency"] == x["concurrency"]
            assert w["isl"] + 1 == x["isl"]
            assert (w["isl"] + w["osl"]) % 256 == 0


def test_control_capacity():
    # Validate the intervention on a synthetic row. It must already be extended.
    from growth_design import fingerprint

    row = dict(
        batch=12,
        boundary=768,
        arm="R",
        live=705,
        capacity=[768, 1024, 1024],
        ns=[1] * 64,
        tokens_sha256="f" * 64,
        prompt_sha256=fingerprint(inputs(0, 12, 768, "R")),
    )
    validate(row, (12, 768, "R"), 0)
    with pytest.raises(AssertionError):
        validate({**row, "capacity": [768, 768, 1024]}, (12, 768, "R"), 0)


def test_full_archive():
    from growth_report import audit

    train, held, fit, test, doc, times, preds = audit()
    assert len(train) == len(held) == len(preds) == len(times) == 12
    assert len(fit) == 12 and len(test) == 18 and len(doc["bandwidth"]) == 189
    assert all(len(g) == BLOCKS for g in test.values())
    assert set(preds) == {p.id for p in held}
