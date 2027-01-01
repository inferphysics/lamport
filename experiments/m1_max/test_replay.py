"""CPU-only protocol and reproduction checks."""

import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from design import FIELDS, GRID, STEPS, plan
from probe import DENSE, TRIALS, dense_peak, read_samples
from replay import RAW, observations, point

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize("split", GRID)
def test_positions_and_directed_neighbors(split):
    cells = GRID[split]
    rows = list(plan(split))
    assert len(rows) == 144
    blocks = [rows[i : i + 12] for i in range(0, 144, 12)]
    for block, group in enumerate(blocks):
        assert Counter(group) == Counter((block, *cell) for cell in cells)
    for pos in range(12):
        assert Counter(group[pos][1:] for group in blocks) == Counter(cells)
    pairs = Counter(pair for group in blocks for pair in itertools.pairwise(r[1:] for r in group))
    assert pairs == Counter(itertools.permutations(cells, 2))


def test_unseen_batch_and_prompt():
    for column in (0, 1):
        fit = {cell[column] for cell in GRID["fit"]}
        assert fit.isdisjoint(cell[column] for cell in GRID["heldout"])


def test_probe_units_and_missing_trial():
    rows = {str(n): [2 * n**3 * rounds // 1024] * TRIALS for n, rounds in DENSE.items()}
    assert dense_peak({"gemm_ns": rows}) == 1.024e12
    rows["1024"].pop()
    with pytest.raises(ValueError, match="times in ns"):
        dense_peak({"gemm_ns": rows})


def test_read_units():
    rows = {str(n): [n * 4096] * TRIALS for n in (96, 192, 288)}
    runs = read_samples({"read_ns": rows})
    assert len(runs) == 3 * TRIALS
    for row in runs:
        assert row["bytes"] / row["seconds"] == pytest.approx(256e9)


def test_batch_step_is_not_divided_by_concurrency(tmp_path):
    path = tmp_path / "times.csv"
    with path.open("w", newline="", encoding="ascii") as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        for run in plan("fit"):
            writer.writerow([*run, STEPS, STEPS * 1_000_000])
    data = observations(path, "fit")
    assert data[2, 64] == data[8, 384] == [0.001] * 12
    with pytest.raises(ValueError, match="invalid run"):
        observations(path, "heldout")


@pytest.mark.parametrize("fault", ["omitted", "extra", "swapped", "missing_step", "zero_time"])
def test_reject_damaged_capture(tmp_path, fault):
    rows = [[*run, STEPS, 100] for run in plan("heldout")]
    if fault == "omitted":
        rows.pop()
    elif fault == "extra":
        rows.append(rows[0])
    elif fault == "swapped":
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "missing_step":
        rows[0][-2] -= 1
    else:
        rows[0][-1] = 0
    path = tmp_path / "times.csv"
    with path.open("w", newline="", encoding="ascii") as out:
        csv.writer(out).writerows([FIELDS, *rows])
    with pytest.raises(ValueError):
        observations(path, "heldout")


def test_published_corpus_matches_every_cell():
    data = observations(HERE / "heldout.csv", "heldout")
    expected = [point("heldout", k, v, f"{RAW}/heldout.csv") for k, v in data.items()]
    assert yaml.safe_load((HERE / "heldout.yaml").read_text(encoding="utf-8")) == {
        "points": expected
    }
    assert observations(HERE / "fit.csv", "fit").keys().isdisjoint(data)


def test_shipped_probe_matches_fit():
    raw = json.loads((HERE / "probe.json").read_text(encoding="ascii"))
    rows = read_samples(raw)
    fit = yaml.safe_load((HERE / "m1-max-24.calib.yaml").read_text(encoding="utf-8"))
    value = fit["tier_read_bytes_per_s"]["unified"]
    assert value["n"] == len(rows)
    assert value["value"] == pytest.approx(sum(r["bytes"] / r["seconds"] for r in rows) / len(rows))
