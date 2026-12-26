"""Offline integrity checks for raw blocks, split, fitted data, and per-token units."""

from __future__ import annotations

import csv
import json
import statistics

import pytest
import replay
import yaml
from collect import BLOCKS, STEPS, WARM, check_rows
from lamport import _core, public


def test_independent_shapes_and_tpot():
    fit, held = replay.observations("fit"), replay.observations("heldout")
    assert (len(fit), len(held)) == (9, 10)
    for axis in (0, 1):
        assert {p[axis] for p in fit}.isdisjoint({p[axis] for p in held})
    for points in (fit, held):
        assert all(pp != WARM and len(ts) == BLOCKS for (pp, _), ts in points.items())
    corpus = public.load_corpus(replay.HERE / "heldout.yaml")
    assert {(p.isl, p.concurrency) for p in corpus} == held.keys()
    for p in corpus:
        assert p.single_batch and p.osl == STEPS and p.metric == "tpot"
        assert p.value == statistics.median(held[p.isl, p.concurrency])


@pytest.mark.parametrize("change", ["duplicate", "wrong_count", "throughput"])
def test_rejects_corrupted_block(change: str):
    with (replay.HERE / "fit.csv").open(encoding="ascii") as f:
        rows = [r for r in csv.DictReader(f) if r["block"] == "1"]
    if change == "duplicate":
        rows[1] = rows[0]
    elif change == "wrong_count":
        rows[-1]["n_kv"] = "0"
    else:
        rows[-1]["speed_tg"] = "0"
    with pytest.raises(ValueError):
        check_rows(rows, "fit", 1)


def test_rebuilds_calibration_from_training_data(tmp_path):
    groups = replay.observations("fit")
    raw = [replay.point("fit", pp, pl, ts) for (pp, pl), ts in groups.items()]
    train = tmp_path / "fit.yaml"
    replay.save(train, {"points": raw})
    measurements = tmp_path / "measurements.yaml"
    replay.save(measurements, replay.kit(public.load_corpus(train), tmp_path))
    rebuilt = yaml.safe_load(_core.calibrate_fit(str(measurements)))
    calib = replay.HERE / f"{replay.MACHINE}.calib.yaml"
    published = json.loads(_core.load_calibration(str(calib))[0])
    for key in ("c0_s", "c1_s"):
        assert rebuilt[key]["n"] == published[key]["n"] == 9
        assert rebuilt[key]["value"] == pytest.approx(published[key]["value"], abs=1e-12)
    bw = "tier_read_bytes_per_s"
    assert rebuilt[bw]["gddr"]["n"] == 33
    assert rebuilt[bw]["gddr"]["value"] == pytest.approx(published[bw]["gddr"]["value"])
