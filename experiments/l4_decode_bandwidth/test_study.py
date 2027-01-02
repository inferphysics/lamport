"""Offline checks. The data here are SYNTHETIC or the published practice run."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study
from study import CARD, FIT, HELDOUT, PRACTICE_TEST, collect, grid


@pytest.fixture(scope="module")
def replay():
    import replay as module

    return module


@pytest.fixture
def fake(tmp_path):
    import synth

    synth.generate(CARD, tmp_path, noise=0.0)
    return tmp_path


def test_heldout_is_new():
    measured = set()
    for path in [*study.KIT.glob("*/*.csv"), *(study.HERE / "practice").glob("*.csv")]:
        if path.name != "telemetry.csv":
            with path.open(encoding="ascii", newline="") as f:
                measured |= {(int(r["pp"]), int(r["pl"])) for r in csv.DictReader(f)}
    assert measured and not grid(HELDOUT) & measured
    assert not {1280, 2816} & {pp for pp, _ in measured}


def test_heldout_lies_inside_the_fit_and_leaves_no_batch_out():
    assert set(HELDOUT[1]) | set(FIT[1]) == set(range(8, 17))
    assert not set(HELDOUT[1]) & set(FIT[1]) and not set(HELDOUT[0]) & set(FIT[0])
    assert min(FIT[0]) < min(HELDOUT[0]) and max(HELDOUT[0]) < max(FIT[0])
    assert all(p % 256 == 0 for p in FIT[0] + HELDOUT[0] + PRACTICE_TEST[0])
    assert max(FIT[0]) + collect.STEPS <= collect.CELLS


def test_recovers_a_synthetic_truth(replay, fake, capsys):
    import synth

    study.main(["fit", str(fake)])
    study.main(["freeze", str(fake)])
    study.main(["heldout", str(fake)])
    doc = replay.yaml.safe_load(replay.calib_path(CARD, fake).read_text())
    bandwidth = doc["tier_read_bytes_per_s"]["gddr"]
    assert bandwidth["n"] == len(FIT[1])
    assert bandwidth["value"] == pytest.approx(0.9 * CARD.nominal_gb_s * 1e9, rel=2e-3)
    assert doc["c0_s"]["value"] == pytest.approx(synth.TRUE_C0, rel=0.05)
    assert "uncalibrated" in capsys.readouterr().out
    study.main(["blocks", str(fake)])


def test_refuses_a_changed_heldout_file(fake):
    study.main(["fit", str(fake)])
    study.main(["freeze", str(fake)])
    with (fake / "heldout.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(SystemExit):
        study.main(["heldout", str(fake)])


def test_measure_refuses_another_protocol():
    with pytest.raises(SystemExit):
        study.measure("0" * 64)


def test_practice_result(capsys):
    study.main(["practice"])
    assert "steps 0.37%  probe 0.57%" in capsys.readouterr().out
