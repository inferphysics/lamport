"""Tests of the extra diagnostics and complete archive."""

from fractions import Fraction
from random import Random

import pytest
from choices_design import HERE, read
from decision import LAUNCHES, RULES, evaluate, finishes
from decision_limits import TRIPLES, collect, details, lower
from decision_plot import draw
from decision_replay import launch

STAIR = [1, 2, 3, 4]
SLOTS = [x for x in STAIR for _ in range(4)]


def fixture(times):
    return {
        m: [finishes(["ABCD".index(c) for c in rule if c != " "], times)]
        for m, rule in RULES.items()
    }


def test_diagnostic():
    assert len(TRIPLES) == 70
    # On the ideal queue the best witness is tight, yet caller outcomes reverse.
    assert lower(list(map(Fraction, SLOTS))) == Fraction(11, 12)
    r = details(fixture(SLOTS))
    assert r["bound"] == pytest.approx(11 / 12)
    assert r["gain"] == pytest.approx(1 / 12)
    assert r["room"] == pytest.approx(0)
    assert r["k1"] == pytest.approx(1 / 3)
    assert r["k2"] == pytest.approx(-1 / 3)
    assert r["uniform"] == pytest.approx(0) and r["last"] == 0
    with pytest.raises(AssertionError):
        lower(SLOTS[::-1])


def test_witness_survives_noise_and_reordering():
    rng = Random(998)
    for _ in range(20):
        times = [rng.randrange(16) for _ in range(16)]
        sorted_times = sorted(times)
        least = lower(sorted_times)
        assert least >= 0
        assert lower([x * 2 + 100 for x in sorted_times]) == pytest.approx(2 * least)
        for loss in evaluate(fixture(times))[1].values():
            assert max(loss.values()) + 1e-8 >= least


def test_common_shift():
    runs = fixture(SLOTS)
    slower = fixture([t + 3 for t in SLOTS])
    r = details({**runs, "split": slower["split"]})
    # Mix spends two thirds of its draws on Split. Shifting all its times
    # leaves its opportunity cost unchanged but increases actual waits.
    assert r["gain"] == pytest.approx(1 / 12)
    assert r["uniform"] == pytest.approx(-2)
    assert r["last"] == -2


def test_archived_plot():
    rows, swaps = collect(HERE / "decision")
    assert set(rows) == set(swaps) == {"R", "D", "S"}
    assert all(len(v) == 12 for v in rows.values())
    assert draw(rows) == (HERE / "decision.svg").read_text(encoding="utf-8")


def test_bad_launch():
    # A plausible replacement call must not survive even if the counts match.
    first = read(HERE / "decision" / "01.json")[0]
    arm = LAUNCHES[0][0]
    with pytest.raises(AssertionError):
        launch(first, 1, LAUNCHES[0][1])
    call = first["waves"][-1]["calls"][-1]
    call[2] += 1
    with pytest.raises(AssertionError):
        launch(first, 1, arm)
    call[2] -= 1
    call[7] = call[6] - 1
    with pytest.raises(AssertionError):
        launch(first, 1, arm)
    call[7] = call[6]
    first["waves"].pop()
    with pytest.raises(ValueError):
        launch(first, 1, arm)
