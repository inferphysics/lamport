"""The unit is the restart pair, including for uncertainty."""

import math

import pytest
from contrasts import bootstrap, contrasts, effects, errors, forecast, paired
from design import CELLS


def test_resampling_stratifies():
    m, lo, hi = bootstrap([0.5] * 4, [2.0] * 4)
    assert m == lo == hi == 1.0
    m, lo, hi = bootstrap([0.5] * 3 + [2.0], [1.0] * 4)
    assert math.isclose(m, 2 ** (-0.25))
    assert 0 < lo < m < hi
    with pytest.raises(ValueError, match="balanced"):
        bootstrap([1.0] * 3, [1.0] * 5)


def test_forecast():
    y = forecast(2.5)
    assert y["8-early"]["first"] == y["8-split"]["mean"] == 400
    assert y["8-late"]["first"] == y["8-split"]["first"] == 120
    assert y["7-split"]["mean"] == y["7-early"]["first"] == 0
    exact = {k: {"queue": v["first"]} for k, v in y.items()}
    err = errors(exact, y)
    assert err == {"first": 0.0, "mean": 280 / 3, "zero": 640 / 3}


def test_subtract_controls_then_pair():
    def fake(delay):
        obs = {}
        for cell in CELLS:
            delta = delay if cell.n == 8 else 0
            obs[cell.label, False] = {"drain": 100 - delta, "stall": 4}
            obs[cell.label, True] = {"ttft": 4 + delta, "drain": 100 + delta, "stall": 8}
        return effects(obs)

    diff = paired(fake(10), fake(25))
    assert contrasts(diff, "ttft")["step"] == 15
    assert contrasts(diff, "stall_cost")["step"] == 0
    assert contrasts(diff, "drain_cost")["step"] == 30
    assert contrasts(diff, "drain_cost")["spare"] == 0
    assert contrasts(diff, "ttft")["relief"] == 0
    assert contrasts(paired(fake(25), fake(10)), "ttft")["step"] == -15
