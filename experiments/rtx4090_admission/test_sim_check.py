"""Check the simulator clock against a constant-step server."""

import pytest
from design import CELLS
from sim_check import matched


def test_release_in_simulator():
    engine = (lambda _plan, _state: 0.001, "{}")
    for cell in CELLS:
        for limit in (8, 9):
            wait, service = matched(engine, cell, limit)
            expected = min(cell.outputs(1)) - cell.trigger if cell.n == limit else 0
            assert wait == pytest.approx(expected)
            assert service == pytest.approx(1)
