"""Ensure the follow-up cannot change the scheduled workload or the primary flags."""

import json

import pytest
import server
from design import CELLS
from prefill_grid import GRIDS, dispatches, grid_values, options, schedule


def test_grid_inputs():
    for block in (1, 2):
        inputs = list(schedule(block))
        assert len(inputs) == len({x[-1] for x in inputs}) == 21
        measured = [[c.n for k, c, _ in inputs if k == i] for i in range(1, 7)]
        assert len(set(map(tuple, measured))) == 6
        assert all(sorted(ns) == [6, 7, 8] for ns in measured)
        assert all(cell in CELLS for _, cell, _ in inputs)
    original = server.EXTRA.copy()
    for label, sizes in GRIDS.items():
        with options(label):
            assert server.EXTRA[:-3] == original
            assert json.loads(server.EXTRA[-1]) == {"prefill_cudagraph_capture_token_sizes": sizes}
        assert original == server.EXTRA


def test_grid_log():
    row = b"|    71  |  72 | 1 | CUDAGraphMode.PIECEWISE | 2 |\n"
    assert dispatches(row * 2) == [[71, 72, "PIECEWISE", 4]]
    with pytest.raises(ValueError, match="dispatch padding"):
        dispatches(row.replace(b"72", b"73"))
    assert grid_values(b"grid': [1, 2, 4]", b"grid") == [1, 2, 4]
    same = b"grid': [1, 2, 4]\n"
    assert grid_values(same * 2, b"grid") == [1, 2, 4]
    with pytest.raises(ValueError, match="grid log"):
        grid_values(same + b"grid': [1, 4]", b"grid")
    with pytest.raises(ValueError, match="grid log"):
        grid_values(b"", b"grid")


def test_incremental_coverage():
    from grid_audit import cutoff

    c = [[64, 64, "PIECEWISE", 7], [70, 70, "PIECEWISE", 7], [71, 72, "PIECEWISE", 7]]
    assert cutoff(c, "C")
    assert not cutoff(c, "B")
    assert not cutoff(c[:2], "C")
    c[2] = [71, 71, "NONE", 7]
    assert cutoff(c, "B")
    assert not cutoff(c, "C")
    c[2][-1] = 6
    assert not cutoff(c, "B")


def test_followup_records():
    from grid_audit import published

    published()
