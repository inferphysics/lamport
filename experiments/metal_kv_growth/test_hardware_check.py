"""Validate the base case and reject incomplete or damaged Metal samples."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hardware_check import ORDERS, verify


def test_native_order():
    assert all(sorted(col) == list(ORDERS[0]) for col in zip(*ORDERS, strict=True))


@pytest.fixture
def row():
    # Known small synthetic fixture. Four warm-ups are excluded only from timing.
    return {
        "sum": int(np.random.RandomState(99).randint(1, 33, size=1 << 20, dtype=np.uint32).sum()),
        "mib": 4,
        "output_bytes": 8192,
        "ns": [[1, 1]] * 4 + [[32, 64]] * 21,
    }


def test_rates(row):
    assert verify(row, 4, 32, np.random.RandomState(99)) == [2**17, 2**16]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("sum", 0),
        ("output_bytes", 0),
        ("ns", [[1, 1]] * 24),
        ("ns", [[0, 1]] * 25),
        ("ns", [[2, 1]] * 25),
    ],
)
def test_invalid(row, field, bad):
    with pytest.raises(AssertionError):
        verify({**row, field: bad}, 4, 32, np.random.RandomState(99))
