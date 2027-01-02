"""Fixed schedule and workloads. All pair and slot indices are one-based."""

from collections.abc import Iterator
from typing import NamedTuple

ORDERS = ["DP", "PD", "DD", "PD", "DP", "PD", "DP", "DD", "DP", "PD"]
MODEL = "Qwen3-0.6B-Base"
CAP = 8
CONTEXT = 1024
SCORE_SEED = 280100
STOCK = (512, 128, CAP, 104)
# (input, output, clients). Interleave lengths and concurrency.
TRAINING = (
    (160, 64, 3),
    (672, 96, 6),
    (320, 160, 10),
    (672, 96, 10),
    (320, 160, 3),
    (160, 64, 6),
    (320, 160, 6),
    (160, 64, 10),
    (672, 96, 3),
)


def training():
    """One client batch of warm-up, then five counted batches' worth per shape."""
    for i, (p, o, c) in enumerate(TRAINING):
        yield p, o, c, 6 * c, 270000 + i


class Cell(NamedTuple):
    n: int
    trigger: int
    staggered: bool = False

    @property
    def label(self) -> str:
        suffix = "split" if self.staggered else "early" if self.trigger == 32 else "late"
        return f"{self.n}-{suffix}"

    def outputs(self, pair: int) -> list[int]:
        if not self.staggered:
            return [192] * self.n
        first, other = {7: (84, 210), 8: (80, 208)}[self.n]
        out = [other] * self.n
        out[(pair - 1) % self.n] = first
        return out


CELLS = (
    Cell(8, 32),
    Cell(7, 144),
    Cell(6, 32),
    Cell(8, 32, True),
    Cell(7, 32),
    Cell(8, 144),
    Cell(7, 32, True),
    Cell(6, 144),
)


def stock(pair: int):
    return (*STOCK, SCORE_SEED + pair)


def trials(pair: int) -> Iterator[tuple[Cell, bool, int]]:
    """Cycle through all first cells across the eight non-null pairs."""
    real = sum(o != "DD" for o in ORDERS[: pair - 1])
    shift = real if ORDERS[pair - 1] != "DD" else pair - 1
    for j in range(len(CELLS)):
        index = (j + shift) % len(CELLS)
        arrival_first = (index + shift) % 2 == 0
        for arrival in (arrival_first, not arrival_first):
            yield CELLS[index], arrival, 310000 + pair * 100 + 2 * index + int(arrival)
