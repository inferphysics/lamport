"""Predetermined split and balanced run order for one MLX decode experiment."""

from itertools import product

STEPS = 64
FIELDS = ("block", "batch", "prompt", "steps", "elapsed_ns")
GRID = {
    "fit": tuple(product((2, 4, 6, 8), (64, 192, 384))),
    "heldout": tuple(product((3, 5, 7), (96, 144, 288, 352))),
}


def plan(split):
    """Williams design for twelve cells. Consecutive differences cover 1..11 modulo 12."""
    cells = GRID[split]
    order = (0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6)
    for block in range(len(cells)):
        for index in order:
            yield block, *cells[(index + block) % len(cells)]
