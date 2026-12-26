"""Fixed workloads. Each two-server block shares both the order and prompt IDs."""

from __future__ import annotations

from typing import NamedTuple

MODEL = "models/qwen3-1.7b-base"
MACHINE = "m4-pro-20"
EXTRA = ["--host", "127.0.0.1", "--kv-cache-memory-bytes", "2147483648"]
ARMS = ("baseline", "plan")
# Balanced Latin square. Once in each direction of server order.
ORDER = ("ABDC", "BCAD", "CDBA", "DACB", "CDBA", "DACB", "ABDC", "BCAD")
CONDITIONS = {"A": (6, 96), "B": (6, 1152), "C": (12, 96), "D": (12, 1152)}


class Trial(NamedTuple):
    label: str
    clients: int
    prompt: int
    output: int
    count: int
    seed: int


PRIMARY = Trial("primary", 6, 96, 128, 120, 32000)


def training(session: int) -> list[Trial]:
    cells = [(2, 256), (4, 768), (8, 256), (2, 768), (4, 256), (8, 768)]
    rows = [
        Trial(f"train-{session}-{i}", c, p, 96, 5 * c, 1000 + 6 * session + i)
        for i, (c, p) in enumerate(cells)
    ]
    offset = 2 * session
    return rows[offset:] + rows[:offset]


def pair(block: int) -> tuple[tuple[str, str], list[Trial]]:
    # Each condition appears in each ordinal position once per arm order.
    arms = ARMS if block in (0, 3, 4, 7) else ARMS[::-1]
    rows = [
        Trial(k, *CONDITIONS[k], 128, 72, 4000 + 4 * block + "ABCD".index(k)) for k in ORDER[block]
    ]
    return arms, rows
