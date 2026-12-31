"""Prospective release-order test. No fitting to the new runs."""

import random
from pathlib import Path
from statistics import mean

from choices_design import PROMPT

# Every ordering of the three servers twice. No sharing across launches.
LAUNCHES = ("SRD", "DRS", "RSD", "SDR", "RDS", "DSR", "RDS", "SDR", "DSR", "RSD", "DRS", "SRD")
NAMES = ("single", "pair", "full", "random")
ORDERS = ("0132", "1203", "2310", "3021")
SPACING_US = 4_000
# Median R launch means for the sorted G4 full-set finishes, blocks 1-12,
# from the original archive. Use this fixed staircase only for predictions.
STAIR_MS = (702.587, 1404.161, 2093.494, 2766.720)
# For each requested number of completed choices, the predicted fastest order.
PICKS = {1: "single", 2: "pair", 4: "full"}


def where(block, arm):
    return Path("order") / f"{block:02d}-{arm}.json"


def schedule(block):
    assert 1 <= block <= len(LAUNCHES)
    for rep in range(-1, 4):
        for idx in ORDERS[(rep + block) % 4]:
            yield rep, NAMES[int(idx)]


def requests(block, rep, order):
    """Permutation of the same sixteen (prompt, seed) pairs across all orders."""
    ident = 5 * block + rep
    prompts = []
    for group in range(4):
        rng = random.Random(31_000_000 + 4 * ident + group)
        prompts.append([rng.randrange(500, 22_000) for _ in range(PROMPT)])
    ids = list(range(4))
    random.Random(32_000_000 + block).shuffle(ids)
    offset = rep % 4
    ids = ids[offset:] + ids[:offset]
    width = {"single": 1, "pair": 2, "full": 4, "random": 4}[order]
    cases = []
    for start in range(0, 4, width):
        for g in ids:
            for i in range(start, start + width):
                seed = 33_000_000 + 16 * ident + 4 * g + i
                cases.append((g, i, prompts[g], seed))
    if order == "random":
        random.Random(34_000_000 + ident).shuffle(cases)
    return cases


def clocks(groups, elapsed):
    """Average time in ms to k completed choices, over the four prompts."""
    buckets = [[] for _ in range(4)]
    for group, t in zip(groups, elapsed, strict=True):
        buckets[group].append(t)
    assert all(len(row) == 4 for row in buckets)
    for row in buckets:
        row.sort()
    return {k: mean(row[k - 1] for row in buckets) for k in PICKS}


def forecast(batch):
    return clocks([row[0] for row in batch], [STAIR_MS[i // 4] for i in range(16)])
