"""Repack successive pairs of TP8 stacks, preserving each bus and both page halves."""

from __future__ import annotations

import math
import runpy
from pathlib import Path

BASE = runpy.run_path(str(Path(__file__).with_name("replay.py")))
CHANNELS, ROWS, PAGES = BASE["CHANNELS"], BASE["ROWS"], BASE["PAGES"]
PAIRS = 78
# Old start, new start, number of bank pairs. Reuse four groups whole.
# The two 15-pair groups each send one pair to the last 14-pair group.
RUNS = (
    (0, 0, 12),
    (12, 26, 12),
    (24, 12, 14),
    (38, 76, 1),
    (39, 52, 12),
    (51, 64, 12),
    (63, 38, 14),
    (77, 77, 1),
)
FOLD = tuple(dst + i for _, dst, size in RUNS for i in range(size))
BACK = tuple(FOLD.index(i) for i in range(PAIRS))
# Control: transpose the plane and the pair column within each bank row.
TRANSPOSE = tuple(26 * (i % 3) + 2 * ((i % 39) // 3) + i // 39 for i in range(PAIRS))


def locate(page: int) -> tuple[int, int, int, int]:
    """Page p in the second shard has index PAGES + p on this device."""
    shard, local = divmod(page, PAGES)
    channel, plane, even, row = BASE["decode"](local)
    z, pair = divmod(FOLD[39 * plane + even // 2], 26)
    return CHANNELS * shard + channel, z, 2 * pair, row


def inverse(channel: int, plane: int, bank: int, row: int) -> int:
    shard, c = divmod(channel, CHANNELS)
    z, pair = divmod(BACK[26 * plane + bank // 2], 39)
    return shard * PAGES + BASE["encode"](c, z, 2 * pair, row)


def check_pages() -> None:
    assert [src + i for src, _, size in RUNS for i in range(size)] == list(range(PAIRS))
    for page in range(2 * PAGES):
        c, z, b, r = locate(page)
        assert 0 <= c < 60 and 0 <= z < 3 and 0 <= r < 1280
        assert 0 <= b < 52 and b % 2 == 0
        assert inverse(c, z, b, r) == inverse(c, z, b + 1, r) == page


def before(pair: int) -> int:
    return 3 * (pair // 39) + min(2, pair % 39 // 12)


def after(pair: int) -> int:
    return 2 * (pair // 26) + int(pair % 26 >= 12)


def worst_extra(mapping: tuple[int, ...]) -> int:
    """Worst extra cold group touches in one row on one channel, over every subset."""
    edges = {(before(i), after(j)) for i, j in enumerate(mapping)}
    # Fix the active old groups. Taking all pairs in those groups maximizes
    # the new count. Thus 64 masks suffice instead of 2**78 subsets.
    worst = 0
    for mask in range(64):
        opened = {dst for src, dst in edges if (1 << src) & mask}
        worst = max(worst, len(opened) - mask.bit_count())
    return worst


def touches(start: int, length: int, batch: int) -> tuple[int, int, int]:
    """Distinct cold (channel, row, group) keys, both shards together."""
    original, transpose, folded = set(), set(), set()
    for offset in range(start, start + length):
        for request in range(batch):
            page = BASE["packed"](offset, request)
            q, c = divmod(page, CHANNELS)
            row, pair = divmod(q, PAIRS)
            original.add((c, row, before(pair)))
            transpose.add((c, row, after(TRANSPOSE[pair])))
            folded.add((c, row, after(FOLD[pair])))
    # The second KV head has the same trace on a disjoint set of buses.
    return 2 * len(original), 2 * len(transpose), 2 * len(folded)


def budget() -> tuple[int, int, int]:
    """Keep both shards page aligned. Drop one copy of each norm and its scale page."""
    pages, scales, _ = BASE["budget"]()
    norms = BASE["LAYERS"] * 2
    data, extra = 2 * pages - 2 * norms, 2 * scales - norms
    return data, extra, 2 * PAGES * 95 // 100 - data - extra


def layout(
    density: float, *, pitch: int = 2, bands: int = 1, fixed_grid: bool = False
) -> tuple[int, int, int, int, int]:
    """Smallest square on the bond grid for regular, unrotated 4 x 13 tiles."""

    def tile(w: int) -> tuple[int, int]:
        return math.ceil(20 * 2**20 / (pitch**2 * density * w)), math.ceil(3264 / (4 * w))

    height, pads = tile(88)
    best = max(15 * 4 * 88, 4 * (13 * height + bands * pads)), 15, 88, height, pads
    # Even one tile spans 4*w sites. No wider candidate can improve this bound.
    for w in range(1, best[0] // 4 + 1):
        h, gap = tile(w)
        for across in range(1, 61):
            if 60 % across == 0 and (not fixed_grid or across == 15):
                side = max(4 * w * across, (13 * h + bands * gap) * (60 // across))
                best = min(best, (side, across, w, h, gap))
    return best


def ring_traffic() -> tuple[int, int, int]:
    """Track the source ranks in each chunk of one BF16 all-reduce on four devices."""
    chunk_bytes = 32 * 8192 * 2 // 8  # two directions, four chunks per direction
    sent = [0] * 4
    for direction in (1, -1):
        # The two rings run concurrently over disjoint halves. A bit identifies
        # a contributor. Read every send before mutating any receive in the round.
        masks = [[1 << r] * 4 for r in range(4)]
        for step in range(6):
            chunks = [(r - direction * step) % 4 for r in range(4)]
            payload = [masks[r][c] for r, c in enumerate(chunks)]
            for r, c in enumerate(chunks):
                dst = (r + direction) % 4
                if step < 3:  # reduce-scatter
                    assert masks[dst][c] & payload[r] == 0
                    masks[dst][c] |= payload[r]
                else:  # all-gather
                    assert payload[r] == 0b1111
                    masks[dst][c] = payload[r]
                sent[r] += chunk_bytes
        assert all(row == [0b1111] * 4 for row in masks)
    assert len(set(sent)) == 1
    return 6, chunk_bytes, sent[0]


def bill(
    area: float, wafer: float = 5992, *, layers: int = 3, independent: bool = False
) -> tuple[int, float]:
    """Recompute card cost for a four-device card, including a yield stress."""
    ratio = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * (ratio**2 - math.sqrt(2) * ratio))
    dram = 0.975 * (1 + 0.08 * area / 1000) ** -10
    logic = (1 + 0.09 * area / 1000) ** -10
    good = logic * dram ** (layers if independent else 1) * 0.95**layers * 0.99
    one = ((9500 + layers * (wafer + 1000)) / sites + 10) / good + area * 0.025253
    return sites, 4 * one


def main() -> None:
    check_pages()
    print("verified pages", 2 * PAGES, "budget", *budget())
    print("worst extra, transposed and folded", worst_extra(TRANSPOSE), worst_extra(FOLD))
    print("batch, window, total cold touches: original, transposed, folded")
    for batch in (1, 8, 16, 32):
        for length in (8, 30, 64, 256):
            # Prefix and suffix at each layer. Count the full layer only once.
            starts = sorted({256 * layer + j for layer in range(80) for j in (0, 256 - length)})
            traces = [touches(s, length, batch) for s in starts]
            print(batch, length, *(sum(col) for col in zip(*traces, strict=True)))
    print("rounds, bytes per port per round, total sent per rank", ring_traffic())
    logic = 9.14 + 20.08 + 13 * 0.63 + 8 * 2**20 * 0.274e-6 + 225.792 * 0.31884
    for pitch, bands in ((3, 2), (3, 1), (2, 2), (2, 1)):
        grid = layout(590, pitch=pitch, bands=bands)
        print("pitch, bands", pitch, bands, grid, *bill(max(logic, (grid[0] * pitch / 1000) ** 2)))
    for density in (590, 580, 560.5, 531):
        for fixed in (False, True):
            grid = layout(density, fixed_grid=fixed)
            print("density", density, fixed, grid, *bill(max(logic, (0.002 * grid[0]) ** 2)))
    area = 10.584**2
    for extra in (0, 1, 2.5, 10, 15):
        print("logic adder", extra, *bill(max(area, logic + extra)))
    print("wafer $7000", *bill(area, 7000))
    print("independent DRAM yields", *bill(area, independent=True))
    # Compare the 2 um and 3 um shared-band layouts, allowing a separate
    # process penalty on each of the three joins of the 2 um design.
    control = bill(10.620**2)[1]
    price = bill(area)[1]
    slope = bill(area, 5993)[1] - price
    print("break-even DRAM wafer", 5992 + (control - price) / slope)
    package = 4 * area * 0.025253
    print("break-even yield per bond", 0.95 * ((price - package) / (control - package)) ** (1 / 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all checks are active.")
    main()
