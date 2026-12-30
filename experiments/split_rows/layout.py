"""Geometric and access checks for the paired-edge proposal.

Run with Python from the project root. Units are um and ns unless noted.
These are checks on budgets and logical addressing, not a routed die.
"""

from __future__ import annotations

import math
import runpy
from collections import Counter
from itertools import product
from pathlib import Path

HOME = Path(__file__).resolve().parent
IM = runpy.run_path(str(HOME / "control/image.py"))
R = IM["R"]
NX, NY = 64, 65
WIDTH, HEIGHT = 1176, 930
COLS, LINES = 512, 416
CELL = 0.001
FILL = 71 / 83
X = math.sqrt(CELL * 37.9 / 33.1)
Y = CELL / X
PORT = WIDTH * HEIGHT
ROWS = int(R["ROWS"])


def stripe(bank: int, row: int) -> int:
    """Logical stripe within a side. The other side supplies the upper bank."""
    return 4 * (bank % 16) + 2 * (bank // 16 % 2) + row // LINES


def cell(bank: int, row: int, beat: int, wire: int) -> tuple[int, int, int, int]:
    """Return mat (x,y), wordline and bitline for one bit in a bank."""
    if not (0 <= bank < 64 and 0 <= row < ROWS and 0 <= beat < 16 and 0 <= wire < 1024):
        raise ValueError((bank, row, beat, wire))
    y = stripe(bank, row)
    x = bank // 32 * 32 + 2 * beat + wire // COLS
    if y == 0 and wire % 2 == 0:
        y = 64
    return x, y, row % LINES, wire % COLS


def address(x: int, y: int, line: int, bit: int) -> tuple[int, int, int, int]:
    if not (0 <= x < NX and 0 <= y < NY and 0 <= line < LINES and 0 <= bit < COLS):
        raise ValueError((x, y, line, bit))
    if (y == 0 and bit % 2 == 0) or (y == 64 and bit % 2 == 1):
        raise ValueError("unused half of edge mat")
    k = y % 64
    bank = x // 32 * 32 + k // 2 % 2 * 16 + k // 4
    return bank, (k % 2) * LINES + line, x // 2 % 16, x % 2 * COLS + bit


def conflicts(open_rows: list[int]) -> int:
    """Each interior mat taps the strips before and after it. The ends share a code."""
    taps = Counter(t for k in open_rows for t in ((k - 1) % 64, k))
    return sum(n - 1 for n in taps.values())


def array_check() -> int:
    """Factor the row and column permutations. Exhaust both sides and both edge polarities."""
    assert ROWS == 2 * LINES
    coords = set()
    for bank, row in product(range(64), range(ROWS)):
        k = stripe(bank, row)
        coords.add((bank // 32, k, row % LINES))
        for bit in (0, 1):
            assert address(*cell(bank, row, 0, bit)) == (bank, row, 0, bit)
    assert len(coords) == 64 * ROWS
    # The beat and wire mapping depends only on the side and on k == 0.
    for bank, row in product((0, 32), (0, LINES)):
        bits = set()
        for beat, wire in product(range(16), range(1024)):
            c = cell(bank, row, beat, wire)
            assert address(*c) == (bank, row, beat, wire)
            bits.add(c)
        assert len(bits) == 16384
    group: set[tuple[int, int]] = set()
    for half, row in product(range(2), range(ROWS)):
        banks = [16 * half + i for i in range(16)]
        codes = [stripe(bank, row) for bank in banks]
        assert codes == [stripe(bank + 32, row) for bank in banks]
        assert conflicts(codes) == 0
        group.update((k, row % LINES) for k in codes)
    assert len(group) == 64 * LINES
    assert conflicts(list(range(16))) == 15
    assert conflicts([0, 63]) == 1
    return len(coords) * 2048


def fifo(head: bool, slip: int = 0) -> tuple[int, int, int]:
    """Replay a whole template at single-port SRAM terminals, one 128-byte beat at a time.

    Slot and beat identify the address. Track the page tag separately to detect
    stale reads and early overwrites, including partial-stripe handoffs.
    slip=1 retimes data one tick later to test the conflict detector.
    """
    span, writer, reader = IM["program"](head)
    write = [-1] * span
    next_slot = 0
    for desc in writer:
        if desc.args[0] != 2:
            continue
        at = desc.time + 16 + slip
        assert desc.args[4] == next_slot % 24
        for i in range(32):
            assert write[at + i] == -1
            write[at + i] = 32 * next_slot + i
        next_slot += 1
    seen = 0
    read = [(-1, 0)] * span
    for desc in reader:
        slot, count, _, _, length = desc.args
        assert slot == seen % 384 and 32 * math.ceil(count / 16) <= length
        for j in range(0, count, 16):
            for i in range(32):
                t = desc.time + 32 * (j // 16) + i
                assert read[t][0] == -1
                read[t] = (32 * (seen + j) + i, min(count - j, 16))
        seen += count
    assert seen == next_slot * 16
    # Every port is written together. A tag is retired on its only read.
    tags = [[-1] * (24 * 32) for _ in range(16)]
    overlap = collisions = moved = 0
    for w, (r, n) in zip(write, read, strict=True):
        if w >= 0 and n:
            overlap += n
            if w % 2 == r % 2:
                collisions += n
        if w >= 0:
            for bank in tags:
                assert bank[w % 768] == -1
                bank[w % 768] = w
        if n:
            base, beat = divmod(r, 32)
            for p in range(base, base + n):
                tag = p // 16 * 32 + beat
                bank = tags[p % 16]
                assert bank[tag % 768] == tag
                bank[tag % 768] = -1
                moved += 1
    assert all(max(bank) == -1 for bank in tags)
    assert moved == seen * 32
    return moved, overlap, collisions


def size(
    cell_area: float = CELL,
    fill: float = FILL,
    spare_col: int = 8,
    ecc: int = 0,
    mats: int = NY,
) -> float:
    return NX * mats * (COLS + spare_col + 4 + ecc) * (LINES + 8 + 4) * cell_area / fill


def pitch_budget() -> tuple[float, float]:
    """Band width per local word driver and height per sensing strip."""
    return (WIDTH - NX * 524 * X) / (NX + 1), (HEIGHT - NY * 428 * Y) / (NY - 1)


def sell(need: float) -> tuple[float, float]:
    """Isotropically grow the core with unchanged strip and rim, fixed process and test rule."""
    k = max(1.0, math.sqrt(need / PORT))
    area = (4 * (WIDTH * k + 24) + 48) * (4 * HEIGHT * k + 48) * 1e-6
    return area, R["etched"](math.sqrt(area))


def density_check(fraction: float) -> float:
    return 64 * ROWS * 2048 * 8 * fraction * 1e6 / (0.59 * 2**30)


def pad_map() -> dict[tuple[int, int], str]:
    """Map external signal sites from the top. Opposite sides reverse clockwise order."""
    result: dict[tuple[int, int], str] = {}
    wires = ["AUX", *[f"D{i}" for i in range(8)], "CLK+", "CLK-"]
    wires += [f"D{i}" for i in range(8, 16)] + ["FEC"]

    def add(x: int, y: int, name: str) -> None:
        assert 0 <= x < 53 and 0 <= y < 41 and (x, y) not in result
        result[x, y] = name

    for right, lane, lower in product(range(2), range(3), range(2)):
        end = "E" if right else "W"
        direction = "TX" if right != lower else "RX"
        for k, wire in enumerate(wires):
            depth = 3 * lane + 2 * (k % 2)
            add(
                52 - depth if right else depth,
                10 + 10 * lower + k // 2,
                f"{end}{lane}_{direction}_{wire}",
            )
    for i, direction in enumerate(("TX", "RX")):
        for k, wire in enumerate(wires if i == 0 else reversed(wires)):
            add(16 + 10 * i + k // 2, 2 * (k % 2), f"H_{direction}_{wire}")
    assert len(result) == 14 * 20
    for i in range(25):
        add(14 + i, 40, f"C{i}")
    assert len(set(result.values())) == len(result)
    extra = 0
    for x, y in product(range(53), range(41)):
        if (x, y) not in result:
            add(x, y, "P" if extra % 2 else "G")
            extra += 1
    return result


def opens() -> tuple[int, int]:
    """Refresh and excess activated 2 KiB bank rows in one step over all ports, per stack."""
    waste = refresh = 0
    for head, repeats in ((False, 80), (True, 1)):
        _, writer, _ = IM["program"](head)
        counts = Counter(c.args[0] for c in writer)
        refresh += counts[3] * 512 * repeats
        waste += repeats * (512 * counts[1] - 32 * (counts[2] + counts[4]))
    # 32 potentially unrelated embedding lookups with the same broadcast command.
    # Two table scale stripes, charged as distinct opens.
    waste += 32 * (512 - 2) + 2 * (512 - 32)
    return refresh, waste


def main() -> None:
    print("bytes per port", array_check(), "um between mats", pitch_budget())
    print("max cell um2", CELL * PORT / size(), "min fill", size(fill=1) / PORT)
    print("port um2, die mm2 and USD per card at fixed rates")
    for case, need in (
        ("selected", size()),
        ("16 spares", size(spare_col=16)),
        ("extra mat row", size(mats=66)),
        ("32 check bits", size(ecc=32)),
        ("82% cell fill", size(fill=0.82)),
        ("1025 nm2", size(0.001025)),
        ("1050 nm2", size(0.00105)),
        ("1100 nm2", size(0.0011)),
        ("0.59 with 83/100 x 95/100 bank fraction", density_check(0.83 * 0.95)),
        ("0.59 with 83/100 bank fraction", density_check(0.83)),
    ):
        print(case, need, sell(need))
    print("C4", Counter(k if k in ("P", "G") else "signal" for k in pad_map().values()))
    for head in (False, True):
        print("head", head, "beats, overlaps, conflicts", fifo(head), "one ns slip", fifo(head, 1))
    counts = opens()
    m = R["machine"].load(R["MACHINE"]).data
    _, ms, _, _ = R["replay"](R["step"](m), R["Config"]())
    peak = R["load_silicon"](R["PRICES"]).breakdown(m)["power_w"]
    upper = peak + 8 * (2.048 * 0.88 - 1.6 * 0.77)
    print("ms", ms, "W", peak, upper, "refresh rows, excess rows", counts)
    for nj in (1.8, 6.0):
        rr, wr = [n * nj * 1e-6 / ms for n in counts]
        print(
            "nJ, W refresh, excess, total, C",
            nj,
            rr,
            wr,
            upper + rr + wr,
            R["temperature"](upper + rr + wr),
        )


if __name__ == "__main__":
    main()
