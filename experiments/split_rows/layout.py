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
NX, NY = 32, 65
WIDTH, HEIGHT = 1085, 1004
COLS, LINES = 1024, 488
CHECK, REPAIR, DUMMY = 12, 32, 4
WIRE = COLS + CHECK
DENSITY = (16 / 37.47) * 1.30 * 1.25
CELL = 0.0008
FILL = 71 / 83
X = math.sqrt(CELL * 37.9 / 33.1)
Y = CELL / X
PORT = WIDTH * HEIGHT
ROWS = int(R["ROWS"])


def mat_lines(x: int, *, checks: int = 16) -> int:
    """Data and check bitlines for one vertical column including the paired ends."""
    if not 0 <= x < NX:
        raise ValueError(x)
    return COLS + (checks if x % 16 < CHECK else 0)


def packing() -> tuple[int, int, int]:
    """Account for every used bitline at one local wordline. All LINES repeat it."""
    start = unused = 0
    for x in range(NX):
        n = mat_lines(x)
        for y in range(NY):
            for bit in range(n):
                if (y == 0 and bit % 2 == 0) or (y == NY - 1 and bit % 2 == 1):
                    unused += 1
                    continue
                assert cell(*address(x, y, 0, bit)) == (x, y, 0, bit)
        # Physical bitlines have the same coordinates in all rows of a column.
        # Charge both end halves and all spare and dummy bitlines.
        start += n + REPAIR + DUMMY
    assert start == 24 * 1076 + 8 * 1060
    assert unused == start - (REPAIR + DUMMY) * NX
    assert unused * (NY - 1) * LINES == 64 * ROWS * 16 * WIRE
    return start, unused, start * NY * (LINES + 12)


def stripe(bank: int, row: int) -> int:
    """Logical stripe within a side. The other side supplies the upper bank."""
    return 4 * (bank % 16) + 2 * (bank // 16 % 2) + row // LINES


def cell(bank: int, row: int, beat: int, wire: int) -> tuple[int, int, int, int]:
    """Return mat (x,y), wordline and bitline for one bit in a bank."""
    if not (0 <= bank < 64 and 0 <= row < ROWS and 0 <= beat < 16 and 0 <= wire < WIRE):
        raise ValueError((bank, row, beat, wire))
    y = stripe(bank, row)
    if wire < COLS:
        upper, local = divmod(wire, 512)
        mat, group = divmod(local, 32)
        group += 32 * upper
    else:
        mat, group = wire - COLS, 64
    x = bank // 32 * 16 + mat
    bit = 16 * group + (beat ^ (mat & 1))
    if y == 0 and bit % 2 == 0:
        y = 64
    return x, y, row % LINES, bit


def address(x: int, y: int, line: int, bit: int) -> tuple[int, int, int, int]:
    if not (0 <= x < NX and 0 <= y < NY and 0 <= line < LINES and 0 <= bit < mat_lines(x)):
        raise ValueError((x, y, line, bit))
    if (y == 0 and bit % 2 == 0) or (y == 64 and bit % 2 == 1):
        raise ValueError("unused half of edge mat")
    k = y % 64
    side, mat = divmod(x, 16)
    bank = side * 32 + k // 2 % 2 * 16 + k // 4
    group, tap = divmod(bit, 16)
    if group < 64:
        upper, low = divmod(group, 32)
        wire = 512 * upper + 32 * mat + low
    else:
        assert mat < CHECK and group == 64
        wire = COLS + mat
    return bank, (k % 2) * LINES + line, tap ^ (mat & 1), wire


def burst_check() -> tuple[int, int]:
    """All starting offsets in each used row type, including the half-occupied ends."""
    windows = worst = 0
    for x, y in product(range(16), (0, 1, 64)):
        n = mat_lines(x)
        beats: list[int | None] = []
        for bit in range(n):
            if y in (0, 64) and bit % 2 == (y == 64):
                beats.append(None)
                continue
            bank, row, beat, wire = address(x, y, 0, bit)
            assert cell(bank, row, beat, wire) == (x, y, 0, bit)
            beats.append(beat)
        for start in range(n - 15):
            active = [b for b in beats[start : start + 16] if b is not None]
            assert len(set(active)) == len(active)
            windows += 1
            if y == 1 and start + 16 < n:
                worst += beats[start] == beats[start + 16]
    return windows, worst


def repair_check(*, guard: int = DUMMY) -> tuple[int, int]:
    """Check a sufficient column-repair rule, including across mat boundaries.

    A select can replace a line only with the same tap in a spare group
    on that mat. Include *every* spare and primary in the check. Disabling
    unused lines, replaced originals or an end half only removes terms.
    """
    assert REPAIR == 2 * 16 and guard >= 0
    beats: list[int | None] = []
    for x in range(16):
        n = mat_lines(x)
        assert n % 16 == 0
        for bit in range(n + REPAIR):
            tap = bit % 16
            if bit < n:
                _, _, j, _ = address(x, 1, 0, bit)
                assert j == tap ^ (x & 1)
                for spare in (n + tap, n + 16 + tap):
                    assert (bit - spare) % 16 == 0
            beats.append(tap ^ (x & 1))
        beats.extend([None] * guard)
    windows = failures = 0
    for start in range(len(beats) - 15):
        occupied = [j for j in beats[start : start + 16] if j is not None]
        failures += len(occupied) != len(set(occupied))
        windows += 1
    return windows, failures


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
        for beat, wire in product(range(16), range(WIRE)):
            c = cell(bank, row, beat, wire)
            assert address(*c) == (bank, row, beat, wire)
            bits.add(c)
        assert len(bits) == WIRE * 16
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


def fifo(
    head: bool, slip: int = 0, panels: int = 14, frequent: bool = False
) -> tuple[int, int, int]:
    """Undelayed control. For the actual staggered reads see distribution.py.

    Slot and beat identify the address. Track the page tag separately to detect
    stale reads and early overwrites, including partial-stripe handoffs.
    slip=1 retimes data one tick later to test the conflict detector.
    """
    span, writer, reader = IM["program"](head, panels, frequent)
    write = [-1] * span
    next_slot = 0
    for desc in writer:
        if desc.args[0] != 2:
            continue
        at = desc.time + R["Config"]().receive + slip
        assert desc.args[4] == next_slot % 16
        for i in range(32):
            assert write[at + i] == -1
            write[at + i] = 32 * next_slot + i
        next_slot += 1
    seen = 0
    read = [(-1, 0)] * span
    for desc in reader:
        slot, count, _, _, length = desc.args
        assert slot == seen % 256 and 32 * math.ceil(count / 16) <= length
        for j in range(0, count, 16):
            for i in range(32):
                t = desc.time + 32 * (j // 16) + i
                assert read[t][0] == -1
                read[t] = (32 * (seen + j) + i, min(count - j, 16))
        seen += count
    assert seen == next_slot * 16
    # Every port is written together. A tag is retired on its only read.
    tags = [[-1] * (16 * 32) for _ in range(16)]
    overlap = collisions = moved = 0
    for w, (r, n) in zip(write, read, strict=True):
        if w >= 0 and n:
            overlap += n
            if w % 2 == r % 2:
                collisions += n
        if w >= 0:
            for bank in tags:
                assert bank[w % 512] == -1
                bank[w % 512] = w
        if n:
            base, beat = divmod(r, 32)
            for p in range(base, base + n):
                tag = p // 16 * 32 + beat
                bank = tags[p % 16]
                assert bank[tag % 512] == tag
                bank[tag % 512] = -1
                moved += 1
    assert all(max(bank) == -1 for bank in tags)
    assert moved == seen * 32
    return moved, overlap, collisions


def size(
    cell_area: float = CELL,
    fill: float = FILL,
    spare_col: int = REPAIR,
    sideband: int = 16,
    mats: int = NY,
) -> float:
    lines = sum(mat_lines(x, checks=sideband) + spare_col + 4 for x in range(NX))
    return lines * mats * (LINES + 8 + 4) * cell_area / fill


def pitch_budget() -> tuple[float, float]:
    """Band width per local word driver and height per sensing strip."""
    extent = sum(mat_lines(x) + REPAIR + DUMMY for x in range(NX))
    return (WIDTH - extent * X) / (NX + 1), (HEIGHT - NY * 500 * Y) / (NY - 1)


def sell(need: float) -> tuple[float, float]:
    """Isotropically grow the core with unchanged strip and rim, fixed process and test rule."""
    k = max(1.0, math.sqrt(need / PORT))
    area = (4 * (WIDTH * k + 22) + 48) * (4 * HEIGHT * k + 48) * 1e-6
    return area, R["etched"](math.sqrt(area))


def density_check(fraction: float, density: float = DENSITY) -> float:
    return 64 * ROWS * 2048 * 8 * fraction * (WIRE / 1024) * 1e6 / (density * 2**30)


def cross_check(
    fraction: float = 0.83,
    *,
    uniform: bool = False,
    spare: tuple[int, int] = (0, 0),
    die: float = 36.0,
) -> float:
    """DDR5 comparison. 'spare' adds row and column repairs per 512 to the reference."""
    raw = NY * 500 * sum(1076 if uniform else mat_lines(x) + REPAIR + DUMMY for x in range(NX))
    ddr = 16 * 2**30 * (136 / 128) * math.prod(1 + x / 512 for x in spare)
    return die * 1e6 * fraction * (raw / ddr) / (1.30 * 1.25)


def pad_map() -> dict[tuple[int, int], str]:
    """Map external signal sites from the top. Opposite sides reverse clockwise order."""
    result: dict[tuple[int, int], str] = {}
    wires = ["AUX", *[f"D{i}" for i in range(8)], "CLK+", "CLK-"]
    wires += [f"D{i}" for i in range(8, 16)] + ["FEC"]

    def add(x: int, y: int, name: str) -> None:
        assert 0 <= x < 49 and 0 <= y < 44 and (x, y) not in result
        result[x, y] = name

    for right, lane, lower in product(range(2), range(3), range(2)):
        end = "E" if right else "W"
        direction = "TX" if right != lower else "RX"
        for k, wire in enumerate(wires):
            depth = 3 * lane + 2 * (k % 2)
            add(
                48 - depth if right else depth,
                10 + 10 * lower + k // 2,
                f"{end}{lane}_{direction}_{wire}",
            )
    for i, direction in enumerate(("TX", "RX")):
        for k, wire in enumerate(wires if i == 0 else reversed(wires)):
            add(14 + 10 * i + k // 2, 2 * (k % 2), f"H_{direction}_{wire}")
    assert len(result) == 14 * 20
    for i in range(26):
        add(11 + i, 43, f"C{i}")
    assert len(set(result.values())) == len(result)
    extra = 0
    for x, y in product(range(49), range(44)):
        if (x, y) not in result:
            add(x, y, "P" if extra % 2 else "G")
            extra += 1
    return result


def opens(panels: int = 14, frequent: bool = False) -> tuple[int, int]:
    """Refresh and excess activated 2 KiB bank rows in one step over all ports, per stack."""
    waste = refresh = 0
    for head, repeats in ((False, 80), (True, 1)):
        _, writer, _ = IM["program"](head, panels, frequent)
        counts = Counter(c.args[0] for c in writer)
        refresh += counts[3] * 512 * repeats
        waste += repeats * (512 * counts[1] - 32 * (counts[2] + counts[4]))
    # 32 potentially unrelated embedding lookups with the same broadcast command.
    # Two table scale stripes, charged as distinct opens.
    waste += 32 * (512 - 2) + 2 * (512 - 32)
    return refresh, waste


def main() -> None:
    print("physical bitlines across port, half-row slots, cells", packing())
    print("bytes per port", array_check(), "um between mats", pitch_budget())
    print("16-cell windows, failing 17-cell controls", burst_check())
    print("repair envelope, violations, no guard", repair_check(), repair_check(guard=0))
    print("max cell um2", CELL * PORT / size(), "min fill", size(fill=1) / PORT)
    print("port um2, die mm2 and USD per card at fixed rates")
    for case, need in (
        ("selected", size()),
        ("48 spares", size(spare_col=48)),
        ("extra mat row", size(mats=66)),
        ("32 check positions on wired mats", size(sideband=32)),
        ("82% cell fill", size(fill=0.82)),
        ("850 nm2", size(0.00085)),
        ("900 nm2", size(0.0009)),
        ("1000 nm2", size(0.001)),
        ("D1c at 0.59, 83/100 bank fraction", density_check(0.83, 0.59)),
        ("LPDDR comparison at 83%", density_check(0.83)),
        ("DDR5 comparison at 83%, only wired checks", cross_check()),
        ("DDR5 with redundant columns", cross_check(spare=(0, 16))),
        ("DDR5 with redundant lines", cross_check(spare=(8, 16))),
        ("DDR5 at 32 Gb, seals", cross_check(die=70.35 / 2)),
        ("DDR5 uniform mats", cross_check(uniform=True)),
        ("DDR5 comparison at 85%", cross_check(0.85)),
    ):
        print(case, need, sell(need))
    print("C4", Counter(k if k in ("P", "G") else "signal" for k in pad_map().values()))
    for panels, head in product((14, 15), (False, True)):
        print(
            panels,
            head,
            "undelayed control, beats, overlaps, conflicts",
            fifo(head, 0, panels),
            "one ns slip",
            fifo(head, 1, panels),
        )
    m = R["machine"].load(R["MACHINE"]).data
    power = R["load_silicon"](R["PRICES"]).breakdown(m)["power_w"]
    for panels in (14, 15):
        counts = opens(panels)
        print("short retention, refresh and excess rows", opens(panels, True))
        c = R["Config"](panels=panels)
        _, ms, _, _ = R["replay"](R["simulated"](m, c), c)
        nominal = power + (panels - 14) * 8.192 * 0.54
        upper = nominal + 8 * (2.048 * 0.88 - 1.6 * 0.77)
        print("ms", ms, "W", nominal, upper, "refresh rows, excess rows", counts)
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
