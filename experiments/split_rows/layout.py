"""Geometric and access checks for the two-wafer proposal.

Run with Python from the project root. Units are um and ns unless noted.
These are checks on budgets and logical addressing, not a routed die.
"""

from __future__ import annotations

import math
import runpy
from collections import Counter
from itertools import pairwise, product
from pathlib import Path

HOME = Path(__file__).resolve().parent
IM = runpy.run_path(str(HOME / "control/image.py"))
R = IM["R"]
# Physical cell coordinates (per port): two wafers, eight strips, 64 sense pairs
# per strip, two arms per pair, twelve vertical bitlines per arm and tap.
WAFERS, STRIPS, PAIRS = 2, 8, 64
ARMS, SELECT, LEVELS, USED = 2, 12, 128, 122
TAPS, SPARE, CHECK = 1064, 65, 12
WIRE = 1024 + CHECK
ROWS = int(R["ROWS"])
WIDTH, HEIGHT, BAY = 738, 1464, 24
ALL = (1 << 16) - 1


def position(plane: int, pair: int, row: int, mat: int) -> tuple[int, ...]:
    """The mat includes the bank half. Coordinates exclude the tap along the bitline row."""
    if not (0 <= plane < 4 and 0 <= pair < 32 and 0 <= row < ROWS and 0 <= mat < 32):
        raise ValueError((plane, pair, row, mat))
    block, local = divmod(row, 2 * USED)
    level, odd = divmod(local, 2)
    # Reverse side order on alternate levels. Odd sense pairs exchange
    # their left/right connections once, preserving the raw test pattern.
    side = (odd ^ level ^ mat) & 1
    sense = 4 * (pair % 16) + 2 * (mat // 16) + mat % 2
    return plane % 2, (mat % 16) // 2, sense, plane // 2, 2 * block + pair // 16, level, side


def inverse(d: int, s: int, x: int, a: int, k: int, z: int, side: int) -> tuple[int, ...]:
    """Physical section to plane, low bank number, row, mat. Reject all guard addresses."""
    dims = (WAFERS, STRIPS, PAIRS, ARMS, SELECT, USED, 2)
    p = d, s, x, a, k, z, side
    row = 2 * USED * (k // 2) + 2 * z + ((side ^ z ^ x) & 1)
    if row >= ROWS or any(not 0 <= q < n for q, n in zip(p, dims, strict=True)):
        raise ValueError(p)
    return d + 2 * a, x // 4 + 16 * (k % 2), row, 16 * (x // 2 % 2) + 2 * s + x % 2


def lane(wire: int) -> tuple[int, int]:
    if not 0 <= wire < WIRE:
        raise ValueError(wire)
    if wire >= 1024:
        return wire - 1024, 64
    upper, col = divmod(wire, 512)
    mat, group = divmod(col, 32)
    return mat, group + upper * 32


def skip(group: int, fault: int) -> int:
    """A static steering code per shared path. The same skip on both wafers."""
    if not (0 <= group < SPARE and 0 <= fault <= SPARE):
        raise ValueError
    return group + int(group >= fault)


def unskip(physical: int, fault: int) -> int:
    if not (0 <= physical <= SPARE and 0 <= fault <= SPARE) or physical == fault:
        raise ValueError
    return physical - int(physical > fault)


def repair_check() -> tuple[int, int, int]:
    """Map every possible omission including used spares and reserved check bits.

    A shared skip applies to all rows, banks and logical planes on a given
    mat and port. Permit one unusable DQ path there. It is legal to skip
    the spare and to ship without a repair.
    """
    bonds = runpy.run_path(str(HOME / "bonds.py"))
    contacts = set(bonds["wiring"]().values())
    assert set(range(16 * 66)) <= contacts
    directed = live = cases = 0
    for fault in range(SPARE + 1):
        signals = set()
        for wire in range(WIRE):
            m, g = lane(wire)
            dest = skip(g, fault)
            pin = m * 66 + dest
            assert dest != fault and unskip(dest, fault) == g
            assert pin in contacts and pin not in signals
            signals.add(pin)
            directed += 1
        assert len(signals) == WIRE
        for m in range(16):
            groups = 64 + int(m < CHECK)
            targets = {skip(g, fault) for g in range(groups)}
            assert fault not in targets and len(targets) == groups
            for g in targets:
                for i in range(16):
                    # Same beat, same physical mat. Higher bank is 16 beats later.
                    assert (16 * g + i) % 16 == i
                    live += 1
            cases += 1
    return directed, live, cases


def cell(
    plane: int, pair: int, row: int, beat: int, wire: int, *, fault: int = SPARE
) -> tuple[int, ...]:
    """One of 32 beats at this port. Omit physical group fault on this mat."""
    if not 0 <= beat < 32:
        raise ValueError(beat)
    mat, group = lane(wire)
    head = position(plane, pair, row, mat + 16 * (beat // 16))
    return (*head, 16 * skip(group, fault) + beat % 16)


def address(
    d: int, s: int, x: int, a: int, k: int, z: int, side: int, bit: int, *, fault: int = SPARE
) -> tuple[int, ...]:
    """Invert steering. An omitted group or guard has no address."""
    plane, pair, row, col = inverse(d, s, x, a, k, z, side)
    half, mat = divmod(col, 16)
    physical, beat = divmod(bit, 16)
    group = unskip(physical, fault)
    if 0 <= group < 64:
        wire = 512 * (group // 32) + 32 * mat + group % 32
    elif group == 64 and mat < CHECK:
        wire = 1024 + mat
    else:
        raise ValueError((col, bit))
    return plane, pair, row, 16 * half + beat, wire


def geometry() -> tuple[int, int, int]:
    """Count physical cells, primary cells including check bits and payload bytes per port."""
    raw = WAFERS * STRIPS * PAIRS * ARMS * SELECT * LEVELS * 2 * TAPS
    primary = 4 * 32 * ROWS * 32 * WIRE
    payload = 4 * 32 * ROWS * 4096
    # Each arm contains six 244-row blocks per bank half.
    assert 2 * USED * (SELECT // 2) == ROWS + 8
    assert raw > primary > 8 * payload
    return raw, primary, payload


def array_check() -> tuple[int, int, int]:
    """Each level/side is local to a column. Check the endpoints and incomplete last block."""
    cols = 0
    for idx in product(range(2), range(8), range(64), range(2), range(12)):
        base = inverse(*idx, 0, 0)
        assert position(*base) == (*idx, 0, 0)
        cols += 1
        for z, side in ((117, 1), (118, 0), (121, 1)):
            if idx[-1] >= 10 and z >= 118:
                continue
            assert position(*inverse(*idx, z, side)) == (*idx, z, side)
    assert cols == 24576
    coverage = runpy.run_path(str(HOME / "screen/paired/coverage.py"))
    masks = [ALL] + [x ^ y for x in coverage["partitions"]() for y in (0, ALL)]
    checks = active = 0
    for p, half, block in product(range(4), range(2), range(6)):
        dest: dict[tuple[int, int], tuple[int, ...]] = {}
        for low, m in product(range(16), range(32)):
            args = p, 16 * half + low, block * 244, m
            d, s, x, a, k, z, side = position(*args)
            assert inverse(d, s, x, a, k, z, side) == args
            assert (s, x) not in dest
            dest[s, x] = low, a, k, side ^ (x % 2)
        assert len(dest) == 512
        for mask in masks:
            drivers: dict[tuple[int, int], list[tuple[int, ...]]] = {}
            for (s, x), source in dest.items():
                if mask >> source[0] & 1:
                    drivers.setdefault((s, x // 4), []).append(source)
            assert len(drivers) == 8 * mask.bit_count()
            assert all(len(v) == 4 and len(set(v)) == 1 for v in drivers.values())
            checks += 1
            active += sum(len(v) for v in drivers.values())
    return cols, checks, active


def transfers() -> tuple[int, int]:
    """A lane always uses the same burst register and global wires in its strip."""
    seen: set[tuple[int, ...]] = set()
    for beat, wire in product(range(32), range(WIRE)):
        key = 3, 31, ROWS - 1, beat, wire
        data = cell(*key)
        assert address(*data) == key
        _, s, x, _, _, _, _, bit = data
        local = (bit // 16) * 2 + x % 2
        assert local < (130 if s < 6 else 128)
        seen.add((s, local, beat))
    assert len(seen) == 33152
    parts = 0
    for p, h, block, low, high in product(range(4), range(2), range(6), range(16), range(2)):
        used = set()
        for m in range(16):
            _, s, x, a, k, _, _ = position(p, 16 * h + low, block * 244, 16 * high + m)
            assert (s, x % 2) == divmod(m, 2)
            assert (x // 4, x // 2 % 2, a, k) == (low, high, p // 2, 2 * block + h)
            used.add((s, x % 2))
        assert len(used) == 16
        parts += len(used)
    return len(seen), parts


def burst_check() -> tuple[int, int, int]:
    """At fixed beat, active x indices are 24 columns apart and taps have stride 16.

    Count the vulnerable next sizes too. Include spare sites even if the original
    and spare cannot both be used. A rectangle spanning strips or levels can
    only remove bits for the current codeword, which goes to just one level.
    """
    widths = []
    for arm, k, bank in product(range(2), range(12), range(2)):
        start = 12 * arm + k
        seq = [24 * (4 * low + 2 * bank + m) + start for low in range(16) for m in range(2)]
        widths.extend(y - x for x, y in pairwise(seq))
    # Allow adjacent strips to address the same x. Their active Y bands
    # are separated by 183 - 106.4 um, far over sixteen 0.100 um pitches.
    assert HEIGHT / 8 - TAPS * 0.1 > 1.6
    count = failures = 0
    for mat in range(16):
        seq2 = [i % 16 if (i // 16 <= 64 or mat < CHECK) else -1 for i in range(16 * (SPARE + 1))]
        for i in range(len(seq2) - 15):
            selected = [v for v in seq2[i : i + 16] if v >= 0]
            assert len(set(selected)) == len(selected)
            count += 1
            if i + 16 < len(seq2):
                failures += seq2[i] >= 0 and seq2[i] == seq2[i + 16]
    return min(widths), count, failures


def checkerboard() -> int:
    """The raw generator uses beat XOR row XOR mat. Check against 3-D cell parity."""
    n = 0
    # Selector, physical wafer and burst half change only even offsets.
    for row, mat, beat in product(range(ROWS), range(2), range(16)):
        wire = 32 * mat
        _, _, x, a, k, z, side, bit = cell(0, 0, row, beat, wire)
        physical_x = 2 * (24 * x + 12 * a + k) + side
        assert ((physical_x ^ z ^ bit) & 1) == ((row ^ mat ^ beat) & 1)
        n += 1
    for beat, wire in product(range(32), range(WIRE)):
        _, _, x, a, k, z, side, bit = cell(3, 31, 1455, beat, wire)
        j = wire // 32 if wire < 1024 else wire - 1024
        assert (x ^ j) & 1 == 0 and bit % 16 == beat % 16
    return n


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


def pad_map() -> dict[tuple[int, int], str]:
    """Map external signal sites from the top. Opposite sides reverse clockwise order."""
    result: dict[tuple[int, int], str] = {}
    wires = ["AUX", *[f"D{i}" for i in range(8)], "CLK+", "CLK-"]
    wires += [f"D{i}" for i in range(8, 16)] + ["FEC"]

    def add(x: int, y: int, name: str) -> None:
        assert 0 <= x < 33 and 0 <= y < 53 and (x, y) not in result
        result[x, y] = name

    for right, lane, lower in product(range(2), range(3), range(2)):
        end = "E" if right else "W"
        direction = "TX" if right != lower else "RX"
        for k, wire in enumerate(wires):
            depth = 3 * lane + 2 * (k % 2)
            add(
                32 - depth if right else depth,
                16 + 10 * lower + k // 2,
                f"{end}{lane}_{direction}_{wire}",
            )
    for i, direction in enumerate(("TX", "RX")):
        for k, wire in enumerate(wires if i == 0 else reversed(wires)):
            add(6 + 10 * i + k // 2, 2 * (k % 2), f"H_{direction}_{wire}")
    assert len(result) == 14 * 20
    for i in range(26):
        add(4 + i, 52, f"C{i}")
    assert len(set(result.values())) == len(result)
    extra = 0
    for x, y in product(range(33), range(53)):
        if (x, y) not in result:
            add(x, y, "P" if extra % 2 else "G")
            extra += 1
    return result


def staggered() -> dict[tuple[float, float], str]:
    """80 um staggered array. Logical connections are those of pad_map.

    Centers in um. Full columns alternate with columns inset at both
    ends. The host faces north and the ring directions complement each
    other across the vertical centerline. Reflections keep the row phase.
    """
    square = pad_map()
    pads: dict[tuple[float, float], str] = {}

    def center(x: int, y: int) -> tuple[float, float]:
        assert 0 <= x < 41 and 0 <= y < 73 - x % 2
        return 90 + 70.5 * x, 72 + 80 * y + 40 * (x % 2)

    def assign(x: int, y: int, name: str) -> None:
        point = center(x, y)
        assert point not in pads
        pads[point] = name

    for (x, y), name in square.items():
        if name in ("P", "G"):
            continue
        if name.startswith("H"):
            k = 2 * (x - 6) + y // 2
            assign(10 + k // 2, 4 * (k % 2), name)
        elif name.startswith("C"):
            k = int(name[1:])
            assign(7 + k, 70 - 2 * ((k + 5) % 4), name)
        else:
            side = name.startswith("E")
            # Six groups of 20, with the same site permutation on each edge.
            lane, tap = divmod(32 - x if side else x, 3)
            half, offset = divmod(y - 16, 10)
            block = 3 * half + lane
            k, m = divmod(2 * offset + tap // 2, 4)
            depth = 3 * m + (k + block) % 3
            assign(40 - depth if side else depth, 4 + 9 * block + 2 * k + m % 2, name)
    assert len(pads) == 306 and set(pads.values()) == set(square.values()) - {"P", "G"}
    for x in range(41):
        for y in range(73 - x % 2):
            pads.setdefault(center(x, y), "PG"[(x + x // 2 + y) % 2])
    assert len(pads) == 2973
    return pads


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
    print("Cells per port, raw and with checks, payload B", geometry())
    print("Column addresses, openings and active mats", array_check())
    print("Burst pins and mat selects", transfers())
    print("Minimum X spacing, Y windows, failures at length 17", burst_check())
    print("Raw pattern, row/parity/beat combinations", checkerboard())
    print("External contacts", len(staggered()))
    print("Repair paths, taps, settings", repair_check())
    for panels, head in product((14, 15), (False, True)):
        print(
            panels,
            head,
            "beats, overlaps, conflicts",
            fifo(head, 0, panels),
            "one ns slip",
            fifo(head, 1, panels),
        )
    for panels in (14, 15):
        print(panels, "extra rows with both programs", opens(panels), opens(panels, True))


if __name__ == "__main__":
    main()
