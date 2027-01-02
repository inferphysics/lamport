"""Geometric and access checks for the dual-deck proposal.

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
# Physical cell coordinates (per port): two decks, eight strips, 64 sense pairs
# per strip, two arms per pair, eleven vertical bitlines per arm and tap.
DECKS, STRIPS, PAIRS = 2, 8, 64
ARMS, SELECT, LEVELS, USED = 2, 11, 141, 133
TAPS, SPARE, CHECK = 1064, 65, 12
WIRE = 1024 + CHECK
ROWS = int(R["ROWS"])
WIDTH, HEIGHT, BAY = 708, 1248, 18
ALL = (1 << 16) - 1


def position(plane: int, pair: int, row: int, mat: int) -> tuple[int, ...]:
    """The mat includes the bank half. Coordinates exclude the tap along the bitline row."""
    if not (0 <= plane < 4 and 0 <= pair < 32 and 0 <= row < ROWS and 0 <= mat < 32):
        raise ValueError((plane, pair, row, mat))
    slot, odd = divmod(row + ROWS * (pair // 16), 2)
    column, level = divmod(slot, USED)
    # Reverse side order on alternate levels. Odd sense pairs exchange
    # their left/right connections once, preserving the raw test pattern.
    side = (odd ^ level ^ mat) & 1
    sense = 4 * (pair % 16) + 2 * (mat // 16) + mat % 2
    return plane % 2, (mat % 16) // 2, sense, plane // 2, column, level, side


def inverse(d: int, s: int, x: int, a: int, k: int, z: int, side: int) -> tuple[int, ...]:
    """Physical section to plane, low bank number, row, mat. Reject all guard addresses."""
    dims = (DECKS, STRIPS, PAIRS, ARMS, SELECT, USED, 2)
    p = d, s, x, a, k, z, side
    half, row = divmod(2 * (USED * k + z) + ((side ^ z ^ x) & 1), ROWS)
    if half >= 2 or any(not 0 <= q < n for q, n in zip(p, dims, strict=True)):
        raise ValueError(p)
    return d + 2 * a, x // 4 + 16 * half, row, 16 * (x // 2 % 2) + 2 * s + x % 2


def permute(wire: int) -> int:
    """A fixed involution inside a single mat on the logic die."""
    if wire in (0, 4):
        return wire ^ 4
    if 512 <= wire < 1024 and wire % 32 in (0, 1, 12, 13):
        return wire ^ 12
    return wire


def lane(wire: int) -> tuple[int, int]:
    if not 0 <= wire < WIRE:
        raise ValueError(wire)
    if wire >= 1024:
        return wire - 1024, 64
    upper, col = divmod(permute(wire), 512)
    mat, group = divmod(col, 32)
    return mat, group + upper * 32


def skip(group: int, fault: int) -> int:
    """A static steering code per shared path. The same skip on both decks."""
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


def rotated(pair: int, physical: int, *, raw: bool = False) -> int:
    """Choose one of sixteen open pairs by the as-wired group number.

    Decode the low four pair bits once per 4 KiB page. Each tile drives one group
    in sixteen. The selective raw controller can still open an arbitrary
    subset in physical order. Reads need no data transpose.
    """
    if not 0 <= pair < 32 or not 0 <= physical <= SPARE:
        raise ValueError
    return pair if raw else pair ^ (physical & 15)


def phase(beat: int, physical: int) -> int:
    """Exchange the 16-beat halves on alternate runs of 16 groups."""
    if not 0 <= beat < 32 or not 0 <= physical <= SPARE:
        raise ValueError
    return beat ^ (physical & 16)


def cell(
    plane: int, pair: int, row: int, beat: int, wire: int, *, fault: int = SPARE, raw: bool = False
) -> tuple[int, ...]:
    """One of 32 beats at this port. Omit physical group fault on this mat."""
    if not 0 <= beat < 32:
        raise ValueError(beat)
    mat, group = lane(wire)
    physical = skip(group, fault)
    half = phase(beat, physical) // 16
    head = position(plane, rotated(pair, physical, raw=raw), row, mat + 16 * half)
    return (*head, 16 * physical + beat % 16)


def address(
    d: int,
    s: int,
    x: int,
    a: int,
    k: int,
    z: int,
    side: int,
    bit: int,
    *,
    fault: int = SPARE,
    raw: bool = False,
) -> tuple[int, ...]:
    """Invert steering. An omitted group or guard has no address."""
    plane, pair, row, col = inverse(d, s, x, a, k, z, side)
    half, mat = divmod(col, 16)
    physical, beat = divmod(bit, 16)
    group = unskip(physical, fault)
    if 0 <= group < 64:
        wire = permute(512 * (group // 32) + 32 * mat + group % 32)
    elif group == 64 and mat < CHECK:
        wire = 1024 + mat
    else:
        raise ValueError((col, bit))
    return plane, rotated(pair, physical, raw=raw), row, phase(16 * half + beat, physical), wire


def geometry() -> tuple[int, int, int]:
    """Count pitch sites, primary cells with check bits and payload bytes per port."""
    raw = DECKS * STRIPS * PAIRS * ARMS * SELECT * LEVELS * 2 * TAPS
    primary = 4 * 32 * ROWS * 32 * WIRE
    payload = 4 * 32 * ROWS * 4096
    # Half-bank zero ends partway through column 5. Seven level pairs remain.
    assert USED * SELECT == ROWS + 7 and LEVELS == USED + 6 + 2
    assert raw * (LEVELS - 2) // LEVELS > primary > 8 * payload
    return raw, primary, payload


def cuts() -> list[tuple[int, int, int]]:
    """First logical row in each nonempty intersection of a half and a column."""
    return [
        (half, k, 2 * max(0, k * USED - half * (ROWS // 2)))
        for half in (0, 1)
        for k in range(SELECT)
        if k * USED < (half + 1) * (ROWS // 2) and (k + 1) * USED > half * (ROWS // 2)
    ]


def physical_level(z: int) -> int:
    """Two lost pitches at the section joins. z keeps logical parity."""
    if not 0 <= z < LEVELS - 2:
        raise ValueError(z)
    return z + (z >= 47) + (z >= 93)


def row_code() -> tuple[int, int]:
    """Exhaust both half-banks and every guard on one sense pair."""
    seen = set()
    for h, row in product(range(2), range(ROWS)):
        args = 0, 16 * h, row, 0
        coord = position(*args)
        assert coord not in seen and inverse(*coord) == args
        seen.add(coord)
    rejects = 0
    for k, z, side in product(range(SELECT), range(LEVELS), range(2)):
        coord = (0, 0, 0, 0, k, z, side)
        if coord not in seen:
            try:
                inverse(*coord)
            except ValueError:
                rejects += 1
            else:
                raise AssertionError(coord)
    # Map the payload and the six reserve levels around both seams.
    pitches = {physical_level(z) for z in range(LEVELS - 2)}
    assert pitches == set(range(LEVELS)) - {47, 94}
    positions = {(k, physical_level(z), side) for _, _, _, _, k, z, side in seen}
    assert len(positions) == len(seen)
    assert len(seen) + rejects == 2 * SELECT * LEVELS
    return len(seen), rejects


def array_check() -> tuple[int, int, int]:
    """Each level/side is local to a column. Check the endpoints and incomplete last block."""
    cols = 0
    for idx in product(range(2), range(8), range(64), range(2), range(SELECT)):
        base = inverse(*idx, 0, 0)
        assert position(*base) == (*idx, 0, 0)
        cols += 1
        for z, side in ((62, 1), (63, 0), (125, 1), (132, 1)):
            if idx[-1] * USED + z >= ROWS:
                continue
            assert position(*inverse(*idx, z, side)) == (*idx, z, side)
    assert cols == 22528 and len(cuts()) == 12
    coverage = runpy.run_path(str(HOME / "screen/paired/coverage.py"))
    masks = [ALL] + [x ^ y for x in coverage["partitions"]() for y in (0, ALL)]
    checks = active = 0
    for p, (half, column, row) in product(range(4), cuts()):
        dest: dict[tuple[int, int], tuple[int, ...]] = {}
        for low, m in product(range(16), range(32)):
            args = p, 16 * half + low, row, m
            d, s, x, a, k, z, side = position(*args)
            assert inverse(d, s, x, a, k, z, side) == args
            assert (s, x) not in dest and k == column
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
    for p, (h, column, row), low, high in product(range(4), cuts(), range(16), range(2)):
        used = set()
        for m in range(16):
            _, s, x, a, k, _, _ = position(p, 16 * h + low, row, 16 * high + m)
            assert (s, x % 2) == divmod(m, 2)
            assert (x // 4, x // 2 % 2, a, k) == (low, high, p // 2, column)
            used.add((s, x % 2))
        assert len(used) == 16
        parts += len(used)
    return len(seen), parts


def burst_check() -> tuple[int, int, int]:
    """Minimum X separation in BL columns, Y windows, then failures one tap past.

    A physical Y run is on a single BL column, and can span multiple
    levels and sides. Each codeword uses only one row. A mat contributes
    at most one bit to it per 512 taps. Include check and spare positions.
    """
    widths = []
    for arm, k in product(range(2), range(SELECT)):
        start = SELECT * arm + k
        seq = [2 * SELECT * x + start for x in range(64)]
        widths.extend(y - x for x, y in pairwise(seq))
    # Overcount all 66 groups in their physical order, even though
    # the skip always removes one. Check the seam between bands too.
    pitch = round(HEIGHT / 8 * 10)
    assert pitch == 1560
    count = failures = 0
    for half in range(2):
        ids = [
            (rotated(0, i // 16), phase(16 * half + i % 16, i // 16))
            for i in range(16 * (SPARE + 1))
        ]
        seq2 = ids + [None] * (pitch - len(ids)) + ids
        for i in range(pitch):
            selected = [v for v in seq2[i : i + 512] if v is not None]
            assert len(set(selected)) == len(selected)
            count += 1
            failures += seq2[i] is not None and seq2[i] == seq2[i + 512]
    return min(widths), count, failures


def windows() -> tuple[int, int, int]:
    """Exhaust all repair settings and nonempty corruptions on one X line.

    Up to three positions in one codeword can be hit in a full strip.
    Cross-check the physical permutation, endpoint classes and decoder.
    """
    from itertools import combinations

    ecc = runpy.run_path(str(HOME / "ecc/check.py"))
    check = ecc["classify"]
    col = ecc["data_column"]
    faults = seen = 0
    triples = set()
    for mat in range(16):
        wires = {g: w for w in range(WIRE) for m, g in [lane(w)] if m == mat}
        assert len(wires) == 64 + int(mat < CHECK)
        for fault in range(SPARE + 1):
            by_word: dict[tuple[int, int], list[int]] = {}
            for g, w in wires.items():
                # At a fixed X and physical beat, undo the permutation.
                # All other X and beat choices translate these labels by
                # the same XOR. They give the same sets of wire numbers.
                p = skip(g, fault)
                pair = rotated(0, p)
                beat = phase(0, p)
                loc = cell(0, pair, 0, beat, w, fault=fault)
                assert loc[1:3] == (mat // 2, mat % 2) and loc[-1] == p * 16
                assert address(*loc, fault=fault) == (0, pair, 0, beat, w)
                by_word.setdefault((pair, beat), []).append(w)
                seen += 1
            assert len(by_word) == 32
            for word in by_word.values():
                assert 1 <= len(word) <= 3
                for n in range(1, len(word) + 1):
                    for error in combinations(word, n):
                        s = 0
                        for w in error:
                            s ^= col(w) if w < 1024 else 1 << (w - 1024)
                        expected = "data" if error[0] < 1024 else "check"
                        assert check(s) == (expected if n == 1 else "poison")
                        faults += 1
                        if n == 3:
                            triples.add(tuple(sorted(error)))
    # More than one physical X line can defeat the code. The first
    # four groups of a mat now use distinct tiles on this beat.
    assert col(1) ^ col(2) ^ col(4) == col(7)
    assert len({cell(0, 0, 0, 0, w)[2] for w in (1, 2, 4)}) == 3
    return seen, faults, len(triples)


def service_coverage() -> tuple[int, int, int, int]:
    """Do the factory programs reach every in-service bit after repair?

    At fixed plane, half, row, mat and physical group g, changing the
    raw pair by g mod 16 sends it to the same cell as service. The half
    and tap permutations are common. Exhaust the independent domains
    below instead of iterating over whole stacks or content patterns.
    """
    coverage = runpy.run_path(str(HOME / "screen/paired/coverage.py"))
    masks = [x ^ y for x in coverage["partitions"]() for y in (0, ALL)]
    assert len(masks) == 14
    reached = [sum((mask >> tile) & 1 for mask in masks) for tile in range(16)]
    assert reached == [7] * 16

    # The controller selects a physical tile in raw mode. The access
    # is single-driver and on an enabled tile, including shifted lanes.
    pins = pairs = gates = 0
    for g in range(66):
        for pair, beat in product(range(32), range(32)):
            raw = pair ^ (g % 16)
            assert rotated(pair, g) == rotated(raw, g, raw=True)
            assert raw // 16 == pair // 16
            assert phase(beat, g) == (beat + 16 * (g // 16)) % 32
            pairs += 1
        for mask in masks:
            for raw in range(16):
                if not (mask >> raw & 1):
                    continue
                assert rotated(raw, g, raw=True) == raw
                gates += 1

    # Iterate all skip settings and data/check paths. Use end rows
    # from both the first and truncated final block on all four planes.
    live = 0
    for w, fault in product(range(WIRE), range(66)):
        mat, group = lane(w)
        g = group + int(group >= fault)
        assert g != fault and g < 65 + int(mat < CHECK)
        # Pin plus the 16-way pair and 32-beat bijection covers this
        # many cells per fixed row, bank half and plane, for this test.
        live += 16 * 32
        for plane, row in product(range(4), (243, 1455)):
            low = (w + 3 * fault + plane) % 16
            pair = low + 16 * (plane % 2)
            beat = (w + fault + row) % 32
            raw = pair ^ (g % 16)
            a = cell(plane, pair, row, beat, w, fault=fault)
            b = cell(plane, raw, row, beat, w, fault=fault, raw=True)
            assert a == b and a[-1] // 16 == g and a[2] // 4 == raw % 16
            assert address(*a, fault=fault, raw=True) == (plane, raw, row, beat, w)
            assert address(*a, fault=fault) == (plane, pair, row, beat, w)
            pins += 1
    # Omitting the bypass with a partial mask would select a closed tile.
    assert masks[0] == 0x8787
    assert masks[0] & 1 and not (masks[0] >> rotated(0, 3) & 1)
    return pins, pairs, gates, live


def checkerboard() -> int:
    """The raw generator uses beat XOR row XOR mat. Check against 3-D cell parity."""
    n = 0
    # Selector, physical deck and burst half change only even offsets.
    for row, mat, beat in product(range(ROWS), range(2), range(16)):
        wire = 32 * mat
        _, _, x, a, k, z, side, bit = cell(0, 0, row, beat, wire, raw=True)
        physical_x = 2 * ((2 * x + a) * SELECT + k) + side
        assert ((physical_x ^ z ^ bit) & 1) == ((row ^ mat ^ beat) & 1)
        n += 1
    for beat, wire in product(range(32), range(WIRE)):
        _, _, x, a, k, z, side, bit = cell(3, 31, 1455, beat, wire, raw=True)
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
    """Counterpart of pad_map. Coordinates from upper left, micrometres."""
    cols, rows = 41, 62
    sx, sy, height = 69.5, 80, 5040
    square = pad_map()
    pads: dict[tuple[float, float], str] = {}

    def center(x: int, y: int) -> tuple[float, float]:
        assert 0 <= x < cols and 0 <= y < rows - x % 2
        return 1440 + sx * (x - (cols - 1) / 2), height / 2 + sy * (y - (rows - 1 - x % 2) / 2)

    def assign(x: int, y: int, name: str) -> None:
        point = center(x, y)
        assert point not in pads
        pads[point] = name

    for (x, y), name in square.items():
        if name in ("P", "G"):
            continue
        if name.startswith("H"):
            k = 2 * (x - 6) + y // 2
            assign((cols - 21) // 2 + k // 2, 4 * (k % 2), name)
        elif name.startswith("C"):
            k = int(name[1:])
            assign((cols - 27) // 2 + k, rows - 2 - 2 * ((k + 5) % 3), name)
        else:
            side = name.startswith("E")
            lane, tap = divmod(32 - x if side else x, 3)
            half, offset = divmod(y - 16, 10)
            block = 3 * half + lane
            k, m = divmod(2 * offset + tap // 2, 4)
            depth = 3 * m + (k + 2 * block) % 3
            assign(cols - 1 - depth if side else depth, 5 + 8 * block + 2 * k + m % 2, name)
    assert len(pads) == 306 and set(pads.values()) == set(square.values()) - {"P", "G"}
    for x in range(cols):
        for y in range(rows - x % 2):
            phase = x + x // 2
            pads.setdefault(center(x, y), "PG"[(phase + y) % 2])
    assert len(pads) == cols * rows - cols // 2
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
    print("row codes and reserved", row_code())
    print("Pitch sites per port, primary cells with checks, payload B", geometry())
    print("Column addresses, openings and active mats", array_check())
    print("Burst pins and mat selects", transfers())
    print("Minimum X spacing, Y windows, failures at length 513", burst_check())
    print("Line endpoints, corruption cases and distinct triples", windows())
    print("Raw pattern, row/parity/beat combinations", checkerboard())
    print("Service vs raw, endpoints, phase classes, mask checks, cells", service_coverage())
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
