"""Test order, resource use and signature checks for the 24-port layout."""

from __future__ import annotations

import math
from collections.abc import Iterator
from itertools import combinations, permutations, product

PORTS, PLANES, ROWS, PAIRS, WIDTH = 24, 3, 1292, 32, 1024
# Four vectors of three disjoint 8-port masks.
# Physical port number increases across each row of the 6 by 4 grid.
SLOT = (12, 18, 21, 20, 5, 13, 6, 0, 16, 1, 8, 10, 15, 11, 4, 9, 17, 22, 3, 2, 7, 23, 14, 19)
REFRESH = 2 * PLANES * ROWS * 100


def groups(port: int) -> tuple[int, ...]:
    # 24 ports are eight triples. All four partitions give three groups of 8.
    triple, p = divmod(SLOT[port], 3)
    a, b = divmod(triple + 1, 3)
    return p, (p + a) % 3, (p + b) % 3, (p + a - b) % 3


def masks(scan: int) -> list[int]:
    return [sum(1 << p for p in range(24) if groups(p)[scan] == i) for i in range(3)]


def phases(descending: bool, scan: int) -> tuple[int, ...]:
    order = tuple(masks(scan))
    return order[::-1] if descending else order


def march(length: int, scan: int) -> Iterator[tuple[int, int, bool, int]]:
    """Yield address, port mask, write and invert for one plane and background."""
    up, down = range(length), range(length - 1, -1, -1)
    forward = phases(False, scan)
    reverse = phases(True, scan)
    for addr in up:
        for ports in forward:
            yield addr, ports, True, 0
    for addresses, order in ((up, forward), (down, reverse)):
        for inverse in (0, 1):
            for addr in addresses:
                for ports in order:
                    yield addr, ports, False, inverse
                    yield addr, ports, True, 1 - inverse
    for addr in up:
        for ports in forward:
            yield addr, ports, False, 0


def wire_signature(port: int, wire: int) -> int:
    """The 32 beat values at one DQ position in the identification page."""
    raw = (port << 10) | wire
    return sum((1 if raw & (1 << i) else 2) << (2 * i) for i in range(16))


def word(port: int, plane: int, row: int, pair: int, beat: int, *, pos: int) -> int:
    """The word's coordinate and its complement in the upper half."""
    lo = port << 27 | plane << 25 | row << 14 | pair << 9 | beat << 4 | pos
    return lo | ((lo ^ 0xFFFFFFFF) << 32)


def budget(width: int = 8, access_ns: int = 200) -> tuple[int, int, int, int]:
    """Time in ns. Each stage refreshes all rows at least once per block."""
    if (
        not 1 <= width <= PORTS
        or PORTS % width
        or access_ns < 164
        or access_ns * 75_000 + REFRESH > 32_000_000
    ):
        raise ValueError((width, access_ns))

    def duration(count: int) -> int:
        # Same 75k hardware divider in every run. At 200 ns this
        # is 15 ms plus a full refresh. At slower speeds check retention.
        chunk = 75_000
        return count * access_ns + math.ceil(count / chunk) * REFRESH

    groups = PORTS // width
    sweep = groups * PAIRS * ROWS
    # Two traversals with uniform and alternating backgrounds on each plane.
    scans = 4 * PLANES * duration(10 * sweep)
    # Write all planes, read all planes. Repeat complemented.
    tags = 4 * PLANES * duration(sweep)
    # Test paths one at a time. Keep every walking polarity.
    walk = PLANES * PORTS * duration(2 * WIDTH * 2)
    # Exercise all wires together as on a normal burst with a unique pattern.
    identifiers = PLANES * duration(4)
    return scans, tags, walk, identifiers


def checks() -> None:
    assert sorted(SLOT) == list(range(PORTS))
    for k in range(4):
        m = masks(k)
        assert sum(m) == 2**24 - 1 and all(x.bit_count() == 8 for x in m)
        assert m[0] | m[1] | m[2] == 2**24 - 1
        print(k, *(f"{x:06x}" for x in m))
    pairs = 0
    for i, j in combinations(range(PORTS), 2):
        overlap = sum(x == y for x, y in zip(groups(i), groups(j), strict=True))
        assert overlap <= 2
        if abs(i % 6 - j % 6) <= 1 and abs(i // 6 - j // 6) <= 1:
            assert overlap >= 1
            pairs += 1
    assert pairs == 68
    dq = [wire_signature(p, j) for p in range(PORTS) for j in range(WIDTH)]
    assert len(set(dq)) == len(dq) == 24576 and all(x.bit_count() == 16 for x in dq)
    # Even beats are 15 unique coordinate bits plus a common zero.
    # Odd beats immediately invert. For any pair, select the common zero
    # and any differing bit. Include the second page with both polarities
    # reversed. This gives 00->11, 11->00, 01->10 and 10->01.
    for k, signature in enumerate(dq):
        assert (signature >> 30) == 2
        assert (signature ^ (signature >> 1)) & 0x55555555 == 0x55555555
        assert all(((signature >> (2 * i)) & 1) == ((k >> i) & 1) for i in range(16))
    assert math.comb(len(dq), 2) == 301_977_600
    print("wire pairs", math.comb(len(dq), 2))
    print("timing ns", *budget(), sum(budget()))
    for width in (1, 2, 4, 6, 8, 12, 24):
        print(width, *(f"{sum(budget(width, ns)) * 1e-9:.6f}" for ns in (164, 200, 225, 250)))
    print("port reads/writes", 40 * PLANES * PORTS * PAIRS * ROWS)


def projected(
    a: tuple[int, ...], b: tuple[int, ...], parity: int, other: int, offset: int = 0
) -> Iterator[tuple[int, bool, int, int]]:
    """Remove commands to cells outside a pair for a two-cell fault model.

    A and B have the indicated bit parities in the checkerboard.
    Within a plane the order key is (local address, port group).
    """
    for scan, (ag, vg) in enumerate(zip(a, b, strict=True)):
        bg_a = parity & scan
        bg_b = other & scan
        first = (0, ag)
        second = (offset, vg)
        seq = (3,) if first == second else (1, 2) if first < second else (2, 1)
        for mask in seq:
            yield mask, True, bg_a, bg_b
        for order in (seq, seq[::-1]):
            for inverse in (0, 1):
                for mask in order:
                    yield mask, False, bg_a ^ inverse, bg_b ^ inverse
                    yield mask, True, bg_a ^ inverse ^ 1, bg_b ^ inverse ^ 1
        for mask in seq:
            yield mask, False, bg_a, bg_b


def inject_pair(trace: tuple[tuple[int, bool, int, int], ...], edge: int, mode: int) -> bool:
    """A transitioning while B is idle forces B low, high or inverted."""
    x = y = 0
    for mask, write, a, b in trace:
        if write:
            if mask & 1:
                if mask == 1 and x != a and a == edge:
                    y = (1 - y) if mode == 2 else mode
                x = a
            if mask & 2:
                y = b
        elif (mask & 1 and x != a) or (mask & 2 and y != b):
            return True
    return False


def paired_faults(code: list[tuple[int, ...]], offsets: tuple[int, ...] = (0,)) -> tuple[int, int]:
    alarms = misses = 0
    for p, q in permutations(range(PORTS), 2):
        for i, j, z in product((0, 1), (0, 1), offsets):
            trace = tuple(projected(code[p], code[q], i, j, z))
            for edge, mode in product((0, 1), (0, 1, 2)):
                if inject_pair(trace, edge, mode):
                    alarms += 1
                else:
                    misses += 1
    return alarms, misses


def projection_check() -> None:
    """Check the reduced traces directly against the generator on 3 addresses."""
    for p, q in combinations(range(PORTS), 2):
        for delta in (-1, 0, 1):
            a = 1
            b = 1 + delta
            left = 1 << p
            right = 1 << q
            mask = left | right
            projected_ops = []
            for scan in range(4):
                for addr, ports, write, inv in march(3, scan):
                    if not ports & mask:
                        continue
                    selects = int(addr == a and bool(ports & left)) + 2 * int(
                        addr == b and bool(ports & right)
                    )
                    if selects:
                        projected_ops.append((selects, write, inv, inv ^ (scan & 1)))
            assert list(projected(groups(p), groups(q), 0, 1, delta)) == projected_ops


def coord_check() -> None:
    """All entries in a small stack, including aliases across planes and ports."""
    sample = list(product(range(8), range(3), range(4)))
    values = [word(p, d, r, 0, 0, pos=0) for p, d, r in sample]
    scale = len(values)
    assert len(set(values)) == scale
    # An injective, stable remapping in both directions has no visible effect.
    for i, j in [(0, 1), (0, 4), (0, 12), (0, scale - 1)]:
        m = list(range(scale))
        m[i], m[j] = m[j], m[i]
        storage = [0] * scale
        for k, value in enumerate(values):
            storage[m[k]] = value
        assert [storage[m[k]] for k in range(scale)] == values
    # Exhaust all directed source/destination pairs. When writes collide,
    # the later value wins. The previous pass determines unselected contents,
    # so check both complementary writes before accepting a clean result.
    ones = (1 << 64) - 1
    for shadow_write, shadow_read in [(False, True), (True, False), (True, True)]:
        found = 0
        for src, dst in permutations(range(scale), 2):
            storage = [0] * scale
            for flip in (0, ones):
                for i, val in enumerate(values):
                    loc = dst if shadow_write and i == src else i
                    storage[loc] = val ^ flip
                if any(
                    storage[dst if shadow_read and i == src else i] != (val ^ flip)
                    for i, val in enumerate(values)
                ):
                    found += 1
                    break
        assert found == scale * (scale - 1)
        print("address alias", shadow_write, shadow_read, found)
    # Adjacent 32-bit words store the code and its complement.
    for value in values:
        assert value >> 32 == ~value & 0xFFFFFFFF
    for p, d, start in sample:
        assert (
            word(p, d, start, 0, 0, pos=0) & 0xFFFFFFFF
            == ((p * 4 + d) * 2048 + start) * 32 * 32 * 16
        )


def small_cells() -> int:
    """Inject a stuck bit and a blocked transition for each direction."""
    errors = 0
    for p in range(PORTS):
        for index, parity in product(range(4), (0, 1)):
            trace = []
            for scan in range(4):
                for addr, ports, write, inv in march(4, scan):
                    if ports & (1 << p) and addr == index:
                        trace.append((write, (scan & parity) ^ inv))
            assert len(trace) == 40
            for kind, level in product(("stuck", "blocked"), (0, 1)):
                state = 0
                for write, val in trace:
                    if write:
                        if kind == "stuck":
                            state = level
                        elif val != level:
                            state = val
                    elif state != val:
                        errors += 1
                        break
                else:
                    raise AssertionError((p, index, parity, kind, level))
    return errors


def validate() -> None:
    checks()
    projection_check()
    coord_check()
    assert small_cells() == 768
    print("bit faults", 768)
    fixed = paired_faults([(p // 8,) * 4 for p in range(PORTS)])
    rotated = [groups(p) for p in range(PORTS)]
    changed = paired_faults(rotated)
    serial = paired_faults([(p,) * 4 for p in range(PORTS)])
    distinct = paired_faults(rotated, (-1, 1))
    print("alarms and misses", fixed, changed, serial, distinct)
    assert serial == changed == (13248, 0)
    assert fixed == (9216, 4032)
    assert distinct == (26496, 0)


if __name__ == "__main__":
    validate()
