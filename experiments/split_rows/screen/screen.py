"""Test order, resource use and signature checks for the 16-port layout."""

from __future__ import annotations

import math
from collections.abc import Iterator
from itertools import combinations, permutations, product

PORTS, PLANES, ROWS, PAIRS, WIDTH = 16, 4, 1456, 32, 1036
# Each scan uses one bit of a port's code. Complements are two rows apart.
# Physical numbers are row-major on the 4 x 4 grid.
SLOT = (0, 1, 2, 3, 4, 5, 6, 7, 15, 14, 13, 12, 11, 10, 9, 8)
REFRESH = 2 * PLANES * ROWS * 120


def groups(port: int) -> tuple[int, ...]:
    return tuple((SLOT[port] >> scan) & 1 for scan in range(4))


def masks(scan: int) -> list[int]:
    return [sum(1 << p for p in range(PORTS) if groups(p)[scan] == i) for i in range(2)]


def phases(descending: bool, scan: int) -> tuple[int, ...]:
    order = tuple(masks(scan))
    return order[::-1] if descending else order


def march(
    length: int, scan: int, *, extended: bool = False
) -> Iterator[tuple[int, int, bool, int]]:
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
                    if extended:
                        yield addr, ports, True, inverse
                    yield addr, ports, True, 1 - inverse
    for addr in up:
        for ports in forward:
            yield addr, ports, False, 0


def wire_signature(port: int, wire: int) -> int:
    """The 32 beat values at one DQ position in the identification page."""
    raw = (port << 11) | wire
    return sum((1 if raw & (1 << i) else 2) << (2 * i) for i in range(16))


def word(port: int, plane: int, row: int, pair: int, beat: int, *, pos: int) -> int:
    """The word's coordinate and its complement in the upper half."""
    lo = port << 28 | plane << 25 | row << 14 | pair << 9 | beat << 4 | pos
    return lo | ((lo ^ 0xFFFFFFFF) << 32)


def budget(
    width: int = 8, access_ns: int = 220, *, extended: bool = False
) -> tuple[int, int, int, int]:
    """Raw commands and refresh requests in ns, before optional hold time."""
    if (
        not 1 <= width <= PORTS
        or PORTS % width
        or access_ns < 184
        or access_ns * 75_000 + REFRESH > 32_000_000
    ):
        raise ValueError((width, access_ns))

    def duration(count: int) -> int:
        # Same 75k hardware divider in every run. At 220 ns this
        # is 16.5 ms plus a full refresh. At slower speeds check retention.
        chunk = 75_000
        return count * access_ns + math.ceil(count / chunk) * REFRESH

    groups = PORTS // width
    sweep = groups * PAIRS * ROWS
    # Two traversals with uniform and alternating backgrounds on each plane.
    scans = 4 * PLANES * duration((14 if extended else 10) * sweep)
    # Write all planes, read all planes. Repeat complemented.
    tags = 4 * PLANES * duration(sweep)
    # Test paths one at a time. Keep every walking polarity.
    walk = PLANES * PORTS * duration(2 * WIDTH * 2)
    # Exercise all wires together as on a normal burst with a unique pattern.
    identifiers = PLANES * duration(4)
    return scans, tags, walk, identifiers


def retention(gap_ns: int = 32_000_000) -> tuple[int, int, int]:
    """Hold both tag polarities with a matched pair of refresh walks.

    Return extra tester time, locations held per polarity and lost
    18 ms cases on the single-port sample used by hold_tb.v.
    """
    groups = PLANES * ROWS * 2
    pause = gap_ns - REFRESH
    if pause < 0 or pause % 2:
        raise ValueError("Require a nonnegative pause in 500 MHz clocks")
    bits = 0
    alarms = 0
    for group in range(groups):
        start = 120 * group
        end = REFRESH + pause + 120 * group
        assert end - start == gap_ns
        bits += PORTS * (PAIRS // 2) * 32 * WIDTH
        # Pick one wire on one beat in a page on port 15. Test the
        # original and complemented values against both weak states.
        plane = group % PLANES
        row, half = divmod(group // PLANES, 2)
        pair = 16 * half + group % 16
        wire = group % WIDTH
        beat = (group // WIDTH + group) % 32
        if wire < 1024:
            data = word(15, plane, row, pair, beat, pos=wire // 64)
            value = (data >> (wire % 64)) & 1
        else:
            high = ((row & 3) << 10) | (pair << 5) | beat
            value = (high >> (wire - 1024)) & 1
        for initial, weak in product((value, 1 - value), (0, 1)):
            alarms += initial == weak and end - start > 18_000_000
    return 2 * gap_ns, bits, alarms


def checks() -> None:
    assert sorted(SLOT) == list(range(PORTS))
    for k in range(4):
        m = masks(k)
        assert sum(m) == 2**PORTS - 1 and all(x.bit_count() == 8 for x in m)
        assert m[0] | m[1] == 2**PORTS - 1
        print(k, *(f"{x:04x}" for x in m))
    pairs = 0
    for i, j in combinations(range(PORTS), 2):
        overlap = sum(x == y for x, y in zip(groups(i), groups(j), strict=True))
        assert overlap <= 3
        if abs(i % 4 - j % 4) <= 1 and abs(i // 4 - j // 4) <= 1:
            assert overlap >= 1
            pairs += 1
    assert pairs == 42
    dq = [wire_signature(p, j) for p in range(PORTS) for j in range(WIDTH)]
    assert len(set(dq)) == len(dq) == 16576 and all(x.bit_count() == 16 for x in dq)
    # Even beats are 15 unique coordinate bits plus a common zero.
    # Odd beats immediately invert. For any pair, select the common zero
    # and any differing bit. Include the second page with both polarities
    # reversed. This gives 00->11, 11->00, 01->10 and 10->01.
    for k, signature in enumerate(dq):
        assert (signature >> 30) == 2
        assert (signature ^ (signature >> 1)) & 0x55555555 == 0x55555555
        p, wire = divmod(k, WIDTH)
        number = p * 2048 + wire
        assert all(((signature >> (2 * i)) & 1) == ((number >> i) & 1) for i in range(16))
    assert math.comb(len(dq), 2) == 137_373_600
    print("wire pairs", math.comb(len(dq), 2))
    print("timing ns before holds", *budget(), sum(budget()))
    holds, bits, alarms = retention()
    assert (holds, bits, alarms) == (64_000_000, 98_855_550_976, 23_296)
    print("hold ns, bits per polarity, alarms", holds, bits, alarms)
    print("timing ns with holds", sum(budget()) + holds)
    for width in (1, 2, 4, 8, 16):
        print(width, *(f"{sum(budget(width, ns)) * 1e-9:.6f}" for ns in (184, 220, 240, 260)))
    print("port reads/writes", 40 * PLANES * PORTS * PAIRS * ROWS)


def projected(
    a: tuple[int, ...],
    b: tuple[int, ...],
    parity: int,
    other: int,
    offset: int = 0,
    *,
    extended: bool = False,
    style: str = "split",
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
        # Two faster controls. "ends" coalesces only setup and final read.
        # "read" also coalesces reads within pairs before the split writes.
        ends = (3,) if style != "split" and offset == 0 else seq
        for mask in ends:
            yield mask, True, bg_a, bg_b
        for order in (seq, seq[::-1]):
            for inverse in (0, 1):
                together = style == "read" and offset == 0
                if together:
                    yield 3, False, bg_a ^ inverse, bg_b ^ inverse
                for mask in order:
                    if not together:
                        yield mask, False, bg_a ^ inverse, bg_b ^ inverse
                    if extended:
                        yield mask, True, bg_a ^ inverse, bg_b ^ inverse
                    yield mask, True, bg_a ^ inverse ^ 1, bg_b ^ inverse ^ 1
        for mask in ends:
            yield mask, False, bg_a, bg_b


def paired_faults(code: list[tuple[int, ...]], offsets: tuple[int, ...] = (0,)) -> tuple[int, int]:
    alarms = misses = 0
    for p, q in permutations(range(PORTS), 2):
        for i, j, z in product((0, 1), (0, 1), offsets):
            trace = tuple(projected(code[p], code[q], i, j, z))
            for edge, mode in product((0, 1), (0, 1, 2)):
                if disturb(trace, 0, edge, mode):
                    alarms += 1
                else:
                    misses += 1
    return alarms, misses


def projection_check(extended: bool = False) -> None:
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
                for addr, ports, write, inv in march(3, scan, extended=extended):
                    if not ports & mask:
                        continue
                    selects = int(addr == a and bool(ports & left)) + 2 * int(
                        addr == b and bool(ports & right)
                    )
                    if selects:
                        projected_ops.append((selects, write, inv, inv ^ (scan & 1)))
            t = projected(groups(p), groups(q), 0, 1, delta, extended=extended)
            assert list(t) == projected_ops


def coord_check() -> None:
    """All entries in a small stack, including aliases across planes and ports."""
    sample = list(product(range(8), range(PLANES), range(4)))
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
            == ((p * 8 + d) * 2048 + start) * 32 * 32 * 16
        )


def small_cells(extended: bool = False) -> int:
    """Inject a stuck bit and a blocked transition for each direction."""
    errors = 0
    for p in range(PORTS):
        for index, parity in product(range(4), (0, 1)):
            trace = []
            for scan in range(4):
                for addr, ports, write, inv in march(4, scan, extended=extended):
                    if ports & (1 << p) and addr == index:
                        trace.append((write, (scan & parity) ^ inv))
            assert len(trace) == (56 if extended else 40)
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


def page_hits(extended: bool) -> tuple[int, int]:
    """Writes immediately following a read or write of the same open page.

    One scan. Groups are contiguous within each paired sweep. A refresh
    splits the pair or triplet if a page command starts on a divider tick.
    Count the splits by their absolute offsets from the start of the scan.
    """
    size = 2 * ROWS * PAIRS
    span = 3 if extended else 2
    after_read, after_write = 4 * size, 4 * size if extended else 0
    for boundary in range(75_000, (4 * span + 1) * size, 75_000):
        if boundary < size:
            continue
        position = (boundary - size) % span
        after_read -= int(position == 1)
        after_write -= int(position == 2)
    return after_read * 4 * PLANES, after_write * 4 * PLANES


def extended_budget(
    width: int = 8,
    access_ns: int = 220,
    *,
    extended: bool = False,
    rate: int = 512,
    control_ns: int = 4000,
    setup_ns: int = 1_000_000,
    area: float = 2.880 * 5.040,
    hit_ns: int | None = None,
    close_after_write: bool = False,
) -> tuple[int, int, int]:
    """Array and link schedules in ns and price in cents for a complete stack.

    Reserve the larger of the reference allowance and the explicit schedule
    in each bucket. Rates in decimal MB/s. Assumes a continuous local clock.
    """
    if min(rate, area) <= 0 or min(control_ns, setup_ns) < 0:
        raise ValueError("invalid tester parameters")
    march_ns, tag_ns, walk_ns, sig_ns = budget(width, access_ns, extended=extended)
    groups = (1382 + 16) * 2 * PLANES
    trips = 4 * groups
    # Two images resident in SRAM. Read status after each complete return.
    local_bytes = 2 * 2**20 + 8192 + 64 * trips
    local_ns = trips * (2048 + control_ns) + PLANES * setup_ns
    array = march_ns + tag_ns + 64_000_000 + local_ns + math.ceil(1000 * local_bytes / rate)
    link_bytes = PLANES * (2 * 2**20 + 512)
    interface = walk_ns + sig_ns + PLANES * (1600 + setup_ns) + math.ceil(1000 * link_bytes / rate)
    interval = area * 6 / 50
    limit = (14 / width) * interval * ((15 / 11) if extended else 1)
    if hit_ns is not None:
        if width != 8 or not extended or not 64 <= hit_ns <= access_ns:
            raise ValueError("require the extended eight-port schedule and a complete burst")
        # All reads reopen the row. Reduce the allowance only in proportion
        # to the array page time saved, keeping at least the original 14/8.
        reads, writes = page_hits(extended)
        discount = (access_ns - hit_ns) * (reads + (0 if close_after_write else writes))
        array -= discount
        original = 44 * PLANES * 2 * PAIRS * ROWS * access_ns
        limit = 14 / width * interval * max(1, 15 / 11 - discount / original)
    sec = interval + max(array * 1e-9, limit) + max(interface * 1e-9, 0.108 * interval)
    return array, interface, math.ceil(sec * 3.82 * 321.943 / 218.056)


def disturb(
    trace: tuple[tuple[int, bool, int, int], ...],
    action: int,
    level: int,
    effect: int,
    initial: int = 0,
) -> bool:
    """An event on A while B is idle disturbs B. Check the complete repeated trace.

    Event 0 changes A to level. Event 1 rewrites that level. Event 2 reads it.
    Event 3 writes it regardless of the original value. Disturbance may be
    overwritten, or two inversions may cancel before the next observation.
    """
    x, y = divmod(initial, 2)
    for mask, write, a, b in trace:
        if not write and ((mask & 1 and x != a) or (mask & 2 and y != b)):
            return True
        triggered = (write and action in (int(x == a), 3)) or (not write and action == 2)
        if mask == 1 and a == level and triggered:
            y = 1 - y if effect == 2 else effect
        if write:
            if mask & 1:
                x = a
            if mask & 2:
                y = b
    return False


def sensitivity(
    *, extended: bool, offsets: tuple[int, ...] = (0,), style: str = "split", initial: int = 0
) -> list[int]:
    counts = [0] * 4
    for p, q in permutations(range(PORTS), 2):
        for i, j, z in product((0, 1), (0, 1), offsets):
            t = tuple(projected(groups(p), groups(q), i, j, z, extended=extended, style=style))
            for event, level, effect in product(range(4), (0, 1), range(3)):
                counts[event] += disturb(t, event, level, effect, initial)
    return counts


def compare_screens() -> None:
    for extra in (False, True):
        print("same-address detections", extra, sensitivity(extended=extra))
        print("offset detections", extra, sensitivity(extended=extra, offsets=(-1, 1)))
        for w in (16, 8, 4):
            print("width", w, extra, "array ns, link ns, cents", extended_budget(w, extended=extra))
        for rate in (512, 256, 20):
            print("MB/s", rate, extra, extended_budget(extended=extra, rate=rate))
    assert sensitivity(extended=False) == [5760, 1005, 5760, 5760]
    assert sensitivity(extended=False, style="ends") == [5760, 0, 5760, 5760]
    assert sensitivity(extended=False, style="read")[0] == 4416
    assert extended_budget(16) == (2_331_222_848, 173_793_120, 25)
    assert extended_budget(8) == (4_291_814_208, 173_793_120, 36)
    assert extended_budget(8, extended=True) == (5_715_665_728, 173_793_120, 44)
    assert page_hits(False) == (5_963_776, 0)
    assert page_hits(True) == (5_963_776, 5_963_536)
    for target in (100, 102, 120, 220):
        for close in (False, True):
            row = extended_budget(extended=True, hit_ns=target, close_after_write=close)
            print("write ns", target, "close after write", close, row)
    for state in range(4):
        assert sensitivity(extended=True, offsets=(-1, 0, 1), initial=state) == [17280] * 4


def validate() -> None:
    checks()
    projection_check()
    projection_check(True)
    coord_check()
    assert small_cells() == small_cells(True) == 512
    compare_screens()
    print("bit faults", 512)
    fixed = paired_faults([(p // 8,) * 4 for p in range(PORTS)])
    rotated = [groups(p) for p in range(PORTS)]
    changed = paired_faults(rotated)
    serial = paired_faults([(p,) * 4 for p in range(PORTS)])
    distinct = paired_faults(rotated, (-1, 1))
    together = paired_faults([(0,) * 4 for _ in range(PORTS)])
    print("alarms and misses", fixed, changed, serial, distinct)
    print("all ports active, same addresses", together)
    assert together == (0, 5760)
    assert serial == changed == (5760, 0)
    assert fixed == (3072, 2688)
    assert distinct == (11520, 0)


if __name__ == "__main__":
    validate()
