"""A command budget for the monitor and its production screen.

This is a schedule, not a gate count or a claim of coverage on silicon.
Durations in ns. The timer issues to eight ports at a time. The independent
reference checks coverage of the page masks as well as elapsed time.
"""

from __future__ import annotations

import math
from itertools import product

ROWS = 1456
GROUPS = 4 * 2 * ROWS
SCAN = GROUPS * 120
INTERVAL = 4096
MASKS = list(product(range(2), repeat=2))
# Each letter denotes one full pass. Use raw, unencoded access for
# the storage patterns. W, R stand for write and compare. Every address
# receives the indicated pattern before the next compare of that pattern.
PATTERNS = ("zero", "ones", "grid", "inverted-grid", "address", "inverted-address")


def steps():
    # Descending compare after the normal compare, reversing port and
    # pair mask order too. Idle neighbours hold the previous background.
    for pattern in PATTERNS:
        yield pattern, "W", False
        yield pattern, "R", False
        yield pattern, "R", True
    for pattern in reversed(PATTERNS):
        yield pattern, "W", True
        yield pattern, "R", False
    # Two additional address-and-inverse patterns receive the long hold.
    for pattern in ("address", "inverted-address"):
        yield pattern, "W", False
        yield pattern, "H", False
        yield pattern, "R", False


def visit(index, reverse=False):
    # A command number maps to a mask, a row address and a burst order.
    n = len(MASKS) * GROUPS
    rank = n - index - 1 if reverse else index
    m, location = divmod(rank, GROUPS)
    row, address = divmod(location, 8)
    wafer, arm = address % 2, address // 2 % 2
    port_mask, pair_mask = MASKS[m]
    first = pair_mask + 16 * (address // 4)
    pairs = tuple(range(first, first + 16, 2))
    order = pairs[::-1] if reverse else pairs
    return wafer, arm, row, port_mask, order


def cover():
    counts = [[0] * 16 for _ in range(16)]
    for p, b in MASKS:
        ports = list(range(p, 16, 2))
        pairs = list(range(b, 16, 2))
        assert len(ports) == len(pairs) == 8
        for i, j in product(ports, pairs):
            counts[i][j] += 1
    assert counts == [[1] * 16 for _ in range(16)]
    n = GROUPS * len(MASKS)
    seen = set()
    for i in range(n):
        w, a, r, ports, pairs = visit(i)
        assert 0 <= r < ROWS and len(pairs) == 8 and pairs[0] // 16 == pairs[-1] // 16
        assert visit(n - 1 - i, True) == (w, a, r, ports, pairs[::-1])
        seen.add((w, a, r, ports, pairs))
    assert len(seen) == n
    return GROUPS * sum(map(sum, counts))


def budget():
    pages = cover()
    # Each visit uses 120 ns for a close/open then eight 100 ns transfers.
    # Intersperse full coverage refresh trains. The last interval is
    # padded only by an actual train. W→H starts after that last train.
    visit = 120 + 8 * 100
    n = GROUPS * len(MASKS)
    scans_per_pass = math.ceil(n / INTERVAL)
    assert INTERVAL * visit + SCAN < 32_000_000
    timeline = SCAN  # uniform origin for the first interval
    passes = 0
    holds = 0
    last = None
    downward = 0
    for data, action, reverse in steps():
        assert data in PATTERNS
        if action == "W":
            last = data
        else:
            assert data == last
        if action == "H":
            # All groups were refreshed in a fixed order at the end of W.
            # Pause so a second train in the same order reaches each group
            # exactly 32 ms later. This does not test longer retention.
            timeline += (32_000_000 - SCAN) + SCAN
            holds += 1
        else:
            assert action in ("W", "R")
            timeline += n * visit + scans_per_pass * SCAN
            passes += 1
            downward += int(reverse)
    assert holds == 2 and passes == 34 and downward == 12
    # Two isolated directions, with a full reset + eight clocks per probe,
    # at 500 MHz. Exercise one injected syndrome bit per line and port,
    # plus two clean values. Controller setup and readout are extra.
    wires = 2 * 16 * (1028 + 2) * 9 * 2
    return dict(
        passes=passes,
        descending=downward,
        pages_per_pass=pages,
        elapsed_s=timeline / 1e9,
        refresh_gap_ns=INTERVAL * visit + SCAN,
        holds=holds,
        probe_s=wires / 1e9,
    )


if __name__ == "__main__":
    print(budget())
