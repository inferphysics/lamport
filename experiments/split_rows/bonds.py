"""Paired wafer contacts. Geometry in um, open contacts per net, switched load.

The 4 by 4 port array repeats one field on a single interface.
Wire shorts, alignment, parasitic extraction and signal integrity are outside
this continuity check.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from itertools import pairwise, product

WIDTH, HEIGHT = 708, 1248
PITCH, RIM = 2, 24
BANDS, BLOCKS = 8, 16
UNIT = WIDTH / BLOCKS
GROUP = "APBGCAPBGC"
SIGNALS = "ABC"
PORTS, INTERFACES = 16, 1
DATA, NETS = 1056, 1092
SPAN = 5 * PITCH


def wiring() -> dict[tuple[int, int], int]:
    """Map physical stream numbers to the contact strips in bands of two mats.

    One half of a band carries one logical mat at a time. Fold groups
    by eights so adjacent IDs are one block apart, including the turns.
    The ninth position in each half has two signals and room for control.
    """
    out: dict[tuple[int, int], int] = {}
    ctrl = DATA
    for s in range(BANDS):
        for half in range(2):
            for g in range(66):
                row, pos = divmod(g, 8)
                lane = 8 * half + (pos if row % 2 == 0 else 7 - pos)
                out[s, row * BLOCKS + lane] = 66 * (2 * s + half) + g
        for i in range(5 if s < 4 else 4):
            out[s, 8 * BLOCKS + 2 + i] = ctrl
            ctrl += 1
    assert ctrl == NETS and len(out) == NETS
    return out


def path() -> tuple[float, float, int]:
    """Longest adjacent hop in the skip mux, pad feed and differential tap count."""
    positions = {}
    base = (WIDTH - 16 * UNIT) / 2
    for (s, idx), n in wiring().items():
        j, lane = divmod(idx, 16)
        if n >= DATA:
            continue
        center = base + (lane + 0.5) * UNIT
        # Midpoint of the two redundant contacts, 4 um slot pitch.
        x = center + (-4, 0, 4)[j % 3]
        y = 13 + 2 * (j // 3)
        mat, g = divmod(n, 66)
        assert mat // 2 == s and g // 8 == j and lane // 8 == mat % 2
        positions[n] = x, y, center, j, g
    longest = serial = 0.0
    lines = set()
    for n, (x, y, center, j, g) in positions.items():
        # Register centroids on a regular pitch. Put them to one
        # side of each block and allow for routing to the tie end.
        dx = abs(center + 19 - x) + SPAN / 2
        dy = 18 + 0.8 + (j + 0.5) * 11.6 - y
        serial = max(serial, dx + dy)
        lane = n // 66 % 2
        for bit in range(4):
            lines.add((n // 132, 8 * g + 4 * lane + bit))
        if g:
            u, v, *_ = positions[n - 1]
            longest = max(longest, abs(u - x) + abs(v - y))
    assert len(lines) == DATA * 4
    return longest, serial, len(lines)


def pads(port: int) -> Iterator[tuple[float, float, str, int]]:
    """Centers in um from the north-west of the site. Three rows of ten per block."""
    if not 0 <= port < PORTS:
        raise ValueError(port)
    x0 = RIM + (port % 4) * WIDTH + (WIDTH - BLOCKS * UNIT) / 2
    y0 = RIM + (port // 4) * HEIGHT
    wire = wiring()
    for s in range(BANDS):
        for lane in range(BLOCKS):
            center = x0 + UNIT * (lane + 0.5)
            for row in range(3):
                y = y0 + (HEIGHT / BANDS) * s + 13 + PITCH * row
                for slot, label in enumerate(GROUP):
                    k = label
                    x = round(center + (slot - 4.5) * PITCH, 6)
                    if k in SIGNALS:
                        # The first two rows bear six wires. The last
                        # three positions take two data bits and any
                        # ninth data or command bit. Interleave by 16 to balance bands.
                        idx = (3 * row + SIGNALS.index(k)) * BLOCKS + lane
                        n = wire.get((s, idx))
                        if n is not None:
                            yield x, y, "S", n
                            continue
                        k = "PG"[slot % 2]
                    yield x, y, k, -1


def connected(opens: tuple[int, ...], *, ties: bool) -> bool:
    """Reach the top. Bit i in a mask means an open on member i at this boundary."""
    active = 3
    for mask in opens:
        active &= ~mask
        if not active:
            return False
        if ties:
            active = 3
    return True


def audit() -> tuple[dict[str, int], int, int]:
    """Check every pad on a boundary and exhaust the topology of one replicated net."""
    occupied = set()
    count: Counter[str] = Counter()
    for p in range(PORTS):
        xl, yl = RIM + (p % 4) * WIDTH, RIM + (p // 4) * HEIGHT
        signals: dict[int, list[tuple[float, float]]] = {}
        for x, y, k, n in pads(p):
            assert xl + 6 <= x <= xl + WIDTH - 6
            assert yl + 13 <= y <= yl + HEIGHT - 1
            dx = (x - xl - (WIDTH - 16 * UNIT) / 2) % UNIT
            dy = (y - yl) % (HEIGHT / BANDS)
            assert 2 <= dx <= UNIT - 2 and 13 <= dy <= 17
            assert (x, y) not in occupied
            occupied.add((x, y))
            count[k] += 1
            if k == "S":
                signals.setdefault(n, []).append((x, y))
        assert set(signals) == set(range(NETS))
        for (x1, y1), (x2, y2) in signals.values():
            assert round(x2 - x1, 6) == SPAN and y1 == y2
    assert len(occupied) == PORTS * BANDS * BLOCKS * 3 * len(GROUP)
    rows: dict[float, list[float]] = {}
    for x, y in occupied:
        rows.setdefault(y, []).append(x)
    for seq in [list(rows), *rows.values()]:
        seq.sort()
        assert min(round(b - a, 6) for a, b in pairwise(seq)) >= PITCH
    tied = straight = 0
    for mask in product(range(4), repeat=INTERFACES):
        a = connected(mask, ties=True)
        b = connected(mask, ties=False)
        assert a == (3 not in mask)
        assert b == (all(m <= 1 for m in mask) or all(m in (0, 2) for m in mask))
        tied += a
        straight += b
    return dict(count), tied, straight


def switched_w(
    via_ff: float = 3.0,
    pad_ff: float = 0.32,
    bus_ff_um: float = 0.2,
    volts: float = 1.2,
) -> float:
    """Additional C V^2 f for one full charge per ns on every signal."""
    extra_ff = INTERFACES * (via_ff + pad_ff) + (INTERFACES + 1) * SPAN * bus_ff_um
    return PORTS * NETS * extra_ff * 1e-15 * volts**2 * 1e9


if __name__ == "__main__":
    counts, tied, straight = audit()
    print("skip hop um, serial um, differential pairs", path())
    print("One interface per stack", counts)
    print("Open masks reaching memory of four, tied and direct", tied, straight)
    print("Extra W, proxy and 4x capacitance", switched_w(), switched_w(12, 1.28, 0.8))
