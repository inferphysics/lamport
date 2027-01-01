"""Paired wafer contacts. Geometry in um, open contacts per net, switched load.

The 4 by 4 port array repeats the same field at each of four interfaces.
Wire shorts, alignment, parasitic extraction and signal integrity are outside
this continuity check.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from itertools import product

WIDTH, HEIGHT = 852, 1200
STRIP = 18
PITCH = 2
RIM = 24
GROUP = "APBGCPDAGBPCGD"
SIGNALS = "ABCD"
COLS = HEIGHT // PITCH
ROWS = STRIP // PITCH
PORTS = 16
INTERFACES = 4
NETS = 1024 + 12 + 36  # 31 command + 5 clock, reset and control.
GROUPS = NETS // len(SIGNALS)
ACROSS = (GROUPS + ROWS - 3) // (ROWS - 2)
PAD = (COLS - ACROSS * len(GROUP)) // 2
SPAN = 7 * PITCH


def pads(port: int) -> Iterator[tuple[float, float, str, int]]:
    """Contact centers in chip coordinates, kind (S/P/G), net index local to port."""
    if not 0 <= port < PORTS:
        raise ValueError(port)
    x0 = RIM + (port % 4) * WIDTH + WIDTH - STRIP
    y0 = RIM + (port // 4) * HEIGHT + (HEIGHT - COLS * PITCH) / 2
    for group in range(GROUPS):
        row, col = divmod(group, ACROSS)
        x = x0 + (row + 1.5) * PITCH
        for slot, k in enumerate(GROUP):
            y = y0 + (PAD + col * len(GROUP) + slot + 0.5) * PITCH
            if k in SIGNALS:
                yield x, y, "S", group * 4 + SIGNALS.index(k)
            else:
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
    assert ROWS == 9 and COLS == 600
    assert GROUPS <= ACROSS * (ROWS - 2) and PAD >= 1
    occupied = set()
    count: Counter[str] = Counter()
    for p in range(PORTS):
        xl, yl = RIM + (p % 4) * WIDTH + WIDTH - STRIP, RIM + (p // 4) * HEIGHT
        signals: dict[int, list[tuple[float, float]]] = {}
        for x, y, k, n in pads(p):
            assert xl + 1.5 * PITCH <= x <= xl + STRIP - 1.5 * PITCH
            assert yl + 1.5 * PITCH <= y <= yl + HEIGHT - 1.5 * PITCH
            assert (x, y) not in occupied
            occupied.add((x, y))
            count[k] += 1
            if k == "S":
                signals.setdefault(n, []).append((x, y))
        assert set(signals) == set(range(NETS))
        for (x1, y1), (x2, y2) in signals.values():
            assert y2 - y1 == SPAN and x1 == x2
    assert len(occupied) == PORTS * GROUPS * len(GROUP)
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
    pad_ff: float = 0.08,
    bus_ff_um: float = 0.2,
    volts: float = 1.2,
) -> float:
    """Additional C V^2 f for one full charge per ns on every signal."""
    extra_ff = INTERFACES * (via_ff + pad_ff) + (INTERFACES + 1) * SPAN * bus_ff_um
    return PORTS * NETS * extra_ff * 1e-15 * volts**2 * 1e9


if __name__ == "__main__":
    counts, tied, straight = audit()
    print("One interface per stack", counts)
    print("Open masks reaching plane 4 of 256, tied and end-only", tied, straight)
    print("Extra W, proxy and 4x capacitance", switched_w(), switched_w(12, 0.32, 0.8))
