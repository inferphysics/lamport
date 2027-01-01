"""Column timing at the interface and the energy split between decks.

The service side uses the command images issued to row_group.v.
The factory examples use the shortest gaps in the two test programs.
All times in ns. A row operation is OPEN or REFRESH. A page is 32 beats.
"""

from __future__ import annotations

import math
import runpy
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
IMAGE = runpy.run_path(str(HERE / "control/image.py"))
R = IMAGE["R"]
OPEN, READ, REFRESH, WRITE = range(1, 5)
ROW_W = 512 * 6 * 1.28 / 120
DATA_W = 16 * 1056 * 0.88 * 1.28 / 1000


@dataclass(frozen=True)
class Event:
    time: int
    op: int
    deck: int
    pair: int = 0

    def duration(self, tick: int) -> int:
        return 120 if self.op in (OPEN, REFRESH) else 32 * tick


@lru_cache(maxsize=4)
def stream(
    panels: int = 14, frequent: bool = True, lookup: int = 1
) -> tuple[tuple[Event, ...], int]:
    """Worst same-deck broadcasts for all embeddings and scales, then the 81 programs.

    Concatenate without the engine's additional idle time. Include distribution
    and the cost of the input exchange. Refreshes follow stream_issue.v.
    """
    cfg = R["Config"](panels=panels, frequent=frequent)
    assert (cfg.gap, cfg.burst, cfg.delay, cfg.receive, cfg.encode) == (120, 32, 16, 24, 8)
    events = []
    base = 0
    for i in range(34):
        events.extend([Event(base, OPEN, lookup), Event(base + 120, READ, lookup)])
        base += 120 + 32 + cfg.receive + (cfg.delay if i < 32 else 0)
        if i == 31:
            base += cfg.exchange
    cursor = 0
    for head in (False, True):
        span, writer, _ = IMAGE["program"](head, panels, frequent)
        for index in [80] if head else range(80):
            if head:
                base += 1024
            base += 27
            for c in writer:
                op, d, y, q, _, mask = c.args
                assert mask == 65535
                if op == REFRESH:
                    plane = cursor // 2 % 4
                    cursor = (cursor + 1) % (8 * 1456)
                else:
                    turn = 4 * (q // 16) + d + 135 * index % 8
                    plane = turn % 4
                    pair = q % 16 + 16 * (turn // 4 % 2)
                    row = index * 2160 // 128 + y + turn // 8
                    stripe = R["inverse"](0, plane, pair, row) // 16
                    assert plane % 2 == stripe // 16 % 2
                events.append(Event(base + c.time, op, plane % 2, 0 if op == REFRESH else pair))
            base += span
    return tuple(events), base


def timing(
    events: tuple[Event, ...],
    span: int,
    tick: int = 1,
    *,
    drain: float = 20.0,
    clear: float = 1.0,
    skew: float = 0.090,
    slew: float = 0.320,
    page_delay: float = 0.75,
) -> tuple[int, int, float, float]:
    """Check shared pads and column buses. Distinct nets are used for commands.

    The last read is captured before close. A new row may start while
    the shift register drains. Neither a new bus drive nor a new fetch
    may overwrite the outgoing word. Writes use a separate parallel hold.
    """
    if tick not in (1, 2) or drain < 8 or min(clear, page_delay, slew) <= 0 or skew < 0:
        raise ValueError
    # Calibration target for each switch. Center the whole 10-90%
    # transition window, not just the 50% crossing, on the phase.
    radius = skew + slew / 2
    opened = None
    serial = free = 0
    restore = bus = 0.0
    drop = -1.0
    local: dict[tuple[int, int], float] = {}
    counts = [0, 0]
    closest = idle = math.inf
    for e in events:
        t, op, d = e.time, e.op, e.deck
        assert t >= free and d in (0, 1)
        free = t + e.duration(tick)
        if op in (OPEN, REFRESH):
            assert t >= restore
            opened = d if op == OPEN else None
            continue
        assert op in (READ, WRITE) and opened == d
        reading = op == READ
        # The first group takes four ticks. Continue to charge eight
        # for delivery to the queue, including a four-tick deskew buffer.
        begin = t + (4 * tick if reading else 0)
        assert begin >= serial
        serial = begin + 32 * tick
        # Both directions use the same pulses. Writes start after
        # collecting four serial beats. Read data at the register must
        # be stable before precharge and held across the capture edge.
        anchor = t if reading else t + 4 * tick
        change = anchor - 0.5
        assert change >= drop + 0.0625 and change + page_delay + 0.125 <= anchor + 0.375
        for pack in range(8):
            u = anchor + 4 * tick * pack
            first, last = u + 0.9375, u + 3.1875
            early, late = first - radius, last + radius
            # Effective drive from FULL enable until receiver capture.
            # No credit for the opening or closing edge.
            assert first + radius + 1.6875 <= u + 2.875
            assert last - radius >= u + 2.9375
            assert early >= bus
            closest = min(closest, early - bus)
            # Gate off the receiver before reset. Leave 125 ps for
            # turn-on and 62.5 ps for turn-off, plus reported slack.
            assert late + 0.125 <= u + 3.5625
            assert late + 0.5 <= u + 4 * tick
            bus = u + 3.5625 + clear + 0.0625
            # The permutation of the 128 (pair, pack) keys is a
            # bijection for each physical g. Equality of keys is the
            # exact condition for touching the same four latches.
            key = e.pair % 16, pack
            assert u >= local.get(key, 0)
            finish = u + 4 if reading else u + drain
            assert reading or finish - late >= 12
            drop = late
            local[key] = finish
            restore = max(restore, finish)
            counts[int(not reading)] += 1
        if not reading:
            assert restore <= free + 20
    assert span >= max(free, serial, restore, bus)
    for x, y in pairwise(events):
        if x.op == WRITE and y.op in (OPEN, REFRESH):
            idle = min(idle, y.time - x.time - 32 * tick - drain)
    return counts[0], counts[1], closest, idle


def factory() -> dict[str, tuple[int, int, float, float]]:
    # speed.cpp: write sixteen pages at rate, then read sixteen at rate.
    ops = [Event(0, OPEN, 1)]
    ops.extend(Event(120 + 32 * i, WRITE, 1, i) for i in range(16))
    ops.append(Event(800, OPEN, 1))
    ops.extend(Event(920 + 32 * i, READ, 1, i) for i in range(16))
    out = {"service": timing(tuple(ops), 2048 - 63)}
    # paired/timing.v: chains of 8. End every opening with 36 ns quiet.
    for n in (1, 8):
        ops = []
        start = 0
        for op in (WRITE, READ, WRITE, READ, READ, WRITE):
            ops.append(Event(start, OPEN, 1))
            start += 120
            for i in range(n):
                ops.append(Event(start, op, 1, i))
                start += 68 if i + 1 == n else (44 if op == READ else 56)
        ops.append(Event(start, REFRESH, 1))
        out[f"raw {n}"] = timing(tuple(ops), start + 120)
    return out


def energy(events: tuple[Event, ...], span: int) -> tuple[np.ndarray, np.ndarray]:
    """Make a periodic row / data load. No subtraction of row costs on useful bursts."""
    last = 0
    dt = []
    power = []
    for e in events:
        ns = e.duration(1)
        idle = e.time - last
        assert idle >= 0
        if idle:
            dt.append(idle)
            power.append((0.0, 0.0))
        dt.append(ns)
        last = e.time + ns
        p = ROW_W if ns == 120 else DATA_W
        power.append((0.0, p) if e.deck else (p, 0.0))
    assert last <= span
    if last < span:
        dt.append(span - last)
        power.append((0.0, 0.0))
    assert sum(dt) == span
    return np.asarray(dt), np.asarray(power)


def pulse(
    dt: np.ndarray, power: np.ndarray, *, cells: float = 0.5, flat: float = 0.0
) -> tuple[float, ...]:
    """Periodic, uniform four-slab temperature ripple at pulse boundaries.

    Lump silicon and oxide heat capacities at their far surfaces.
    Retain DC thermal resistance for wiring. No credit for metal,
    plate or via capacity. Remove the constant heat sources.
    """
    if not 0 <= cells <= 1 or flat < 0 or power.shape != (len(dt), 2) or min(dt) <= 0:
        raise ValueError
    area = 16 * 0.708 * 8 * 0.138
    silica = 0.01128 * 2.203 * 703e-6
    c = area * np.array([0.030 * 0.00163, 0.007 * 0.00163, silica, silica])
    up = area / (3.8 + 0.030 / 0.120)
    a = area / (3.5 + 1.2 + 0.007 / 0.120)
    b = area / (0.01128 / 0.0012 + 1.5)
    g = np.array([[up + a, -a, 0, 0], [-a, a + b, -b, 0], [0, -b, 2 * b, -b], [0, 0, -b, b]])
    root = np.sqrt(c)
    rates, v = np.linalg.eigh(g / np.outer(root, root))
    assert rates.min() > 0
    transform = v / root[:, None]
    # One vector per pulse, the exact stationary solution in each mode.
    extra = power.T @ dt / dt.sum() if not flat else np.full(2, flat / 2)
    change = power - extra
    loads = np.column_stack(((1 - cells) * change.sum(1), cells * change))
    target = loads @ transform[1:] / rates
    out = np.zeros_like(target)
    # Summing exponentially weighted inputs gives the stationary state just before the
    # period. Evaluate forward and verify closure at that boundary.
    for i, rate in enumerate(rates):
        scale = -1.0e-9 * rate
        alpha = np.exp(dt * scale)
        delta = target[:, i] * (-np.expm1(dt * scale))
        rest = dt.sum() - dt.cumsum()
        initial = float(np.exp(rest * scale) @ delta / -math.expm1(dt.sum() * scale))
        x = initial
        for j, (m, u) in enumerate(zip(alpha, delta, strict=True)):
            x = x * m + u
            out[j, i] = x
        assert abs(x - initial) < 1e-10
    return tuple(map(float, (out @ transform.T).max(axis=0)))


def stress_test() -> dict[str, float]:
    """Steady equivalents per command run before injection of any test logic power."""
    # One plane at a time, using the complete traffic and all opened rows.
    raw_bytes = DATA_W * 32
    row = ROW_W * 120
    # Calculate a separate long service run at maximum duty without tester pauses.
    return {
        "partial reads": (row / 4 + 4 * raw_bytes) / (120 + 7 * 44 + 68),
        "full cold": (row + raw_bytes) / 188,
        "service": (2 * row + 32 * raw_bytes) / 2048,
        "refresh": ROW_W,
    }


def main() -> None:
    for frequent in (False, True):
        events, span = stream(frequent=frequent)
        dt, p = energy(events, span)
        print("frequent", frequent, "time", span, "commands", len(events))
        print("read, write groups, slack and drain to opening ns", timing(events, span))
        avg = p.T @ dt / dt.sum()
        print("W per deck", avg, "B share", avg[1] / sum(avg))
        print("rise over average at pulse boundaries K", pulse(dt, p))
        high = 8 * 2.048 * 0.88 * 1.28
        opens = runpy.run_path(str(HERE / "layout.py"))["opens"]
        high += sum(opens(14, True)) * 6.0e-6 * 1.28 / 9.627485
        print("over balanced stress K", pulse(dt, p, flat=high))
        print("75% cell heat, rise over average K", pulse(dt, p, cells=0.75))
        print("75% cell heat, over balanced stress K", pulse(dt, p, cells=0.75, flat=high))
        print("all cell heat, over balanced stress K", pulse(dt, p, cells=1.0, flat=high))
    print("factory", factory(), stress_test())


if __name__ == "__main__":
    main()
