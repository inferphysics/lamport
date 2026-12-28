"""A bounded-buffer timing check for the 48-port design, independent of the scorer.

Times are ns. An entry in the credit list releases a 48-page stripe. Projected
weights stay in the FIFO through their last 64-cycle use. Each 128-position
window returns complete key stripes before taking its value product.
See README.md for transfer, overlap and local storage assumptions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

PORTS = 48
CLOCK = 1.05  # cycles/ns
SLOTS = 9


@dataclass(frozen=True)
class Card:
    panels: int = 51
    ring_lanes: int = 17

    @property
    def link(self) -> float:
        return self.ring_lanes * 12.6  # payload bytes/ns in one direction

    @property
    def reduction(self) -> float:
        return 6 * (200 + 32 * 8192 * 2 / 4 / self.link)


@dataclass
class Stream:
    gap: float
    offset: int
    slots: int = SLOTS
    card: Card = Card()
    consumed: int = 0
    arrivals: list[float] = field(default_factory=list)
    releases: list[float] = field(default_factory=list)

    def wait(self, count: int) -> float:
        """Issue stripes in order. Don't start the transfer until a slot is free."""
        # A held packet can block progress even if this request alone fits.
        occupied = self.consumed - len(self.releases) * PORTS
        if count <= 0 or occupied + count > self.slots * PORTS:
            raise ValueError("The request and all unreleased pages must fit together")
        self.consumed += count
        while len(self.arrivals) * PORTS < self.consumed:
            i = len(self.arrivals)
            ready = self.arrivals[-1] if i else 0.0
            if i >= self.slots:
                ready = max(ready, self.releases[i - self.slots])
            gap = self.gap if (i + self.offset) % 16 == 0 else 0.0
            self.arrivals.append(ready + (gap if i else 100.0) + 64)
        return self.arrivals[-1]

    def release(self, time: float) -> None:
        # A partially consumed stripe still owns its slot.
        self.releases.extend([time] * (self.consumed // PORTS - len(self.releases)))


def project(s: Stream, now: float, inputs: int, outputs: int, *, gather: bool = False) -> float:
    """Use at most 51 panels, pairing gate and up panels in each wave."""
    panels = outputs // 64
    waves = math.ceil(panels / s.card.panels)
    width, more = divmod(panels, waves)
    for wave in range(waves):
        active = width + int(wave < more)
        if outputs == 14336:
            active = 46 if wave < 2 else 44
        for k in range(inputs // 64):
            # Only steps within a wave can prefetch from SRAM. A late packet
            # must still spend six cycles in the read pipeline.
            ready = s.wait(active)
            if k == 0:
                ready = max(now, ready)
            now = max(now, ready + 6 / CLOCK)
            now += 64 / CLOCK
            s.release(now)
        now += (31 + 63 + 8) / CLOCK  # fill, drain and steering
        if gather:
            now += 3 * (200 + active * 64 * 32 * 2 / s.card.link)
    return now


def attention(s: Stream, now: float, switch: int, split: bool) -> float:
    """One 128-position block per request in a group. The last group has 16."""
    for i in range(0, 32 * 32, 24):
        blocks = min(24, 32 * 32 - i)
        # 48 split panels each serve two independent 8 x 64 paths.
        # Stagger four cohorts, resting one each tick to bound SRAM traffic.
        clocks = (6 + 172 + 7 + 63) / CLOCK
        pages = 8 * blocks
        # Both schedules start the key product as soon as keys arrive.
        # The control changes only when the key stripes are released.
        now = max(now, s.wait(pages)) + clocks
        if split:
            s.release(now)
        ready = s.wait(pages)
        now = max(now + switch / CLOCK, ready) + clocks
        s.release(now)
    return now


def layer(offset: int, gap: float, switch: int, split: bool, fifo: int, card: Card) -> float:
    # Separate startup + one stripe for norms/scales and one for KV updates.
    s = Stream(gap, offset, fifo, card)
    now = project(s, 0.0, 8192, 2560)
    now = attention(s, now, switch, split)
    now = project(s, now, 2048, 8192) + card.reduction
    now = project(s, now, 8192, 14336)
    now = project(s, now, 7168, 8192) + card.reduction
    assert s.consumed == 52224 + 16384
    return now + 5000 + 2 * (100 + 64)


def replay(
    gap: float = 80,
    switch: int = 32,
    *,
    fifo: int = SLOTS,
    split: bool = True,
    cooler: bool = False,
) -> float:
    """One decode step, 80 layers. Keep the engine's CPU and layer charges."""
    if fifo <= 0 or gap < 0 or switch < 0:
        raise ValueError("Check the timing and FIFO capacity")
    card = Card(50, 15) if cooler else Card()
    # Stream 1,430 stripes per layer. Evaluate the exact alignment cycle.
    period = 16 // math.gcd(1430, 16)
    layers = sum(layer(i * 1430 % 16, gap, switch, split, fifo, card) for i in range(period))
    # Input row pages are on distinct ports. Serialize all 32 requests.
    lookups = 32 * (100 + 64) + card.reduction
    head = Stream(gap, 0, fifo, card)
    output = project(head, 0, 8192, 32064, gather=True)
    assert head.consumed == 64128
    # Three more stripes for FP32 block scales on both tables and the last norm.
    return (660000 + lookups + layers * (80 // period) + output + 100 + 3 * 64) / 1e6


if __name__ == "__main__":
    for gap in (70, 75, 80, 85, 86, 90, 100):
        print(f"gap {gap:3d} ns, {replay(gap):.6f} ms/token")
    for switch in (16, 32, 48, 64):
        print(f"switch {switch:3d} cycles, {replay(switch=switch):.6f} ms/token")
    print(f"hold keys with values, {replay(split=False):.6f} ms/token")
    for slots in (7, 8, 9):
        print(f"FIFO slots {slots:2d}, {replay(fifo=slots):.6f} ms/token")
    for count in (9, 10, 16, 20, 24):
        print(f"100 ns gap, 64 cycles, {count} slots, {replay(100, 64, fifo=count):.6f} ms/token")
    for gap in (85, 90):
        delay = replay(gap, 64, fifo=24, cooler=True)
        print(f"cooler, {gap} ns, 64 cycles, 24 slots, {delay:.6f} ms/token")
