"""Bounded page replay for one fixed TP4 decode step. All event times are integer ns.

Run with Python alone. The engine and the silicon scorer do not use these routines.
See README.md for the two clock domains, forwarding paths and unverified assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

PORTS = 48
STRIPES = 1430
PAGE = 4096
PAIRS = 24  # Ordinary bank pairs per physical plane and port.


@dataclass(frozen=True)
class Card:
    slots: int = 24
    gap: int = 100
    row: int = 24
    tick: int = 176
    ring: int = 14
    clock: float = 2.0
    crossing: int = 2

    def __post_init__(self) -> None:
        if self.slots < 4 or self.gap < 0 or self.row < 1 or self.ring < 1 or self.crossing < 0:
            raise ValueError("Invalid row, link or queue setting")
        if self.row not in (8, 16, 24) or not 0 < self.clock <= 2:
            raise ValueError("Check the bank grouping and clock domains")
        if self.tick < 8 + ceil(256 / self.clock) + ceil(70 / self.clock):
            raise ValueError("Insufficient time for route, SRAM, 128 words and array drain")

    def collective(self, pages: int, hops: int) -> int:
        return hops * (200 + ceil(pages * PAGE / (12.6 * self.ring)))


@dataclass
class Stream:
    card: Card
    phase: int
    pages: int = 0
    arrived: list[int] = field(default_factory=list)
    released: list[int] = field(default_factory=list)
    reads: list[tuple[int, int, int, int]] = field(default_factory=list)

    def wait(self, count: int) -> int:
        """First time all required words are in SRAM and visible to the reader."""
        c = self.card
        if count < 1 or self.pages + count > (len(self.released) + c.slots) * PORTS:
            raise ValueError("Transfer cannot fit without overwriting live pages")
        self.pages += count
        while len(self.arrived) * PORTS < self.pages:
            i = len(self.arrived)
            start = self.arrived[-1] if i else 0
            if i >= c.slots:
                start = max(start, self.released[i - c.slots] + c.crossing)
            # One shared data bus per port. One logical row from one plane.
            if not i:
                start += 100
            # With a 16-pair row limit the last eight pairs need their own ACT.
            elif (self.phase + i) % PAIRS % c.row == 0:
                start += c.gap
            self.arrived.append(start + 64)
        return self.arrived[-1] + c.crossing

    def retire(self, begin: int, end: int, release: int) -> None:
        first = self.reads[-1][3] if self.reads else 0
        assert self.arrived[-1] + self.card.crossing <= begin < end <= release
        self.reads.append((begin, end, first, self.pages))
        # Retain the stripe straddling this read and the next, even for one page.
        self.released.extend([release] * (self.pages // PORTS - len(self.released)))


def widths(columns: int) -> list[int]:
    """Split over 27 panels. Gate and up must remain in pairs."""
    pair = 2 if columns == 14336 else 1
    tiles = columns // (64 * pair)
    count = ceil(tiles / (27 // pair))
    small, extra = divmod(tiles, count)
    return [(small + int(i < extra)) * pair for i in range(count)]


def project(s: Stream, now: int, inputs: int, columns: int) -> int:
    c = s.card
    # One read of 128 B at 1 GHz supplies two 64 B words at 2 GHz.
    for width in widths(columns):
        for k in range(inputs // 64):
            ready = s.wait(width)
            # Within a wave only, issue the next read eight ns ahead of use.
            start = max(ready, now if k == 0 else now - 8)
            duration = ceil(64 / c.clock)
            now = start + 8 + duration
            s.retire(start, start + duration, now)
        now += ceil((31 + 63 + 8) / c.clock)
        if columns == 32064:
            now += c.collective(width, 3)
    # Earlier BF16 tiles drain while the following wave runs. Serialize the last.
    return now + {2560: 160, 8192: 128, 14336: 160, 32064: 0}[columns]


def packets(t: int) -> tuple[tuple[str, int], ...]:
    """The physical scan order. A cohort is eight requests at one 128-token window."""
    return tuple((kind, i) for kind, i in (("K", t), ("V", t - 2)) if 0 <= i < 128)


def attention(s: Stream, now: int) -> int:
    # Tick t handles QK(t), normalization(t-1), PV(t-2), merge(t-3).
    # The four groups repeat in order. The prior merge retires before group reuse.
    for t in range(131):
        count = 64 * len(packets(t))
        if count:
            now = max(now, s.wait(count))
            # One 64 B read per path every two array ticks, including when downclocked.
            s.retire(now, now + ceil(256 / s.card.clock), now + s.card.tick)
        now += s.card.tick
    return now + 160  # finish normalization and write 32 x 2048 BF16 values


def layer(c: Card, phase: int) -> tuple[int, Stream]:
    s = Stream(c, phase)
    collective = c.collective(32, 6) + 64  # final residual and RMS reduction tail
    now = project(s, 0, 8192, 2560)
    now = attention(s, now)
    now = project(s, now, 2048, 8192) + collective
    now = project(s, now, 8192, 14336)
    now = project(s, now, 7168, 8192) + collective
    assert s.pages == 52224 + 16384 and len(s.arrived) == STRIPES
    # Fetch metadata separately before QKV. Append one page per request after the layer.
    return now + 5000 + 2 * (100 + 64), s


def replay(c: Card = Card()) -> float:
    # No averaging: twelve phases do not divide eighty. The head starts mid-row too.
    by_phase: dict[int, int] = {}
    total = 660000 + 32 * (100 + 64) + c.collective(32, 6) + 128
    for i in range(80):
        phase = i * STRIPES % PAIRS
        if phase not in by_phase:
            by_phase[phase] = layer(c, phase)[0]
        total += by_phase[phase]
    head = Stream(c, 80 * STRIPES % PAIRS)
    total += project(head, 0, 8192, 32064)
    assert head.pages == 64128
    # Table scales and the final norm occupy three aligned consecutive stripes.
    return (total + 100 + 3 * 64) / 1e6


def assign(s: Stream) -> tuple[list[int], int]:
    """Map stripes to 12 groups of 48 single-ported 8 KiB banks, two pages per bank.

    The low bit selects the page. Reject overlap even if simultaneous operations
    touch disjoint ports. Also count conflicts for a simple modulo-12 rotation.
    """
    writes = [(t - 64, t, range(i, i + 1)) for i, t in enumerate(s.arrived)]
    reads = [(a, b, range(i // PORTS, (j - 1) // PORTS + 1)) for a, b, i, j in s.reads]
    release = s.released + [s.reads[-1][1]] * (len(writes) - len(s.released))
    neighbors: list[set[int]] = [set() for _ in writes]
    live: list[tuple[int, range]] = []
    for a, b, stripes in sorted(writes + reads, key=lambda event: event[0]):
        live = [(end, r) for end, r in live if end > a]
        active = {j for _, r in live for j in r}
        assert active.isdisjoint(stripes)
        for i in stripes:
            assert b <= release[i]
            for j in active.union(stripes):
                if i != j:
                    neighbors[max(i, j)].add(min(i, j))
        live.append((b, stripes))

    mapping: list[int] = []
    free = [[0, 0] for _ in range(12)]
    for i, (start, _, _) in enumerate(writes):
        banned = {mapping[j] // 2 for j in neighbors[i]}
        options = []
        for group, ends in enumerate(free):
            held = [t for t in ends if t > start]
            if group not in banned and len(held) < 2:
                options.append((len(held), max(held, default=0), group))
        if not options:
            raise ValueError(f"No available bank for stripe {i}")
        group = min(options)[-1]
        page = free[group].index(min(free[group]))
        free[group][page] = release[i] + s.card.crossing
        mapping.append(group * 2 + page)
    assert all(mapping[i] // 2 != mapping[j] // 2 for i, row in enumerate(neighbors) for j in row)
    return mapping, sum(i % 12 == j % 12 for i, row in enumerate(neighbors) for j in row)


if __name__ == "__main__":
    for trial in (
        Card(),
        Card(slots=8),
        Card(slots=16),
        Card(gap=110),
        Card(gap=120),
        Card(gap=125),
        Card(gap=126),
        Card(gap=128),
        Card(row=16),
        Card(row=8),
        Card(tick=180),
        Card(tick=183),
        Card(tick=184),
        Card(tick=190),
        Card(ring=13),
        Card(ring=12),
        Card(clock=1.95),
        Card(clock=1.90, tick=180),
        Card(clock=1.75, tick=195),
    ):
        print(f"{replay(trial):.6f} ms  {trial}")
    card = Card()
    head = Stream(card, 80 * STRIPES % PAIRS)
    project(head, 0, 8192, 32064)
    conflicts = [assign(layer(card, i)[1])[1] for i in range(0, PAIRS, 2)]
    print("Modulo-12 conflict pairs by phase:", conflicts, "head:", assign(head)[1])
