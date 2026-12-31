"""Wall time for a clean full-stack test. All arithmetic in ns until pricing."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import permutations
from typing import NamedTuple

from experiments.plane_balance.layout import PAGE, PORTS, STRIPES, WIRES, Layout

MS = 1_000_000
SECOND = 1_000 * MS
OPEN = 104
TICK = 2
BEATS = 32
BURST = BEATS * TICK
DRAIN = 36
WALK = tuple(1 << p for p in range(PORTS))
ALL = sum(WALK)
BUDGET = 15 * MS  # reserve 1 ms before the 16 ms engineering limit


def masks() -> tuple[int, ...]:
    """Port numbers are four-bit codes. Include both polarities of every bit."""
    selected = []
    for b in range(4):
        first = sum(bit for p, bit in enumerate(WALK) if p & (1 << b))
        selected.extend((first, ALL ^ first))
    return tuple(selected)


def probes(site: Layout) -> Iterator[tuple[int, int, tuple[int, ...]]]:
    """One stripe per group, all stripes on both edges of each row block."""
    full = masks()
    edges = {0, site.lines - 1, site.lines, 2 * site.lines - 1}
    for group in range(site.groups):
        plane, _, row = site.address(group * STRIPES)
        if row in edges:
            for slot in range(STRIPES):
                yield plane, group * STRIPES + slot, full
        else:
            slot = (group // site.planes + plane) % STRIPES
            yield plane, group * STRIPES + slot, full[:2]


def spot_coverage(site: Layout) -> tuple[int, int, int]:
    """Count address-specific directional faults in one idealized model.

    When p is selected and v idle, v incorrectly follows a write enable.
    Compare to the old value on v. All ports see the same bit on each write.
    Model a single such fault, persistent until readback. Do not add counts
    from different masks if they detect the same fault.
    """
    families = 0
    separation = []
    patterns = Counter(selected for _, _, selected in probes(site))
    for selected, addresses in patterns.items():
        assert all(m.bit_count() == PORTS // 2 for m in selected)
        for p, v in permutations(range(PORTS), 2):
            fired = [m for m in selected if m & 1 << p and not m & 1 << v]
            if not fired:
                assert ((p ^ v) & 1) == 0 and len(selected) == 2
                continue
            separation.append(len(fired))
            for initial in (0, ALL):
                first = fired[0]
                expected = initial ^ first
                observed = initial ^ (first | 1 << v)
                assert observed ^ expected == 1 << v
                # Full-port writes alone cannot exercise the idle case.
                assert (ALL | 1 << v) == ALL
                families += addresses
    return families, min(separation), max(separation)


class Result(NamedTuple):
    raw: int
    row_hits: int
    sweeps: int
    holds: int
    work: int
    time: int
    longest: int
    parts: dict[str, int]


@dataclass
class Window:
    """Every block ends with a full sweep. Never split a dependent read/write pair."""

    groups: int
    paired_ns: int
    opening: int
    raw: int = 0
    hits: int = 0
    other: int = 0
    sweeps: int = 0
    holds: int = 0
    longest: int = 0
    parts: list[tuple[str, int]] = field(default_factory=list)

    @property
    def sweep(self) -> int:
        return self.opening * self.groups

    @property
    def cold_ns(self) -> int:
        return self.opening + BURST + DRAIN

    def block(
        self, label: str, *, cold: int = 0, paired: int = 0, extra: int = 0, hold: bool = False
    ) -> None:
        elapsed = cold * self.cold_ns + paired * self.paired_ns + extra + self.sweep
        if elapsed > BUDGET:
            raise ValueError(f"ordinary refresh exceeds budget for {label}")
        self.raw += cold + paired
        self.hits += paired
        self.other += extra
        self.sweeps += 1
        self.longest = max(self.longest, elapsed)
        if hold:
            # A second identical sweep begins exactly 32 ms after the first began.
            self.holds += 1
            self.sweeps += 1
            self.other += 32 * MS - self.sweep
            elapsed += 32 * MS
        self.parts.append((label, elapsed))

    def finish(self) -> Result:
        work = self.cold_ns * (self.raw - self.hits) + self.paired_ns * self.hits + self.other
        time = work + self.sweep * self.sweeps
        assert time == sum(t for _, t in self.parts)
        subtotals: Counter[str] = Counter()
        for name, elapsed in self.parts:
            subtotals[name] += elapsed
        return Result(
            self.raw, self.hits, self.sweeps, self.holds, work, time, self.longest, dict(subtotals)
        )


class Screen(NamedTuple):
    array: Result
    interface: Result
    array_charged: float
    interface_charged: float
    logic: float
    dollars: float


def program(
    site: Layout,
    *,
    opening: int = OPEN,
    paired_ns: int = 140,
    rate_mb_s: int = 512,
    width: int = WIRES,
    area: float | None = None,
) -> Screen:
    """Full-width page commands, serialized planes, conservative busy intervals."""
    if area is not None and area < site.area:
        raise ValueError("smaller than memory array")
    if paired_ns < BURST + DRAIN or paired_ns % TICK or rate_mb_s <= 0 or width < WIRES:
        raise ValueError("transfer budget")
    if opening < OPEN or opening % TICK or 2 * opening + 32 * 32 > 2048:
        raise ValueError("opening outside the service template")
    pages = site.groups * STRIPES // site.planes
    a = Window(site.groups, paired_ns, opening)
    link = Window(site.groups, paired_ns, opening)

    def transfer(size: int) -> int:
        return TICK * math.ceil(size * 1000 / (rate_mb_s * TICK))

    # Four March C- runs, two on each background. A stage does one cold
    # access per page, optionally followed immediately by an inverse write.
    for _ in range(4):
        for _ in range(site.planes):
            a.block("write up", cold=pages)
            for direction in ("up", "up", "down", "down"):
                # Split only between pairs when trying a slower tester.
                chunk = (BUDGET - a.sweep) // (a.cold_ns + paired_ns)
                if chunk <= 0:
                    raise ValueError("test cycle exceeds refresh budget")
                for start in range(0, pages, chunk):
                    n = min(pages - start, chunk)
                    a.block("read, invert " + direction, cold=n, paired=n)
            a.block("read up", cold=pages)

    # Hold every page on all planes together. Include the final read sweep.
    for _ in range(2):
        for p in range(site.planes):
            a.block("tag write", cold=pages, hold=p == site.planes - 1)
        for _ in range(site.planes):
            a.block("tag read", cold=pages)

    # All directed port pairs on boundary rows, opposite parities elsewhere.
    # Per address, polarity and mask: write all, invert selected, read all.
    per_plane = Counter[int]()
    for plane, _, selected in probes(site):
        per_plane[plane] += 2 * len(selected) * 3
    for plane in range(site.planes):
        a.block("masked", cold=per_plane[plane])

    # Destructive service check: four write/read trips per usable group.
    # Reload the two images once. Include per-plane setups, status traffic
    # and extra refresh passes even though a trip needs no old data.
    images = 2 * STRIPES * PAGE * PORTS
    payload = images + 8192
    setup = site.planes * MS
    if setup + transfer(payload) + a.sweep <= BUDGET:
        a.block("load", extra=transfer(payload) + setup)
    else:
        # Slower fixtures may need a sweep between images.
        a.block("setup", extra=setup)
        a.block("tables", extra=transfer(8192))
        for _ in range(2):
            a.block("load", extra=transfer(images // 2))
    trip = 2048 + 4000 + transfer(64)
    used = 95 * site.groups // 100
    assert used >= site.used
    chunk = (BUDGET - a.sweep) // trip
    if chunk <= 0:
        raise ValueError("trip exceeds refresh budget")
    for start in range(0, 4 * used, chunk):
        a.block("service", extra=trip * min(chunk, 4 * used - start))

    # Each plane gets all walking-one and walking-zero patterns one port
    # at a time, one signature pair and a full-rate test on all ports.
    for _ in range(site.planes):
        for _ in WALK:
            link.block("walking", cold=4 * width)
        wire = MS + 1600 + transfer(images + 512)
        if wire + 4 * link.cold_ns + link.sweep <= BUDGET:
            link.block("signature", cold=4, extra=wire)
        else:
            for _ in range(2):
                link.block("load", extra=transfer(images // 2))
            link.block("signature", cold=4, extra=MS + 1600 + transfer(512))

    arr, io = a.finish(), link.finish()
    logic = 6 * (site.area if area is None else area) / 50
    array = max(arr.time / SECOND, 14 * logic / PORTS)
    interface = max(io.time / SECOND, 0.018 * logic * site.planes)
    dollars = math.ceil((logic + array + interface) * 100 * 0.0382 * 321.943 / 218.056) / 100
    return Screen(arr, io, array, interface, logic, dollars)
