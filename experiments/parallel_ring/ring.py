"""Cost and timing checks for eight stacks. Integer ns, 4 KiB pages.

Run with standard Python. See the adjacent README for the limits of the model.
"""

from __future__ import annotations

from functools import lru_cache
from math import ceil, floor, pi, sqrt
from typing import NamedTuple

PORTS = 8
ROWS = 1452
ACTIVE = 5688  # microns
SIDE = ACTIVE + 2 * 24
AREA = (SIDE / 1000) ** 2
GROUPS = ROWS * 8  # two refresh groups per row on four memory dies
ARRAY = 44 * 4 * (64 * ROWS // 3) * 4
LINKS = 2 * 1024 * 2 * 4 * PORTS + 16
BLOCK = 72000
META = 19
PAGES = META + 26112 + 8192
STRIPES = ceil(PAGES / PORTS)
TABLE = (16064 * 8192) // (PORTS * 4096)


def locate(port: int, stripe: int, span: int = 32) -> tuple[int, int, int, int, int]:
    """Row, plane, band, depth and column. Pair the banks above and below a field."""
    band, tile = divmod(port, 4)
    row, index = divmod(stripe, 256)
    group, rank = divmod(index, span)
    section, plane = divmod(group, 4)
    depth, column = divmod(section * span + rank, 8)
    return row, plane, band, depth, 8 * tile + column


def screen(area: float, intervals: float = 1 + 8 / 6 + 4 / 100) -> float:
    """Tester time billed per diced stack before yield. Round up to cents."""
    return ceil(100 * (0.0382 * 321.943 / 218.056) * (6 * area / 50) * intervals) / 100


def sweep_ns(operations: int, slot: int = 200, refresh: int = 100) -> int:
    """Full refresh after each block, including the last partial one."""
    return operations * slot + ceil(operations / BLOCK) * GROUPS * refresh


def logic_area() -> float:
    """Active area in mm2 before adding the seal."""
    control = 3.67 + 2 * 1.25 + (50 - 45.43)
    stages = 596736 * 0.2916 / 400000
    return control + stages + 0.16 + 5.27 + 3.66 + 4.718592 * 0.274 + 114.688 * 0.088023105


def enclosure(
    *, density: float = 0.59, fraction: float = 0.83, extra: float = 0, pitch: int = 3
) -> int:
    """Repack the field and banks for a larger outline. No assumed shrink.

    Bank dimensions are on a tenth-micron grid. Keep both field guards and
    at least the original bank area requirement, with aspect at most 2:1.
    """
    area = ROWS * 2048 * 8 * fraction * 1e6 / (density * 2**30)
    # A tile is eight banks wide, sixteen deep, with one field in the middle.
    # Do not split a 13-site group across two rows of pads.
    options: list[int] = []
    for across in range(1, 289):
        low = max(ACTIVE, ceil(1000 * sqrt(logic_area() + extra)))
        high = low + 20000
        while low < high:
            side = (low + high) // 2
            field = max(30, (ceil(288 / across) + 2) * pitch)
            w, h = side * 10 // 32, (side - field * 2 - 8) * 10 // 32
            # Limit each dimension by twice the other, then test area.
            fits = min(w, 2 * h) * min(h, 2 * w) >= 100 * area
            pads = 4 * (13 * across + 2) * pitch <= side
            if fits and pads:
                high = side
            else:
                low = side + 1
        options.append(low)
    return min(options) + 48


def wafer_rows() -> list[int]:
    """Count whole pitch squares inside 147 mm on a grid straddling both axes."""
    pitch = SIDE + 80
    n = 147000 // pitch
    # The farthest corner from the center is at (x*pitch, y*pitch).
    return [
        2 * sum((x * x + y * y) * pitch**2 <= 147000**2 for x in range(1, n + 1))
        for y in range(1, n + 1)
    ]


def bill(
    area: float,
    planes: int = 4,
    *,
    independent: bool = False,
    stacks: int = 8,
    street: float = 0.08,
    edge: float = 3,
    test: float | None = None,
) -> tuple[int, float]:
    """Reconstruct the stock bill and allow one-factor controls."""
    r = (150 - edge) / (sqrt(area) + street)
    sites = floor(pi * (r * r - sqrt(2) * r))
    logic = (1 + 0.09 * area / 1000) ** -10
    memory = 0.975 * (1 + 0.08 * area / 1000) ** -10
    good = logic * memory ** (planes if independent else 1) * 0.95**planes * 0.99
    gross = (9500 + (5992 + 1000) * planes) / sites
    charge = screen(area) if test is None else test
    return sites, stacks * ((gross + charge) / good + 0.025253 * area)


class Design(NamedTuple):
    slots: int = 48
    act: int = 100
    burst: int = 16
    span: int = 32
    advance: int = 0
    hop: int = 100
    refresh: int = 100
    tick: int = 200
    delivery: int = 16
    norm: int = 640
    append_reads: int = 0

    def travel(self, count: int) -> int:
        """One direction at 115.2 B/ns. No fractional nanoseconds."""
        return self.hop + (count * 5 + 575) // 576

    def reduction(self) -> int:
        return 14 * self.travel(32768) + 96

    def gather(self, panels: int) -> int:
        return 7 * self.travel(panels * 2048) + 128


class Packet(NamedTuple):
    name: str
    pages: int
    hold: int
    drain: int = 0
    exchange: int = 0
    after: int = 0


def dense(c: Design, name: str, k: int, n: int) -> list[Packet]:
    """Split the output evenly, keeping gate/up on adjacent panels."""
    pair = 2 if name == "gate" else 1
    blocks = n // (64 * pair)
    waves = ceil(blocks / (14 // pair))
    low, extra = divmod(blocks, waves)
    steps: list[Packet] = []
    for i in range(waves):
        width = pair * (low + int(i < extra))
        steps.extend([Packet(name, width, 32)] * (k // 64 - 1))
        drain, after = 117, 0
        sync = c.gather(width) if name == "logits" else 0
        if i == waves - 1:
            if name in ("qkv", "gate"):
                drain += 192
            if name in ("out", "down"):
                drain += 144
                sync = c.reduction()
                after = c.norm if name == "out" else 0
        steps.append(Packet(name, width, 32, drain, sync, after))
    return steps


def layer(c: Design) -> list[Packet]:
    data = [Packet("meta", META, 64, c.norm)]
    data += dense(c, "qkv", 8192, 1280)
    # Four groups of eight requests. K at i, V at i+2. After 128
    # cache packets, process the four masked tails from local storage.
    for i in range(135):
        pages = 32 * (int(i < 128) + int(2 <= i < 130))
        data.append(Packet("kv", pages, c.tick, 192 if i == 134 else 0))
    data += dense(c, "out", 1024, 8192)
    data += dense(c, "gate", 8192, 7168)
    data += dense(c, "down", 3584, 8192)
    return data


class Trace(NamedTuple):
    elapsed: int
    opens: dict[int, int]
    writes: list[int]
    reads: list[int]
    stalls: int


def stream(c: Design, phase: int, packets: list[Packet]) -> Trace:
    """Emit actual times. The reader and the DRAM path share a ring of SRAM banks.

    Finish a whole stripe before using it. Delay the return of each credit
    until after the packet's last read, including any partial final stripe.
    The producer may run ahead during a reduction after the refresh ends.
    """
    if c.span not in (16, 32) or not 0 <= c.advance <= c.act:
        raise ValueError("bad row geometry or overlap")
    opens: dict[int, int] = {}
    writes: list[int] = []
    reads: list[int] = []
    release = [0] * c.slots
    writer = cursor = consumer = stalls = restart = available = 0
    for req in packets:
        first = cursor // PORTS
        cursor += req.pages
        limit = ceil(cursor / PORTS)
        if limit - first > c.slots:
            raise ValueError("packet too large for FIFO")
        for stripe in range(len(writes), limit):
            slot = stripe % c.slots
            credit = release[slot] + 2 if stripe >= c.slots else 0
            if not stripe or restart or (phase + stripe) % c.span == 0:
                start = max(credit, restart, available, writer - c.advance)
                opens[stripe] = start
                available = start + c.act
                restart = 0
            issue = max(credit, writer, available)
            writes.append(issue)
            writer = issue + c.burst
        ready = writer + 2 + c.delivery if req.pages else 0
        stalls += max(0, ready - consumer)
        start = max(consumer, ready)
        reads.append(start)
        consumer = start + req.hold
        if req.pages:
            for stripe in range(first, limit):
                release[stripe % c.slots] = consumer
        consumer += req.drain
        if req.exchange:
            gap = req.exchange if req.name == "logits" else 37 * c.refresh
            restart = consumer + gap
            consumer += req.exchange + req.after
    return Trace(max(consumer, restart), opens, writes, reads, stalls)


class Time(NamedTuple):
    layer_min: int
    layer_max: int
    head: int
    gathers: int
    stalls: int
    total: float


def replay(c: Design | None = None) -> Time:
    """Retain the larger service floor at each phase. Fixed stock clock and byte rates."""
    if c is None:
        c = Design()
    ops = layer(c)

    @lru_cache(None)
    def body(phase: int) -> tuple[int, int]:
        trace = stream(c, phase, ops)
        return trace.elapsed - 2 * c.reduction(), trace.stalls

    bodies, stalls = zip(*(body(i * STRIPES % c.span) for i in range(80)), strict=True)
    logits = dense(c, "logits", 8192, 16064)
    gathers = sum(op.exchange for op in logits)
    end = stream(c, 80 * STRIPES % c.span, logits).elapsed - gathers
    # The core models 16,032 outputs. The replay moves a padded shard of 16,064.
    peak = 14 * 8192
    compute = 26112 * 4096 * 64 / (peak * 0.7) + 4096 * 32 * 1024 * 4 / (peak * 0.6)
    read = 34308 * 4096 / 1600 + c.act
    sync = 2 * (14 * c.hop + 2 * 7 / 8 * 524288 / 230.4)
    head = max(16032 * 8192 * 64 / (peak * 0.7), 16032 * 8192 / 1600 + c.act)
    time = 660000 + 80 * 5000 + sum(max(b, compute, read) for b in bodies)
    time += 80 * max(sync, 2 * c.reduction()) + max(head, end) + gathers
    time += 4 * (1 + c.append_reads) * (c.act + c.burst + 32) * 80
    time += 32 * (c.act + c.burst + 16) + c.reduction() + 3 * (c.act + c.burst) + 1024
    return Time(min(bodies), max(bodies), end, gathers, sum(stalls), time / 1e6)


if __name__ == "__main__":
    for case in [
        Design(),
        Design(burst=17),
        Design(append_reads=1),
        Design(slots=24),
        Design(hop=200),
        Design(act=120, refresh=120),
        Design(tick=208),
        Design(tick=224),
        Design(span=16, advance=80),
        Design(span=16, advance=80, burst=18),
        Design(span=16, advance=80, burst=18, append_reads=1),
        Design(span=16, advance=80, burst=19),
    ]:
        print(case, replay(case))
    print("Half-wafer", wafer_rows(), "whole sites", 2 * sum(wafer_rows()))
    for name, ops in [("memory", ARRAY), ("interface", LINKS)]:
        print(name, ops, ceil(ops / BLOCK), sweep_ns(ops))
    print("stacks, side, sites, fee | selected, free, six, eight, serial, $10, per-plane, 5 mm")
    for stacks, side, fee in [(4, 8124, 0.58), (8, 5784, 0.47), (8, SIDE, 0.53)]:
        area = (side / 1000) ** 2
        sites, selected = bill(area, stacks=stacks, test=fee)
        costs = [
            bill(area, stacks=stacks, test=charge)[1]
            for charge in (0, screen(area), screen(area, 2.04), screen(area, 9), 10)
        ]
        costs += [
            bill(area, stacks=stacks, test=fee, independent=True)[1],
            bill(area, stacks=stacks, test=fee, edge=5)[1],
        ]
        print(stacks, side, sites, fee, "|", *(f"{v:.2f}" for v in [selected, *costs]))
    for side in [
        enclosure(),
        enclosure(density=16 * 1.3 / 37.47),
        enclosure(fraction=1),
        enclosure(pitch=4),
        enclosure(extra=5),
        enclosure(extra=1.01),
        enclosure(extra=1.25),
    ]:
        print(side, bill((side / 1000) ** 2))
