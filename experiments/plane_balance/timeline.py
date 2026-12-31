"""One-rank schedule for fixed TP8, in integer ns. See README for hardware sources.

The stripe geometry, address order and queue replay here are for the compact
layout. Datapath budgets and the online attention sequence follow #455.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from lamport import _core, machine
from lamport import sizing as grid

from experiments.plane_balance.layout import (
    BLOCK,
    DOWN,
    GATE_UP,
    LAYERS,
    LOGITS,
    OUT,
    PAGE,
    PORTS,
    QKV,
    STRIPES,
    TABLE,
    TABLE_STRIPES,
    Layout,
    div_up,
)

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "models/llama-3.1-70b/config.json"
RANKS = 8


@dataclass(frozen=True)
class Work:
    site: Layout
    panels: int
    opening: int = 104  # 100 ns + two 500 MHz control cycles
    transfer: int = 32
    hop: int = 75
    rewrite: bool = False
    preload: bool = True
    pack_writes: bool = True
    refresh: int = 40

    @property
    def exchange(self) -> int:
        # Two phases of seven ring hops. The input has 32 x 8192 BF16 values.
        return 14 * (self.hop + math.ceil(32 * 8192 * 2 / RANKS / 172.8)) + 96

    @property
    def refresh_ns(self) -> int:
        return self.opening * self.refresh

    @property
    def append_ns(self) -> int:
        stripe = self.opening + self.transfer
        return 2 * (stripe + 40 + (stripe + 24 if self.rewrite else 0))

    @property
    def rate(self) -> float:
        return min(1600.0, STRIPES * PORTS * PAGE / (STRIPES * self.transfer + self.opening))


def waves(shape: tuple[int, int], panels: int) -> list[int]:
    """64 output columns per panel. Keep SiLU pairs together across waves."""
    step = 2 if shape == GATE_UP else 1
    groups = shape[1] // (64 * step)
    count = div_up(groups, panels // step)
    q, r = divmod(groups, count)
    return [step * (q + 1)] * r + [step * q] * (count - r)


class Window:
    """Compile stripe fills as soon as their 16-entry FIFO slots become free.

    No new burst during a refresh or a gather. Fills reach single-port SRAM
    on even cycles and departures start on odd cycles. Delays include the
    per-port address checks. All deadlines are absolute from this stream's start.
    """

    def __init__(self, work: Work, base: int, *, side: int | None = None):
        self.work = work
        self.base = base
        self.side = side
        # The previous down exchange (or the input exchange) can supply
        # the side stripe and seed this window after its refresh finishes.
        # Keep 30 ns for issue and round down to whole bank periods.
        lead = (
            max(0, work.exchange - work.refresh_ns - 30) if side is not None and work.preload else 0
        )
        self.origin = -2 * (lead // 2)
        self.running = self.origin
        self.bus_free = self.origin
        self.pages = 0
        self.fills: list[int] = []
        self.released: list[int | None] = []
        self.reads: list[tuple[int, int, int, int]] = []
        self.new_group: list[bool] = []
        self.opens = 0
        self.reopen = True

    def location(self, i: int) -> int:
        if self.side is None:
            return self.base + i
        return self.side if i == 0 else self.base + i - 1

    def fill(self) -> None:
        index = len(self.fills)
        freed = self.released[index - 16] if index >= 16 else self.origin
        if freed is None:
            raise RuntimeError("producer overtook a live page")
        stripe = self.location(index)
        first = self.reopen or stripe % STRIPES == 0 or stripe != self.location(index - 1) + 1
        self.new_group.append(first)
        self.opens += int(first)
        start = max(freed, self.bus_free) + self.work.opening * int(first)
        start += start % 2
        self.fills.append(start + 24)  # includes 16 ns distribution and 8 ns checks
        self.released.append(None)
        self.bus_free = start + self.work.transfer
        self.reopen = False

    def packet(self, count: int, hold: int) -> None:
        end = self.pages + count
        while len(self.fills) < div_up(end, PORTS):
            self.fill()
        # Wait for all participating pages, 2 ns of SRAM and a 16 ns steering path.
        read = max(self.running - 16, self.fills[-1] + self.work.transfer + 2) | 1
        self.running = read + hold + 16
        self.reads.append((self.pages, end, read, read + hold))
        for j in range(self.pages // PORTS, end // PORTS):
            self.released[j] = self.running + 2
        self.pages = end

    def matrix(self, shape: tuple[int, int]) -> None:
        for occupied in waves(shape, self.work.panels):
            for _ in range(shape[0] // 64):
                self.packet(occupied, 32)
            self.running += 53 + 16 + 32 + 16
            if shape == TABLE:
                # Stop between vocabulary waves. Gathers are charged separately.
                self.bus_free = self.running
                self.reopen = True

    def attention(self) -> None:
        # 128 cached packets and four single-position local packets. Start
        # PV two ticks behind QK. Allow one more tick for the final merge.
        for tick in range(135):
            for packet in (tick, tick - 2):
                if 0 <= packet < 128:
                    self.packet(32, 64)
                else:
                    self.running += 64
            self.running += 64
        self.running += 64 + 193

    def block(self) -> int:
        # Read a *separate* side stripe before the exactly 134 full groups.
        self.packet(PORTS, 64)
        # Leave room for the last staggered slice and distribution.
        self.running = max(0, self.running) + 128
        self.matrix(QKV)
        self.running = (self.running + 215) | 1
        self.attention()
        self.matrix(OUT)
        self.running += 140
        assert self.bus_free + 24 <= self.running
        self.bus_free = self.running + self.work.refresh_ns
        if self.work.pack_writes:
            self.bus_free += self.work.append_ns
        self.reopen = True
        self.running += self.work.exchange + 128
        self.matrix(GATE_UP)
        self.running += 215
        self.matrix(DOWN)
        self.running += 140
        assert self.bus_free + 24 <= self.running
        assert self.pages == PORTS * (1 + BLOCK)
        return self.running - self.work.exchange


class Estimate(NamedTuple):
    engine_ms: float
    scheduled_ms: float
    body_ns: int
    body_opens: int
    head_opens: int
    max_refresh_ms: float


def estimate(w: Work) -> Estimate:
    m = machine.load(HERE / "machine.yaml").data
    m = grid.vary(m, "peak.fp8", w.panels * 8.192e12)
    m = grid.vary(m, "tier.stacked_dram.capacity_bytes", w.site.capacity)
    m = grid.vary(m, "tier.stacked_dram.read_bytes_per_s", w.rate * 1e9)
    m["topology"][0]["hop_ns"] = w.hop
    stack_path = next(row for row in m["device"]["paths"] if row["id"] == "stack")
    stack_path["latency_ns"] = w.opening
    cm = _core.CostModel.from_machine_json(str(MODEL), json.dumps(m))
    plan = dict(
        tp=RANKS,
        weight_format="fp8",
        kv_format="fp8",
        compute_format="fp8",
        default_placement={"stacked_dram": 1.0},
    )
    step = json.loads(cm.step(json.dumps(plan), json.dumps({"contexts": [4096] * 32})))
    assert step["feasible"] and step["realisable_engine"]
    assert step["capacity_used"] == {"stacked_dram": 11_504_713_728, "host": 0, "sram": 0}
    # Every block starts on a group boundary. The side always needs its own opening.
    decoder = Window(w, 0, side=w.site.meta(0))
    body = decoder.block()
    output = Window(w, LOGITS)
    output.matrix(TABLE)
    assert len(output.fills) == TABLE_STRIPES
    engine = 1e9 * step["tpot"]
    total = engine + 30 * (LAYERS + 1)
    for layer in step["layers"]:
        total += max(0, body - 1e9 * max(layer["t_comp"], layer["t_read"]))
        total += max(0, 2 * w.exchange - 1e9 * layer["t_sync"])
    # Head table includes output padding. Subtract the native unpadded floor first.
    head = 8192 * 16032
    floor = max(head / w.rate, 2 * 32 * head / (8192 * w.panels * 0.7))
    total += max(0, output.running - floor)
    for active in waves(TABLE, w.panels):
        gather = 128 + 7 * (w.hop + math.ceil(32 * 64 * active * 2 / 172.8))
        total += gather + gather % 2
    stripe = w.opening + w.transfer
    # Input rows, first ring, two scale stripes and final RMSNorm.
    total += 32 * (stripe + 40) + w.exchange + 2 * (stripe + 24) + 1024
    # Two separate append stripes per layer, including first-write initialization.
    if not w.pack_writes:
        total += LAYERS * w.append_ns
    total += LAYERS * max(0, w.refresh_ns - w.exchange)
    # The first refresh is in the body and the second in the final exchange.
    # Whole repeated steps give a loose bound even across the vocabulary pass.
    turns = div_up(w.site.groups, 2 * LAYERS * w.refresh)
    return Estimate(
        engine / 1e6, total / 1e6, body, decoder.opens, output.opens, turns * total / 1e6
    )
