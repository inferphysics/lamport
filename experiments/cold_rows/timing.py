"""Replay the 4-KiB transfers in layout.py. A conditional check outside the scorer.

There are 21 ticks per ns, hence 20 ticks per 1.05 GHz cycle. Each active 32x64
panel streams one 64x64 FP8 weight page in 64 cycles. For every batch of panels,
wait for the last page. A port cannot reuse its FIFO slot until its previous
consumer releases it. Nothing in this script changes the machine or price file.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from layout import (
    BATCH,
    DEPTH,
    H0,
    HEAD,
    KV,
    LANES,
    LAYERS,
    M0,
    META,
    NORM,
    OPS,
    PAGE,
    PANELS,
    PORTS,
    SCALES,
    W0,
    WEIGHTS,
)

NS, CLOCK = 21, 20
LINK = LANES * 12.6
WINDOW = 256  # 128 positions x 32 requests for a single KV head
STEP = 64 * CLOCK
ROUTE = 5 + 2  # rotate 19 ports within each band, then correct one surplus lane
HOP = 200 * NS
SRAM_FILL = ceil(5 * NS / CLOCK)  # cycles to first byte on a pipelined read
CPU = (500_000 + 5000 * BATCH) * NS
HIDDEN = BATCH * 8192 * 2


def panel(first: int, width: int, offset: int) -> int:
    """Offline order for a K step. Keep each output on the same accumulator.

    A width of 3d+r needs d panels in each band and one more in bands
    [0,r). Each source band gets d or d+1 pages. When the two sets of
    extras differ, move the one surplus page to the one missing lane.
    """
    band = (first + offset) % 3
    destination = 3 * (offset // 3) + band
    if destination < width:
        return destination
    r = width % 3
    missing = next(b for b in range(r) if (b - first) % 3 >= r)
    return width - r + missing


def cycles(ticks: int) -> int:
    return ((ticks + CLOCK - 1) // CLOCK) * CLOCK


def reduce_time(size: int) -> int:
    return 6 * cycles(HOP + ceil(NS * (size // 4) / LINK))


def gather_time(size: int) -> int:
    """Per rank. Send a local BF16 stripe, then forward twice."""
    return 3 * cycles(HOP + ceil(NS * size / LINK))


def arithmetic(flops: int, efficiency: float) -> int:
    return ceil(flops / (PANELS * 32 * 64 * 2 * efficiency)) * CLOCK


@dataclass(frozen=True)
class Timing:
    slots: int = 4
    rate: int = 64  # GB/s when transmitting
    gap: int = 100  # ns for each 13- or 14-pair group touched
    cap_compute: bool = False
    turn: int = 32  # budget for switching between QK and PV, cycles
    spill: bool = False
    kv_read: int = 4000  # GB/s while consuming KV from the staging area
    attention_eff: float = 0.60
    serial_lookup: bool = False
    reread: bool = False
    stream_head: bool = True

    @property
    def transfer(self) -> int:
        return ceil(NS * PAGE / self.rate)

    def small(self, pages: int) -> int:
        """Each short metadata or update pass uses at most one page per port."""
        assert 0 < pages <= PORTS
        return cycles(self.gap * NS + self.transfer)

    def projection(self, start: int, k: int, n: int, reduce: bool, *, gather: bool = False) -> int:
        """Stage time. Inputs are a page offset and K,N in units of 64."""
        bus = [0] * PORTS
        free = [[0] * PORTS for _ in range(self.slots)]
        array = ring = 0
        cursor = start
        gap, transfer = self.gap * NS, self.transfer
        tiles = ceil(n / PANELS)
        for tile in range(tiles):
            width = (n + tile) // tiles
            begin = array
            for _ in range(k):
                # Consecutive pages rotate across the three bands. Each
                # band takes at most 17 consecutive (cyclic) ports of 19.
                # Pages are stored in panel() order, with a pipelined route.
                ready = array
                for page in range(cursor, cursor + width):
                    index, port = divmod(page, PORTS)
                    opening = page < start + PORTS or index % DEPTH in (0, 14)
                    slot = free[index % self.slots]
                    bus[port] = max(bus[port], slot[port]) + transfer + gap * opening
                    ready = max(ready, bus[port])
                array = cycles(ready) + STEP
                for page in range(cursor, cursor + width):
                    index, port = divmod(page, PORTS)
                    free[index % self.slots][port] = array
                cursor += width
            # Pipelined routing, then systolic fill/drain. The optional
            # stricter test limits dense FLOPS separately on every tile.
            array += (SRAM_FILL + ROUTE + 31 + 63) * CLOCK
            if self.cap_compute:
                array = max(array, begin + arithmetic(2 * BATCH * k * width * PAGE, 0.7))
            if gather:
                assert not reduce
                # No queue of logits. One stripe can be on the wire
                # while the next is being accumulated.
                assert ring <= array
                ring = array + gather_time(width * PAGE)
        # For O and down, wait for the whole projection, then reduce
        # in place. No overlap or concurrent reductions are needed.
        if reduce:
            ring = array + reduce_time(n * PAGE)
        return max(array, ring)

    def attention(self, first: int) -> int:
        """Two alternating 1 MiB buffers. Charge one opening for every group touched."""
        bus = [0] * PORTS
        free = [0, 0]
        done = 0
        # One head per window, 128 positions for all 32 requests.
        # Charge both serial inner dimensions even if the arithmetic
        # floor would take less. Keep online state and scores local.
        chunk = WINDOW
        half = KV // 2
        assert half % chunk == 0
        spill = 0
        if self.spill:
            state = 32 * 8 * 130 * 4
            scores = 32 * 8 * 128 * 4
            traffic = chunk * PAGE + 2 * (state + scores)
            spill = cycles(ceil(NS * traffic / (8000 - PORTS * self.rate)))
        consume = (
            max(
                arithmetic(chunk * PAGE * 16, self.attention_eff),
                cycles(ceil(chunk * PAGE * NS / self.kv_read)),
                (128 + 128) * CLOCK,
                spill,
            )
            + self.turn * CLOCK
        )
        for i, lo in enumerate(range(first, first + KV, chunk)):
            for port in range(PORTS):
                a = (lo + PORTS - 1 - port) // PORTS
                b = (lo + chunk + PORTS - 1 - port) // PORTS
                opens = int(i == 0)
                for edge in (0, 14):
                    opens += (b - 1 - edge) // DEPTH - (a - 1 - edge) // DEPTH
                if i == 0 and a % DEPTH in (0, 14):
                    opens -= 1
                bus[port] = (
                    max(bus[port], free[i % 2]) + (b - a) * self.transfer + opens * self.gap * NS
                )
            done = cycles(max(done, *bus)) + SRAM_FILL * CLOCK + consume
            if (lo + chunk - first) % half == 0:
                done += (ROUTE + 31 + 63) * CLOCK
            free[i % 2] = done
        return done

    def ms(self) -> float:
        """Serial phases. Keep the stock compute and collective floor in each layer."""
        # All input scale pages in one pass. Serialize requests, but
        # fetch both pages of a row on their two distinct ports.
        lookup = 3 * BATCH if self.serial_lookup else 1 + BATCH
        total = CPU + lookup * self.small(1) + reduce_time(HIDDEN)
        period = PORTS * DEPTH
        floor = arithmetic(2 * BATCH * WEIGHTS * PAGE, 0.7) + arithmetic(16 * KV * PAGE, 0.6)
        for layer in range(LAYERS):
            start = W0 + layer * WEIGHTS
            work = self.attention(layer * KV)
            for op, (k, n) in enumerate(OPS):
                work += self.projection(start % period, k, n, op in (1, 3))
                start += k * n
            total += max(work, floor + 2 * reduce_time(HIDDEN)) + 5000 * NS
            # The last 32 reads per head are in the KV pass. Retain
            # them until both heads finish, then pay two full writes.
            passes = 4 if self.reread else 2
            total += self.small(META) + passes * self.small(BATCH)
        assert start == H0
        total += self.small(SCALES + NORM)
        head = self.projection(H0 % period, *HEAD, False, gather=self.stream_head)
        minimum = arithmetic(2 * BATCH * (M0 - H0) * PAGE, 0.7)
        # Even if the aggregate compute floor binds, allow the full
        # last stripe after it. The bulk control needs extra storage.
        if self.stream_head:
            last = ceil(HEAD[1] / ceil(HEAD[1] / PANELS))
            total += max(head, minimum + gather_time(last * PAGE))
        else:
            total += max(head, minimum) + gather_time(HEAD[1] * PAGE)
        return total / (NS * 1e6)


if __name__ == "__main__":
    for trial in (
        Timing(),
        Timing(serial_lookup=True),
        Timing(reread=True),
        Timing(stream_head=False),
        Timing(reread=True, stream_head=False),
        Timing(slots=3),
        Timing(slots=2),
        Timing(gap=150),
        Timing(cap_compute=True),
        Timing(rate=56, gap=0),
        Timing(rate=56),
        Timing(turn=64),
        Timing(spill=True),
        Timing(kv_read=3427),
        Timing(rate=40, kv_read=3000),
        Timing(attention_eff=0.15),
    ):
        print(trial, f"{trial.ms():.5f} ms", flush=True)
