"""Finite queues and layer barriers for the equal-port study. Run from the repo root."""

from __future__ import annotations

import json
import math
import runpy
from pathlib import Path
from typing import Any, NamedTuple

from lamport import _core, machine

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "models/llama-3.1-70b/config.json"
ROTATE = runpy.run_path(str(HERE / "layout.py"))["rotation"]
PHASES = tuple(map(ROTATE, range(48)))
# Pages per TP rank. Matrices precede the separate BF16 norm vectors.
DENSE = (5120, 4096, 28672, 14336)
OUTPUT = 80 * sum(DENSE)
INPUT = OUTPUT + 64512  # pad the head to 126 local panels
NORMS = INPUT + 64128
KV = NORMS + 640
STRIDE = 516
SCALES = KV + 80 * 32 * STRIDE
TABLE_SCALES = SCALES + 80 * 320
END = TABLE_SCALES + 68
CLOCK = 1.05  # cycles/ns
CYCLES_MS = 1_050_000


def resident(scale: float = 1) -> dict[str, Any]:
    """Keep all engine weights and KV on DRAM, reserving all SRAM for scratch."""
    m = machine.load(HERE / "machine.yaml").data
    m["device"]["paths"][1]["read_bytes_per_s"] *= scale
    m["device"]["compute"]["peak_flops_per_s"]["bf16"] *= scale
    m["topology"][0]["bytes_per_s"] *= scale
    model = _core.CostModel.from_machine_json(str(MODEL), json.dumps(m), "{}")
    plan = {
        "tp": 4,
        "weight_format": "fp8",
        "kv_format": "fp8",
        "compute_format": "bf16",
        "default_placement": {"stacked_dram": 1.0},
    }
    return json.loads(model.step(json.dumps(plan), json.dumps({"contexts": [4096] * 32})))


class Output(NamedTuple):
    end: int
    tail: int


class Clock:
    """All times in cycles. The origin is the first possible compute cycle of a phase."""

    def __init__(
        self,
        rate: float = 67.5,
        gap: float = 100,
        slots: int = 18,
        vector: int = 320,
        act: int = 4,
        skew: bool = True,
        hop_extra: int = 16,
    ):
        if not 11 <= slots <= 18 or vector < 128 or not 1 <= act <= 16:
            raise ValueError("unsupported queue depth, vector cost or ACT limit")
        if not math.isfinite(rate) or rate <= 0 or not math.isfinite(gap) or gap < 0:
            raise ValueError("expected positive pin rate and nonnegative row penalty")
        # Serial work per port on the pin path and a 62.5 GB/s controller path.
        # The controller consumes the burst as it arrives, with no FIFO credit
        # until both have finished. They share the same reserved slot.
        self.beat = math.ceil(4096 * CLOCK / rate)
        self.control = math.ceil(4096 * CLOCK / 62.5)
        self.gap = math.ceil(gap * CLOCK)
        self.slots = slots
        self.vector = vector
        self.act = act
        self.phase = PHASES if skew else (0,) * 48
        self.hop = 210 + hop_extra
        self.start()

    def start(self, lead: int = 0) -> None:
        """Only immutable weights may arrive before their input activations."""
        self.bus = [-lead] * 48
        self.forward = [-lead] * 48
        self.release = [-lead] * (48 * self.slots)
        self.issues: dict[int, int] = {}

    def page(self, first: int, offset: int) -> int:
        word, port = divmod(first + offset, 48)
        pair = (word + self.phase[port]) % 97
        t = max(self.bus[port], self.release[offset % len(self.release)])
        if offset < 48 or pair % 16 == 0:
            # An ACT reserves one issue slot for this region. Limit the number
            # of issuances per clock, not the count of activations in progress.
            bit = 1 << (port % 16)
            while True:
                used = self.issues.get(t, 0)
                if used.bit_count() < self.act and not used & bit:
                    self.issues[t] = used | bit
                    break
                t += 1
            t += self.gap
        self.bus[port] = t + self.beat
        self.forward[port] = max(t, self.forward[port]) + self.control
        return max(self.bus[port], self.forward[port])

    def burst(self, first: int, count: int) -> int:
        """A short cold command, small enough to fit the available slots."""
        assert count <= 48 * self.slots
        self.start()
        return max(self.page(first, j) for j in range(count))

    def attention(self, first: int) -> int:
        """Interleave QK of the next window with PV of the preceding window."""
        self.start()
        core = [0] * 16
        state = [0] * 16
        for window in range(64):
            for region in range(16):
                start = 256 * window + region
                data = max(self.page(first, start + t * 16) for t in range(16))
                qk = max(core[region], data) + 156 + 7
                previous = 0
                if window:
                    previous = max(qk + 16, state[region]) + 92 + 7
                    for t in range(16):
                        j = (start - 256 + 16 * t) % len(self.release)
                        self.release[j] = previous
                core[region] = previous + 16 if window else qk
                # Only score work may overlap the prior PV. Wait for its running
                # numerator before rescaling that state and committing this window.
                scores = max(qk, state[region]) + 128
                state[region] = max(scores, previous) + self.vector - 128
        return max(*core, *state) + 92 + 7 + 32

    def matrix(
        self,
        first: int,
        k: int,
        panels: int,
        *,
        lead: int = 0,
        ring: str = "",
        overlap: bool = True,
    ) -> Output:
        """Each local panel reads one 256 x 16 FP8 page per block of K."""
        self.start(lead)
        tiles = math.ceil(panels / 13)
        count, wide = divmod(panels, tiles)
        core = [0] * 16
        # Two shared input chunks and two ring buffers. Send a tile only once
        # every region has produced it. Backpressure prevents early reuse.
        inputs = [0, 0]
        messages = [0, 0]
        offset = network = wire = 0
        for tile in range(tiles):
            width = count + int(tile < wide)
            for _ in range(k // 256):
                data = []
                for region in range(16):
                    data.append(
                        max(self.page(first, offset + 16 * j + region) for j in range(width))
                    )
                for half in range(2):
                    launch = max(network, inputs[half], messages[tile % 2])
                    network = launch + 128
                    for i in range(16):
                        core[i] = max(data[i], core[i], launch + 108) + 128
                    inputs[half] = max(core)
                for j in range(width):
                    pos = (offset + j * 16) % len(self.release)
                    self.release[pos : pos + 16] = core
                offset += width * 16

            # Fill/drain, local steering and scratch startup.
            core = [v + 31 + 15 + 7 + 6 for v in core]
            finish = max(core)
            if panels == 56:
                # Gate/up goes through the same two-buffer discipline. Allow
                # four vector passes on 16 lanes per region, plus a hand-off.
                wire = max(wire, finish) + 64 * width + 16
                messages[tile % 2] = wire
            if ring and overlap:
                wire = max(wire, finish) + self.transfer(ring, width)
                messages[tile % 2] = wire
        if ring and not overlap:
            # Optimistic serialized control, ignoring whole-head storage.
            wire = finish + self.transfer(ring, panels)
        return Output(max(wire, finish), max(0, wire - finish))

    def transfer(self, ring: str, panels: int) -> int:
        """Four ranks, fourteen lanes, 12 payload bytes per lane per clock."""
        if ring not in ("reduce", "gather"):
            raise ValueError("expected reduce or gather")
        data = 32 * 256 * panels * 2
        hops, chunk = (6, data // 4) if ring == "reduce" else (3, data)
        return hops * (self.hop + math.ceil(chunk / 168))


def replay(
    step: dict[str, Any],
    clock: Clock,
    *,
    prefetch: bool = True,
    overlap: bool = True,
) -> float:
    """Price the complete decode step. Never shorten an engine layer or the head."""
    elapsed = math.ceil(step["t_cpu"] * 1e9 * CLOCK)
    elapsed += 96 * (clock.gap + max(clock.beat, clock.control))
    elapsed += clock.transfer("reduce", 32)
    for layer in range(80):
        start = layer * sum(DENSE)
        meta = SCALES + layer * 320
        scales = clock.burst(meta, 48)
        norms = clock.burst(NORMS + 8 * layer, 4) + clock.burst(NORMS + 8 * layer + 4, 4)
        query = clock.matrix(start, 8192, 10)
        # The transpose uses the on-chip buses. DRAM can fetch the independent
        # scale pages while they run. Charge both when testing no prefetch.
        side = clock.burst(meta + 48, 272)
        transpose = max(492, side) if prefetch else 492 + side
        kv = KV + 32 * STRIDE * layer
        attention = clock.attention(kv)

        output = clock.matrix(start + DENSE[0], 2048, 32, ring="reduce", overlap=overlap)
        # Only weights go into the queues before the output reduction completes.
        gate = clock.matrix(start + sum(DENSE[:2]), 8192, 56, lead=output.tail if prefetch else 0)
        # Wait for every product. Only immutable weights can arrive while
        # finishing gate/up, so no reduction buffers alias the last up tile.
        down = clock.matrix(
            start + sum(DENSE[:3]),
            7168,
            32,
            ring="reduce",
            lead=gate.tail if prefetch else 0,
            overlap=overlap,
        )
        # The value transpose touches four stripes per request in the new
        # 32-position tail. Write all 128 pages plus one scale page per region.
        write = clock.burst(kv + 32 * 512, 128) + clock.burst(meta + 48 + 256, 16)
        drain = max(0, write - down.tail) if prefetch else write
        # Six explicit storage hand-offs. Keep the 5 us engine overhead too.
        service = scales + norms + query.end + transpose + attention
        service += output.end + gate.end + down.end + 6 * 6 + 5250
        floor = math.ceil(step["layers"][layer]["t_layer"] * 1e9 * CLOCK)
        elapsed += max(service, floor) + drain

    head = step["stage_times"][0] - sum(entry["t_layer"] for entry in step["layers"])
    logits = clock.matrix(OUTPUT, 8192, 126, ring="gather", overlap=overlap)
    elapsed += max(logits.end - logits.tail, math.ceil(head * 1e9 * CLOCK)) + logits.tail
    elapsed += clock.burst(TABLE_SCALES, 32) + clock.burst(TABLE_SCALES + 64, 4)
    return elapsed / CYCLES_MS


def scratch() -> dict[str, int]:
    """Live bytes. A new phase can reuse dead storage only at the explicit fences."""
    queues = 48 * 18 * 4096
    steering = 5 * 48 * 192 + 2 * 16 * 512
    metadata = 48 * 18 * 16 + 16 * 1024 + 2 * 8192 * 2 + 4096
    # Two 2 KiB ring FIFOs per row. Also retain new K/V and scale data until append.
    permanent = queues + steering + metadata + 2 * 2048 * 4 + 16 * 2048
    scale = 48 * 4096
    residual = 32 * 8192 * 2
    query = 32 * 2560 * 2
    attn = 32 * 2048 * 2
    transit = 16 * 2048
    partials = 2 * 32 * 3328 * 4
    chunks = 2 * 16 * 32 * 128 * 2
    rings = 2 * 32 * 2816 * 2
    dense = permanent + scale + 2 * residual + partials + transit + chunks
    kv = permanent + scale + residual + 2 * query + transit + 272 * 4096
    scores = 2 * 32 * 16 * 64 * 4
    state = 32 * 16 * 130 * 4
    return {
        "QKV": dense + 2 * query,
        "transpose": kv + residual,
        "attention": kv + scores + state + attn,
        "O": dense + attn + rings,
        "gate/up": dense + 32 * 7168 * 2 + 2 * 32 * 1536 * 2,
        "down": dense + 32 * 7168 * 2 + rings,
        "head": dense + 2 * 32 * 3328 * 2,
    }


def main() -> None:
    step = resident()
    print("used pages", END, "scratch bytes", scratch())
    for scale in (1.0, 0.99, 0.98):
        print(f"scale {scale}, stack-only engine {1000 * resident(scale)['tpot']:.6f} ms")
    for name, model in (
        ("three ports per region", Clock()),
        ("no address rotation", Clock(skew=False)),
        ("16 slots", Clock(slots=16)),
        ("110 ns gap", Clock(gap=110)),
        ("125 ns gap", Clock(gap=125)),
        ("64 GB/s pin rate", Clock(rate=64)),
        ("60 GB/s without row penalty", Clock(rate=60, gap=0)),
        ("384 vector cycles", Clock(vector=384)),
        ("512 vector cycles", Clock(vector=512)),
    ):
        print(f"{name}: {replay(step, model):.6f} ms")
    print(f"no prefetch: {replay(step, Clock(), prefetch=False):.6f} ms")
    print(f"no segmented ring: {replay(step, Clock(), overlap=False):.6f} ms")


if __name__ == "__main__":
    main()
