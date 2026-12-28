"""Page, service-time and price checks for the four-device card. Run from the repo root."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

from lamport import _core, machine, sizing

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAGE, PORTS, LAYERS = 4096, 120, 80
SLOTS, DIES, ROWS = 10, 4, 1232
STRIPE = PORTS * SLOTS
PAGES = STRIPE * DIES * ROWS
# Two replicated norms, column-sharded QKV, row-sharded O, gate+up and down.
WEIGHTS = (2, 5120, 4096, 2, 28672, 14336)
TABLE = 128256 * 8192 // 4 // PAGE
KV = 32 * 512
SHAPES = ((8192, 2560), (2048, 8192), (8192, 14336), (7168, 8192))
HEAD = (8192, 32064)
WIDTH, PANELS = 64, 28
TILE = PANELS * WIDTH
CLK = 2.0  # cycles/ns
LINK = 11 * 12.6  # bytes/ns
RATE = 28.8  # bytes/ns per half
PAYLOAD = LAYERS * (KV + sum(WEIGHTS)) + 2 * TABLE
MACHINE = HERE / "machine.yaml"
PEAK = PANELS * 32 * WIDTH * 2 * CLK * 1e9


def locate(page: int) -> tuple[int, int, int, int, int]:
    """Physical pair, side, die, first bank and row."""
    if not 0 <= page < PAGES:
        raise ValueError(page)
    stripe, port = divmod(page, PORTS)
    group, slot = divmod(stripe, SLOTS)
    row, die = divmod(group, DIES)
    return port % 60, port // 60, die, slot, row


def inverse(pair: int, side: int, die: int, bank: int, row: int) -> int:
    """Either of the two banks gives the same page number."""
    slot = bank % SLOTS
    return ((row * DIES + die) * SLOTS + slot) * PORTS + side * 60 + pair


def walk() -> None:
    for page in range(PAGES):
        pair, side, die, bank, row = locate(page)
        assert 0 <= pair < 60 and 0 <= side < 2 and 0 <= die < DIES
        assert 0 <= bank < bank + SLOTS < 20 and 0 <= row < ROWS
        assert inverse(pair, side, die, bank, row) == page
        assert inverse(pair, side, die, bank + SLOTS, row) == page
    print("pages checked in both directions:", PAGES)


def card(area: float, wafer: float = 5992, bond: float = 0.95, wafer_yield: float = 0.975) -> float:
    r = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * (r**2 - math.sqrt(2) * r))
    logic = (1 + 0.09 * area / 1000) ** -10
    memory = wafer_yield * (1 + 0.08 * area / 1000) ** -10
    good = logic * memory * bond**DIES * 0.99
    raw = (9500 + DIES * (wafer + 1000)) / sites + 10
    return 4 * (raw / good + area * 0.025253)


def side_mm(gain: float, pitch: int = 3) -> float:
    """Smallest square at fixed 3 by 20 pairs and 10 by 2 banks per side."""
    if min(gain, pitch) <= 0:
        raise ValueError("need positive gain and pitch")
    bank = 36e6 * ROWS / (2**20 * gain * pitch**2)

    def width(h: int) -> int:
        guard = 12 + math.ceil(6400 / (2 * h - 2))
        return (20 * math.ceil(bank / h) + guard) * 3

    # Height alone rules out all taller candidates once the width at h=76 fits.
    upper = max(76, math.ceil(width(76) / 40))
    return min(max(width(h), 40 * h) for h in range(2, upper + 1)) * pitch / 1000


def scale_count() -> int:
    """One BF16 per 128x128 block, one per norm. K and V have two local heads."""

    def blocks(k: int, n: int) -> int:
        return math.ceil(k / 128) * math.ceil(n / 128)

    kv = 32 * 2 * 2 * blocks(4096, 128)
    per_layer = kv + 2 + sum(blocks(*shape) for shape in SHAPES)
    return LAYERS * per_layer + 2 * blocks(*HEAD)


def kv_page(layer: int, request: int, head: int, token: int) -> int:
    """Rotate each group of eight requests by one row to avoid conflicting tail writes."""
    if not (0 <= layer < LAYERS and 0 <= request < 32 and 0 <= head < 2 and 0 <= token < 4096):
        raise ValueError("KV coordinate outside this step")
    group, lane = divmod(request, 8)
    window, row = divmod(token // 16, 8)
    slot = ((row + 1 + group) % 8) * 16 + lane * 2 + head
    return layer * KV + window * 512 + group * 128 + slot


def writes(token: int, ports: int, *, skew: bool = True, start: int = 0) -> tuple[int, int, float]:
    """At one position update a page for both heads of every request, once each."""
    if ports not in (60, PORTS):
        raise ValueError("use all wide or all split ports")
    queues: list[list[int]] = [[] for _ in range(ports)]
    for r, h in itertools.product(range(32), range(2)):
        page = kv_page(0, r, h, token) if skew else 512 * r + token // 16 * 2 + h
        p = start + page
        queues[p % ports].append(p // STRIPE)
    ns = [100 * len(set(o)) + len(o) * PAGE * ports / (RATE * PORTS) for o in queues]
    kib = sum(len(set(o)) for o in queues) * (STRIPE * 4 // ports)
    return max(map(len, queues)), kib, max(ns)


def scratch(slots: int) -> tuple[int, int, int]:
    """Separate lifetimes. Two 128 KiB ring buffers and ten pages of scales throughout."""
    if slots < 1:
        raise ValueError("need at least one slot")
    queues = slots * PAGE * PORTS + 7 * 64 * PORTS
    scales = 10 * PAGE
    residual = 32 * 8192 * 2
    ring = 2 * residual // 4
    common = residual + scales + ring
    accumulators = 2 * 32 * TILE * 4
    temporary = 32 * 2 * (2560 + 2048 + 14336) + 32 * 2048 * 4
    # Local logits are gathered once. Consume the incoming shards by ring chunk.
    projection = common + residual + queues + accumulators
    # Eight KV groups, Q, FP32 scores, partial O, maxima and sums and two staging tiles.
    attention_buffers = 8 * 128 * PAGE + 32 * 2048 * (2 + 4 + 4) + 32 * 16 * 2 * 4 + 2 * 128 * 1024
    return projection + temporary, common + attention_buffers, projection + 32 * HEAD[1] * 2


def step(m: dict[str, Any], context: int = 4096, packed: bool = False) -> dict[str, Any]:
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    cm = _core.CostModel.from_machine_json(model, json.dumps(m))
    state = json.dumps({"contexts": [float(context)] * 32})
    formats = {"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"}
    if packed:
        plan = dict(formats, tp=4, default_placement={"stacked_dram": 1.0})
        result = json.loads(cm.step(json.dumps(plan), state))
    else:
        raw = cm.search(json.dumps(formats), state, m["device_count"], [1], "engine")
        result = json.loads(raw)["best"]["step"]
    assert result["feasible"] and result["realisable_engine"]
    return dict(result)


def scale(m: dict[str, Any], memory: float, compute: float, link: float) -> float:
    d = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", memory * RATE * PORTS * 1e9)
    d = sizing.vary(d, "peak.bf16", compute * PEAK)
    d = sizing.vary(d, "level.card.bytes_per_s", link * LINK * 1e9)
    return float(step(d)["tpot"]) * 1000


def burst(start: int, count: int, ports: int, gap_ns: float, rate: float = RATE) -> float:
    """Contiguous case in O(ports). Each port visits consecutive stripe numbers."""
    if not (
        ports in (PORTS, PORTS // 2) and rate > 0 and start >= 0 and count >= 0 and gap_ns >= 0
    ):
        raise ValueError("invalid burst")
    transfer = PAGE * ports / (rate * PORTS)
    worst = 0.0
    for i in range(min(count, ports)):
        first = start + i
        extra = (count - 1 - i) // ports
        last = first + extra * ports
        opened = 1 + last // STRIPE - first // STRIPE
        worst = max(worst, (extra + 1) * transfer + opened * gap_ns)
    return worst


def matrix(
    start: int,
    k: int,
    n: int,
    slots: int,
    gap: float,
    rate: float,
    shared: bool = False,
    *,
    dense_cap: float = 1.0,
    panels: int = PANELS,
) -> float:
    """Time one projection in ns, allowing prefetch across output tiles."""
    if (
        slots < 1
        or min(k, n) < 1
        or k % 64
        or n % 64
        or rate <= 0
        or not 0 < dense_cap <= 1
        or panels < 1
    ):
        raise ValueError("need whole 64x64 blocks, a queue slot and positive data rate")
    clock = 0.0
    idle = [0.0] * PORTS
    release = [[0.0] * slots for _ in idle]
    p = start
    tile = panels * WIDTH
    for col in range(0, n, tile):
        width = min(tile, n - col)
        pages = width // 64
        before = clock
        for _ in range(k // 64):
            ready = clock
            for page in range(p, p + pages):
                port = page % PORTS
                slot = page // PORTS % slots
                first = page < start + PORTS or page % STRIPE < PORTS
                cost = PAGE / rate + (gap if first else 0)
                idle[port] = max(idle[port], release[port][slot]) + cost
                ready = max(ready, idle[port])
            clock = (math.ceil(ready * CLK) + 64) / CLK
            for page in range(p, p + pages):
                release[page % PORTS][page // PORTS % slots] = clock
            p += pages
        # Pipeline and fill/drain per tile. SRAM charge counts each activation read once.
        traffic = 64 * (k + width) + (2 * k * width if shared else 0)
        clock = max(
            clock + 5 + (7 + 31 + WIDTH - 1) / CLK,
            before + traffic / 6000,
            before + k / CLK / dense_cap,
        )
    assert p == start + k * n // PAGE
    return clock


def attention(
    start: int,
    gap: float,
    rate: float,
    *,
    buffers: int = 8,
    vec_ops: float = 8.0,
    reread: bool = False,
    panels: int = PANELS,
) -> float:
    """Retire in order. Four stages per cohort, eight independently filled SRAM slices."""
    if buffers < 1 or rate <= 0 or start % KV or gap < 0 or vec_ops <= 0 or panels < 16:
        raise ValueError("expected a queue, positive rate and aligned KV layer")
    # Four independent eight-row blocks on each of eight panels. Each pass splits 128 output
    # columns over two panels per row group. Allow local transfers as well.
    stage = (128 + 7 + 63 + 7) / CLK + 5
    vector = vec_ops * 8 * 16 * 128 / 960
    # Two concurrent products consume 16 x 128 FP8 values each per cycle.
    # Feed half of each KV operand from its 128 KiB local staging buffer.
    # Read the remainder from SRAM during the 128-cycle inner product.
    # Refill staging between products, with 5 ns latency and 5 ns for steering.
    fill = 2 * 128 * 1024 / 6000 + 10
    transfer = 128 / CLK + fill
    tick = math.ceil(max(stage, vector, transfer) * CLK) / CLK
    if buffers < 4 and not reread:
        raise ValueError("the last four cohorts must stay live until the tail write")
    bus = [0.0] * PORTS
    free = [0.0] * buffers
    ready = 0.0
    for w in range(KV // 128):
        base = start + w * 128
        for r in range(PORTS):
            p = base + r
            n = 1 + (127 - r) // PORTS
            prev = (p - PORTS) // STRIPE if w else p // STRIPE - 1
            opened = (p + (n - 1) * PORTS) // STRIPE - prev
            port = p % PORTS
            bus[port] = max(bus[port], free[w % buffers]) + n * PAGE / rate + opened * gap
        # One group per tick. Each group returns after four ticks.
        issued = math.ceil(max(ready, max(bus) + fill) * CLK) / CLK
        ready = issued + tick
        free[w % buffers] = issued + 4 * tick
    last = ready + 3 * tick
    math_floor = 4 * 32 * 4096 * 2048 / (PEAK * panels / PANELS) / 0.6 * 1e9
    # Tail pages on 64 distinct ports. Keep the last four cohorts until this write.
    writes = gap + PAGE / rate
    return max(last, math_floor) + writes * (2 if reread else 1)


def trial(
    packed: dict[str, Any],
    slots: int,
    gap: float,
    rate: float,
    shared: bool = False,
    *,
    buffers: int = 8,
    vec_ops: float = 8.0,
    reread: bool = False,
    lanes: int = 11,
    dense_cap: float = 1.0,
    panels: int = PANELS,
) -> float:
    """Additional serial schedule. The engine step is a floor for each layer."""
    if lanes <= 0 or gap < 0 or not 1 <= buffers <= 8:
        raise ValueError("invalid ring, gap or buffer count")
    link = lanes * 12.6
    reduce = 6 * 200 + 1.5 * 32 * 8192 * 2 / link
    # Norms and residuals, SiLU and gating, then a rotary allowance.
    pointwise = (2 * 32 * 8192 * 5 + 32 * 7168 * 5 + 32 * 2560 * 4) / 960
    p = LAYERS * KV
    total = float(packed["tpot"]) * 1e9
    for i, layer in enumerate(packed["layers"]):
        cost = (
            attention(
                i * KV, gap, rate, buffers=buffers, reread=reread, vec_ops=vec_ops, panels=panels
            )
            + pointwise
        )
        for j, (k, n) in enumerate(SHAPES):
            if j % 2 == 0:
                cost += burst(p, 2, PORTS, gap, rate)
                p += 2
            cost += matrix(p, k, n, slots, gap, rate, shared, dense_cap=dense_cap, panels=panels)
            p += k * n // PAGE
        floor = 1e9 * max(layer["t_comp"], layer["t_read"])
        total += max(0.0, cost - floor)
        total += 2 * reduce - 1e9 * layer["t_sync"]
    assert p + 2 * TABLE == PAYLOAD
    # Both input pages for one row use different ports. Keep all 32 lookups serial.
    total += 32 * (gap + PAGE / rate) + reduce
    head = matrix(p + TABLE, *HEAD, slots, gap, rate, shared, dense_cap=dense_cap, panels=panels)
    total += max(0.0, head - 2 * 32 * 8192 * 32064 / (PEAK * panels / PANELS) / 0.7 * 1e9)
    total += 3 * 200 + 0.75 * 32 * 128256 * 2 / link
    # Fetch the scales for each layer and both tables. Up to ten neighboring pages.
    total += (LAYERS + 2) * (gap + PAGE / rate)
    total += 32 * 8192 * 5 / 960
    return total / 1e6


def main() -> None:
    walk()
    m = machine.load(MACHINE).data
    packed = step(m, packed=True)
    print("packed ms", 1000 * packed["tpot"])
    print(
        "scales",
        scale_count(),
        "pages left",
        int(packed["capacity_limit"]["stacked_dram"] / PAGE)
        - PAYLOAD
        - math.ceil(2 * scale_count() / PAGE),
    )
    print("skew, ports, busiest pages, KiB opened, ns, full scan ns")
    for skew, ports in itertools.product((False, True), (60, PORTS)):
        cases = [
            writes(16 * t, ports, skew=skew, start=i * KV)
            for i, t in itertools.product(range(LAYERS), range(256))
        ]
        scan = max(burst(i * KV, KV, ports, 100) for i in range(LAYERS))
        print(skew, ports, *(round(max(v), 3) for v in zip(*cases, strict=True)), round(scan, 3))
    print("density gain, pitch, side in mm, USD at 4988, 5992, 7500 per DRAM wafer")
    for gain, pitch in (
        (1.30, 3),
        (1.275, 3),
        (1.25, 3),
        (1.2375, 3),
        (1.225, 3),
        (1.20, 3),
        (1.0, 3),
        (1.30, 4),
        (1.30, 6),
    ):
        side = side_mm(gain, pitch)
        print(
            gain, pitch, round(side, 3), *(round(card(side**2, w), 2) for w in (4988, 5992, 7500))
        )
    print("memory, compute and ring factors, planner ms")
    for factors in ((0.90, 1, 1), (1, 0.90, 1), (1, 1, 0.90), (0.97,) * 3, (0.96,) * 3, (1,) * 3):
        print(factors, round(scale(m, *factors), 6))
    print("slots, gap ns, GB/s per side, shared, scratch B, replay ms")
    for slots, gap, rate, shared in (
        (1, 100, 32, False),
        (2, 100, 32, False),
        (3, 100, 32, False),
        (3, 150, 32, False),
        (3, 200, 32, False),
        (3, 100, 32, True),
        (3, 0, RATE, False),
        (3, 100, RATE, False),
        (3, 100, 31.25, False),
    ):
        print(
            slots,
            gap,
            rate,
            shared,
            scratch(slots),
            round(trial(packed, slots, gap, rate, shared), 6),
        )
    print("one change, replay ms")
    for buffers in (4, 6):
        print("KV buffers", buffers, round(trial(packed, 3, 100, 32, buffers=buffers), 6))
    for ops in (10, 12):
        print("ops per score", ops, round(trial(packed, 3, 100, 32, vec_ops=ops), 6))
    print("reread tail", round(trial(packed, 3, 100, 32, reread=True), 6))
    print("limit tiles to 70%", round(trial(packed, 3, 100, 32, dense_cap=0.7), 6))
    print("panels, planner ms, replay ms")
    for count in (26, 27, 28, 29, 30):
        variant = step(sizing.vary(m, "peak.bf16", PEAK * count / PANELS), packed=True)
        print(
            count,
            round(variant["tpot"] * 1000, 6),
            round(trial(variant, 3, 100, 32, panels=count), 6),
        )


if __name__ == "__main__":
    main()
