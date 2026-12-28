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
PAGE, PORTS, LAYERS = 4096, 110, 80
SLOTS, DIES, ROWS = 14, 3, 1280
STRIPE = PORTS * SLOTS
PAGES = STRIPE * DIES * ROWS
# Two replicated norms, column-sharded QKV, row-sharded O, gate+up and down.
WEIGHTS = (2, 5120, 4096, 2, 28672, 14336)
TABLE = 128256 * 8192 // 4 // PAGE
KV = 32 * 512
SHAPES = ((8192, 2560), (2048, 8192), (8192, 14336), (7168, 8192))
HEAD = (8192, 32064)
WIDTH = 100
TILE = 32 * WIDTH
CLK = 1.05  # cycles/ns
LINK = 18 * 12.6  # bytes/ns
RATE = 28.8  # bytes/ns per half
PAYLOAD = LAYERS * (KV + sum(WEIGHTS)) + 2 * TABLE
MACHINE = HERE / "machine.yaml"
PEAK = 8 * 128 * WIDTH * 2 * 1.05e9


def locate(page: int) -> tuple[int, int, int, int, int]:
    """Physical pair, side, die, first bank and row."""
    if not 0 <= page < PAGES:
        raise ValueError(page)
    stripe, port = divmod(page, PORTS)
    group, slot = divmod(stripe, SLOTS)
    row, die = divmod(group, DIES)
    # Bank b and b + 7 occupy the same column in two consecutive strips.
    return port % 55, port // 55, die, 14 * (slot // 7) + slot % 7, row


def inverse(pair: int, side: int, die: int, bank: int, row: int) -> int:
    """Either of the two banks gives the same page number."""
    slot = 7 * (bank // 14) + bank % 7
    return ((row * DIES + die) * SLOTS + slot) * PORTS + side * 55 + pair


def walk() -> None:
    for page in range(PAGES):
        pair, side, die, bank, row = locate(page)
        assert 0 <= pair < 55 and 0 <= side < 2 and 0 <= die < DIES
        assert 0 <= bank < bank + 7 < 28 and 0 <= row < ROWS
        assert inverse(pair, side, die, bank, row) == page
        assert inverse(pair, side, die, bank + 7, row) == page
    print("pages checked in both directions:", PAGES)


def card(area: float, wafer: float = 5992, bond: float = 0.95, wafer_yield: float = 0.975) -> float:
    r = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * (r**2 - math.sqrt(2) * r))
    logic = (1 + 0.09 * area / 1000) ** -10
    memory = wafer_yield * (1 + 0.08 * area / 1000) ** -10
    good = logic * memory * bond**DIES * 0.99
    raw = (9500 + DIES * (wafer + 1000)) / sites + 10
    return 4 * (raw / good + area * 0.025253)


def side_mm(gain: float) -> float:
    """Hold bank width and routing corridor fixed. Lengthen banks as needed."""
    area = 36e6 * 2.5 / (2048 * gain)
    height = math.ceil(area / (48 * 9))
    return max(3540, 11 * 4 * height) * 0.003


def scale_count() -> int:
    """One BF16 per 128x128 block, one per norm. K and V have two local heads."""

    def blocks(k: int, n: int) -> int:
        return math.ceil(k / 128) * math.ceil(n / 128)

    kv = 32 * 2 * 2 * blocks(4096, 128)
    per_layer = kv + 2 + sum(blocks(*shape) for shape in SHAPES)
    return LAYERS * per_layer + 2 * blocks(*HEAD)


def scratch(slots: int) -> int:
    """Peak over decoder and vocabulary phases, in bytes, for the explicit plan."""
    queues = slots * PAGE * PORTS + 7 * 64 * PORTS
    scales = 10 * PAGE  # One layer, including the worst alignment.
    hidden = 2 * 32 * 8192 * 2
    accumulators = 2 * 32 * TILE * 4
    temporary = 32 * 2 * (2560 + 2048 + 14336) + 32 * 2048 * 4
    logits = 2 * 32 * HEAD[1] * 2
    return queues + hidden + accumulators + max(temporary, logits) + scales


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


def scatter(length: int, ports: int, gap_ns: float, start: int = 0) -> tuple[int, int, float]:
    """Read the same range of pages from 32 requests. Coalesce by port and open row."""
    pages = [0] * ports
    rows: list[set[int]] = [set() for _ in pages]
    for i, j in itertools.product(range(32), range(length)):
        p = start + i * 512 + j
        pages[p % ports] += 1
        rows[p % ports].add(p // STRIPE)
    ns = PAGE * ports / (RATE * PORTS)
    busy = max(n * ns + len(r) * gap_ns for n, r in zip(pages, rows, strict=True))
    return max(pages), sum(map(len, rows)) * (2 * 3080 // ports), busy


def burst(start: int, count: int, ports: int, gap_ns: float, rate: float = RATE) -> float:
    """Contiguous case in O(ports). Each port visits consecutive stripe numbers."""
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
    start: int, k: int, n: int, slots: int, gap: float, rate: float, shared: bool = False
) -> float:
    """Time one projection in ns, allowing prefetch across output tiles."""
    if slots < 1 or min(k, n) < 1 or k % 64 or n % 64 or rate <= 0:
        raise ValueError("need whole 64x64 blocks, a queue slot and positive data rate")
    clock = 0.0
    idle = [0.0] * PORTS
    release = [[0.0] * slots for _ in idle]
    p = start
    for col in range(0, n, TILE):
        width = min(TILE, n - col)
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
        clock = max(clock + (7 + 31 + WIDTH - 1) / CLK, before + traffic / 6000)
    assert p == start + k * n // PAGE
    return clock


def trial(
    packed: dict[str, Any], slots: int, gap: float, rate: float, shared: bool = False
) -> float:
    """Additional schedule check. Return ms, leaving the official step untouched."""

    def read(start: int, count: int) -> float:
        return burst(start, count, PORTS, gap, rate)

    p = LAYERS * KV
    total = float(packed["tpot"]) * 1e9
    attention = 4 * 32 * 4096 * 2048 / PEAK / 0.6 * 1e9
    for i, layer in enumerate(packed["layers"]):
        cost = max(read(i * KV, KV), attention)
        for j, (k, n) in enumerate(SHAPES):
            if j % 2 == 0:
                cost += read(p, 2)
                p += 2
            cost += matrix(p, k, n, slots, gap, rate, shared)
            p += k * n // PAGE
        total += max(0.0, cost - 1e9 * max(layer["t_comp"], layer["t_read"]))
    assert p + 2 * TABLE == PAYLOAD
    # Serialize both input pages per request and the BF16 vocabulary collectives.
    total += 64 * (gap + PAGE / rate) + 9 * 200 + 32 * 2 * (1.5 * 8192 + 0.75 * 128256) / LINK
    head = matrix(p + TABLE, *HEAD, slots, gap, rate, shared)
    total += max(0.0, head - 2 * 32 * 8192 * 32064 / PEAK / 0.7 * 1e9)
    # One wave of KV page updates per layer, plus one scale fetch per phase.
    # Each scale range (including a split page) spans <=10 distinct ports.
    total += (2 * LAYERS + 2) * (gap + PAGE / rate)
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
    print("pages per request, ports, busiest pages, KiB opened, ns at 100 ns/open")
    for length, n in itertools.product((1, 2, 8, 32, 512), (55, 110)):
        cases = [scatter(length, n, 100, i * KV) for i in range(LAYERS)]
        print(length, n, *(round(max(v), 3) for v in zip(*cases, strict=True)))
    print("transfer, side in mm, USD per card at 4988, 5992, 7500 per memory wafer")
    for gain in (1.30, 1.275, 1.25, 1.2375, 1.225, 1.20, 1.0):
        side = side_mm(gain)
        print(gain, round(side, 3), *(round(card(side**2, w), 2) for w in (4988, 5992, 7500)))
    print("memory, compute and link factors, planner ms")
    for factors in (
        (0.90, 1, 1),
        (1, 0.90, 1),
        (1, 1, 0.90),
        (0.99, 0.99, 0.99),
        (0.985, 0.985, 0.985),
        (0.98, 0.98, 0.98),
        (0.95, 0.95, 0.95),
        (1, 1, 1),
    ):
        print(factors, round(scale(m, *factors), 6))
    print("slots, gap (ns), GB/s per side, shared, SRAM bytes, replay ms")
    for slots, gap, rate, shared in (
        (1, 100, 32, False),
        (2, 100, 32, False),
        (3, 100, 32, False),
        (3, 150, 32, False),
        (3, 200, 32, False),
        (3, 250, 32, False),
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


if __name__ == "__main__":
    main()
