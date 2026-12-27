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
SLOTS, DIES, ROWS = 7, 3, 1280
STRIPE = PORTS * SLOTS
PAGES = STRIPE * 2 * DIES * ROWS
# Two replicated norms, column-sharded QKV, row-sharded O, gate+up and down.
WEIGHTS = (2, 5120, 4096, 2, 28672, 14336)
TABLE = 128256 * 8192 // 4 // PAGE
KV = 32 * 512
PITCH = math.ceil(KV / PORTS) * PORTS
MACHINE = HERE / "machine.yaml"
PEAK = 8 * 128 * 112 * 2 * 1.05e9


def locate(page: int) -> tuple[int, int, int, int, int]:
    """Physical pair, side, die, first bank and row."""
    if not 0 <= page < PAGES:
        raise ValueError(page)
    stripe, port = divmod(page, PORTS)
    group, slot = divmod(stripe, SLOTS)
    row, bank_group = divmod(group, DIES * 2)
    die, half = divmod(bank_group, 2)
    # Bank b and b + 7 occupy the same column in two consecutive strips.
    return port % 55, port // 55, die, 14 * half + slot, row


def inverse(pair: int, side: int, die: int, bank: int, row: int) -> int:
    """Either of the two banks gives the same page number."""
    group = (row * DIES + die) * 2 + bank // 14
    return (group * SLOTS + bank % 7) * PORTS + side * 55 + pair


def walk() -> None:
    for page in range(PAGES):
        pair, side, die, bank, row = locate(page)
        assert 0 <= pair < 55 and 0 <= side < 2 and 0 <= die < DIES
        assert 0 <= bank < bank + 7 < 28 and 0 <= row < ROWS
        assert inverse(pair, side, die, bank, row) == page
        assert inverse(pair, side, die, bank + 7, row) == page
    print("pages checked in both directions:", PAGES)


def card(area: float, wafer: float = 4988, bond: float = 0.95, wafer_yield: float = 0.975) -> float:
    r = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * (r**2 - math.sqrt(2) * r))
    logic = (1 + 0.09 * area / 1000) ** -10
    memory = wafer_yield * (1 + 0.08 * area / 1000) ** -10
    good = logic * memory * bond**DIES * 0.99
    raw = (9500 + DIES * (wafer + 1000)) / sites + 10
    return 4 * (raw / good + area * 0.025253)


def side_mm(loss: float) -> float:
    bank_um2 = 37.47 * 1e6 * 2.5 / (2048 * (1 - loss))
    height = math.ceil(bank_um2 / (58 * 9))
    return max(4070, 11 * 4 * (height + 4)) * 0.003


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
    d = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", memory * 3437.5e9)
    d = sizing.vary(d, "peak.bf16", compute * PEAK)
    d = sizing.vary(d, "level.card.bytes_per_s", link * 112e9)
    return float(step(d)["tpot"]) * 1000


def scatter(length: int, ports: int, gap_ns: float, start: int = 0) -> tuple[int, int, float]:
    """Read the same range of pages from 32 requests. Coalesce by port and open row."""
    pages = [0] * ports
    rows: list[set[int]] = [set() for _ in pages]
    for i, j in itertools.product(range(32), range(length)):
        p = start + i * 512 + j
        pages[p % ports] += 1
        rows[p % ports].add(p // STRIPE)
    ns = PAGE * ports / 3437.5
    busy = max(n * ns + len(r) * gap_ns for n, r in zip(pages, rows, strict=True))
    return max(pages), sum(map(len, rows)) * (3080 // ports), busy


def burst(start: int, count: int, ports: int, gap_ns: float) -> float:
    """Contiguous case in O(ports). Each port visits consecutive stripe numbers."""
    transfer = PAGE * ports / 3437.5
    worst = 0.0
    for i in range(min(count, ports)):
        first = start + i
        extra = (count - 1 - i) // ports
        last = first + extra * ports
        opened = 1 + last // STRIPE - first // STRIPE
        worst = max(worst, (extra + 1) * transfer + opened * gap_ns)
    return worst


def budget(packed: dict[str, Any], ports: int, gap_ns: float) -> float:
    """Supplementary timing estimate in ms. Keep the engine's layer overlap rule."""
    p = LAYERS * PITCH
    total = float(packed["tpot"]) * 1e9
    for i, layer in enumerate(packed["layers"]):
        read = burst(i * PITCH, KV, ports, gap_ns)
        for count in WEIGHTS:
            read += burst(p, count, ports, gap_ns)
            p += count
        total += max(0.0, read - 1e9 * max(layer["t_comp"], layer["t_read"]))
    # Serialize even the two pages per input row. Add both BF16 vocabulary collectives.
    total += 64 * (gap_ns + PAGE * ports / 3437.5)
    total += 9 * 200 + 32 * 2 * (1.5 * 8192 + 0.75 * 128256) / 112
    head_ns = 2 * 32 * 8192 * 128256 / 4 / (PEAK * 0.7) * 1e9
    total += max(0.0, burst(p + TABLE, TABLE, ports, gap_ns) - head_ns)
    return total / 1e6


def main() -> None:
    walk()
    m = machine.load(MACHINE).data
    packed = step(m, packed=True)
    end = LAYERS * (PITCH + sum(WEIGHTS)) + 2 * TABLE
    print("pages left after padding:", int(packed["capacity_limit"]["stacked_dram"] / PAGE) - end)
    print("stream gap (ns), full and split estimates (ms)")
    for gap in (0, 50, 100, 110, 115, 120):
        print(gap, *(round(budget(packed, n, gap), 6) for n in (55, 110)))
    print("pages per request, ports, busiest count, opened KiB, busiest ns at 100 ns/open")
    for length, n in itertools.product((1, 2, 8, 32, 512), (55, 110)):
        cases = [scatter(length, n, 100, i * PITCH) for i in range(7)]
        print(length, n, *(round(max(v), 3) for v in zip(*cases, strict=True)))
    print("density loss, side, costs at low/middle/high memory price")
    for loss in (0.0, 0.01, 0.02, 0.05, 0.10):
        side = side_mm(loss)
        print(loss, side, *(round(card(side**2, w), 2) for w in (3984, 4988, 5992)))
    print("memory, compute and link factors, planner ms")
    for factors in (
        (0.86, 1, 1),
        (0.87, 1, 1),
        (0.90, 1, 1),
        (1, 0.95, 1),
        (1, 1, 0.90),
        (0.95, 0.95, 0.95),
        (0.98, 0.98, 0.98),
        (1, 1, 1),
    ):
        print(factors, round(scale(m, *factors), 6))


if __name__ == "__main__":
    main()
