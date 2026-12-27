"""Reproduce the geometry, address and timing checks for the four-stack study."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from lamport import _core, machine

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / "models/llama-3.1-70b/config.json"
PAGE = 4096
PORTS = 58
PAIRS = 20
PLANES = 4
ROWS = 1280
USABLE = 1216  # reserve the last 5% of *each* physical bank
LAYERS = 80
BATCH = 32
COLUMNS = 512  # pages per request and layer at context 4096
STRIDE = 521  # keep nine additional columns available for appends
TABLE = 64_128  # one vocabulary table, sharded four ways, in pages
WEIGHTS = (2, 5120, 4096, 2, 28672, 14336)  # norm, QKV, O, norm, gate/up, down
KV_START = LAYERS * sum(WEIGHTS) + 2 * TABLE
USED = KV_START + LAYERS * BATCH * COLUMNS
AREA = 116.380944
LOGIC = 115.239434624
BANK = 36 * 2.5 / 2048  # mm^2 at planar density


def price(
    area: float,
    planes: int = PLANES,
    *,
    wafer: float = 4988,
    bond: float = 0.95,
    independent: bool = False,
) -> float:
    """Single-chip packages at the stated wafer prices, including the test of each stack."""
    radius = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * radius * (radius - math.sqrt(2)))
    logic = (1 + area * 0.09 / 1000) ** -10
    dram = 0.975 * (1 + area * 0.08 / 1000) ** -10
    good = logic * dram ** (planes if independent else 1) * bond**planes * 0.99
    stack = ((9500 + planes * (wafer + 1000)) / sites + 10) / good
    return 4 * (stack + area * 0.025253)


def layout(loss: float, guard: int) -> tuple[int, int, int, int]:
    """Minimum square side for the two 10 by 2 flanks, in 3 um pitches."""

    def tile(h: int) -> tuple[int, int, int, int]:
        w = math.ceil(BANK * 1e6 / ((1 - loss) * 9 * h))
        gap = 2 * (guard + math.ceil(6400 / (h - guard)))
        return max(2 * (20 * w + gap), PORTS * h), w, h, gap

    # Once vertical extent alone exceeds a feasible side, larger h cannot win.
    upper = tile(62)[0] // PORTS
    return min(tile(h) for h in range(guard + 1, upper + 1))


def floor_report() -> None:
    for ports in range(52, 65, 2):
        pairs = math.ceil(USED / (USABLE * PLANES * ports))
        lower = ports * (2 * pairs * BANK + 81**2 * 36e-6)
        print(f"{ports} ports, {pairs} pairs, area bound {lower:.6f} mm^2")
    for depth in (2, 3, 4, 5):
        banks = 2 * math.ceil(USED / (USABLE * depth))
        area = max(LOGIC, banks * BANK + 52 * 6400 * 36e-6)
        print(f"{depth} planes, optimistic floor {area:.6f} mm^2, ${price(area, depth):.2f}")
    for loss in (0.0, 0.02, 0.05, 0.10):
        # Reapply #437's 58-pitch width and 44 horizontal strips of height h+4.
        h = math.ceil(37.47 * 2.5e6 / (2048 * 9 * 58 * (1 - loss)))
        peer = max(4070, 44 * (h + 4)) ** 2 * 9e-6
        for guard in (1, 4):
            side, w, height, gap = layout(loss, guard)
            cost = price(side**2 * 9e-6)
            print(
                f"{loss:.0%} loss, guard {guard}, bank {w}x{height}, gap >= {gap}, "
                f"side {side}, ${cost:.2f}, #437 ${price(peer, 3):.2f}"
            )
    # 74 ports split 29+29+16. Pay another 16-port controller and fixed share.
    side = 2 * math.ceil(math.sqrt(LOGIC + 5 + 4.57) / 0.006)
    print(f"32 banks per port, {side} pitches, ${price(side**2 * 9e-6):.2f}")
    print(
        f"adding both internal fabrics, control and vector blocks: "
        f"${price(LOGIC + 2 * (6.60 + 3.67 + 1.25)):.2f}"
    )
    for factor in (1.0, 1.40, 1.405, 11600 / 5120):
        area = max(AREA, LOGIC + 20.08 * (factor - 1))
        print(f"controller area x{factor:g}, ${price(area):.2f}")
    for area, depth in ((AREA, 4), (149.0841, 3)):
        costs = [price(area, depth, wafer=q) for q in (3984, 4988, 5992)]
        print(
            f"{depth} planes at wafer low / midpoint / high",
            *(f"{c:.2f}" for c in costs),
            "independent",
            f"{price(area, depth, independent=True):.2f}",
        )


def kv_page(layer: int, request: int, column: int, order: str = "flip") -> int:
    """One column holds eight successive positions for each request."""
    first = KV_START + layer * STRIDE * BATCH
    if order == "packed":
        return first + request * COLUMNS + column
    if order == "padded":
        return first + request * STRIDE + column
    if order == "flip":
        request ^= (column // (PORTS // 2)) & 1
    elif order != "transpose":
        raise ValueError(order)
    return first + column * BATCH + request


def check_pages() -> None:
    """Invert every physical page, including the reserve, a few rows at a time."""
    step = PORTS * PAIRS * PLANES
    for first in range(0, ROWS, 32):
        pages = np.arange(first * step, (first + 32) * step)
        slot, port = np.divmod(pages, PORTS)
        level, pair = np.divmod(slot, PAIRS)
        row, plane = np.divmod(level, PLANES)
        assert np.array_equal(row < USABLE, pages < USABLE * step)
        assert np.all(row < ROWS)
        # Alternate controller columns. Invert from either bank in each
        # mirrored pair, on opposite sides of the vertical strip.
        channel, controller = np.divmod(port, 2)
        y, x = np.divmod(pair, 10)
        assert np.all(channel < 29) and np.all(y < 2)
        for bank in (x, 19 - x):
            index = np.minimum(bank, 19 - bank)
            slot_id = ((row * PLANES + plane) * 2 + y) * 10 + index
            assert np.array_equal(pages, slot_id * PORTS + channel * 2 + controller)
    print(f"{ROWS * step:,} pages inverted, {USABLE * step - USED:,} left before growth")


def touches(pages: Iterable[int]) -> list[tuple[int, int]]:
    """(transfers, distinct row opens) on each busy port, coalescing same-row reads."""
    rows: dict[int, set[int]] = defaultdict(set)
    counts = [0] * PORTS
    for page in pages:
        slot, port = divmod(page, PORTS)
        counts[port] += 1
        rows[port].add(slot // PAIRS)
    return [(counts[p], len(opened)) for p, opened in rows.items()]


def span(start: int, count: int) -> Iterable[tuple[int, int]]:
    """Same load calculation in O(ports) for one contiguous run."""
    for port in range(PORTS):
        lo = (start + PORTS - 1 - port) // PORTS
        hi = (start + count + PORTS - 1 - port) // PORTS
        if hi > lo:
            yield hi - lo, (hi - 1) // PAIRS - lo // PAIRS + 1


def busy(traffic: Iterable[tuple[int, int]], rate: float, gap: float) -> float:
    """Nanoseconds until the last port finishes, starting with all rows closed."""
    return max(count * PAGE / rate + opens * gap for count, opens in traffic)


def prefix(requests: int, columns: int, order: str) -> tuple[int, float]:
    """Worst busy port over all layer starting addresses, for a prefix of the batch."""
    peaks, times = [], []
    for layer in range(LAYERS):
        traffic = touches(
            kv_page(layer, r, c, order) for r in range(requests) for c in range(columns)
        )
        peaks.append(max(n for n, _ in traffic))
        times.append(busy(traffic, 64, 100))
    return max(peaks), max(times)


def resident(
    *, context: int = 4096, ports: int = PORTS, pairs: int = PAIRS, scale: float = 1.0
) -> dict[str, Any]:
    """An explicit TP4 placement reserving all SRAM for scratch."""
    m = machine.load(HERE / "machine.yaml").data
    d = m["device"]
    d["tiers"][1]["capacity_bytes"] = ports * pairs * PLANES * ROWS * PAGE
    d["paths"][1]["read_bytes_per_s"] = ports * 57.6e9 * scale
    d["compute"]["peak_flops_per_s"]["bf16"] *= scale
    m["topology"][0]["bytes_per_s"] *= scale
    model = _core.CostModel.from_machine_json(str(MODEL), json.dumps(m), "{}")
    plan = dict(
        tp=4,
        weight_format="fp8",
        kv_format="fp8",
        compute_format="bf16",
        default_placement={"stacked_dram": 1.0},
    )
    return json.loads(model.step(json.dumps(plan), json.dumps({"contexts": [context] * BATCH})))


def stream_ms(step: dict[str, Any], gap: float, rate: float, link: float) -> float:
    """Keep engine overlap, but price each tensor's row opens and payload separately."""
    extra = 0.0
    for i, layer in enumerate(step["layers"]):
        start = i * sum(WEIGHTS)
        read = busy(span(KV_START + i * BATCH * STRIDE, COLUMNS * BATCH), rate, gap)
        for n in WEIGHTS:
            read += busy(span(start, n), rate, gap)
            start += n
        extra += max(0, read - max(layer["t_read"], layer["t_comp"]) * 1e9)

    head = step["stage_times"][0] - sum(layer["t_layer"] for layer in step["layers"])
    extra += max(0, busy(span(LAYERS * sum(WEIGHTS), TABLE), rate, gap) - head * 1e9)
    # Serialize 32 input rows of two pages each. One append per request and
    # layer touches distinct ports, charging a whole page for each partial write.
    extra += (2 * BATCH + LAYERS) * (PAGE / rate + gap)
    extra += 9 * 200 + (1.5 * BATCH * 8192 * 2 + 0.75 * BATCH * 128256 * 2) / link
    return step["tpot"] * 1000 + extra / 1e6


def main() -> None:
    floor_report()
    check_pages()
    for requests, columns in ((32, 1), (32, 8), (32, 32), (32, 512), (1, 58), (1, 512)):
        print(
            f"{requests} x {columns} (packed, padded, transpose, flip):",
            *(prefix(requests, columns, k) for k in ("packed", "padded", "transpose", "flip")),
        )
    for scale in (1.0, 0.98, 0.95, 0.93):
        step = resident(scale=scale)
        print(f"scale {scale}, engine {step['tpot'] * 1000:.6f} ms")
        for rate in (64.0, 57.6):
            print(
                f"  {rate} GB/s before scaling, gaps 0/100/150/175 ns:",
                *(
                    f"{stream_ms(step, g, rate * scale, 126 * scale):.6f}"
                    for g in (0, 100, 150, 175)
                ),
            )


if __name__ == "__main__":
    main()
