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
PAIRS = 27
PLANES = 3
ROWS = 1280
USABLE = 1216  # reserve the last 5% in every bank
LAYERS = 80
BATCH = 32
COLUMNS = 512  # eight positions per request page
STRIDE = 521
TABLE = 64_128  # pages per vocabulary table
# Physical addresses include BF16 norms. Lamport charges two pages per norm.
WEIGHTS = (4, 5120, 4096, 4, 28672, 14336)
KV_START = LAYERS * sum(WEIGHTS) + 2 * TABLE
USED = KV_START - 4 * LAYERS + LAYERS * BATCH * COLUMNS
SCALE_START = KV_START + LAYERS * BATCH * STRIDE
WEIGHT_SCALES = 3 + 8 + 14 + 8  # one FP32 per local output row
SCALE_STRIDE = WEIGHT_SCALES + math.ceil(STRIDE / 2)
# Two tables of row scales and one final BF16 norm.
ALLOCATED = SCALE_START + LAYERS * SCALE_STRIDE + 2 * 32 + 4
CAPACITY = PORTS * PAIRS * PLANES * USABLE
AREA = 110.25
LOGIC = 109.86512704
BANK = 36 * 2.5 / (2048 * 1.30)  # mm^2 at the proposed planar density
PEER = 112.7844  # #437 at 1d0a364


def price(
    area: float,
    planes: int = PLANES,
    *,
    wafer: float = 5992,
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


def layout(loss: float, pitch: float = 3, sites: int = 3584) -> tuple[int, int, int, int]:
    """Retile the two 9 x 3 fields in 3 um units. Keep a 1% bank margin."""

    def tile(h: int) -> tuple[int, int, int, int]:
        w = math.ceil(BANK * 1e6 / ((1 - loss) * 0.99 * 9 * h))
        # Four grid lines of clearance on each edge, even corridor width.
        rows = (3 * h - 8) * 3 // pitch
        strip = 8 + 2 * math.ceil(math.ceil(sites / rows) * pitch / 6)
        side = max(2 * (18 * w + strip), 29 * 3 * h, math.sqrt(LOGIC) / 0.003)
        return 2 * math.ceil(side / 2), w, h, strip

    # Any taller bank would exceed a known feasible height before counting wiring.
    upper = tile(40)[0] // 87
    return min(tile(h) for h in range(4, upper + 1))


def wafer_sites(gain: float, x_phase: float, y_phase: float) -> int:
    """Unbonded 16 Gib dies, holding Y52K aspect, 5 mm edge and 0.2 mm scribe."""
    ratio = 6.35 / 5.67
    dx = math.sqrt(36 * ratio / gain) + 0.2
    dy = math.sqrt(36 / ratio / gain) + 0.2
    x = np.arange(-math.ceil(145 / dx), math.ceil(145 / dx) + 1)
    y = np.arange(-math.ceil(145 / dy), math.ceil(145 / dy) + 1)
    # Require all four corners including the saw street inside the usable circle.
    xx = ((np.abs(x + x_phase) + 0.5) * dx) ** 2
    yy = ((np.abs(y + y_phase) + 0.5) * dy) ** 2
    return int(np.count_nonzero(xx[:, None] + yy <= 145**2))


def repair_yield(fault: float) -> float:
    """Extra independent site faults after three interfaces, without rail faults."""
    bad = 1 - (1 - fault) ** PLANES
    # One spare per 16 data wires, two copies of each command.
    data = (1 - bad) ** 17 + 17 * bad * (1 - bad) ** 16
    return (data**64 * (1 - bad * bad) ** 128) ** PORTS


def edge_report() -> None:
    gain = 36 * 2.5e6 / (2048 * 285 * 120)
    print(f"minimum density gain for this bank {gain:.6f}")
    # Smooth 294 mm geometry for equal 16 Gib dies. Separate gross-site gain
    # from the relative yield needed to reach 1.30x total output.
    a = math.pi * 147**2 / 36
    b = math.pi * 294 / math.sqrt(72)
    equivalent = ((b + math.sqrt(b**2 + 4 * a * 1.30 * (a - b))) / (2 * a)) ** 2
    relative = 1.30 * (a - b) / (a * gain - b * math.sqrt(gain))
    print(f"smooth density {equivalent:.6f}, breakeven relative yield {relative:.6f}")
    for x in (0.0, 0.5):
        for y in (0.0, 0.5):
            counts = [wafer_sites(g, x, y) for g in (1.0, gain, 1.30)]
            print(f"phase {x} {y}, sites {counts}, yield ratio {1.30 * counts[0] / counts[1]:.6f}")
    for ppm in (10, 50, 60, 61, 75, 100):
        good = repair_yield(ppm * 1e-6)
        package = 4 * AREA * 0.025253
        print(f"{ppm} ppm, repair pass {good:.6f}, ${(price(AREA) - package) / good + package:.2f}")


def floor_report() -> None:
    for loss in (0.0, 0.01, 0.02, 0.05, 0.10):
        # #437's posted 48-pitch width and its own 5 x 11 port-pair grid.
        height = math.ceil(BANK * 1e6 / ((1 - loss) * 9 * 48))
        peer = max(3540, 44 * height) ** 2 * 9e-6
        for pitch in (3, 6):
            side, w, h, strip = layout(loss, pitch)
            print(
                f"{loss:.0%} loss, pitch {pitch}, {w}x{h}, strip {strip}, side {side}, "
                f"${price(side**2 * 9e-6):.2f}, #437 ${price(peer):.2f}"
            )
    for pitch in (math.sqrt(10), 6.5):
        side = layout(0, pitch)[0]
        print(f"TSV spacing {pitch:.4f} um, {side} pitches, ${price(side**2 * 9e-6):.2f}")
    twin = layout(0, sites=6400)[0]
    print(f"full twins at 3 um, {twin} pitches, ${price(twin**2 * 9e-6):.2f}")
    for extra in (1.25, 3.67, 1.25 + 3.67, 2 * (1.25 + 3.67 + 6.60), 20.08 * (11745 / 5120 - 1)):
        side = 2 * math.ceil(math.sqrt(LOGIC + extra) / 0.006)
        print(f"logic +{extra:g} mm^2, {side} pitches, ${price(side**2 * 9e-6):.2f}")
    # Also reprice #442 at 10fd333 using the same yield convention.
    for a in (AREA, 112.021056, PEER):
        print(f"{a} mm^2, stock ${price(a):.2f}, independent ${price(a, independent=True):.2f}")
    print(f"old four-plane design ${price(116.380944, 4, wafer=4988):.2f}")
    edge_report()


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
        y, x = np.divmod(pair, 9)
        assert np.all(channel < 29) and np.all(y < 3)
        for bank in (x, 17 - x):
            index = np.minimum(bank, 17 - bank)
            slot_id = ((row * PLANES + plane) * 3 + y) * 9 + index
            assert np.array_equal(pages, slot_id * PORTS + channel * 2 + controller)
    print(f"{ROWS * step:,} pages inverted, {CAPACITY - ALLOCATED:,} left after growth and scales")


def group(slot: int) -> int:
    """Number the two activations of 14 and 13 pairs in each row of each plane."""
    row, pair = divmod(slot, PAIRS)
    return 2 * row + int(pair >= 14)


def touches(pages: Iterable[int]) -> list[tuple[int, int]]:
    """(transfers, distinct row opens) on each busy port, coalescing same-row reads."""
    rows: dict[int, set[int]] = defaultdict(set)
    counts = [0] * PORTS
    for page in pages:
        slot, port = divmod(page, PORTS)
        counts[port] += 1
        rows[port].add(group(slot))
    return [(counts[p], len(opened)) for p, opened in rows.items()]


def span(start: int, count: int) -> Iterable[tuple[int, int]]:
    """Same load calculation in O(ports) for one contiguous run."""
    for port in range(PORTS):
        lo = (start + PORTS - 1 - port) // PORTS
        hi = (start + count + PORTS - 1 - port) // PORTS
        if hi > lo:
            yield hi - lo, group(hi - 1) - group(lo) + 1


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
    d["paths"][1]["read_bytes_per_s"] = ports * 56e9 * scale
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


# Tensor-parallel (K, N) shapes. Gate and up share a single sweep.
PROJECTIONS = (None, (8192, 2560), (2048, 8192), None, (8192, 14336), (7168, 8192))
OUTPUT = (8192, 32064)
TILE = 32 * 104


def panel_ns(
    first: int, k: int, width: int, rate: float, gap: float, slots: int, *, split: bool = False
) -> float:
    """Cycle through a finite FIFO at each port. The page payload is a 64x64 FP8 block."""
    assert k % 64 == width % 64 == 0 and 0 < width <= TILE and slots > 0
    stripes = 2 if split else 1
    assert stripes * width <= TILE and k % (64 * stripes) == 0
    lanes = stripes * width // 64
    # A tick is 1/63 ns. The 64 and 56 GB/s page times and logic cycle are integral.
    beat = math.ceil(PAGE * 63 / rate)
    activation = math.ceil(gap * 63)
    port_ready = [0] * PORTS
    slot_free = [0] * (PORTS * slots)
    end = 0
    for start in range(0, k * width // PAGE, lanes):
        # Rotate port numbering so that the tile starts at local port 0.
        # An aligned group spans at most 52 of 58 ports, one page each.
        for offset in range(start, start + lanes):
            port = offset % PORTS
            opened = offset < PORTS or ((first + offset) // PORTS) % PAIRS in (0, 14)
            issue = max(port_ready[port], slot_free[offset % len(slot_free)])
            done = issue + beat + (activation if opened else 0)
            port_ready[port] = done
            end = max(end, done)
        # Start on a logic clock edge. Issue 64 K values before releasing any slot.
        end = ((end + 59) // 60 + 64) * 60
        for offset in range(start, start + lanes):
            slot_free[offset % len(slot_free)] = end
    # Six stages steer a rotation of 58 lanes. Drain a 32 x 104 array including tails.
    return (end + (6 + 31 + 103) * 60) / 63


def tensor_ns(
    first: int,
    pages: int,
    shape: tuple[int, int] | None,
    rate: float,
    gap: float,
    slots: int,
    shared: bool,
    split_tails: bool,
) -> float:
    """Serialize output tiles, explicitly reducing two partial sums on short tails."""
    if not slots or shape is None:
        return busy(span(first, pages), rate, gap)
    k, n = shape
    assert k * n == pages * PAGE
    elapsed = 0.0
    for column in range(0, n, TILE):
        width = min(TILE, n - column)
        split = split_tails and width <= TILE // 2
        stream = panel_ns(first, k, width, rate, gap, slots, split=split)
        # Broadcast one BF16 input per array. Split tiles charge their outputs below.
        scratch = 2 * BATCH * (8 * k + (0 if split else width))
        if shared:
            scratch += 2 * k * width
        elapsed += max(stream, scratch / 6000)
        if split:
            # Two FP32 writes, two reads and one BF16 write. Serialize traffic,
            # reduction on 128 accumulator lanes and a 100 ns hand-off.
            elements = BATCH * width
            elapsed += 18 * elements / 6000 + elements / (128 * 1.05) + 100
        first += k * width // PAGE
    return elapsed


def stream_ms(
    step: dict[str, Any],
    gap: float,
    rate: float,
    *,
    slots: int = 4,
    shared: bool = False,
    split_tails: bool = True,
    chunk: int = 128,
) -> float:
    """Retain engine floors, including any host, collective and layer overhead."""

    def region(first: int, pages: int, shape: tuple[int, int] | None = None) -> float:
        return tensor_ns(first, pages, shape, rate, gap, slots, shared, split_tails)

    assert chunk > 0 and COLUMNS % chunk == 0 and chunk % 2 == 0
    extra = 0.0
    for i, layer in enumerate(step["layers"]):
        start = i * sum(WEIGHTS)
        scales = SCALE_START + i * SCALE_STRIDE
        read = region(scales, WEIGHT_SCALES)
        # Alternate scale and data bursts. Each region starts with closed rows.
        for col in range(0, COLUMNS, chunk):
            read += region(scales + WEIGHT_SCALES + col // 2, chunk // 2)
            data = region(KV_START + (i * STRIDE + col) * BATCH, chunk * BATCH)
            attention = 4 * BATCH * 16 * (8 * chunk) * 128 / (0.60 * 223641.6)
            read += max(data, attention)
        for count, shape in zip(WEIGHTS, PROJECTIONS, strict=True):
            read += region(start, count, shape)
            start += count
        extra += max(0, read - max(layer["t_read"], layer["t_comp"]) * 1e9)

    head = step["stage_times"][0] - sum(layer["t_layer"] for layer in step["layers"])
    output = region(LAYERS * sum(WEIGHTS), TABLE, OUTPUT)
    output += region(ALLOCATED - 68, 32) + region(ALLOCATED - 4, 4)
    extra += max(0, output - head * 1e9)
    # Each input row takes two pages plus a scale page. Charge two more rounds
    # per layer to append to the 32 distinct data ports and the shared scale page.
    extra += (3 * BATCH + 2 * LAYERS) * (PAGE / rate + gap)
    # Input all-reduce and one logits gather per output tile, all with BF16 payloads.
    extra += (6 + math.ceil(OUTPUT[1] / TILE) * 3) * 200 + (
        1.5 * BATCH * 8192 * 2 + 0.75 * BATCH * 128256 * 2
    ) / 151.2
    return step["tpot"] * 1000 + extra / 1e6


def main() -> None:
    floor_report()
    check_pages()
    for requests, columns in ((32, 1), (32, 32), (32, 512), (1, 58), (1, 512)):
        print(
            f"{requests} x {columns} (packed, padded, transpose, flip):",
            *(prefix(requests, columns, k) for k in ("packed", "padded", "transpose", "flip")),
        )
    for scale in (1.0, 0.99, 0.98, 0.97):
        print(f"joint scale {scale}, engine {resident(scale=scale)['tpot'] * 1000:.6f} ms")
    step = resident()
    print(f"64 columns per scale burst, {stream_ms(step, 100, 64, chunk=64):.6f} ms")
    for rate, gap, slots, shared, split in (
        (64, 100, 4, False, True),
        (64, 110, 4, False, True),
        (64, 111, 4, False, True),
        (64, 100, 3, False, True),
        (64, 100, 2, False, True),
        (64, 100, 4, True, True),
        (64, 100, 4, False, False),
        (64, 125, 4, False, True),
        (56, 0, 4, False, True),
        (56, 100, 4, False, True),
    ):
        t = stream_ms(step, gap, rate, slots=slots, shared=shared, split_tails=split)
        print(
            f"{rate} GB/s, {gap} ns gap, {slots} slots, shared SRAM {shared}, "
            f"split K {split}, {t:.6f} ms"
        )


if __name__ == "__main__":
    main()
