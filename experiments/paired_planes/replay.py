"""Physical page replay for the two-plane card. No changes to Lamport's score."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHANNELS, ROWS, PAIRS = 30, 1280, 39
PAGES = CHANNELS * ROWS * PAIRS * 2
PAGE = 4096
LAYERS, REQUESTS, LENGTH = 80, 32, 256


def decode(p: int) -> tuple[int, int, int, int]:
    """Return the channel, plane, even bank and row. The odd bank holds the second half."""
    q, channel = divmod(p, CHANNELS)
    row, within = divmod(q, 2 * PAIRS)
    plane, pair = divmod(within, PAIRS)
    return channel, plane, 2 * pair, row


def encode(channel: int, plane: int, bank: int, row: int) -> int:
    """Both 2 KiB halves give the same physical page number."""
    return ((2 * row + plane) * PAIRS + bank // 2) * CHANNELS + channel


# Prefixes of length 1, 2, 4, 8 and 16 use floor(30 * i / batch) in some order.
# Within each doubling, order the new phases to limit intermediate discrepancies.
PHASE = (
    0,
    15,
    7,
    22,
    11,
    26,
    3,
    18,
    9,
    24,
    1,
    13,
    20,
    5,
    28,
    16,
    8,
    21,
    27,
    12,
    2,
    19,
    6,
    23,
    14,
    29,
    10,
    25,
    4,
    17,
)
INVERSE = tuple(PHASE.index(i) for i in range(CHANNELS))
EXACT = (1, 2, 4, 8, 16, 29, 30, 31, 32)


def packed(s: int, request: int) -> int:
    """Keep 32 pages together. Change which request receives which page."""
    if request < CHANNELS:
        slot = (PHASE[request] - s) % CHANNELS
    else:
        # Last two pages rotate through 15 pairs. Swap owners on each pass.
        slot = CHANNELS + ((request - CHANNELS + s // 15) % 2)
    return s * REQUESTS + slot


def unpack(p: int) -> tuple[int, int]:
    s, slot = divmod(p, REQUESTS)
    if slot < CHANNELS:
        return s, INVERSE[(slot + s) % CHANNELS]
    return s, CHANNELS + ((slot - CHANNELS - s // 15) % 2)


def verify_maps() -> None:
    # Distinct inverse images establish injectivity without allocating a page table.
    for page in range(PAGES):
        c, plane, even, row = decode(page)
        assert 0 <= row < ROWS and 0 <= even < 2 * PAIRS - 1
        assert even % 2 == 0 and plane in (0, 1) and 0 <= c < CHANNELS
        assert encode(c, plane, even, row) == encode(c, plane, even + 1, row) == page
    end = LAYERS * LENGTH * REQUESTS
    for p in range(end):
        s, r = unpack(p)
        assert 0 <= r < REQUESTS and 0 <= s < LAYERS * LENGTH
        assert packed(s, r) == p


def budget() -> tuple[int, int, int]:
    """Payload in whole pages, an optional scale allowance and unassigned space."""
    m = json.loads((ROOT / "models/llama-3.1-70b/config.json").read_bytes())
    width, inner = m["hidden_size"], m["intermediate_size"]
    assert m["num_hidden_layers"] == LAYERS and not m["tie_word_embeddings"]
    assert m["num_key_value_heads"] == 8 and width == m["num_attention_heads"] * 128
    assert not m["attention_bias"] and not m["mlp_bias"]
    # Replicate two norms. Shard Q, K, V, O and the three MLP projections eight ways.
    kv = 4096 * 2 * 128
    assert kv == LENGTH * PAGE
    matrices = [width] * 2 + [width**2 // 8] * 2 + [width * 128] * 2
    matrices += [width * inner // 8] * 3
    tables = [m["vocab_size"] * width // 8] * 2
    parts = (matrices + [kv] * REQUESTS) * LAYERS + tables
    assert all(n % PAGE == 0 for n in parts)
    payload = sum(parts) // PAGE
    # Stress capacity with a separate FP16 scale per 256 bytes and page-align each part.
    scales = sum(math.ceil(n / (128 * PAGE)) for n in parts)
    unassigned = PAGES * 95 // 100 - payload - scales
    assert unassigned >= 0
    return payload, scales, unassigned


def address(order: str, s: int, r: int) -> int:
    if order == "request":
        layer, offset = divmod(s, LENGTH)
        return (layer * REQUESTS + r) * LENGTH + offset
    if order == "offset":
        return s * REQUESTS + r
    if order != "packed":
        raise ValueError(order)
    return packed(s, r)


def verify_balance() -> None:
    # A full period adds exactly one page per channel for each active request.
    for r in range(REQUESTS):
        c = [packed(s, r) % CHANNELS for s in range(60)]
        assert sorted(c[:30]) == list(range(CHANNELS)) and c[:30] == c[30:]
    # Exhaust every prefix batch, start phase and remainder. Measure discrepancy
    # in thirtieths of a page to keep the comparisons exact.
    for batch in range(1, REQUESTS + 1):
        worst = 0
        for start in range(CHANNELS):
            counts = [0] * CHANNELS
            for size in range(1, CHANNELS + 1):
                s = start + size - 1
                for r in range(batch):
                    counts[packed(s, r) % CHANNELS] += 1
                target = size * batch
                worst = max(worst, max(counts) * CHANNELS - target, target - min(counts) * CHANNELS)
        assert worst <= 50
        assert (worst < CHANNELS) == (batch in EXACT)


def traffic(order: str, start: int, k: int, batch: int) -> tuple[int, int]:
    """Busiest channel in pages, and distinct channel/plane/group/row activations."""
    queues = [0] * CHANNELS
    opened = set()
    for r in range(batch):
        for s in range(start, start + k):
            c, plane, bank, row = decode(address(order, s, r))
            queues[c] += 1
            group = min(bank // 24, 2)
            opened.add((c, plane, group, row))
    return max(queues), len(opened)


def sensitivity(density: float, wafer: float) -> tuple[int, int, float]:
    """Re-tile when density falls. Hold the geometry family and price model fixed."""

    # Multiplying Mb/mm² by a 9 µm² site gives bits per site.
    def side(w: int) -> int:
        h = math.ceil(20 * 2**20 / (density * 9 * w))
        gap = math.ceil(3264 / (6 * w))
        return max(36 * w, 5 * (13 * h + 3 * gap))

    # Widths above 100 give a side over 3600 in every case below.
    pitches = min(side(w) for w in range(1, 101))
    assert 3096 <= pitches <= 3600
    area = (pitches * 0.003) ** 2
    radius = 145 / (pitches * 0.003 + 0.2)
    sites = math.floor(math.pi * (radius**2 - math.sqrt(2) * radius))
    good = (1 + 0.09 * area / 1000) ** -10 * (1 + 0.08 * area / 1000) ** -10
    good *= 0.975 * 0.95**2 * 0.99
    one = ((9500 + 2 * (wafer + 1000)) / sites + 10) / good + area * 0.025253
    return pitches, sites, 8 * one


def replay() -> None:
    verify_maps()
    verify_balance()
    print("pages checked", PAGES)
    print("payload, scale allowance, remaining", budget())
    for density, wafer in ((590, 5992), (580, 5992), (560.5, 5992), (531, 5992), (590, 7000)):
        print("sensitivity", density, wafer, *sensitivity(density, wafer))
    # Each experiment starts cold. Compare prefixes and suffixes of all layers.
    for batch in (1, 8, 16, 32):
        for k in (1, 8, 15, 30, 64, 256):
            cases = sorted({s * LENGTH + j for s in range(LAYERS) for j in (0, LENGTH - k)})
            row = []
            contiguous: list[tuple[int, int]] = []
            for order in ("request", "offset", "packed"):
                values = [traffic(order, s, k, batch) for s in cases]
                pages = max(v[0] for v in values)
                if order == "packed":
                    assert pages == math.ceil(k * batch / CHANNELS)
                if batch == REQUESTS and order == "packed":
                    assert values == contiguous
                if order == "offset":
                    contiguous = values
                row.append((pages, max(v[1] for v in values)))
            print(batch, k, *row)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all checks are active.")
    replay()
