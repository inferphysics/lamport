"""Physical checks for three equal-depth ports per region. No model or scorer changes."""

from __future__ import annotations

import math

import numpy as np

REGIONS = 16
PORTS = 48
PAIRS = 97
USABLE = 1216
STRIDE = PAIRS * USABLE
ROWS = 1280
AREA = 10.416**2
LOGIC = 108.197056512
BANK = 36e6 * 2.5 / (2048 * 1.30)  # planar proxy, square micrometres
# Each element is the left half of a mirrored bank pair, in row-major order.
EXTRA = (7, 5)
BANKS = [(x, y) for y in range(11) for x in range(9) if (x, y) not in ((8, 4), (8, 5), EXTRA)] + [
    EXTRA
]


def rotation(port: int) -> int:
    """Each group of 16 ports sees a different rotation of the same region order."""
    lane, region = divmod(port, REGIONS)
    return 32 * (3 * ((region + 5 * lane) % REGIONS) + lane)


def check_map() -> None:
    """Decode then independently invert from both banks of every page, including reserves."""
    xy = np.array(BANKS)
    index = np.full((11, 18), -1)
    for i, (x, y) in enumerate(BANKS):
        index[y, x] = index[y, 17 - x] = i

    phase = np.array([rotation(p) for p in range(PORTS)])
    for begin in range(0, PORTS * ROWS * PAIRS, 65536):
        pages = np.arange(begin, min(begin + 65536, PORTS * ROWS * PAIRS))
        word, port = np.divmod(pages, PORTS)
        lane, region = np.divmod(port, REGIONS)
        slot = np.where(word < STRIDE, (word + phase[port]) % STRIDE, word)
        row, pair = np.divmod(slot, PAIRS)
        assert np.array_equal(row < USABLE, word < STRIDE)
        assert np.all(row < ROWS)
        plane = np.where(pair == 96, lane, pair // 32)
        physical = np.where(pair == 96, 96, 3 * (pair % 32) + lane)
        col, y = xy[physical].T
        for x in (col, 17 - col):
            j = index[y, x]
            assert np.all(j >= 0)
            p = region + REGIONS * np.where(j == 96, plane, j % 3)
            local = PAIRS * row + np.where(j == 96, 96, 32 * plane + j // 3)
            back = np.where(row < USABLE, (local - phase[p]) % STRIDE, local)
            assert np.array_equal(back * PORTS + p, pages)


def boundaries(phase: list[int]) -> tuple[int, int, int]:
    """Max logical openings in an aligned, arbitrary or one-region 48-page window."""
    page = np.arange(PORTS * (PAIRS + 1) - 1)
    word, port = np.divmod(page, PORTS)
    start = (word + np.asarray(phase)[port]) % PAIRS % 16 == 0
    windows = np.lib.stride_tricks.sliding_window_view(start, PORTS)
    counts = windows.sum(axis=1)
    # Every 16th page is in the same region, independent of starting port.
    peak = windows.reshape(len(windows), 3, REGIONS).sum(axis=1).max()
    return int(counts[::REGIONS].max()), int(counts.max()), int(peak)


def tile(loss: float = 0, pitch: float = 3.2, extra_logic: float = 0) -> tuple[int, float, float]:
    """Retain 1% bank margin. Widen the two center seams to clear the via field."""

    def fit(h: float) -> tuple[int, float, float]:
        w = math.ceil(2 * BANK / (0.99 * (1 - loss) * h)) / 2
        wide = 16 * w + max(2 * w, 78 * pitch + 24)
        tall = 9 * h + max(2 * h, 135 * pitch + 24)
        side = max(wide, tall, 250 * math.sqrt(LOGIC + extra_logic))
        return 3 * math.ceil(side / 3), w, h

    # An existing feasible side bounds h even if the vertical seam were free.
    limit = 2 * fit(236.5)[0] // 11
    return min(fit(u / 2) for u in range(1, limit + 1))


def price(
    area: float = AREA, *, wafer: float = 5992, independent: bool = False, ppm: int = 0
) -> float:
    """Separate organic packages and three bonds. Optional extra site-failure stress."""
    r = 145 / (math.sqrt(area) + 0.2)
    sites = math.floor(math.pi * r * (r - math.sqrt(2)))
    logic = (1 + area * 0.09 / 1000) ** -10
    dram = 0.975 * (1 + area * 0.08 / 1000) ** -10
    good = logic * dram ** (3 if independent else 1) * 0.95**3 * 0.99
    if ppm:
        q = 1 - (1 - ppm / 1e6) ** 3
        data = sum(math.comb(18, i) * q**i * (1 - q) ** (18 - i) for i in range(3))
        good *= (data * (1 - q * q) ** 2) ** (64 * PORTS)
    return 4 * (((9500 + 3 * (wafer + 1000)) / sites + 10) / good + 0.025253 * area)


def logic_bound(margin_ms: float, controllers: float, mib: int, fixed: float) -> float:
    """TP4, stock efficiencies and hop, no memory traffic. See the derivation in README."""
    dense = 2 * 32 * 213_909_504
    attention = 4 * 32 * 16 * 4096 * 128
    head = 2 * 32 * 64128 * 4096
    compute = (80 * (dense / 0.7 + attention / 0.6) + head / 0.7) / 2.1504e9
    ring = 80 * 3 * 32 * 8192 * 2 / 12.6e6
    product = (math.sqrt(0.31884 * 2.1504 * compute) + math.sqrt(0.63 * ring)) ** 2
    return product / (8.748 - margin_ms) + controllers + fixed + mib * 2**20 * 0.274e-6 + 0.63


def main() -> None:
    check_map()
    print(f"inverted {PORTS * PAIRS * ROWS:,} pages, {PORTS * STRIDE:,} usable")
    for phase in ([0] * PORTS, [32 * p for p in range(PORTS)], list(map(rotation, range(PORTS)))):
        print("openings (aligned, arbitrary, local)", boundaries(phase))
    print("side in um, bank width and height in um, USD per card")
    for loss in (0, 0.01, 0.02, 0.05):
        for pitch in (3.2, 4, 6, 6.5):
            side, w, h = tile(loss, pitch)
            print(f"{loss:.0%} loss, {pitch} um, {side}, {w}, {h}, ${price((side / 250) ** 2):.2f}")
    for extra in (0.5, 1.25, 3.67, 5.04, 6.60, 2 * (6.60 + 3.67)):
        side = tile(extra_logic=extra)[0]
        print(f"extra {extra:g} mm^2, ${price((side / 250) ** 2):.2f}")
    # Areas from the pinned comparison runs on the same engine.
    for a in (AREA, 109.244304, 110.25):
        print(f"{a:g} mm^2, ${price(a):.2f}, independent ${price(a, independent=True):.2f}")
    for ppm in (50, 100, 200, 300, 400):
        print(f"additional {ppm} ppm, ${price(ppm=ppm):.2f}")
    for margin in (0, 0.1, 0.15):
        lower = logic_bound(margin, 20.08, 4, 9.14)
        print(
            f"two 32-port blocks, margin {margin:g} ms, floor {lower:.6f} mm^2, ${price(lower):.2f}"
        )


if __name__ == "__main__":
    main()
