"""Physical wafer fields at the exact card pitch. Coordinates in micrometres."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import accumulate, product

X_UM, Y_UM = 3120, 5040
STREET_NM = 12_500
STREET_UM = STREET_NM / 1000
EDGE_UM = 2000
PX_UM, PY_UM = X_UM + STREET_UM, Y_UM + STREET_UM
NX, NY = 8, 6
EXTRA_UM = 90 + STREET_UM
RADIUS_UM = 150_000 - EDGE_UM


@dataclass(frozen=True)
class Map:
    count: int
    complete: int
    partial: int
    clearance_um: float


def wafer(
    extra_um: float = EXTRA_UM,
    margin_um: int = 200,
    *,
    street_nm: int = STREET_NM,
    across: float = 0,
    x0: int = 1425,
    y0: int = 2525,
) -> Map:
    """Count full pitch cells. Offset the field boundary from the wafer center.

    Each new horizontal strip has two cuts and a 90 um monitor band.
    By default a vertical field boundary uses the same cut as an internal one.
    Permit extra clearance on both axes for sensitivity cases.
    """
    if min(across, extra_um, margin_um, street_nm) < 0 or margin_um >= RADIUS_UM:
        raise ValueError("invalid street allowance or radial margin")
    px, py = X_UM * 1000 + street_nm, Y_UM * 1000 + street_nm
    fx = NX * px / 1000 + across
    fy = NY * py / 1000 + extra_um
    if fx > 26000 or fy > 33000 or not 0 <= x0 < fx or not 0 <= y0 < fy:
        raise ValueError("field or offset outside allowed range")

    def corners(n: int, extra: float, offset: int, pitch: int) -> list[tuple[int, int]]:
        # Integer nm. Include a half-street on all four edges.
        if extra * 500 != int(extra * 500):
            raise ValueError("half-width must be a whole number of nm")
        half = int(extra * 500)
        stop = RADIUS_UM * 1000 // pitch + n + 2
        result = []
        for i in range(-stop, stop + 1):
            lo = i * pitch + (2 * (i // n) + 1) * half - 1000 * offset
            hi = lo + pitch
            result.append((i // n, max(abs(lo), abs(hi)) ** 2))
        return result

    xs = corners(NX, across, x0, px)
    ys = corners(NY, extra_um, y0, py)
    limit = (1000 * (RADIUS_UM - margin_um)) ** 2
    counts: dict[tuple[int, int], int] = {}
    outer = 0
    for (i, x2), (j, y2) in product(xs, ys):
        if x2 + y2 <= limit:
            outer = max(outer, x2 + y2)
            counts[i, j] = counts.get((i, j), 0) + 1
    full = sum(n == NX * NY for n in counts.values())
    return Map(sum(counts.values()), full, len(counts) - full, RADIUS_UM - math.sqrt(outer) / 1000)


@dataclass(frozen=True)
class Cut:
    common_nm: int
    rim_nm: int
    depth_nm: int

    @property
    def usable(self) -> bool:
        return self.common_nm * 10 > self.depth_nm and self.rim_nm >= 20_000


def cut(
    shift_nm: int = 200,
    error_nm: int = 300,
    depth_nm: int = 105_000,
    *,
    street_nm: int = STREET_NM,
) -> Cut:
    """Worst through-opening and seal clearance over both mask offsets.

    Count two independent registrations, from one die to the other
    at the single bond and to the final opening at the rear.
    Consider one axis at a time. The limiting separation is convex in the
    signed offsets, so it attains a maximum on the corners of their box.
    Each edge may move independently by error_nm. Bound inward errors for
    the opening and outward errors for the nearest seal separately.
    """
    if min(shift_nm, error_nm, street_nm) < 0 or depth_nm <= 0:
        raise ValueError("invalid offset or depth")
    common = street_nm
    intrusion = 0
    if street_nm % 2:
        raise ValueError("half-street must be a whole number of nm")
    for shifts in product((-shift_nm, shift_nm), repeat=2):
        centers = list(accumulate(shifts, initial=0))
        left = max(x - street_nm // 2 + error_nm for x in centers)
        right = min(x + street_nm // 2 - error_nm for x in centers)
        common = min(common, right - left)
        intrusion = max(intrusion, max(centers) - min(centers) + error_nm)
    return Cut(common, 24_000 - intrusion, depth_nm)


def main() -> None:
    print("field um", NX * PX_UM, NY * PY_UM + EXTRA_UM)
    for extra in (0, EXTRA_UM, 150, 200):
        print("extra um", extra, wafer(extra))
    print("two strips", wafer(across=EXTRA_UM))
    print("150 um margin", wafer(margin_um=150, x0=915, y0=5120))
    for shift in (200, 699, 700):
        c = cut(shift)
        print("shift nm", shift, c, c.usable)
    print("wider cut", cut(depth_nm=110_000, street_nm=15_000))
    print("wider map", wafer(105, 150, street_nm=15_000, x0=1500, y0=2525))


if __name__ == "__main__":
    main()
