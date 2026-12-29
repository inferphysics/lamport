"""Whole sites, reticle fields and street registration. Dimensions are in um or nm."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import accumulate, product

SIDE_UM = 5732
STREET_UM = 10
EDGE_UM = 2000
PITCH_UM = SIDE_UM + STREET_UM
NX, NY = 4, 5
# One 90 um monitor strip plus a second cut at each field boundary.
EXTRA_UM = 90 + STREET_UM
RADIUS_UM = 150_000 - EDGE_UM


@dataclass(frozen=True)
class Map:
    count: int
    complete: int
    partial: int
    clearance_um: float


def wafer(extra_um: int = EXTRA_UM, margin_um: int = 100) -> Map:
    """Center a field crossing, then keep whole pitch squares in the usable disk."""
    if extra_um < 0 or not 0 <= margin_um < RADIUS_UM:
        raise ValueError("invalid street allowance or radial margin")

    # Use double distances so the half-cut at each edge is charged exactly.
    def far(i: int, n: int) -> int:
        return (abs(2 * i + 1) + 1) * PITCH_UM + abs(2 * (i // n) + 1) * extra_um

    stop = RADIUS_UM // PITCH_UM + 1
    limit = (2 * (RADIUS_UM - margin_um)) ** 2
    counts: dict[tuple[int, int], int] = {}
    outer = 0
    for i, j in product(range(-stop, stop), repeat=2):
        d2 = far(i, NX) ** 2 + far(j, NY) ** 2
        if d2 <= limit:
            outer = max(outer, d2)
            field = i // NX, j // NY
            counts[field] = counts.get(field, 0) + 1
    full = sum(n == NX * NY for n in counts.values())
    return Map(sum(counts.values()), full, len(counts) - full, RADIUS_UM - math.sqrt(outer) / 2)


@dataclass(frozen=True)
class Cut:
    common_nm: int
    rim_nm: int
    depth_nm: int

    @property
    def usable(self) -> bool:
        return self.common_nm * 10 > self.depth_nm and self.rim_nm >= 20_000


def cut(shift_nm: int = 200, error_nm: int = 300, depth_nm: int = 80_000) -> Cut:
    """Worst through-opening and seal clearance over all four bond offsets.

    Consider one axis at a time. The limiting separation is convex in the
    signed offsets, so it attains a maximum on the corners of their box.
    Each edge may move independently by error_nm. Bound inward errors for
    the opening and outward errors for the nearest seal separately.
    """
    if min(shift_nm, error_nm) < 0 or depth_nm <= 0:
        raise ValueError("invalid offset or depth")
    common = STREET_UM * 1000
    intrusion = 0
    for shifts in product((-shift_nm, shift_nm), repeat=4):
        centers = list(accumulate(shifts, initial=0))
        left = max(x - STREET_UM * 500 + error_nm for x in centers)
        right = min(x + STREET_UM * 500 - error_nm for x in centers)
        common = min(common, right - left)
        intrusion = max(intrusion, max(centers) - min(centers) + error_nm)
    return Cut(common, 24_000 - intrusion, depth_nm)


def main() -> None:
    print("field um", NX * PITCH_UM + EXTRA_UM, NY * PITCH_UM + EXTRA_UM)
    for extra in (0, 100, 150, 200):
        print("extra um", extra, wafer(extra))
    for shift in (200, 350, 400):
        c = cut(shift)
        print("shift nm", shift, c, c.usable)


if __name__ == "__main__":
    main()
