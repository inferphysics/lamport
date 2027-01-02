"""Convert a DDR5 production cost per unit to a wafer proxy.

No die yield, extra streets or edge exclusion deducted for the main conversion.
See README.md for sources and the comparison with a full-disk proration.
"""

from __future__ import annotations

from math import isqrt
from typing import NamedTuple


class Tile(NamedTuple):
    x0: int
    x1: int
    y0: int
    y1: int

    def children(self):
        if self.x1 - self.x0 >= self.y1 - self.y0:
            mid = (self.x0 + self.x1) // 2
            return self._replace(x1=mid), self._replace(x0=mid)
        mid = (self.y0 + self.y1) // 2
        return self._replace(y1=mid), self._replace(y0=mid)


def possible(width: int, height: int, radius: int, tile: Tile) -> int:
    """Bound any continuous translation of the grid inside this closed tile.

    Bring each rectangle as close to centre as its two shift intervals
    permit. Count every rectangle attainable somewhere in the tile, even
    if those minima require different shifts. At a singleton this counts
    the actual complete dies at one translation.
    """
    x0, x1, y0, y1 = tile
    hw, hh = width // 2, height // 2
    assert width == hw * 2 > 0 and height == hh * 2 > 0
    assert 0 <= x0 <= x1 <= hw and 0 <= y0 <= y1 <= hh
    limit = radius // height + 1
    count = 0
    for j in range(-limit, limit + 1):
        # Minimum attainable farthest-corner distance along y.
        y = max(0, j * height + y0, -j * height - y1) + hh
        if y > radius:
            continue
        # isqrt is exact for this comparison since the minimum attainable
        # x distance of a column to zero also has an integer coordinate.
        dx = isqrt(radius * radius - y * y) - hw
        if dx < 0:
            continue
        # Count i for which [i*w+x0, i*w+x1] touches [-dx, dx].
        count += (dx - x0) // width + (dx + x1) // width + 1
    return count


def maximum(width: int = 7450, height: int = 7150, radius: int = 150000):
    """Return a witness and an upper bound. Inputs in um, offsets in nm.

    Translation by a pitch does not change the grid. Reflection about each
    diameter reduces the search to 0..half pitch. An unresolved interval
    contributes its upper bound, not an assumed feasible count.
    """
    w, h, r = width * 1000, height * 1000, radius * 1000
    assert w > 0 and h > 0 and r > 0
    stack = [Tile(0, w // 2, 0, h // 2)]
    found, upper, point = 0, 0, (0, 0)
    while stack:
        tile = stack.pop()
        count = possible(w, h, r, tile)
        if count <= found:
            continue
        x = (tile.x0 + tile.x1) // 2
        y = (tile.y0 + tile.y1) // 2
        n = possible(w, h, r, Tile(x, x, y, y))
        if n > found:
            found, point = n, (x, y)
        if count > found:
            if max(tile.x1 - tile.x0, tile.y1 - tile.y0) <= 1:
                upper = max(count, upper)
            else:
                stack.extend(tile.children())
    return found, max(found, upper), point


def proxy(sites, unit=2.00, multiplier=2.0):
    return sites * unit * multiplier


if __name__ == "__main__":
    for radius in (150000, 148000):
        feasible, high, offset = maximum(radius=radius)
        print(
            f"R={radius} um, {feasible} sites at {offset} nm, bound {high}, "
            f"wafer proxy at bound USD {proxy(high):,.2f}"
        )
