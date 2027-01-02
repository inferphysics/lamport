"""Check the whole-unit conversion by a column sweep independent of bisection."""

from __future__ import annotations

from math import isqrt


def column_bound(w=7450, h=7150, radius=150000, step=1):
    """Upper bound by x strips in um and a sweep of vertical intervals.

    At the nearest possible x of each column in the strip, round the
    allowed farthest y outwards. Each column may pick its own x, but
    all columns must share the same y. Reflections allow half-pitch
    shifts. Use an exact event sort even when two bounds coincide.
    """
    hw, hh = w // 2, h // 2
    assert w == 2 * hw > 0 and h == 2 * hh > 0 and step > 0
    top = 0
    for x in range(0, hw, step):
        start = 0
        events = []
        for sign in (1, -1):
            first = x if sign == 1 else w - min(x + step, hw)
            for farthest_x in range(first + hw, radius + 1, w):
                l2 = radius**2 - farthest_x**2
                reach = isqrt(l2)
                reach += int(reach**2 < l2)
                if reach < hh:
                    continue
                q, a = divmod(reach - hh, h)
                # For displacement y from 0 to hh, this column fits
                # 2q + (y <= a) + (y >= h-a) whole rectangles.
                start += 2 * q + 1
                if a < hh:
                    events.append((a, 1))  # departure after equality
                if h - a <= hh:
                    events.append((h - a, -1))  # arrival at equality
        top = max(top, start)
        for _, sign in sorted(events):
            start -= sign
            top = max(top, start)
    return top


def witness(x, y, w=7450, h=7150, radius=150000):
    """Count all four corners explicitly, using integer nm."""
    w, h, r = 1000 * w, 1000 * h, 1000 * radius
    assert 0 <= x < w and 0 <= y < h
    count = 0
    for i in range(-(r // w + 2), r // w + 2):
        for j in range(-(r // h + 2), r // h + 2):
            count += all(
                (i * w + x + dx) ** 2 + (j * h + y + dy) ** 2 <= r**2
                for dx in (-w // 2, w // 2)
                for dy in (-h // 2, h // 2)
            )
    return count


if __name__ == "__main__":
    for radius, x, y in [(150000, 3261193, 202585), (148000, 116406, 4921)]:
        print(radius, witness(x, y, radius=radius), column_bound(radius=radius))
