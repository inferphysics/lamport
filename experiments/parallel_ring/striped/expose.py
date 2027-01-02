"""Construct a shot-by-shot witness for the gross die count. Distances in nm."""

from math import floor, pi, sqrt


def expose(*, margin=90_000, edge=2_000_000, street=12_500, monitor=90_000):
    # Rotate the die. The origin lies at an intersection of two streets,
    # including the monitor band. Each field adds one street and the band.
    x_pitch = 6_032_000 + street
    y_pitch = 2_760_000 + street
    extra = monitor + street
    assert extra % 2 == 0
    field_x, field_y = 4 * x_pitch, 11 * y_pitch + extra
    assert field_x <= 26_000_000 and field_y <= 33_000_000
    radius = 150_000_000 - edge
    used = set()
    full = partial = farthest = 0
    for a in range(-7, 7):
        for b in range(-6, 6):
            count = 0
            for i in range(4):
                for j in range(11):
                    x = a * field_x + i * x_pitch
                    y = b * field_y + extra // 2 + j * y_pitch
                    # Include the full half-street on all four sides.
                    d2 = max(u * u + v * v for u in (x, x + x_pitch) for v in (y, y + y_pitch))
                    if d2 <= (radius - margin) ** 2:
                        assert (x, y) not in used
                        used.add((x, y))
                        farthest = max(d2, farthest)
                        count += 1
            if count == 44:
                full += 1
            elif count:
                partial += 1
    assert 7 * field_x > radius and 6 * field_y > radius
    assert {(-x - x_pitch, -y - y_pitch) for x, y in used} == used
    ratio = radius / (sqrt(6_032_000 * 2_760_000) + street)
    return {
        "field_um": (field_x / 1000, field_y / 1000),
        "full": full,
        "partial": partial,
        "sites": len(used),
        "clearance_um": (radius - sqrt(farthest)) / 1000,
        "priced": floor(pi * ratio * (ratio - sqrt(2))),
    }


def cut():
    # Opposing 200 nm errors on two consecutive joins, both polarities.
    from itertools import product

    gaps, rims = [], []
    for da, db in product((-200, 200), repeat=2):
        offsets = (0, da, da + db)
        gaps.append(12_500 - 600 - max(offsets) + min(offsets))
        rims.append(24_000 - 300 - max(map(abs, offsets)))
    assert 105_000 / min(gaps) < 10
    return min(gaps), min(rims), 105_000 - 30_000 - 2 * (7_000 + 140 * 80)


if __name__ == "__main__":
    for changes in ({}, {"margin": 150_000}, {"street": 15_000}, {"edge": 3_000_000}):
        print(changes, expose(**changes))
    print("Opening, rim and remaining depth in nm", cut())
