"""11 columns per sense input, 140 levels and four interleaved check bits.

Run this file directly with Python 3.11+. These are necessary packing and
timing checks, not a routed layout. Units: um, kOhm, fF, ns and mV.
"""

from __future__ import annotations

from math import exp, floor, log, sqrt

WIDTH = 678
BAND = 187
HEIGHT = 8 * BAND
LEVELS = 140
COLUMNS = 11
ROWS = 1456
PITCH = 0.476
TAPS = 1048
DIE = (4 * WIDTH + 48) * (4 * HEIGHT + 48) / 1e6
PAYLOAD = 16 * 4 * 64 * ROWS * 2048


def place(plane, bank_pair, row, mat):
    """Select one BL. Lower and upper bank groups occupy opposite cell sides."""
    wafer = plane % 2
    arm = plane // 2
    group, pair = divmod(bank_pair, 16)
    bank, i = divmod(mat, 16)
    band, idx = divmod(i, 2)
    sense = 4 * pair + 2 * bank + idx
    z, k = divmod(row, COLUMNS)
    x = (2 * sense + arm) * COLUMNS + k
    return wafer, band, x, z, group ^ (z & 1) ^ idx


def unpack(wafer, band, x, z, side):
    team, k = divmod(x, COLUMNS)
    sense, arm = divmod(team, 2)
    pair, lane = divmod(sense, 4)
    bank, idx = divmod(lane, 2)
    row = z * COLUMNS + k
    if z >= LEVELS - 6 or row >= ROWS:
        return None
    mat = 16 * bank + 2 * band + idx
    group = side ^ idx ^ (z & 1)
    return 2 * arm + wafer, 16 * group + pair, row, mat


def source(i, g):
    """Index, consecutive physical group. Return (data or check, payload lane)."""
    if g < 64:
        return "D", 64 * i + g
    if g == 64 and i % 4 == 3:
        return "P", i // 4
    return None


def wire(w, beat):
    """Map one logical lane and beat to (mat, physical tap, parity stripe)."""
    if w < 1024:
        i, g = divmod(w, 64)
    else:
        i, g = 4 * (w - 1024) + 3, 64
    return i + 16 * (beat // 16), 16 * g + beat % 16, (g + i // 4) % 4


def check_addresses():
    # The tile and arm have no dependence on z or the parity of the bank
    # group. Factor the check over 11 radial positions and the two z parities.
    lines = set()
    for arm in range(2):
        for d in range(2):
            for k in range(COLUMNS):
                opened = set()
                for pair in range(16):
                    for m in range(32):
                        a = place(2 * arm + d, pair, k, m)
                        assert a[:3] not in lines
                        lines.add(a[:3])
                        opened.add((a[1], a[2] // (2 * COLUMNS)))
                        for group in (0, 1):
                            for z in (0, 1):
                                key = 2 * arm + d, pair + 16 * group, COLUMNS * z + k, m
                                assert unpack(*place(*key)) == key
                assert len(opened) == 8 * 64
    assert len(lines) == 2 * 8 * 64 * 2 * COLUMNS
    # Check every address at fixed mat parity, with both possible inversions.
    for idx in range(2):
        for group in range(2):
            for row in range(ROWS):
                key = 3, 15 + 16 * group, row, 30 + idx
                assert unpack(*place(*key)) == key
    assert (
        sum(unpack(0, 0, k, z, 0) is None for k in range(COLUMNS) for z in range(LEVELS))
        == LEVELS * COLUMNS - ROWS
    )
    assert ROWS <= (LEVELS - 6) * COLUMNS
    assert PAYLOAD == 12_213_813_248
    return len(lines)


def check_bursts():
    # In one selected mat the first 64 groups hold data. Its optional
    # 65th group holds one of the four parity lanes. Eight guards follow.
    wires = {}
    for t in range(32):
        stripes = [0] * 4
        for w in range(1028):
            m, tap, stripe = wire(w, t)
            assert tap < TAPS - 8 and (m, tap) not in wires
            tag = source(m % 16, tap // 16)
            assert tag == (("D", w) if w < 1024 else ("P", w - 1024))
            assert t == 16 * (m // 16) + tap % 16
            assert stripe == ((w + w // 256) % 4 if w < 1024 else w - 1024)
            wires[m, tap] = t, stripe
            stripes[stripe] += 1
        assert stripes == [257] * 4
    total = 0
    for m in range(32):
        seq = [wires.get((m, p)) for p in range(TAPS)]
        # A consecutive 64-tap window has no two live positions with
        # the same (beat, stripe). Every shorter interval nests in one.
        for start in range(TAPS - 63):
            active = [x for x in seq[start : start + 64] if x is not None]
            assert len(active) == len(set(active))
            total += 1
        assert seq[0] == seq[64]  # An undetected pair exactly 64 apart.
    assert len(wires) == 32896
    return total


def floorplan():
    """A tile covers four sense-pair positions. Decimal lengths use um."""
    tile = WIDTH / 16
    usable = BAND - 24
    body = TAPS / 10
    end = (usable - body) / 2
    left_x = tile - 4 * 2 * COLUMNS * PITCH
    assert left_x > 0
    # Each 11-column arm splits into six plus five. Each column
    # contributes one contact per side on each level at each end.
    treads = 4 * 2 * COLUMNS * 2
    feeds = 16 * LEVELS + treads
    cols = floor(tile / 0.24)
    rows = floor((end - LEVELS * 0.18) / 0.24) - 1
    assert 0.238 * treads <= tile and rows * cols >= feeds
    s = (14 / 26) ** 0.9
    shared = (165 * HEIGHT + 150 * WIDTH) * s / 128
    drivers = (16 * 2 * LEVELS + treads + 8 * COLUMNS) * 0.17
    spare_ends = 2 * end * tile - shared - drivers
    # Keep nine slots even though only one quarter of the mats use a check.
    amps = 4 * TAPS * 0.50
    io = (TAPS - 8) * (0.76 + 0.34 + 0.44 / 4)
    slot = (10.1331 + 2 * 0.4374) * 4 / 0.4 + 8 * 1.10
    spare_body = tile * body - amps - io - 9 * slot
    assert spare_ends > 0 and spare_body > 0
    return {
        "sense_pitch_margin": left_x,
        "total_end_spare": spare_ends,
        "feed_capacity": rows * cols,
        "feed_demand": feeds,
        "body_spare": spare_body,
        "site_mm2": DIE,
    }


def timing(c=4.74814, extra=0, leak=0.17336, access=106.0):
    """Linearized step response. BL first, cell through the access device."""
    bl = 0.128 * LEVELS + 1.1 * COLUMNS / 8 + 1.4 * LEVELS / 87 + extra
    margin = (520 * c - leak * 32) / (bl + c) - 2 - 80.8
    rbl = 0.0167 * LEVELS + 2.7 * COLUMNS / 8 + 40
    rwl = 19.9 * TAPS / 1024 + 40
    cwl = (94.4 + 33.2) * TAPS / 1024
    wl = log(100) * 0.001 * rwl * cwl
    share = log(100) * 0.001 * (access + rbl) * bl * c / (bl + c)
    r1 = rbl + 6
    total = 0.001 * (r1 * (bl + c) + access * c)
    product = 1e-6 * r1 * access * bl * c
    sep = sqrt(total**2 - 4 * product)
    slow, fast = (total + sep) / 2, (total - sep) / 2
    lo, hi = 0, 10 * slow
    for _ in range(60):
        t = (lo + hi) / 2
        residual = (slow * exp(-t / slow) - fast * exp(-t / fast)) / sep
        if residual > 0.01:
            lo = t
        else:
            hi = t
    scale = 2 * bl / (0.128 * 87 + 1.1)
    return {
        "bl_fF": bl,
        "margin_mV": margin,
        "restore_ns": hi,
        "cycle_ns": 2 * wl + share + hi + (1.1 + 1.8) * scale,
    }


if __name__ == "__main__":
    print("Vertical columns", check_addresses(), "burst windows", check_bursts())
    print(floorplan())
    for args in ({}, {"extra": 2}, {"c": 4}, {"access": 212.0}):
        print(args, timing(**args))
