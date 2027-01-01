"""Physical budgets per four sense pairs. See ARRAY.md for source figures.

Units um, ns, fF, kOhm and mV unless labeled. Neither the placements
nor the lumped checks replace transistor and wiring extraction.
"""

from __future__ import annotations

import math
import runpy
from dataclasses import dataclass
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
L = runpy.run_path(str(HERE / "layout.py"))
B = runpy.run_path(str(HERE / "bonds.py"))

LEVELS = L["LEVELS"]
STEP = 0.180
TAPS = L["TAPS"]
TILE_X = 4 * 2 * (12 * 0.476 + 0.288)
TILE_Y = L["HEIGHT"] / 8 - L["BAY"]
ACTIVE = TAPS * 0.100
GIO = 66 * 8
CONTROL_WIDTH = 7.5
TAIL = 0.8
OFFSET = 40.4
BLSA = 0.50
DRIVE = 0.17
RX = 0.76


@dataclass(frozen=True)
class Space:
    control: float
    drivers: float
    sense: float
    io: float
    staging: float
    select: float
    ends: float
    body: float
    slack: float
    width: float


def budget(
    *,
    sa: float = BLSA,
    sw: float = DRIVE,
    io: float = RX,
    feature: float = 14.0,
    extra: float = 0.0,
    edge_scale: float = 0.90,
) -> Space:
    """One end holds the row drivers. Distribute part of shared control into the body."""
    if min(sa, sw, io, feature, edge_scale) <= 0 or extra < 0:
        raise ValueError
    assert math.isclose(B["UNIT"], TILE_X)
    assert TILE_X * 16 <= L["WIDTH"] == B["WIDTH"]
    assert (B["HEIGHT"] / 8 - L["BAY"]) == TILE_Y
    assert TAPS == 2 * GIO + 8
    scale = (feature / 26) ** edge_scale
    control = scale * (165 * L["HEIGHT"] + 150 * L["WIDTH"]) / 128
    # Four sets, two arms, two groups of six BL columns with a pair
    # of WLs each, driven at one end on all levels. Count the
    # decoded side enables as well as the bitline select controls.
    n = 4 * 2 * 2 * LEVELS
    drivers = 2 * (n + 4 * 2 * 12 * 2 + 4 * 2 * 12) * sw
    distributed = min(CONTROL_WIDTH * ACTIVE, control)
    ends = TILE_X * (TILE_Y - ACTIVE - TAIL) - drivers - (control - distributed)
    sense = 4 * TAPS * sa
    # Eight latches per I/O. Four switch equivalents per lane and
    # one precharge per four. Reserve strips for pipelined controls.
    per = io + 4 * sw + extra
    local = GIO * per + GIO // 4 * 0.88
    # Reserve nine serial groups under every tile, including those
    # with only eight. Each has two drivers and four extra receivers.
    register = (5.05926 + 2 * 0.4374) * (feature / 7) ** 2 / 0.4 + 4 * per
    stage = 9 * register
    # Eight phases, three branches, one AND per group, then 16
    # buffered page selects. Include decoded and latched inputs.
    tree = 8 * (4 * 0.17496 + 66 * 0.08748)
    control_cells = 24 * (0.2916 + 0.10206) + 16 * 0.17496
    select = (tree + control_cells) * (feature / 7) ** 2 / 0.4
    body = TILE_X * ACTIVE - sense - local - stage - distributed - select
    # At every 1.6 um slice allocate four sets of 16 sense
    # amplifiers, eight GIO circuits and two double precharge taps.
    width = TILE_X - CONTROL_WIDTH - (4 * 16 * sa + 8 * per + 2 * 0.88) / 1.6
    slack = width * 11.6 - register - select / 9
    return Space(control, drivers, sense, local, stage, select, ends, body, slack, width)


def stairs(
    step: float = STEP, feed: float = 0.240, diameter: float = 0.110
) -> tuple[int, int, float, float, float]:
    """Parallel WL straps. Check edge via fit independently of active circuitry."""
    if not 0 < diameter <= min(step, feed):
        raise ValueError
    # Keep one feed pitch in reserve. Return remaining space before that reserve.
    height = TILE_Y - ACTIVE - TAIL - LEVELS * step
    across = math.floor(TILE_X / feed)
    rows = math.floor((height - feed) / feed)
    need = 2 * 16 * (LEVELS + 18)
    if min(across, rows) <= 0:
        raise ValueError
    return (
        across * rows,
        need,
        height - math.ceil(need / across) * feed,
        LEVELS * 0.080 / diameter,
        step - diameter,
    )


def assignment(step: float = STEP, feed: float = 0.240) -> tuple[int, int, int]:
    """Map both sets of row drivers, the WL selects and the BL selects.

    A strip of six vertical BLs on each side of a pair of sets
    needs 12 (WL) and six (BL) select lines. Reserve 12 columns
    of row selects and an additional six for bitline selection.
    """
    capacity, required, *_ = stairs(step, feed)
    per = math.floor((TILE_X / 16) / feed)
    rows = math.ceil((LEVELS + 18) / per)
    tail = TILE_Y - ACTIVE - TAIL - LEVELS * step
    if capacity < required or (2 * rows + 1) * feed > tail:
        raise ValueError
    sites = set()
    stops = set()
    for d, group in product(range(2), range(16)):
        for idx in range(LEVELS + 18):
            pos = group * per + idx % per, d * rows + idx // per
            assert pos not in sites
            sites.add(pos)
        for k, side, z in product(range(6), range(2), range(LEVELS)):
            key = d, group * 12 + 2 * k + side, z
            assert key not in stops
            stops.add(key)
    assert len(sites) == required and len(stops) == 2 * 4 * 2 * 12 * 2 * LEVELS
    return len(sites), len(stops), len({i for _, i, _ in stops})


def routing(lead: float = 0.1, layers: int = 6) -> tuple[int, int, int]:
    """Conservative cut across steps for one deck and one group of six BLs.

    Count every lead crossing the narrowest cut. Add the BL selects
    and allow one blank track at both edges of each metal plane.
    """
    if lead <= 0 or layers < 1:
        raise ValueError
    width = TILE_X / 16
    tracks = math.floor(width / lead) - 2
    return tracks, layers * tracks, layers * tracks - (LEVELS + 18)


def elevator(width: float = 288.0, bore: float = 40.0, shift: float = 10.0) -> tuple[float, ...]:
    """One post per arm and tap. Distances in nm, clearance to an arm edge."""
    # Place pairs in the unused stripe, staggering every other hit.
    if width <= 0 or shift < 0 or bore <= 0 or shift >= bore:
        raise ValueError
    pos = [(width / 4 * (1 + 2 * (i % 2)), 50 + 100 * i) for i in range(TAPS)]
    spacing = min(math.dist(pos[i], pos[i + d]) for d in (1, 2) for i in range(TAPS - d))
    outer = min(width / 4, spacing / 2) - shift
    if outer <= bore / 2:
        raise ValueError
    return spacing, outer, outer - bore / 2, bore - shift


def post(
    length: float = 12.0,
    *,
    bore: float = 40.0,
    outside: float = 80.0,
    resistivity: float = 2 * (19.3 + 23.4) / 2,
    er: float = 3.9,
) -> tuple[float, float]:
    """Cylinder with a surrounding grounded shell. Length um, radii nm, rho uOhm cm."""
    if min(length, bore, er, resistivity) <= 0 or 2 * outside <= bore:
        raise ValueError
    r = 0.01 * resistivity * length / (math.pi * (0.0005 * bore) ** 2)
    c = 2 * math.pi * 8.8541878128e-3 * er * length / math.log(2 * outside / bore)
    return r / 1000, c


def land(edge: float = 90.0, gap: float = 20.0, count: int = 4) -> float:
    """Square metal landing. Charge two faces, then double for fringing."""
    if min(edge, gap, count) <= 0:
        raise ValueError
    return count * 4 * 3.9 * 8.8541878128e-6 * edge**2 / gap


def lift() -> tuple[float, float]:
    """Via and local strap. Include the unselected deck in both cases."""
    r, c = post(outside=elevator()[1])
    return r + 2.7 * 12 / 8, c + 1.1 * 12 / 8 + max(land(), 0.8)


def word_feed() -> tuple[float, float]:
    """24 um post. Then go all the way across and down the steps at M6 RC."""
    r, c = post(24, bore=110, outside=110)
    route = TILE_X / 16 + (TILE_Y - ACTIVE - TAIL)
    return r + route * 11.8796e-3, c + route * 0.187426 + land(160, count=5) + 1.1 * 12 / 8


def tracks(*, horizontal: float = 0.160, cross: float = 0.100) -> tuple[int, int, int, float]:
    """Two horizontal data layers, a phase layer and one orthogonal layer."""
    if min(horizontal, cross) <= 0:
        raise ValueError
    # Each GIO pair occupies one track per horizontal layer.
    # For each block reserve 9 x 4 x 2 orthogonal jogs to the
    # registers, plus prefetch selectors and two serial tracks per unit.
    h = math.floor(ACTIVE / horizontal + 1e-8)
    n = 9 * 4 * 2 + 16 + 2 * 8 + 2 * 9
    v = math.floor(budget().width / cross)
    # Count eight phase trunks AND eight phase branches, as well
    # as sixteen page nets and two lines per register. Cross-section below includes this
    # number even for lines which need only part of the height.
    # Maximum simultaneous differential jogs at any cross-section.
    # Add spans between the local receiver cluster center and every
    # physical port bit. All spans are in hundredths of a micrometre.
    peak = longest = 0
    for col in range(16):
        lines = [0] * 10642
        for (band, idx), wire in B["wiring"]().items():
            if band or idx % 16 != col or wire >= B["DATA"]:
                continue
            register = 580 + 1160 * (idx // 16)
            lane, group = divmod(wire, 66)
            assert lane in (0, 1)
            for b in range(4):
                tap = 160 * group + 80 * lane + 20 * b + 10
                u, z = sorted((tap, register))
                longest = max(longest, z - u)
                lines[u] += 2
                lines[z] -= 2
        a = 0
        for change in lines:
            a += change
            peak = max(peak, a)
        assert a == 0
    return h - GIO, v - n, v - peak - 16 - 2 * 8 - 2 * 9, longest / 100


def decks(
    count: int, *, width: float = 40.0, shift: float = 10.0, seam: float = 80.0
) -> tuple[int, float, float, int]:
    """Vertical opening stress, nm. Count one full lost pitch per internal seam.

    Hold the exterior height fixed. Stagger the division of the live
    films so one etch sees at most ceil(128/count) pitches. Overlap
    is one-dimensional in this check, with no fill/liner allowance.
    """
    if count < 1 or count > LEVELS or not 0 <= shift < width or seam < 0:
        raise ValueError
    lost = (count - 1) * math.ceil(seam / 80)
    usable = LEVELS - lost
    if usable <= 6:
        raise ValueError
    depth = math.ceil(LEVELS / count) * 80
    blocks = math.ceil(L["ROWS"] / (2 * (usable - 6)))
    return usable, depth / width, width if count == 1 else width - shift, blocks


def cup(
    *,
    length: float = 140.0,
    width: float = 79.0,
    height: float = 59.0,
    wall: float = 5.5,
    film: float = 7.5,
    eot: float = 0.37,
    covered: float = 0.90,
    folded: bool = True,
) -> tuple[float, float, float, float]:
    """Horizontal rectangular storage node, nm. Report fF and leakage area in cm²."""
    inside = min(width, height) - 2 * (wall + film)
    gap = min(100 - width, 80 - height) - 2 * film
    # Reserve the channel, half bitline width, transitions and slit contact.
    end = 238 - length - 40 - 20 - 2 * 15
    if min(inside, gap, end, length, wall, film, eot, covered) <= 0 or covered > 1:
        raise ValueError
    # Ignore end caps. Reduce the internal perimeter by two film
    # widths on each face for charge. Use both full perimeters plus
    # film on the outside for leakage.
    ext = 2 * (width + height)
    core = ext - 8 * wall
    area = (ext + (core - 8 * film if folded else 0)) * length
    leakage = (ext + 8 * film + (core if folded else 0)) * length
    c = 3.9 * 8.8541878128e-6 * covered * area / eot
    return c, gap, end, leakage * 1e-14


def bitline(levels: int = LEVELS, selector: int = 12, extra: float = 0.0) -> float:
    """Use the full 0.128 fF slope and extra parasitics increasing with height."""
    if min(levels, selector) <= 0 or extra < 0:
        raise ValueError
    return 0.128 * levels + 1.1 * selector / 8 + 1.4 * levels / 87 + lift()[1] + extra


def margin(
    cell: float = 4.0,
    *,
    bl: float = bitline(),
    supply: float = 1040,
    leak: float = 0.02,
    hold: float = 32,
    loss: float = 2.0,
    offset: float = OFFSET,
) -> float:
    if min(cell, bl, supply) <= 0 or min(leak, hold, loss, offset) < 0:
        raise ValueError
    return (0.5 * supply * cell - leak * hold) / (cell + bl) - loss - offset


def required(
    *,
    bl: float = bitline(),
    supply: float = 1040,
    leak: float = 0.02,
    hold: float = 32,
    loss: float = 2.0,
    offset: float = OFFSET,
) -> float:
    m = loss + offset
    if m >= supply / 2:
        raise ValueError
    return (m * bl + leak * hold) / (supply / 2 - m)


def settle(
    cell: float,
    bl: float,
    drive: float = 1.0,
    series: float = 46.1876 + lift()[0],
    *,
    driver: float = 6.0,
    share: bool = False,
    error: float = 0.01,
) -> float:
    """Exact two-pole RC check in ns. Skip near-side latch capacitance on writes.

    Line to cell through access transistor. On write use the far-end CBL,
    then the cell. For charge sharing replace the supply by the sense node
    and bound its effective capacitance by putting the full series path
    between the two capacitors. Resistance kOhm, capacitors fF.
    """
    if min(cell, bl, drive, series, driver) <= 0 or not 0 < error < 1:
        raise ValueError
    access = 1100 / (drive * 10.4)
    if share:
        return -math.log(error) * 0.001 * (access + series) * cell * bl / (cell + bl)
    # (R1 Cbl + (R1+R2) Cs) s + R1 R2 Cs Cbl s² + 1
    src = series + driver
    delay = 0.001 * (src * bl + (src + access) * cell)
    product_s = 0.000001 * src * access * cell * bl
    slow = (delay + math.sqrt(delay**2 - 4 * product_s)) / 2
    fast = product_s / slow

    def residual(t: float) -> float:
        return (slow * math.exp(-t / slow) - fast * math.exp(-t / fast)) / (slow - fast)

    lo, hi = 0.0, -2 * math.log(error / 4) * delay
    assert residual(lo) > error > residual(hi)
    for _ in range(55):
        mid = (lo + hi) * 0.5
        if residual(mid) > error:
            lo = mid
        else:
            hi = mid
    return hi


def wire(
    *,
    levels: int = LEVELS,
    cols: int = TAPS,
    line: float = 1.0,
    cw: float = 1.0,
    select: float = 1.0,
    drive: float = 1.0,
    cell: float = 4.0,
    extra: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """A lumped line test with both paths. Do not count dual-end speedup."""
    if min(levels, cols, line, cw, select, drive, cell) <= 0:
        raise ValueError
    # 2 V / 50 uA treated as a series switch. 2.7 kOhm scaled
    # to twelve bitlines may already include part of that resistance.
    switch = 40 * select
    r, c = word_feed()
    word_r = (19.9 * cols / 1024 + r) * line + switch + 6
    word_c = ((94.4 + 33.2) * cols / 1024 + c) * cw
    bl_r = (0.0167 * levels + 2.7 * 12 / 8 + lift()[0]) * line + switch
    bl_c = bitline(levels, extra=extra)
    # Times to 1%, including IV sensitivity at the storage device.
    # mV/uA is kOhm. Change this independently of the selector.
    charge = settle(cell, bl_c, drive, bl_r, share=True)
    restore = settle(cell, bl_c, drive, bl_r)
    word = math.log(100) * 0.001 * word_r * word_c
    # Twice the reference amplification and precharge scaled with bitline load.
    sense = 2 * 1.1 * bl_c / (0.128 * 87 + 1.1)
    equal = 2 * 1.8 * bl_c / (0.128 * 87 + 1.1)
    # Fresh activation, a full write-like restoration, then line fall and precharge.
    activate = word + charge + sense + restore
    close = word + equal
    return word, restore, activate, close, activate + close


def main() -> None:
    print("repeat", TILE_X, TILE_Y, "area", TILE_X * TILE_Y)
    print("under array", budget())
    for opts in (
        {"sa": 0.44},
        {"sa": 0.76},
        {"feature": 15},
        {"edge_scale": 0.7},
        {"io": 0.98},
        {"extra": 0.17},
        {"sw": 0.20},
    ):
        z = budget(**opts)
        print(opts, "end, body, register slack", z.ends, z.body, z.slack)
    print("feed sites, needed, clearance, aspect, step relief", stairs())
    print("drives, taps, X positions", assignment())
    print("stair tracks", routing())
    print(
        "post window",
        elevator(),
        "kOhm, fF",
        post(outside=elevator()[1]),
        "with landing and strap",
        lift(),
    )
    print("word feed", word_feed())
    print("track slacks and furthest jog", tracks())
    for width in (40, 60, 80):
        for count in (1, 2, 3, 4):
            print(
                "nm, decks, levels, aspect, overlap nm, blocks",
                width,
                count,
                *decks(count, width=width),
            )
    cs, _, _, side = cup()
    leak = 0.02 + side * 2e8
    print("fF, gap, end, cm2, fA", *cup(), leak)
    print("strict bitline fF", bitline())
    for eot, film in ((0.41, 6.5), (0.37, 8.7), (0.37, 7.5)):
        for size in (78, 79, 80):
            cap, gap, _, leak_area = cup(width=size, height=size - 20, film=film, eot=eot)
            print(
                "film, width, fF, plate nm, mV",
                film,
                size,
                cap,
                gap,
                margin(cap, offset=2 * OFFSET, leak=0.02 + 2e8 * leak_area),
            )
    for c in (cs, 4.0, 3.55, cup(folded=False)[0]):
        for opts in (
            {"leak": leak},
            {"leak": 1 + side * 2e8},
            {"leak": leak, "bl": bitline(extra=2.0)},
            {"leak": leak, "supply": 1000},
        ):
            print(
                c,
                opts,
                "mV",
                margin(c, **opts),
                margin(c, offset=2 * OFFSET, **opts),
                "fF at double",
                required(offset=2 * OFFSET, **opts),
            )
    for opts2 in (
        {},
        {"cell": cs},
        {"cell": cs, "drive": 0.5},
        {"cell": cs, "drive": 0.25},
        {"cw": 1.5},
        {"select": 2.0},
        {"line": 2.0},
        {"cell": cs, "line": 2.0, "extra": 2.0},
    ):
        print(opts2, "WL restore ACT close total ns", wire(**opts2))


if __name__ == "__main__":
    main()
