"""Necessary conditions for a 24 nm square-pitch memory plane.

This is a set of size, signal and timing budgets, not a device simulation.
See ARRAY.md for the references and for exactly what is being transferred.
Lengths in um unless marked, capacitance in fF, time in ns, currents as named.
"""

from __future__ import annotations

import math
import runpy
from dataclasses import dataclass
from pathlib import Path

L = runpy.run_path(str(Path(__file__).with_name("layout.py")))
PITCH = L["X"]
ROWS = L["PHYSICAL"]
GAPS = L["pitch_budget"]()
assert L["Y"] == PITCH == 0.024 and ROWS == 736
assert L["NX"] == 32 and L["NY"] == 65


@dataclass(frozen=True)
class Tile:
    """Under one repeat of sensing circuitry and the space to its next neighbor."""

    sensing: float
    folds: int
    drives: float
    available: float
    decoders: float

    @property
    def remaining(self) -> float:
        return self.available - self.decoders


def budget(*, node: float = 12, lines: int = 65, swell: float = 1.0, x: int = 0) -> Tile:
    """Fold word drivers out of the sense region. Bill two decoder pairs per port."""
    if node <= 0 or lines < 8 or swell <= 0:
        raise ValueError((node, lines, swell))
    cols = L["mat_lines"](x) + L["REPAIR"] + L["DUMMY"]
    assert cols % 4 == ROWS % 8 == 0
    # Allocate one horizontal gap and one full vertical gap per interior repeat.
    w, h = cols * PITCH + GAPS[0], ROWS * PITCH + GAPS[1]
    scale = (node / 26) ** 0.9
    # Transfer the 47:41 nm BL:WL aspect at F = 16 nm to the reference
    # strips at this node. Widen the perpendicular dimension if the new
    # pitch would reduce circuit area. Also allow two WL pitches per
    # additional data line over eight, and the over-mat height floor.
    bl = max(1.0, 0.047 * node / 16 / PITCH)
    wl = max(1.0, 0.041 * node / 16 / PITCH)
    base = 11 * scale * bl * swell
    sense = max(base * 1.26, base + (lines - 8) * 2 * PITCH)
    space = h - sense
    per_fold = math.floor(space / (8 * PITCH))
    if per_fold <= 0:
        raise ValueError("no word driver fits")
    folds = math.ceil((ROWS // 8) / per_fold)
    drive = 5 * scale * wl * swell * folds
    free = (w - drive) * space
    # Reserve the two outside half rows for the extra set of drivers.
    # No discount
    # for the corners or for migration of global control to logic.
    dec = 2 * scale * (82.5 * L["HEIGHT"] + 150 * L["WIDTH"])
    return Tile(sense, folds, drive, free, dec / (L["NX"] * (L["NY"] - 1)))


def pillar(
    diameter: float = 11,
    height: float = 1100,
    eot: float = 0.30,
    film: float = 5,
    used: float = 0.90,
) -> tuple[float, float, float]:
    """Cylinder exterior only. Dimensions here in nm. Return fF, gap nm and area cm2."""
    if min(diameter, height, eot, film, used) <= 0 or used > 1:
        raise ValueError((diameter, height, eot, film, used))
    area = math.pi * diameter * height
    # Use the planar EOT formula on the inner circumference. Remove
    # inactive height from C but bill the full sidewall for leakage.
    return (
        3.9 * 8.8541878128e-6 * used * area / eot,
        PITCH * 1000 - diameter - 2 * film,
        area * 1e-14,
    )


BL = 11.56  # Half-shield, Lee et al., Table 5
SWING = 132.5
HALF_V = 550  # mV
LOSS = 71.5 + (SWING - 71.5 - 45.97)
OFFSET = 40.4  # mV, their 3-sigma reference
CS = BL * SWING / (HALF_V - SWING)
CBL = BL * ROWS / 1280 + 3.3 * (12 / 26) ** 0.7


def margin(
    cs: float,
    bl: float,
    *,
    hold_ms: float = 32,
    leak_fa: float = 1,
    loss: float = LOSS,
    offset: float = OFFSET,
    supply_mv: float = 2 * HALF_V,
) -> float:
    """Remaining mV after both transferred loss and extra constant leakage."""
    if min(cs, bl, supply_mv) <= 0 or min(hold_ms, leak_fa, loss, offset) < 0:
        raise ValueError((cs, bl, hold_ms, leak_fa))
    return (supply_mv / 2 * cs - hold_ms * leak_fa) / (cs + bl) - loss - offset


def ceiling(cs: float, hold_ms: float, leak_fa: float, offset: float = OFFSET) -> float:
    """Largest total bitline capacitance at zero margin, in fF."""
    return (HALF_V * cs - hold_ms * leak_fa) / (LOSS + offset) - cs


def wire(*, resistance: float = 1, capacitance: float = 1, cols: int = 1060) -> float:
    """Proxy for serial WL and BL settling to within 1%, in ns."""
    if min(resistance, capacitance, cols) <= 0:
        raise ValueError((resistance, capacitance, cols))
    # Lump each full line. kΩ x fF = ps. Scale both R and C with cell count.
    wl = 81.2 * 30.0 * (cols / 1024) ** 2
    bl = 49.6 * 25.0 * (ROWS / 1280) ** 2
    return math.log(100) * resistance * capacitance * (wl + bl) / 1000


def write(cs: float, ua: float) -> float:
    """Minimum time given average cell current for a full 1.1 V change."""
    if min(cs, ua) <= 0:
        raise ValueError((cs, ua))
    return cs * 1.1 / ua


def pickup(cols: int, *, pitch_nm: int = 112, depth: int = 3) -> tuple[int, int] | None:
    """Local contact spacing in nm, with one track set on each side of a band.

    Each wordline is driven from one end, alternating left and right.
    An interior band has half its pickups on either side. At an outside
    edge the unused set is reserved. Leave all intersections empty.
    """
    if cols not in (1044, 1060) or pitch_nm <= 0 or depth < 1:
        raise ValueError((cols, pitch_nm, depth))
    step = round(PITCH * 1000)

    def stripe(n: int, gap: float) -> bool:
        if 2 * depth * pitch_nm > 1000 * gap:
            return False
        # One line per position. Adjacent tracks are pitch_nm apart.
        # Check separation of consecutive centers on each track.
        rightmost: dict[int, int] = {}
        for k in range(n):
            track = depth * (k % 2) + (k // 2) % depth
            a = k * step
            if track in rightmost and a - rightmost[track] < pitch_nm:
                return False
            rightmost[track] = a
        return True

    if stripe(cols, GAPS[1]) and stripe(ROWS, GAPS[0]):
        return cols, ROWS
    return None


def tracks(*, pitch_nm: int = 96, data: int = 65) -> tuple[int, int]:
    """Free track count for two independent directions, no bend or blockage model."""
    if pitch_nm <= 0 or data < 64:
        raise ValueError((pitch_nm, data))
    # One plane-local 16:1 select and differential data on the narrowest
    # mat. One differential interface and its controls across the port.
    vertical = math.floor(1044 * round(1000 * PITCH) / pitch_nm)
    horizontal = math.floor(L["HEIGHT"] * 1000 / (2 * pitch_nm))
    return vertical - 2 * data - 16, horizontal - 2 * L["WIRE"] - 36


def cylinder(planar: float, diameter: float = 11, film: float = 5) -> float:
    """Uniform-dielectric sensitivity with a coaxial instead of flat field."""
    if min(planar, diameter, film) <= 0:
        raise ValueError((planar, diameter, film))
    ratio = 2 * film / diameter
    return planar * ratio / math.log1p(ratio)


def required(hold_ms: float, leak_fa: float, bl: float, offset: float = OFFSET) -> float:
    """Minimum C for a specified voltage offset, assuming constant leakage."""
    if min(hold_ms, leak_fa, bl, offset) < 0 or offset + LOSS >= HALF_V:
        raise ValueError((hold_ms, leak_fa, bl, offset))
    target = LOSS + offset
    return (hold_ms * leak_fa + bl * target) / (HALF_V - target)


def main() -> None:
    for n in (1044, 1060):
        print(
            "contacts with two tracks per side",
            n,
            pickup(n, pitch_nm=96, depth=2),
            pickup(n, pitch_nm=97, depth=2),
        )
    for p in (96, 100, 112, 116, 117, 160, 192):
        print(
            "pitch nm, local BL and WL, trunk tracks left",
            p,
            pickup(1060, pitch_nm=p),
            tracks(pitch_nm=p),
        )
    for node, lines, swell in ((10, 65, 1), (12, 65, 1), (12, 65, 1.1), (13, 65, 1), (12, 130, 1)):
        t = budget(node=node, lines=lines, swell=swell, x=15)
        print("narrow tile", node, lines, swell, t, "remaining um2", t.remaining)
    print("Lee equivalent Cs, recalculated 3-sigma margin", CS, margin(CS, BL, hold_ms=0))
    print("shorter line with extra SA load fF", CBL)
    c, gap, area = pillar()
    leak = 1 + area * 2e-7 * 1e15
    print("target C fF, free gap nm, leakage fA", c, gap, leak)
    print("uniform coaxial alternative fF", cylinder(c))
    for b in (CBL, CBL + 1, BL):
        for m in (16, 32):
            print(
                "BL, ms",
                b,
                m,
                "C needed at 3x and 6x",
                required(m, leak, b),
                required(m, leak, b, 2 * OFFSET),
            )
    for height, eot in ((1100, 0.30), (1100, 0.35), (1100, 0.41), (880, 0.30), (660, 0.30)):
        cs = pillar(height=height, eot=eot)[0]
        for ms in (16, 20, 32):
            print(
                "nm, EOT, ms",
                height,
                eot,
                ms,
                "fF",
                cs,
                "max BL",
                ceiling(cs, ms, leak),
                "mV at short/full",
                *(margin(cs, b, hold_ms=ms, leak_fa=leak) for b in (CBL, BL)),
            )
    for sigmas in (3, 6):
        for b in (CBL, CBL + 1, BL):
            offset = OFFSET * sigmas / 3
            print(
                "offset multiplier, CBL",
                sigmas / 3,
                b,
                "mV nominal and lower V",
                *(margin(c, b, offset=offset, leak_fa=leak, supply_mv=v) for v in (1100, 1000)),
            )
    for r, cap in ((1, 1), (2, 1.25), (3, 1.5)):
        delay = wire(resistance=r, capacitance=cap)
        print(
            "R,C,ns", r, cap, delay, "other ns at 120 ns with 0.5 uA", 120 - delay - write(c, 0.5)
        )
    print("full swing in 10 ns requires average uA", 1.1 * c / 10)


if __name__ == "__main__":
    main()
