"""Necessary conditions for a memory plane with staggered 24 nm capacitors.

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
BIT, WORD = L["X"], L["Y"]
ROWS = L["PHYSICAL"]
GAPS = L["pitch_budget"]()
assert BIT == 0.021 and WORD == 0.024 and ROWS == 736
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


def budget(
    *, node: float = 12, lines: int = 65, swell: float = 1.0, x: int = 0, duplicate: bool = False
) -> Tile:
    """Fold word drivers out of the sense region. One pair per half width."""
    if node <= 0 or lines < 8 or swell <= 0:
        raise ValueError((node, lines, swell))
    cols = L["mat_lines"](x) + L["REPAIR"] + L["DUMMY"]
    assert cols % 4 == ROWS % 8 == 0
    # Allocate one horizontal gap and one full vertical gap per interior repeat.
    w, h = cols * BIT + GAPS[0], ROWS * WORD + GAPS[1]
    scale = (node / 26) ** 0.9
    # Transfer the 47:41 nm BL:WL aspect at F = 16 nm to the reference
    # strips at this node. Widen the perpendicular dimension if the new
    # pitch would reduce circuit area. Also allow two WL pitches per
    # additional data line over eight, and the over-mat height floor.
    bl = max(1.0, 0.047 * node / 16 / BIT)
    wl = max(1.0, 0.041 * node / 16 / WORD)
    base = 11 * scale * bl * swell
    sense = max(base * 1.26, base + (lines - 8) * 2 * WORD)
    space = h - sense
    per_fold = math.floor(space / (8 * WORD))
    if per_fold <= 0:
        raise ValueError("no word driver fits")
    folds = math.ceil((ROWS // 8) / per_fold)
    drive = 5 * scale * wl * swell * folds
    free = (w - drive) * space
    # Reserve the two outside half rows for the extra set of drivers.
    # Two sides, two row strips. Each column decoder spans its own side.
    # As a control charge the full port width to each column decoder.
    span = L["WIDTH"] if duplicate else L["WIDTH"] / 2
    dec = 2 * scale * (82.5 * L["HEIGHT"] + 150 * span)
    return Tile(sense, folds, drive, free, dec / (L["NX"] * (L["NY"] - 1)))


def spacing(bit: float = BIT * 1000, word: float = WORD * 1000, shift: float = 6) -> float:
    """Minimum storage-node spacing in nm. Adjacent columns shift in opposite directions."""
    if min(bit, word) <= 0 or not 0 <= shift <= word / 2:
        raise ValueError((bit, word, shift))
    # Same column, next column in either of the two closest rows, or the
    # next column of the same parity. All other displacements are longer.
    offset = min(2 * shift, word - 2 * shift)
    return min(word, math.hypot(bit, offset), 2 * bit)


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
        spacing() - diameter - 2 * film,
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

    def stripe(n: int, gap: float, pitch: float) -> bool:
        step = round(pitch * 1000)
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

    if stripe(cols, GAPS[1], BIT) and stripe(ROWS, GAPS[0], WORD):
        return cols, ROWS
    return None


def tracks(*, pitch_nm: int = 96, data: int = 65) -> tuple[int, int]:
    """Free track count for two independent directions, no bend or blockage model."""
    if pitch_nm <= 0 or data < 64:
        raise ValueError((pitch_nm, data))
    # One plane-local 16:1 select and differential data on the narrowest
    # mat. One differential interface and its controls across the port.
    vertical = math.floor(1044 * round(1000 * BIT) / pitch_nm)
    horizontal = math.floor(L["HEIGHT"] * 1000 / (2 * pitch_nm))
    return vertical - 2 * data - 16, horizontal - 2 * L["WIRE"] - 36


def cylinder(planar: float, diameter: float = 11, film: float = 5) -> float:
    """Uniform-dielectric sensitivity with a coaxial instead of flat field."""
    if min(planar, diameter, film) <= 0:
        raise ValueError((planar, diameter, film))
    ratio = 2 * film / diameter
    return planar * ratio / math.log1p(ratio)


def radial(
    planar: float, *, bulk_k: float, eot: float = 0.30, diameter: float = 11, film: float = 5
) -> float:
    """Put all excess series EOT at the inner surface of a uniform cylindrical film."""
    if min(eot, bulk_k, diameter, film, planar) <= 0:
        raise ValueError
    bulk = 3.9 * film / bulk_k
    if bulk > eot:
        raise ValueError("bulk EOT already exceeds target")
    shape = cylinder(1.0, diameter, film)
    return planar * eot / (eot - bulk + bulk / shape)


def narrow(
    *,
    eot: float = 0.30,
    diameter: float = 11,
    bulk_k: float = 93,
    pitch: float = BIT,
    supply_mv: float = 1040,
    offset: float = 2 * OFFSET,
    multiplier: float = 1.0,
) -> tuple[float, float, float, float]:
    """Charge the full bitline for inverse spacing, and the outer area for leakage."""
    if min(pitch, multiplier) <= 0:
        raise ValueError
    flat, free, side = pillar(diameter=diameter, height=100 * diameter, eot=eot)
    c = radial(flat, bulk_k=bulk_k, eot=eot, diameter=diameter)
    outer = side * (diameter + 2 * 5) / diameter
    leak = 1 + outer * 2e8
    load = CBL * 0.024 / pitch
    mv = margin(c, load, leak_fa=leak, supply_mv=supply_mv, offset=offset, loss=LOSS * multiplier)
    return c, free, leak, mv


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
            pickup(n, pitch_nm=84, depth=2),
            pickup(n, pitch_nm=85, depth=2),
        )
    for p in (96, 100, 112, 126, 127, 160, 192):
        print(
            "pitch nm, local BL and WL, trunk tracks left",
            p,
            pickup(1060, pitch_nm=p),
            tracks(pitch_nm=p),
        )
    for node, lines, swell in ((10, 65, 1), (12, 65, 1), (12, 65, 1.1), (13, 65, 1), (12, 130, 1)):
        t = budget(node=node, lines=lines, swell=swell, x=15)
        print("narrow tile", node, lines, swell, t, "remaining um2", t.remaining)
    print("duplicate column spans, remaining", budget(x=15, duplicate=True).remaining)
    print("BL, WL pitch and capacitor spacing in nm", BIT * 1000, WORD * 1000, spacing())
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
    print("narrow BL fF", CBL * 0.024 / BIT)
    for d in (11, 11.5):
        for k, eot in (
            (math.inf, 0.30),
            (150, 0.30),
            (93, 0.30),
            (65, 0.30),
            (93, 0.32),
            (93, 0.34),
        ):
            cs, free, current, mv = narrow(diameter=d, bulk_k=k, eot=eot)
            print(
                "diameter, k, EOT",
                d,
                k,
                eot,
                "C, gap, leak, mV at 1.04V",
                cs,
                free,
                current,
                mv,
                "with reference offset",
                narrow(diameter=d, bulk_k=k, eot=eot, offset=OFFSET)[3],
            )
    print("mV controls, 1.00 V, loss +10%", narrow(supply_mv=1000)[3], narrow(multiplier=1.1)[3])
    for r, cap in ((1, 1), (2, 1.25), (3, 1.5)):
        delay = wire(resistance=r, capacitance=cap)
        print(
            "R,C,ns", r, cap, delay, "other ns at 120 ns with 0.5 uA", 120 - delay - write(c, 0.5)
        )
    print("full swing in 10 ns requires average uA", 1.1 * c / 10)


if __name__ == "__main__":
    main()
