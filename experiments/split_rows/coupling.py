"""Distributed charge sharing between the two memory decks.

Floated RC network on reads. Driven network on writes and wordline
changes. All capacitances are to AC ground. This is a circuit budget,
not a device model. See ARRAY.md for dimensions and controls.
"""

from __future__ import annotations

import math
import runpy
from pathlib import Path

import numpy as np

S = runpy.run_path(str(Path(__file__).with_name("square.py")))


class Ladder:
    """Tree of pi sections. Units kOhm, fF and ns."""

    def __init__(self, root: float):
        self.c = [root]
        self.edges: list[tuple[int, int, float]] = []

    def append(self, start: int, r: float, c: float, n: int) -> int:
        if n < 1 or r <= 0 or c < 0 or not 0 <= start < len(self.c):
            raise ValueError
        for _ in range(n):
            self.c[start] += c / (2 * n)
            self.edges.append((start, len(self.c), n / r))
            start = len(self.c)
            self.c.append(c / (2 * n))
        return start

    def decay(self, driver: float = 0) -> tuple[np.ndarray, np.ndarray]:
        c = np.sqrt(self.c)
        if min(c) <= 0 or driver < 0:
            raise ValueError
        g = np.zeros((len(c), len(c)))
        if driver:
            g[0, 0] = 1 / driver
        for i, j, conduct in self.edges:
            g[i, i] += conduct
            g[j, j] += conduct
            g[i, j] = g[j, i] = -conduct
        rates, v = np.linalg.eigh(1000 * g / np.outer(c, c))
        if not driver:
            assert abs(rates[0]) < 1e-6 and rates[1] > 0
            rates[0] = 0
        else:
            assert rates[0] > 0
        return rates, v / c[:, None]

    def times(self, target: int, driver: float = 6, error: float = 0.01) -> float:
        """Time beyond which the sum of absolute transient terms is within tolerance.

        Start with unit charge on target for read, and watch node 0.
        On a driven step start at unit voltage everywhere and watch target.
        """
        if not 0 < error < 1:
            raise ValueError
        rates, v = self.decay(driver)
        if driver:
            weights = v[target] * (self.c @ v)
            assert abs(weights.sum() - 1) < 1e-7
        else:
            weights = v[0] * v[target] * sum(self.c)
            assert abs(weights.sum()) < 1e-7 and abs(weights[0] - 1) < 1e-7
            weights, rates = weights[1:], rates[1:]
        coeff = abs(weights)
        lo, hi = 0.0, math.log(2 * coeff.sum() / error) / min(rates)
        for _ in range(50):
            mid = (lo + hi) / 2
            if coeff @ np.exp(-rates * mid) > error:
                lo = mid
            else:
                hi = mid
        return hi


def lines(
    upper: bool,
    *,
    parts: int = 8,
    drive: float = 1.0,
    line: float = 1.0,
    switch: float = 1.0,
    cw: float = 1.0,
    extra: float = 0.0,
    cell: float = S["cup"]()[0],
    word_switch: float = S["WL_PATH"],
    finger_ff: float = 1.0,
) -> tuple[float, ...]:
    if (
        parts < 1
        or min(cell, line, drive, switch, cw, word_switch) <= 0
        or min(extra, finger_ff) < 0
    ):
        raise ValueError
    s = 40 * switch
    r, c = S["word_feed"]()
    wl = Ladder(0.0)
    a = wl.append(0, r * line, c * cw, parts)
    wl.c[a] += (S["WL_SWITCHES"] - 1) * finger_ff * cw
    b = wl.append(a, word_switch * switch, finger_ff * cw, 1)
    end = wl.append(b, 19.9 * S["TAPS"] / 1024 * line, (94.4 + 33.2) * S["TAPS"] / 1024 * cw, parts)
    word = wl.times(end)

    r, c = S["post"](outside=S["elevator"]()[1])
    lands = max(S["land"](), 0.8)
    bl = Ladder(1.4 * S["LEVELS"] / 87 + extra + lands / 2)
    v = bl.append(0, r * line, c, parts)
    bl.c[v] += lands / 2
    near, far = [
        bl.append(i, 2.7 * S["SELECT"] / 8 * line, 1.1 * S["SELECT"] / 8, parts) for i in (0, v)
    ]
    # Only one selector conducts. Charge the two strap capacitances
    # independently. One feeds the cell and the other is a stub.
    hit = bl.append(far if upper else near, s, 0, 1)
    end = bl.append(hit, 0.0167 * S["LEVELS"] * line, 0.128 * S["LEVELS"], parts)
    target = bl.append(end, 1100 / (10.4 * drive), 0, 1)
    bl.c[target] = cell
    total = S["bitline"](extra=extra)
    assert math.isclose(sum(bl.c), total + cell)
    share = bl.times(target, 0)
    restore = bl.times(target)
    scaled = 2 * (1.1 + 1.8) * total / (0.128 * 87 + 1.1)
    return word, share, restore, 2 * word + share + restore + scaled


def reserve(
    *,
    loss: float = 0.0,
    supply: float = 1040,
    extra: float = 0.0,
    hold: float = 32,
    switch: float = 0.02,
    off: float = 0.5,
) -> tuple[float, ...]:
    """Charge at 99% settling. Cell loss affects capacitance only."""
    if not 0 <= loss < 1 or min(switch, hold, off) < 0 or 0.495 * supply <= 2 + 2 * S["OFFSET"]:
        raise ValueError
    cs, _, _, area = S["cup"]()
    bl = S["bitline"](extra=extra)
    # Include both arms for a full gap. Only one cell out of two
    # bitlines is active. One of two decks drives each strap.
    leak = area * 2e8 + switch
    idle = 4 * S["LEVELS"] - 1
    unselected = 2 * (2 * S["SELECT"] - 1)
    residual = (unselected * off + idle * switch) * 0.000120
    c = cs * (1 - loss)
    q = supply / 2 * c - leak * hold - residual
    drop = 2 + 2 * S["OFFSET"]
    usable = 0.99 * q / (c + bl)
    limit = (drop * bl + 0.99 * (leak * hold + residual)) / (supply * 0.495 - drop)
    return usable - drop, 1 - limit / cs, 0.99 * q / drop - c - bl


def film_energy(
    *, swing: float = 1.1, word: float = 2.2, gate: float = 0.25, extra: float = 1.0
) -> tuple[float, ...]:
    """Dynamic energy sensitivity per 2 KiB activation, in nJ.

    Conservatively put all bitline including strap and reference capacitance,
    the entire word feed and the cell on this film. Use one full CV^2
    on both BLs and the cell, even for a small-swing read. Count all
    twelve WL subselects and the selected BL gate load. Use two active
    sides for gate wiring. The output excludes non-capacitive cell loss.
    """
    if min(swing, word, gate, extra) <= 0:
        raise ValueError
    taps = S["TAPS"]
    count = 16 * taps
    c = S["cup"]()[0]
    cap = S["bitline"](extra=extra)
    bit_nj = count * (2 * cap + c) * swing**2 * 1e-6
    # One 11-column arm plus its reference per sense position. Bound by 24
    # WL lines, although only one is enabled for the selected storage side.
    lead = S["word_feed"]()[1] + (94.4 + 33.2) * taps / 1024 + S["WL_SWITCHES"]
    drive_nj = 16 * 24 * lead * word**2 * 1e-6
    # Full voltage on local selects in both arms and control lead. Allow
    # the same capacitance on every BL tap as on a local WL plus margin.
    # Include both fingers on a selected side line across the full height.
    pick_nj = 16 * 2 * (gate * (taps + 2 * S["LEVELS"]) + 2 * lead) * word**2 * 1e-6
    return bit_nj, drive_nj, pick_nj, bit_nj + drive_nj + pick_nj


def fraction(
    per_row: float,
    opened: int = 19040,
    *,
    span: int = 8795919,
    data_w: float = 8 * 2.048 * 0.88 * 1.28,
) -> tuple[float, ...]:
    """Fraction of the full stressed memory budget on the films, excluding prefetch.

    Give one physical activation to every physical bank, including on
    refresh. Use a compressed continuous trace. Charge one full reversal
    of cell + BL per transferred bit on writes, even for unmodified bits.
    """
    if min(per_row, opened, span, data_w) <= 0:
        raise ValueError
    active = 512 * opened * per_row / span
    writing = 160 * 32 * 16 * 1056 * (S["bitline"]() + S["cup"]()[0]) * 1.1**2 * 1e-6 / span
    high = data_w + (4014080 + 173696) * 7.68 / 9627485
    return active, writing, (active + writing) / high


if __name__ == "__main__":
    for settings in ({}, {"gate": 1.0}, {"word": 3.3, "extra": 3.0, "gate": 1.0}):
        energies = film_energy(**settings)
        print("line, word, select and total nJ per bank", settings, *energies)
        print("W activating, W writing, fraction at stress", *fraction(energies[-1]))
    for case in [
        {},
        {"parts": 16},
        {"drive": 0.25},
        {"line": 2.0},
        {"switch": 1.25},
        {"cw": 1.2},
        {"extra": 2.0},
        {"switch": 2.0},
        {"switch": 2.5},
        {"word_switch": 40, "finger_ff": 0},
        {"finger_ff": 2.0},
        {"drive": 0.25, "line": 1.25, "switch": 1.1, "extra": 1.0, "cw": 1.1},
        {"drive": 0.25, "line": 1.5, "switch": 1.25, "extra": 2.0, "cw": 1.2},
    ]:
        for top in (False, True):
            print(
                "upper" if top else "lower",
                str(case),
                "WL, share, restore, cycle ns",
                *(round(t, 5) for t in lines(top, **case)),
            )
    for opts in [
        {},
        {"loss": 0.04},
        {"off": 5000},
        {"loss": 0.04, "extra": 0.5, "switch": 1, "hold": 32},
        {"loss": 0.04, "extra": 0.5, "switch": 1, "hold": 16},
        {"switch": 1.0},
        {"supply": 1000},
        {"loss": 0.02, "extra": 0.5},
        {"loss": 0.05, "switch": 1.0, "extra": 1.0},
        {"loss": 0.10},
        {"extra": 2.0},
        {"switch": 1.0, "loss": 0.10},
    ]:
        print(opts, "mV, loss limit and extra fF", *reserve(**opts))
