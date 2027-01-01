"""Differential data-line estimate after row sensing. Voltages V, time ns."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Pair:
    length: float = 768.0  # Keep the older width to include 60 um for bends.
    r: float = 8.44765
    c: float = 0.103962
    tap: float = 4.0
    bus: float = 0.63
    drive: float = 6000.0
    precharge: float = 4000.0
    receiver: float = 4.0
    control: float = 3.0
    # From the tap to the far register centroid, using M6 for
    # both the transverse jog and any horizontal displacement.
    jog: float = 36.0
    jr: float = 11.8796
    jc: float = 0.187426

    @property
    def cap(self) -> float:
        return (
            self.length * self.c
            + 16 * self.tap
            + self.receiver
            + 4 * self.control
            + self.jog * self.jc
        )


@lru_cache(maxsize=300)
def ladder(
    p: Pair,
    launch: int,
    sink: int,
    samples: int = 2,
    reset: bool = False,
    phase: int = 0,
    write: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One leg of the pair. Divide each block at its center. Ends insulated."""
    if (
        samples <= 0
        or samples % 2
        or not 0 <= phase < 4
        or not 0 <= launch < 16
        or not 0 <= sink < 16
        or p.jog < 0
    ):
        raise ValueError
    n = 16 * samples
    c = np.full(n + 1, p.length * p.c / n)
    c[[0, -1]] /= 2
    idx = np.arange(16) * samples + samples // 2
    c[idx] += p.tap
    reg = idx[sink]
    eq = idx[phase::4]
    c[eq] += p.control
    # Stagger four precharge taps by bit position so each block
    # services exactly one quarter of the lanes.
    # G in microsiemens and C in fF give rates in inverse ns.
    g = 1e6 * n / p.length / p.r
    diag = np.full(n + 1, 2 * g)
    diag[[0, -1]] = g
    off = np.full(n, -g)
    mat = np.diag(diag) + np.diag(off, k=1) + np.diag(off, k=-1)
    if p.jog:
        # A pi branch. The four-phase reset remains on the trunk.
        mat = np.pad(mat, (0, 1))
        h = 1e6 / (p.jog * p.jr)
        mat[reg, reg] += h
        mat[reg, -1] = mat[-1, reg] = -h
        mat[-1, -1] = h
        c[reg] += p.jog * p.jc / 2
        c = np.append(c, p.jog * p.jc / 2)
        reg = len(c) - 1
    c[reg] += p.receiver
    assert np.isclose(c.sum(), p.cap)
    if reset:
        mat[eq, eq] += 1e6 / p.precharge
    else:
        driver = reg if write else idx[launch]
        mat[driver, driver] += 1e6 / p.drive
    v = np.sqrt(c)
    rates, vec = np.linalg.eigh(mat / (v[:, None] * v[None, :]))
    assert rates.min() > 0
    return v, rates, vec


def residual(
    t: float,
    p: Pair,
    launch: int,
    sink: int,
    *,
    samples: int = 2,
    reset: bool = False,
    phase: int = 0,
    write: bool = False,
) -> np.ndarray:
    """Fraction of an initial full-scale error left at every sample."""
    v, rates, vec = ladder(p, 0 if reset else launch, sink, samples, reset, phase, write)
    return (vec @ (np.exp(-t * rates) * (vec.T @ v))) / v


def check(
    p: Pair = Pair(), *, pulse: float = 1.6875, clear: float = 1.0, samples: int = 2
) -> tuple[float, float, float]:
    """Read and write on the same wires. Scan all picks, swap ends on write.

    One leg starts with a worst full swing, the other at precharge.
    Count its worst residual twice (pessimistic on the discharging leg).
    """
    lost = rest = 0.0
    for reg in range(16):
        r = max(
            float(residual(clear, p, 0, reg, reset=True, samples=samples, phase=q).max())
            for q in range(4)
        )
        rest = max(rest, r)
        for bank in range(16):
            for write in (False, True):
                for q in range(4):
                    left = residual(
                        pulse, p, 0 if write else bank, reg, samples=samples, phase=q, write=write
                    )
                    dst = (bank if write else reg) * samples + samples // 2
                    lost = max(lost, float(left[-1 if p.jog and not write else dst]))
    return p.cap, p.bus * (1 - lost - 2 * rest), p.bus * rest


def cases() -> None:
    # Require 300 mV. Also test a slower output driver and an added load.
    q = Pair()
    for label, p in (
        ("proposed", q),
        ("straight", replace(q, length=708)),
        ("heavier straight", replace(q, length=708, tap=6, drive=8000)),
        ("M4", replace(q, r=18.0365, c=0.178475)),
        ("heavier", replace(q, tap=6)),
        ("slow", replace(q, drive=8000)),
        ("both", replace(q, tap=6, drive=8000)),
        ("trunk only", replace(q, jog=0)),
        ("both on trunk", replace(q, jog=0, tap=6, drive=8000)),
        ("5.5 fF", replace(q, tap=5.5, drive=7500)),
        ("double jog", replace(q, jog=72)),
        ("slower reset", replace(q, tap=6, drive=8000, precharge=5000)),
        ("slower reset only", replace(q, precharge=5000)),
        ("heavier receiver", replace(q, tap=6, drive=8000, receiver=8)),
        ("slower M4", replace(q, r=18.0365, c=0.178475, tap=6, drive=8000)),
        ("overload", replace(q, tap=10, drive=8000)),
        ("M6", replace(q, r=11.8796, c=0.187426)),
        ("slower M6", replace(q, r=11.8796, c=0.187426, tap=6, drive=8000)),
        ("heavier M8", replace(q, tap=14, drive=8000)),
    ):
        print(label, "fF, V at far end, V after clear", *check(p))
        ladder.cache_clear()
    print(
        "Shorter clear",
        *check(replace(q, tap=6, drive=8000, precharge=3000), pulse=2, clear=1),
    )
    for drive, clear in ((1.5, 1.1875), (1.625, 1.0625), (1.75, 0.9375), (1.6875, 0.9), (1.4, 0.8)):
        print(
            "alternate drive and clear",
            drive,
            clear,
            *check(replace(q, tap=6, drive=8000), pulse=drive, clear=clear),
            *check(replace(q, tap=6, drive=8000, jog=0), pulse=drive, clear=clear),
        )
    print("64 sections", *check(q, samples=4))


if __name__ == "__main__":
    cases()
