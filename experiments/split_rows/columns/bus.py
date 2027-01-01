"""Differential data-line estimate after row sensing. Voltages V, time ns."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Pair:
    length: float = 738.0
    r: float = 11.8796
    c: float = 0.187426
    tap: float = 4.0
    bus: float = 0.63
    drive: float = 6000.0
    precharge: float = 6000.0
    receiver: float = 4.0
    control: float = 2.0

    @property
    def cap(self) -> float:
        return self.length * self.c + 16 * self.tap + self.receiver + 4 * self.control


@lru_cache(maxsize=300)
def ladder(
    p: Pair, launch: int, sink: int, samples: int = 2, reset: bool = False, phase: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One leg of the pair. Divide each block at its center. Ends insulated."""
    if (
        samples <= 0
        or samples % 2
        or not 0 <= phase < 4
        or not 0 <= launch < 16
        or not 0 <= sink < 16
    ):
        raise ValueError
    n = 16 * samples
    c = np.full(n + 1, p.length * p.c / n)
    c[[0, -1]] /= 2
    idx = np.arange(16) * samples + samples // 2
    c[idx] += p.tap
    c[idx[sink]] += p.receiver
    eq = idx[phase::4]
    c[eq] += p.control
    assert np.isclose(c.sum(), p.cap)
    # Stagger four precharge taps by bit position so each block
    # services exactly one quarter of the lanes.
    # G in microsiemens and C in fF give rates in inverse ns.
    g = 1e6 * n / p.length / p.r
    diag = np.full(n + 1, 2 * g)
    diag[[0, -1]] = g
    if reset:
        diag[eq] += 1e6 / p.precharge
    else:
        diag[idx[launch]] += 1e6 / p.drive
    off = np.full(n, -g)
    mat = np.diag(diag) + np.diag(off, k=1) + np.diag(off, k=-1)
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
) -> np.ndarray:
    """Fraction of an initial full-scale error left at every sample."""
    v, rates, vec = ladder(p, 0 if reset else launch, sink, samples, reset, phase)
    return (vec @ (np.exp(-t * rates) * (vec.T @ v))) / v


def check(
    p: Pair = Pair(), *, pulse: float = 2.5, clear: float = 3.0, samples: int = 2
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
            for src, dst in ((reg, bank), (bank, reg)):
                for q in range(4):
                    left = residual(pulse, p, src, reg, samples=samples, phase=q)
                    lost = max(lost, float(left[dst * samples + samples // 2]))
    return p.cap, p.bus * (1 - lost - 2 * rest), p.bus * rest


def cases() -> None:
    # Require 300 mV. Also test a slower output driver and an added load.
    q = Pair()
    for label, p in (
        ("proposed", q),
        ("M4", replace(q, r=18.0365, c=0.178475)),
        ("heavier", replace(q, tap=6)),
        ("slow", replace(q, drive=8000)),
        ("both", replace(q, tap=6, drive=8000)),
        ("slower M4", replace(q, r=18.0365, c=0.178475, tap=6, drive=8000)),
        ("overload", replace(q, tap=10, drive=8000)),
        ("M8", replace(q, r=8.44765, c=0.103962)),
    ):
        print(label, "fF, V at far end, V after clear", *check(p))
        ladder.cache_clear()
    print(
        "Guard time withdrawn",
        *check(replace(q, tap=6, drive=8000, precharge=3000), pulse=2, clear=1),
    )
    print("64 sections", *check(q, samples=4))


if __name__ == "__main__":
    cases()
