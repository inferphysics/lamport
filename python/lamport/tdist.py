"""Student's t distribution: the CDF and its quantile, for confidence bounds at any level.

``lamport calibrate fit`` stores 95% intervals built with the table in the Rust core
(``calibrate.rs``: exact to 30 degrees of freedom, 1.960 beyond). :func:`t975` mirrors that table
so a stored interval converts back to its standard error exactly; :func:`quantile` then gives the
bound at another level. The CDF uses the regularized incomplete beta function (continued
fraction, modified Lentz), accurate to about 1e-12 for the levels used here.
"""

from __future__ import annotations

import math

_T975 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
    2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
    2.052, 2.048, 2.045, 2.042,
)  # fmt: skip


def t975(df: int) -> float:
    """The 97.5% quantile exactly as the Rust core's calibration fit uses it."""
    if df <= 0:
        return math.inf
    return _T975[df - 1] if df <= len(_T975) else 1.960


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        for num in (m * (b - m) * x / ((a + m2 - 1) * (a + m2)),
                    -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1))):  # fmt: skip
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x)
          + b * math.log1p(-x))  # fmt: skip
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln) * _betacf(b, a, 1.0 - x) / b


def cdf(t: float, df: float) -> float:
    """``P(T <= t)`` for Student's t with ``df`` > 0 degrees of freedom."""
    if not df > 0:
        raise ValueError("degrees of freedom must be > 0")
    tail = 0.5 * _betai(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def quantile(p: float, df: float) -> float:
    """The ``t`` with ``P(T <= t) = p`` (bisection on the CDF, to double precision)."""
    if not 0.0 < p < 1.0:
        raise ValueError("the level must be strictly between 0 and 1")
    if p < 0.5:
        return -quantile(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while cdf(hi, df) < p:
        lo, hi = hi, hi * 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return hi
