"""Repair units compatible with the interleave in #455, and yield limits."""

from __future__ import annotations

import math
from collections.abc import Iterable

from experiments.plane_balance.economics import full_test
from experiments.plane_balance.layout import Layout


def routes(groups: int, spares: int, failed: Iterable[int]) -> list[int] | None:
    """Replace a whole group even for one fault. Exclude bad spares."""
    bad = set(failed)
    if not bad.issubset(range(groups + spares)):
        raise ValueError("group outside mat")
    if len(bad) > spares:
        return None
    spare = iter(i for i in range(groups, groups + spares) if i not in bad)
    return [next(spare) if i in bad else i for i in range(groups)]


def wordlines(site: Layout, failed: Iterable[int]) -> list[int] | None:
    """Use one map along a horizontal strip, including both halves of a shared row.

    Indices start at the first non-dummy wordline. A failure in any of
    the 32 horizontal mats affects that entire strip. The trigger is
    compared before local selection and refresh uses the very same map.
    """
    bad = set(failed)
    if not bad.issubset(range(site.lines + site.row_spares)):
        raise ValueError("wordline outside strip")
    groups = routes(site.lines // 4, site.row_spares // 4, (j // 4 for j in bad))
    if groups is None:
        return None
    return [4 * g + offset for g in groups for offset in range(4)]


def windows(site: Layout, length: int = 16, dummy: int = 4) -> tuple[int, int]:
    """Worst case for locality. Activate every primary AND every spare on one side."""
    if length < 1 or dummy < 0:
        raise ValueError("invalid window")
    # Each side serves the same 1036 wires at different times. Assign two sets
    # of 32 data beat groups per mat, and a check group on the first 12.
    row: list[int | None] = []
    for mat in range(16):
        groups = 64 + (mat < 12) + site.spares // 16
        for _ in range(groups):
            row.extend(tap ^ (mat % 2) for tap in range(16))
        row.extend([None] * dummy)
    n = max(0, len(row) + 1 - length)
    conflicts = 0
    for start in range(n):
        live = [b for b in row[start : start + length] if b is not None]
        conflicts += len(set(live)) < len(live)
    return n, conflicts


def margin(site: Layout, reference: float, *, nominal: float | None = None) -> float:
    """Fractional loss of good stacks at which the card ties the reference price."""
    package = 8 * site.area * 0.025253
    if reference <= package:
        raise ValueError("price must cover packaging")
    if nominal is None:
        nominal = full_test(site).card
    return 1 - (nominal - package) / (reference - package)


def loss(site: Layout, rate: float, *, rows: bool = False) -> float:
    """Relative loss on moving from two repair groups to one per domain.

    At fixed independent Poisson demand u, the ratio of good fractions per
    domain is (1 + u)/(1 + u + u²/2). Hold all other yield factors constant.
    """
    if rate < 0:
        raise ValueError("negative fault rate")
    domains = site.planes * 4 * site.vertical * (1 if rows else 32)
    return -math.expm1(-domains * math.log1p(0.5 * rate**2 / (1 + rate)))


def crossover(
    site: Layout, reference: float, *, rows: bool = False, nominal: float | None = None
) -> float:
    """Poisson demand per domain at which the area saving disappears."""
    limit = margin(site, reference, nominal=nominal)
    lo, hi = 0.0, 1.0
    if not loss(site, lo, rows=rows) < limit < loss(site, hi, rows=rows):
        raise ValueError("no crossover in [0, 1]")
    for _ in range(60):
        mid = (lo + hi) / 2
        if loss(site, mid, rows=rows) < limit:
            lo = mid
        else:
            hi = mid
    return hi
