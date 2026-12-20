"""One server polling several models (``docs/design/cost-model.md`` s2).

A machine that holds several models serves one at a time: it switches to a model (``S_i``),
serves everything queued for it (exhaustive service), then moves to the next. Model ``i`` has
arrival rate ``lam_i`` and could sustain ``mu_i`` requests/s on the machine alone, so it keeps
the server busy a fraction ``rho_i = lam_i / mu_i``; ``rho`` is their sum.

What is exact and what is not (checked against a simulated server in
``tests/python/test_polling.py``):

* The **cycle** is ``C = S / (1 - rho)`` with ``S`` the sum of the switch times: the switches
  plus the work, which is ``rho`` of every cycle. Exact on average.
* The weighted sum of the mean waits ``sum_i rho_i W_i`` is given exactly by the pseudo-
  conservation law (Boxma and Groenendijk) for exhaustive service and fixed switch times:

      sum_i rho_i W_i = rho sum_i lam_i b_i^2 / (2 (1 - rho)) + rho S / 2
                        + S / (2 (1 - rho)) (rho^2 - sum_i rho_i^2)

  where ``b_i`` is model ``i``'s service time and ``W_i`` its wait before service starts.
* A single model's wait is not given by a closed form, but the law pins down the others:
  ``W_f`` is the law's sum less ``sum_{j != f} rho_j W_j``, divided by ``rho_f``, so a lower
  bound on every other model's wait gives an upper bound on ``W_f``. Two lower bounds:

  - ``own_j``, the wait of an M/D/1 queue (the model alone): always true, but loose, because
    it ignores the server being away. Against the simulation the bound it gives ran from 1.1x
    to 178x the simulated mean, the worst for a model that is a small share of the load.
  - ``own_j + C (1 - rho_j) / 2``: the server is away from ``j`` for a mean ``C (1 - rho_j)``
    and a request arriving then waits at least half of it. Tight: 1.0x to 2.0x the simulated
    mean in every exhaustive case, and 0.985x in one gated case, a 1.5% shortfall. It is an
    approximation to the mean rather than a proven bound, and is what sizing uses.
* The simple readings ``W <= C`` and ``W <= intervisit`` are *not* bounds: a request's wait
  has a long tail, and at high load the mean exceeded both (an early draft of this module
  used the second; the simulation caught it).

Arrivals are independent Poisson streams, service within a visit is exhaustive, and the
server does not skip an empty model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def cycle_s(switch_s: float, rho: float) -> float:
    """``S / (1 - rho)``; infinite at or past full utilisation."""
    return switch_s / (1.0 - rho) if rho < 1.0 else math.inf


def _own_wait(rho_i: float, b_i: float) -> float:
    """Mean wait of an M/D/1 queue with utilisation ``rho_i`` and service time ``b_i``."""
    return rho_i * b_i / (2.0 * (1.0 - rho_i))


def weighted_wait_sum_s(rho_i: Sequence[float], b_i: Sequence[float], switch_s: float) -> float:
    """``sum_i rho_i W_i`` under exhaustive polling (fixed switch time per visit, service
    times ``b_i`` fixed): the pseudo-conservation law. Infinite at ``rho >= 1``."""
    rho = sum(rho_i)
    if rho >= 1.0:
        return math.inf
    lam_b2 = sum(r * b for r, b in zip(rho_i, b_i, strict=True))  # lam_i b_i^2 = rho_i b_i
    quad = rho * rho - sum(r * r for r in rho_i)
    return (rho * lam_b2 / (2.0 * (1.0 - rho)) + rho * switch_s / 2.0
            + switch_s * quad / (2.0 * (1.0 - rho)))  # fmt: skip


def wait_bound_s(
    f: int, rho_i: Sequence[float], b_i: Sequence[float], switch_s: float, *, loose: bool = False
) -> float:
    """An upper estimate of model ``f``'s mean wait before service starts (its own queue and
    the wait for the server to come to it). ``loose`` uses only the always-true lower bound on
    the other models' waits, which can overstate a small model's wait by orders of magnitude."""
    if rho_i[f] <= 0.0:
        return 0.0
    rho = sum(rho_i)
    if rho >= 1.0:
        return math.inf
    c = cycle_s(switch_s, rho)
    total = weighted_wait_sum_s(rho_i, b_i, switch_s)

    def low(j: int) -> float:
        extra = 0.0 if loose else 0.5 * c * (1.0 - rho_i[j])
        return _own_wait(rho_i[j], b_i[j]) + extra

    others = sum(rho_i[j] * low(j) for j in range(len(rho_i)) if j != f)
    return max(0.0, (total - others) / rho_i[f])


def server_wait_bound_s(
    f: int, rho_i: Sequence[float], b_i: Sequence[float], switch_s: float
) -> float:
    """What a request to model ``f`` waits for the server to come to it, beyond the wait its
    own M/D/1 queue would give anyway (which the pools' queueing already counts)."""
    own = _own_wait(rho_i[f], b_i[f]) if rho_i[f] < 1.0 else math.inf
    return max(0.0, wait_bound_s(f, rho_i, b_i, switch_s) - own)
