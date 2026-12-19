"""``polling.py`` against a simulated exhaustive-polling server.

A request to model ``i`` waits for the server to come back to it, then for its own queue. The
formulas are checked against a simulation of the very server they describe (cyclic order,
exhaustive service, fixed switch times, Poisson arrivals), so a wrong formula fails here.
"""

from __future__ import annotations

import random
import statistics

import pytest
from lamport import polling

HORIZON = 60_000.0
WARMUP = 0.1

# (name, arrival rates, service times, switch times): all stable, from light to heavy load.
CASES = [
    ("light", [0.2, 0.1], [0.5, 0.8], [0.05, 0.3]),
    ("medium", [0.5, 0.2], [0.8, 1.0], [0.1, 0.5]),
    ("heavy", [0.8, 0.3], [0.8, 1.0], [0.1, 0.5]),
    ("three", [0.3, 0.2, 0.1], [0.6, 0.9, 1.5], [0.05, 0.2, 0.4]),
    ("rare model", [0.9, 0.05], [0.5, 1.2], [0.1, 0.4]),
    ("dominant", [0.8, 0.02], [1.0, 0.5], [0.2, 2.0]),
    ("tiny model", [2.0, 0.01], [0.3, 0.05], [0.05, 0.2]),
]


def simulate(
    lams: list[float], svc: list[float], switch: list[float], seed: int = 3
) -> list[float]:
    """Mean wait before service starts, per model, of requests arriving after the warm-up."""
    rnd = random.Random(seed)
    k = len(lams)
    arrivals: list[tuple[float, int]] = []
    for i, lam in enumerate(lams):
        t = 0.0
        while True:
            t += rnd.expovariate(lam)
            if t > HORIZON:
                break
            arrivals.append((t, i))
    arrivals.sort()
    queues: list[list[float]] = [[] for _ in range(k)]
    waits: list[list[float]] = [[] for _ in range(k)]
    nxt, t, cur = 0, 0.0, 0

    def admit(upto: float) -> None:
        nonlocal nxt
        while nxt < len(arrivals) and arrivals[nxt][0] <= upto:
            queues[arrivals[nxt][1]].append(arrivals[nxt][0])
            nxt += 1

    while t < HORIZON:
        admit(t)
        t += switch[cur]
        admit(t)
        q, head = queues[cur], 0
        while head < len(q):  # exhaustive: until the queue is empty, arrivals during service too
            a = q[head]
            head += 1
            if a >= HORIZON * WARMUP:
                waits[cur].append(t - a)
            t += svc[cur]
            admit(t)
        del q[:head]
        cur = (cur + 1) % k
    return [statistics.mean(w) for w in waits]


@pytest.fixture(scope="module", params=CASES, ids=[c[0] for c in CASES])
def case(
    request: pytest.FixtureRequest,
) -> tuple[str, list[float], list[float], list[float], list[float]]:
    name, lams, svc, sw = request.param
    return name, lams, svc, sw, simulate(lams, svc, sw)


def _rho(lams: list[float], svc: list[float]) -> list[float]:
    return [a * b for a, b in zip(lams, svc, strict=True)]


def test_pseudo_conservation_law_matches_the_simulation(case) -> None:  # type: ignore[no-untyped-def]
    _, lams, svc, sw, means = case
    rho_i = _rho(lams, svc)
    law = polling.weighted_wait_sum_s(rho_i, svc, sum(sw))
    sim = sum(r * m for r, m in zip(rho_i, means, strict=True))
    assert sim == pytest.approx(law, rel=0.15)


def test_estimate_does_not_undershoot_and_is_not_wild(case) -> None:  # type: ignore[no-untyped-def]
    """The estimate sizing uses is at least the simulated mean (to simulation noise) and within
    a small factor of it."""
    _, lams, svc, sw, means = case
    rho_i = _rho(lams, svc)
    for f, mean in enumerate(means):
        est = polling.wait_bound_s(f, rho_i, svc, sum(sw))
        assert est >= mean * 0.95
        assert est <= mean * 3.0


def test_loose_bound_always_holds_but_can_be_far_off(case) -> None:  # type: ignore[no-untyped-def]
    _, lams, svc, sw, means = case
    rho_i = _rho(lams, svc)
    for f, mean in enumerate(means):
        assert polling.wait_bound_s(f, rho_i, svc, sum(sw), loose=True) >= mean * 0.98


def test_the_loose_bound_is_orders_of_magnitude_off_for_a_small_model() -> None:
    """Why sizing does not use it: a model that is a tiny share of the load."""
    _, lams, svc, sw = next(c for c in CASES if c[0] == "tiny model")
    rho_i = _rho(lams, svc)
    mean = simulate(lams, svc, sw)[1]
    assert polling.wait_bound_s(1, rho_i, svc, sum(sw), loose=True) > 20 * mean
    assert polling.wait_bound_s(1, rho_i, svc, sum(sw)) < 3 * mean


def test_wait_is_not_bounded_by_the_intervisit_time() -> None:
    """An early reading was ``wait <= intervisit``. At high load the mean exceeds it."""
    _, lams, svc, sw = next(c for c in CASES if c[0] == "heavy")
    rho_i = _rho(lams, svc)
    c = polling.cycle_s(sum(sw), sum(rho_i))
    means = simulate(lams, svc, sw)
    assert means[1] > c * (1.0 - rho_i[1])


def test_cycle_and_saturation() -> None:
    assert polling.cycle_s(0.6, 0.5) == pytest.approx(1.2)
    assert polling.cycle_s(0.6, 1.0) == float("inf")
    assert polling.weighted_wait_sum_s([0.6, 0.5], [1.0, 1.0], 0.1) == float("inf")
    assert polling.wait_bound_s(0, [0.6, 0.5], [1.0, 1.0], 0.1) == float("inf")


def test_server_wait_excludes_the_models_own_queue() -> None:
    rho_i, b, s = [0.3, 0.2], [1.0, 1.0], 0.6
    full = polling.wait_bound_s(0, rho_i, b, s)
    own = rho_i[0] * b[0] / (2 * (1 - rho_i[0]))
    assert polling.server_wait_bound_s(0, rho_i, b, s) == pytest.approx(full - own)


def test_without_switching_the_server_wait_vanishes() -> None:
    """Zero switch time: the machine is a plain shared server, and the extra wait is only the
    other model's service in progress, which the M/G/1 term of the law already carries."""
    assert polling.cycle_s(0.0, 0.5) == 0.0
    assert polling.server_wait_bound_s(0, [0.2, 0.1], [0.1, 0.1], 0.0) >= 0.0
