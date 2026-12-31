"""CPU checks of the allocation bound, mixture, queue and decision rule."""

from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, permutations
from statistics import mean

import pytest
from decision import (
    LAUNCHES,
    NEEDS,
    RULES,
    combine,
    delay,
    evaluate,
    finishes,
    forecast,
    requests,
    schedule,
)
from decision_replay import assigned, passed
from order_design import requests as prior

SLOTS = [i // 4 + 1 for i in range(16)]


def test_count_vectors_and_guarantees():
    # Every fixed writer order in the ideal model is a sorted list of four histories.
    options = list(combinations_with_replacement(range(1, 5), 4))
    counts = Counter()
    for shapes in combinations_with_replacement(options, 4):
        if sorted(t for s in shapes for t in s) == SLOTS:
            counts[tuple(map(sum, zip(*shapes, strict=True)))] += 1
    assert len(counts) == 61 and sum(counts.values()) == 465
    assert len(NEEDS) == 35
    witness = ((1, 1, 2, 3), (1, 3, 4, 4), (2, 2, 3, 4))
    values = []
    for q in counts:
        means = [Fraction(n, 4) for n in q]
        assert mean(delay(means, SLOTS, k) for k in witness) == Fraction(11, 12)
        values.append(max(delay(means, SLOTS, k) for k in NEEDS))
    assert min(values) == Fraction(15, 16)
    _, losses = forecast(tuple(Fraction(i) for i in range(1, 5)))
    assert {k: max(v.values()) for k, v in losses.items()} == {
        "pair": Fraction(5, 4),
        "full": Fraction(3, 2),
        "fixed": Fraction(15, 16),
        "split": 1,
        "mix": Fraction(11, 12),
        "half": 1,
    }
    for v in [losses["pair"], losses["full"]]:
        assert (v[1, 1, 2, 4] + v[1, 3, 4, 4]) / 2 == 1
    assert (
        sum(
            delay([Fraction(i) for i in range(1, 5)], SLOTS, k)
            for k in ((1, 1, 2, 4), (1, 3, 4, 4))
        )
        == 2
    )


def test_known_limits_for_uneven_slots():
    slots = [i * i + 2 * i for i in range(16)]
    for k in NEEDS:

        def optimum(counts):
            return mean(slots[sum(counts[: j + 1]) - 1] for j in range(4))

        assert -delay([0] * 4, slots, k) == min(map(optimum, permutations(k)))


def test_mixing_before_maximizing():
    means, loss = forecast()
    assert max(loss["half"].values()) - max(loss["mix"].values()) == pytest.approx(61.17579167)
    assert (
        max(loss["mix"].values())
        < (max(loss["full"].values()) + 2 * max(loss["split"].values())) / 3
    )
    assert means["mix"][0] < means["half"][0] and means["mix"][1] > means["half"][1]


def test_rotation_and_binding():
    assert Counter(LAUNCHES) == Counter("".join(p) for p in permutations("RDS") for _ in range(2))
    seen = set()
    for b in range(1, 13):
        plan = list(schedule(b))
        assert len(plan) == 20
        for rep in range(-1, 4):
            cells = [m for i, m in plan if i == rep]
            assert set(cells) == set(RULES) and len(cells) == 4
            batches = [requests(b, rep, m) for m in cells]
            assert all(sorted(t) == sorted(batches[0]) for t in batches)
            seeds = {x[-1] for x in batches[0]}
            assert len(seeds) == 16 and not seeds & seen
            seen.update(seeds)
            assert not seeds & {x[-1] for x in prior(b, rep, "full")}
        for m, rule in RULES.items():
            assert sorted([i % 4 for i, (_, label) in enumerate(plan[4:]) if label == m]) == list(
                range(4)
            )
            rotations = [[row[0] for row in requests(b, r, m)] for r in range(4)]
            for i, c in enumerate(rule.replace(" ", "")):
                assert sorted(ids[i] for ids in rotations) == list(range(4))
                ids = rotations[0]
                assert ids[i] == ids[rule.replace(" ", "").index(c)]


def test_finish_order():
    # Write order is not finish order.
    labels = [0, 1, 2, 3] * 4
    clocks = list(range(16, 0, -1))
    calls, slots = finishes(labels, clocks)
    assert calls[0] == [4, 8, 12, 16] and slots == list(range(1, 17))
    with pytest.raises(AssertionError):
        finishes([0] * 16, clocks)
    with pytest.raises(ValueError):
        finishes(labels, clocks[:-1])


def test_assignment_sensitivity():
    data = {
        m: [finishes([b[0] for b in requests(1, r, m)], SLOTS) for r in range(4)] for m in RULES
    }
    means, loss = evaluate(data)
    assert all(sum(v) == pytest.approx(10) for v in means.values())
    assert assigned(data) == pytest.approx({m: max(v.values()) for m, v in loss.items()})
    data["full"] = [data["full"][0]] * 4
    assert assigned(data)["full"] >= max(loss["full"].values())
    assert combine([[4] * 4, [0] * 4]) == [2] * 4


def test_boundary():
    controls = {"D": [0] * 12, "S": [-2] * 12}
    assert passed([31] * 10 + [0, 0], controls)
    assert not passed([31] * 9 + [0] * 3, controls)
    assert not passed([30] * 12, controls)
    assert not passed([31] * 12, {**controls, "D": [30] * 12})
