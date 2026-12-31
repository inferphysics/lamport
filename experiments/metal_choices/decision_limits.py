"""Secondary diagnostics only. The signed decision rule lives in decision_replay."""

import argparse
from itertools import combinations_with_replacement, pairwise
from pathlib import Path
from statistics import mean, median

from choices_design import HERE, read
from decision import LAUNCHES, NEEDS, WEIGHTS, combine, evaluate
from decision_replay import launch


def balanced():
    """Three profiles containing exactly three of every caller need in total."""
    for a, b, c in combinations_with_replacement(NEEDS, 3):
        if sorted(a + b + c) == [1] * 3 + [2] * 3 + [3] * 3 + [4] * 3:
            indices = tuple(sum(p[:i]) - 1 for p in (a, b, c) for i in range(1, 5))
            yield indices


TRIPLES = tuple(balanced())


def lower(slots):
    """Certified lower bound on the worst delay for any relabeling of these clocks."""
    assert len(slots) == 16 and all(a <= b for a, b in pairwise(slots))
    cheapest = min(sum(slots[i] for i in indices) for indices in TRIPLES)
    return (3 * sum(slots) / 4 - cheapest) / 12


def details(runs):
    times, loss = evaluate(runs)
    by_template = {m: combine([clock for _, clock in rows]) for m, rows in runs.items()}
    clocks = {m: combine([by_template[t] for t in parts]) for m, parts in WEIGHTS.items()}
    bound = lower(clocks["mix"])
    worst = {m: max(v.values()) for m, v in loss.items()}
    assert worst["mix"] + 1e-8 >= bound
    # Actual caller wait at each rank. Do not subtract the counterfactual floor.
    k = [x - y for x, y in zip(times["half"], times["mix"], strict=True)]
    assert abs(mean(k) - (mean(clocks["half"]) - mean(clocks["mix"]))) < 1e-8
    return {
        "bound": bound,
        "room": worst["mix"] - bound,
        "gain": worst["half"] - worst["mix"],
        "last": clocks["half"][-1] - clocks["mix"][-1],
        "uniform": mean(k),
        **{f"k{i}": v for i, v in enumerate(k, 1)},
    }


def collect(path):
    rows = {arm: [] for arm in "RDS"}
    swaps = {arm: [] for arm in "RDS"}
    end = None
    for block, seq in enumerate(LAUNCHES, 1):
        for raw, arm in zip(read(path / f"{block:02d}.json"), seq, strict=True):
            (start, stop), runs, evidence = launch(raw, block, arm)
            assert end is None or end <= start
            end = stop
            swaps[arm].append(evidence["swap"][0])
            rows[arm].append(details(runs))

    return rows, swaps


def report(path):
    rows, swaps = collect(path)
    for arm, group in rows.items():
        print(arm, "median, third, tenth, count positive")
        for key in group[0]:
            v = sorted(r[key] for r in group)
            print(key, f"{median(v):.3f} {v[2]:.3f} {v[-3]:.3f}", sum(x > 0 for x in v))
        print(arm, "swap-out deltas", *swaps[arm])
    for label, subset in (
        ("no R swap", [j for j in range(12) if not swaps["R"][j]]),
        ("R swap", [j for j in range(12) if swaps["R"][j]]),
        ("no swap in block", [j for j in range(12) if not any(m[j] for m in swaps.values())]),
        ("first six", range(6)),
        ("last six", range(6, 12)),
    ):
        v = [rows["R"][j]["gain"] for j in subset]
        print(label, len(v), f"{median(v):.3f}" if v else "n/a", sum(x > 0 for x in v))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=HERE / "decision")
    report(ap.parse_args().archive)
