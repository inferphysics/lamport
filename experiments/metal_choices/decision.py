"""Four callers share a queue before anyone declares how many choices they need."""

from itertools import combinations_with_replacement
from pathlib import Path
from statistics import mean

from order_design import ORDERS, STAIR_MS
from order_design import requests as base

# Six launch orders twice, four Williams square rows per server after warm-up.
LAUNCHES = ("DSR", "RDS", "SRD", "SDR", "DRS", "RSD", "DRS", "SDR", "RSD", "DSR", "SRD", "RDS")
RULES = {
    "pair": "AABB CCDD AABB CCDD",
    "full": "AAAA BBBB CCCC DDDD",
    "split": "AABC DDDD AABC BBCC",
    "fixed": "AABC BBBC AACC DDDD",
}
# Mean over equiprobable queue positions. Share the mixture across all callers in a wave.
WEIGHTS = {
    "half": ("pair", "full"),
    "mix": ("split", "split", "full"),
}
NEEDS = tuple(combinations_with_replacement(range(1, 5), 4))


def where(block, arm):
    return Path("decision-raw") / f"{block:02d}-{arm}.json"


def schedule(block):
    assert 1 <= block <= len(LAUNCHES)
    for rep in range(-1, 4):
        for i in ORDERS[(rep + block) % 4]:
            yield rep, tuple(RULES)[int(i)]


def requests(block, rep, method):
    # Disjoint IDs. Keep the rotating assignment of physical prompt to role A-D.
    rows = base(1000 + block, rep, "full")
    stacks = {label: iter(rows[i * 4 : (i + 1) * 4]) for i, label in enumerate("ABCD")}
    return [next(stacks[c]) for c in RULES[method].replace(" ", "")]


def finishes(groups, times):
    """Per caller and choice rank, plus the same sixteen terminal times in order."""
    rows = [[] for _ in range(4)]
    for g, t in zip(groups, times, strict=True):
        rows[g].append(t)
    assert all(len(r) == 4 for r in rows)
    return [sorted(r) for r in rows], sorted(t for row in rows for t in row)


def combine(vectors):
    return [mean(col) for col in zip(*vectors, strict=True)]


def delay(means, slots, needs):
    """Expected average delay over the best assignment of those finish times."""
    known = 0
    count = 0
    for k in sorted(needs):
        count += k
        known += slots[count - 1]
    return (sum(means[k - 1] for k in needs) - known) / 4


def evaluate(runs, *, shared=False):
    """Average over rotated roles, replicates and strategy draws before maximizing."""
    assert runs.keys() == RULES.keys()
    means = {m: combine([combine(rows) for rows, _ in v]) for m, v in runs.items()}
    slots = {m: combine([clock for _, clock in v]) for m, v in runs.items()}
    pooled = combine(list(slots.values()))
    for k, items in WEIGHTS.items():
        means[k] = combine([means[m] for m in items])
        slots[k] = combine([slots[m] for m in items])
    losses = {
        m: {need: delay(eta, pooled if shared else slots[m], need) for need in NEEDS}
        for m, eta in means.items()
    }
    return means, losses


def forecast(clocks=STAIR_MS):
    """Only prior runs determine the numerical prediction."""
    times = [t for t in clocks for _ in range(4)]
    data = {}
    for method, rule in RULES.items():
        labels = rule.replace(" ", "")
        data[method] = [finishes(["ABCD".index(c) for c in labels], times)]
    return evaluate(data)
