"""Reconstruct pair-level contrasts. All diagnostic latencies are in milliseconds."""

import itertools
from math import exp, log
from statistics import mean, median

from design import CELLS
from lamport import bench
from server import check


def bootstrap(dp, pd):
    """Full empirical distribution, preserving the four pairs in each order."""

    def sums(seq):
        logs = list(map(log, seq))
        return [sum(draw) for draw in itertools.product(logs, repeat=len(logs))]

    check(len(dp) == len(pd) == 4, "balanced pairs")
    draws = [exp((a + b) / 8) for a, b in itertools.product(sums(dp), sums(pd))]
    return (
        exp(mean(map(log, dp + pd))),
        bench.percentile(draws, 2.5),
        bench.percentile(draws, 97.5),
    )


def effects(cells):
    """Compute each launch's matched intervention effects before comparing arms."""
    out = {}
    for cell in CELLS:
        on = cells[cell.label, True]
        off = cells[cell.label, False]
        out[cell.label] = {
            **on,
            "drain_cost": on["drain"] - off["drain"],
            "stall_cost": on["stall"] - off["stall"],
        }
    return out


def paired(a, b):
    """Launch B minus A. Caller canonicalizes D and P even for PD."""
    rows = {}
    for k, left in a.items():
        rows[k] = {name: b[k][name] - v for name, v in left.items()}
    return rows


def contrasts(diff, metric):
    early = diff["8-early"][metric]
    return {
        "step": early - diff["7-early"][metric],
        "late": diff["8-late"][metric] - diff["7-late"][metric],
        "split": diff["8-split"][metric] - diff["7-split"][metric],
        "spare": diff["7-early"][metric] - diff["6-early"][metric],
        "relief": early - diff["8-split"][metric],
        "age": early - diff["8-late"][metric],
        "matched": diff["8-split"][metric] - diff["8-late"][metric],
    }


def forecast(step_ms):
    predictions = {}
    for c in CELLS:
        lengths = c.outputs(1)
        scale = step_ms if c.n == 8 else 0.0
        predictions[c.label] = {
            "first": (min(lengths) - c.trigger) * scale,
            "mean": (mean(lengths) - c.trigger) * scale,
            "zero": 0.0,
        }
    return predictions


def errors(launch, predictions):
    """Average absolute error across the three saturated cells of one P launch."""
    keys = [cell.label for cell in CELLS if cell.n == 8]
    return {
        rule: mean(abs(launch[k]["queue"] - predictions[k][rule]) for k in keys)
        for rule in ("first", "mean", "zero")
    }


def summary(xs):
    """A compact distribution summary across launch pairs, never across tokens."""
    return (median(xs), min(xs), max(xs), sum(x > 0 for x in xs))


def fmt(xs):
    mid, lo, hi, pos = summary(xs)
    return f"{mid:+.3f} [{lo:+.3f}, {hi:+.3f}] positive {pos}/{len(xs)}"


def report(pairs, predictions):
    """pairs: (order, ratio, default cells, planned or second control cells)."""
    ratios = {o: [r for order, r, _, _ in pairs if order == o] for o in ("DP", "PD", "DD")}
    print("pair geometric mean and 95% interval:", *bootstrap(ratios["DP"], ratios["PD"]))
    for order, xs in ratios.items():
        print(order, "geometric mean", exp(mean(map(log, xs))), "ratios", *xs)
    actual = [(o, a, b, paired(a, b)) for o, _, a, b in pairs if o != "DD"]
    null = [paired(a, b) for o, _, a, b in pairs if o == "DD"]
    print("cell medians in ms: default, plan, paired delta with range and positive count")
    for c in CELLS:
        k = c.label
        print(k)
        for m in ("ttft", "queue", "first", "service", "finish", "drain_cost", "stall_cost"):
            d = median(a[k][m] for _, a, _, _ in actual)
            p = median(b[k][m] for _, _, b, _ in actual)
            print(f"  {m:<12} {d:9.3f} {p:9.3f}", fmt([x[k][m] for _, _, _, x in actual]))
        if c.n == 8:
            print(
                "  queue minus residual on P",
                fmt([b[k]["queue"] - b[k]["residual"] for _, _, b, _ in actual]),
            )
    for m in ("ttft", "queue", "drain_cost", "stall_cost"):
        real = [contrasts(x, m) for _, _, _, x in actual]
        controls = [contrasts(x, m) for x in null]
        print("contrasts for", m)
        for k in real[0]:
            print(" ", k, fmt([r[k] for r in real]), "DD", *(round(r[k], 3) for r in controls))
        for order in ("DP", "PD"):
            print(
                " ",
                order,
                "step",
                fmt([contrasts(x, m)["step"] for o, _, _, x in actual if o == order]),
            )
        print("  step by real pair", *(round(r["step"], 3) for r in real))
    print("mean absolute error by P launch, saturated cells")
    rows = [errors(b, predictions) for _, _, b, _ in actual]
    for rule in rows[0]:
        print(rule, fmt([row[rule] for row in rows]), "overall", mean(row[rule] for row in rows))
