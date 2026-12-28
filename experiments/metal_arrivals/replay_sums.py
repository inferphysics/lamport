"""Verify saved 3.12 aggregates using an older Python without changing the benchmark."""

import math
import random
import sys

from lamport import bench


def _accurate_mean(values):
    return math.fsum(values) / len(values)


def _check_native(native, exact, n):
    # Positive summands. Allow two n-term reductions, division and interpolation
    # in the old interpreter only. The archived numbers must match fsum exactly.
    bound = (2 * n + 16) * (sys.float_info.epsilon / 2)
    assert math.isclose(native, exact, rel_tol=bound / (1 - bound), abs_tol=0.0)


def summary_matches(saved, rows):
    live = bench.summarise(rows)
    if sys.version_info[:2] < (3, 12):
        accurate = _accurate_mean([r.tpot_s for r in rows])
        _check_native(live["tpot_s"]["mean"], accurate, len(rows))
        live = {**live, "tpot_s": {**live["tpot_s"], "mean": accurate}}
    assert saved == live


def comparison_matches(saved, first, second):
    live = bench.compare(first, second)
    if sys.version_info[:2] < (3, 12):
        # Only the first two metrics reduce by mean. Reuse the stock bootstrap
        # draw order on a new RNG, without modifying live, the input or bench.
        rng = random.Random(0)
        a, b = (bench._records(arm) for arm in (first, second))
        metrics = live["metrics"].copy()
        for key, xs, ys in (
            ("output_tok_s", bench._windows(a), bench._windows(b)),
            ("tpot_mean_s", [r.tpot_s for r in a], [r.tpot_s for r in b]),
        ):
            ratio, lo, hi = bench._ratio_ci(xs, ys, _accurate_mean, rng)
            precise = {
                "baseline": _accurate_mean(xs),
                "plan": _accurate_mean(ys),
                "ratio": ratio,
                "ci95": [lo, hi],
            }
            observed = metrics[key]
            for field in ("baseline", "plan", "ratio"):
                _check_native(observed[field], precise[field], len(xs))
            for v, w in zip(observed["ci95"], precise["ci95"], strict=True):
                _check_native(v, w, len(xs))
            metrics[key] = {**observed, **precise}
        live = {**live, "metrics": metrics}
    assert saved == live
