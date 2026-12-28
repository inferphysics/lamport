"""Pre-specified summaries. Restart blocks, not individual requests, are replication units."""

import math
import random
from statistics import geometric_mean, mean, median

from clocked import COUNTERS, DURATIONS
from design import CLOCK, CLOSED, OUTPUT, PROMPT, SHORT, C, clock_seed, digest, offsets, prompts
from lamport import bench
from replay_sums import comparison_matches, summary_matches


def percentile(values, q):
    return sorted(values)[math.ceil(q * len(values)) - 1]


def clock_summary(data, block, pattern):
    seed = clock_seed(block)
    assert data["seed"] == seed and data["pattern"] == pattern
    assert data["prompt_sha256"] == digest(prompts(seed, C + CLOCK))
    assert len(data["warm"]) == C
    for row in data["warm"]:
        assert row["error"] is None and row["generated"] == row["output_tokens"] == OUTPUT
        assert row["prompt_tokens"] == PROMPT
    before, after = data["before"], data["after"]
    assert set(before) == set(after) == COUNTERS
    delta = {k: after[k] - v for k, v in before.items()}
    assert all(math.isfinite(v) and v >= 0 for v in delta.values())
    assert before["request_success_total"] == C
    assert delta["request_success_total"] == CLOCK
    assert delta["generation_tokens_total"] == CLOCK * OUTPUT
    assert delta["prompt_tokens_total"] == CLOCK * PROMPT
    assert all(delta[k + "_seconds_count"] == CLOCK for k in DURATIONS)
    lag, text, dispatch, completed, tpot = [], [], [], [], []
    ordered, previous = True, -1
    for target, row in zip(offsets(pattern), data["rows"], strict=True):
        start, sent, first, end, p, o, reason, done = row
        assert (p, o, reason, done) == (PROMPT, OUTPUT, "length", True)
        assert target <= start <= sent <= first <= end
        ordered &= sent > previous
        previous = sent
        lag.append((sent - target) / 1000)
        text.append((first - target) / 1000)
        dispatch.append((first - sent) / 1000)
        completed.append((end - target) / 1000)
        tpot.append((end - first) / (1000 * (OUTPUT - 1)))
    ok = sum(t <= 500 and e <= 2000 for t, e in zip(text, completed, strict=True))
    return {
        "ttft_ms": mean(text),
        "p95_ms": percentile(text, 0.95),
        "from_send_ms": mean(dispatch),
        "tpot_ms": mean(tpot),
        "e2e_ms": mean(completed),
        "good_pct": 100 * ok / CLOCK,
        "lag95_ms": percentile(lag, 0.95),
        "max_lag_ms": max(lag),
        "qualified": ordered
        and max(lag) < SHORT / 1000
        and percentile(lag, 0.95) <= 5
        and delta["prefix_cache_hits_total"] == delta["num_preemptions_total"] == 0,
        "cache_hits": delta["prefix_cache_hits_total"],
        "preemptions": delta["num_preemptions_total"],
        **{key + "_ms": delta[key + "_seconds_sum"] * 1000 / CLOCK for key in DURATIONS},
    }


def interaction(cells, measure):
    """(Plan - Default) bunched minus (Plan - Default) spread."""
    a, b, c, d = (cells[k][measure] for k in "ABCD")
    return (d - c) - (b - a)


def sign_interval(values):
    """Two-sided 96.14% sign interval for a median of 12 independent continuous draws."""
    assert len(values) == 12
    x = sorted(values)
    return x[2], x[-3]


def assess(blocks, shams):
    values = [interaction(row, "ttft_ms") for row in blocks]
    lo, hi = sign_interval(values)
    valid = all(cell["qualified"] for row in blocks + shams for cell in row.values())
    controls = [interaction(row, "ttft_ms") for row in shams]
    clean = max(map(abs, controls)) < 100
    direction = "unresolved"
    if clean and valid and (lo > 100 or hi < -100):
        direction = "larger cost in bursts" if lo > 100 else "smaller cost in bursts"
    return {
        "median_ms": median(values),
        "sign_interval_ms": [lo, hi],
        "all_qualified": valid,
        "sham_ms": controls,
        "direction": direction,
    }


def closed_ratio(data, order, *, recorded_on_312=False):
    """Recreate stock comparison. Also check rates directly from total tokens / makespan."""
    d, p = data["baseline"], data["plan"]
    for arm in (d, p):
        rows = [bench.Record(**r) for r in arm["records"]]
        assert len(rows) == CLOSED and arm["concurrency"] == arm["warmup"] == C
        assert all(
            r.ok
            and r.prompt_tokens == PROMPT
            and r.output_tokens == r.generated == OUTPUT
            and r.start_s <= r.first_s <= r.end_s
            for r in rows
        )
        if recorded_on_312:
            summary_matches(arm["summary"], rows)
        else:
            assert arm["summary"] == bench.summarise(rows)
    if recorded_on_312:
        comparison_matches(data["comparison"], d, p)
    else:
        assert data["comparison"] == bench.compare(d, p)
    assert not data["comparison"]["warnings"]
    m = data["comparison"]["metrics"]["output_tok_s"]
    ratio, (lo, hi) = m["ratio"], m["ci95"]
    assert math.isclose(
        ratio, p["summary"]["output_tok_s"] / d["summary"]["output_tok_s"], rel_tol=1e-10
    )
    if order == "PD":
        return 1 / ratio, 1 / hi, 1 / lo
    assert order in ("DD", "DP")
    return ratio, lo, hi


def balanced(pairs):
    """Percentile interval resampling whole launch pairs within each order, 20,000 draws."""
    strata = [[x for o, x in pairs if o == arm] for arm in ("DP", "PD")]
    assert all(len(v) == 4 for v in strata)
    rng = random.Random(321603)
    samples = [
        geometric_mean(rng.choice(row) for row in strata for _ in row) for _ in range(20_000)
    ]
    return (
        geometric_mean(strata[0] + strata[1]),
        percentile(samples, 0.025),
        percentile(samples, 0.975),
    )
