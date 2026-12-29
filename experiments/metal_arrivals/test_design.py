"""Offline checks, including failures that should invalidate or qualify a result."""

import json
import math
from collections import Counter
from dataclasses import asdict
from itertools import pairwise, permutations

import pytest
from analysis import assess, balanced, clock_summary, closed_ratio, interaction, sign_interval
from clocked import COUNTERS, DURATIONS, parse_metrics, payload
from design import (
    CLOCK,
    CLOSED,
    HERE,
    LONG,
    OUTPUT,
    PAIRS,
    PROMPT,
    SHAMS,
    SHORT,
    C,
    blocks,
    clock_seed,
    digest,
    manifest,
    offsets,
    prompts,
)
from fit import clock_wait, one_tier
from lamport import bench
from witness import MARKS, validate_log


def test_design():
    assert json.loads((HERE / "schedule.json").read_text()) == json.loads(json.dumps(manifest()))
    assert PAIRS[0] == "DP" and Counter(PAIRS) == {"DP": 4, "PD": 4, "DD": 2}
    rows = [row for k, row in enumerate(blocks()) if k not in SHAMS]
    assert len(rows) == 12
    for col in zip(*rows, strict=True):
        assert Counter(col) == dict.fromkeys("ABCD", 3)
    assert Counter(p for row in rows for p in pairwise(row)) == dict.fromkeys(
        permutations("ABCD", 2), 3
    )
    for pattern in "SB":
        ts = offsets(pattern)
        assert ts[0] == 0 and len(ts) == 96 and ts[-1] == 32_490_000
        assert Counter(b - a for a, b in pairwise(ts)) == {SHORT: 72, LONG: 23}
    assert offsets("B") != offsets("S")
    for row in manifest()["clock"]:
        ids = prompts(row["seed"], C + CLOCK)
        assert len({tuple(q[:16]) for q in ids}) == C + CLOCK
        assert all(len(q) == 128 for q in ids)


def test_service():
    assert clock_wait([0] * 4, 1) == 0
    assert clock_wait([0] * 9, 1) == 6 / 9
    assert clock_wait([t / 1e6 for t in offsets("S")], 1) == 0
    assert clock_wait([t / 1e6 for t in offsets("B")], 1) > 0
    assert json.loads(payload([1]))["max_tokens"] == OUTPUT


def test_tier_guard():
    spec = {
        "name": "m4-pro-16",
        "device": {"tiers": [{"name": "unified", "kind": "lpddr", "uses": ["weights", "kv"]}]},
    }
    assert one_tier(spec)["name"] == "unified"
    spec["device"]["tiers"] *= 2
    with pytest.raises(ValueError):
        one_tier(spec)


def test_gpu_guard():
    proof = {
        "matches": list(MARKS),
        "loaded": True,
        "post_200": 100,
        "errors": 0,
        "args": {"max_num_seqs": 4},
    }
    validate_log(proof, "P", 100)
    with pytest.raises(AssertionError):
        validate_log(proof, "D", 100)
    proof["matches"].pop(0)
    with pytest.raises(AssertionError):
        validate_log(proof, "P", 100)


def test_counter_filter():
    text = [
        f'vllm:{k}{{finished_reason="length",model_name="Qwen3-0.6B-Base"}} 5.0'
        for k in sorted(COUNTERS)
    ]
    text.append(
        'vllm:request_success_total{finished_reason="stop",model_name="Qwen3-0.6B-Base"} 19'
    )
    assert parse_metrics("\n".join(text)) == dict.fromkeys(COUNTERS, 5)
    with pytest.raises(AssertionError):
        parse_metrics("\n".join(text[:-2]))
    with pytest.raises(AssertionError):
        parse_metrics("\n".join([*text, text[0]]))


def fixture():
    seed = clock_seed(1)
    before = dict.fromkeys(COUNTERS, 0)
    before["request_success_total"] = C
    after = before.copy()
    for key in DURATIONS:
        after[key + "_seconds_count"] = CLOCK
    after.update(
        request_success_total=C + CLOCK,
        prompt_tokens_total=CLOCK * PROMPT,
        generation_tokens_total=CLOCK * OUTPUT,
    )
    return {
        "seed": seed,
        "pattern": "S",
        "prompt_sha256": digest(prompts(seed, C + CLOCK)),
        "warm": [
            {"error": None, "generated": OUTPUT, "output_tokens": OUTPUT, "prompt_tokens": PROMPT}
        ]
        * C,
        "before": before,
        "after": after,
        "rows": [
            [t, t + 100, t + 100_000, t + 1_000_000, PROMPT, OUTPUT, "length", True]
            for t in offsets("S")
        ],
    }


def test_record_qualification():
    data = fixture()
    s = clock_summary(data, 1, "S")
    assert s["ttft_ms"] == 100 and s["good_pct"] == 100 and s["qualified"]
    data["rows"][1][1] += 20_000
    assert not clock_summary(data, 1, "S")["qualified"]
    data["rows"][1][5] -= 1
    with pytest.raises(AssertionError):
        clock_summary(data, 1, "S")


@pytest.mark.parametrize(
    "field",
    [
        "request_success_total",
        "prompt_tokens_total",
        "generation_tokens_total",
        "request_queue_time_seconds_count",
    ],
)
def test_counters(field):
    data = fixture()
    data["after"][field] -= 1
    with pytest.raises(AssertionError):
        clock_summary(data, 1, "S")


def test_disrupted_stream():
    data = fixture()
    data["after"]["prefix_cache_hits_total"] = 16
    assert not clock_summary(data, 1, "S")["qualified"]
    with pytest.raises(AssertionError):
        clock_summary(data, 2, "S")
    data["rows"].pop()
    with pytest.raises(ValueError):
        clock_summary(data, 1, "S")


def test_negative_control():
    def case(delta):
        return {
            k: {"ttft_ms": v, "qualified": True}
            for k, v in zip("ABCD", [100, 110, 200, 210 + delta], strict=True)
        }

    assert interaction(case(155), "ttft_ms") == 155
    rows = [case(155)] * 12
    assert assess(rows, [case(1), case(1)])["direction"] == "larger cost in bursts"
    assert assess(rows, [case(1), case(101)])["direction"] == "unresolved"
    assert sign_interval(list(range(12))) == (2, 9)
    assert 1 - 2 * sum(math.comb(12, k) for k in range(3)) / 4096 == 0.96142578125


def test_reversed_pair():
    def arm(scale):
        records = [
            bench.Record(PROMPT, OUTPUT, i * scale, (i + 0.1) * scale, (i + 1) * scale, OUTPUT)
            for i in range(CLOSED)
        ]
        return {
            "concurrency": C,
            "warmup": C,
            "summary": bench.summarise(records),
            "records": list(map(asdict, records)),
        }

    d, p = arm(1), arm(2)
    result = {"baseline": d, "plan": p, "comparison": bench.compare(d, p)}
    from collect import reversed_slots

    swapped = reversed_slots(result)
    restored = reversed_slots(swapped, result["comparison"])
    assert json.dumps(restored, indent=2) == json.dumps(result, indent=2)
    assert closed_ratio(swapped, "PD")[0] == pytest.approx(0.5)
    base, lo, hi = closed_ratio(result, "DP")
    assert base == pytest.approx(0.5)
    assert closed_ratio(result, "PD") == pytest.approx((2, 1 / hi, 1 / lo))
    pairs = [("DP", 2), ("PD", 0.5), ("DD", 42)] * 4
    assert balanced(pairs) == pytest.approx((1, 1, 1))
    result["comparison"]["warnings"].append("bad data")
    with pytest.raises(AssertionError):
        closed_ratio(result, "DP")
