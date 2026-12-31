"""Run on CPU with pytest experiments/metal_choices, with no model or server."""

import itertools
import json
from collections import Counter

import pytest
from choice_analysis import check_metrics, effects, followup, launch, spread, summarise_calls, waves
from choice_engine import validate, verify_backend
from choice_fit import make_corpus
from choice_pairs import verify_pair
from choice_replay import TRAINING
from choice_waves import COUNTERS, consume, fingerprint, parse_metrics, where
from choices_design import (
    HERE,
    MODEL,
    ORDERS,
    OUTPUT,
    PAIRS,
    PROMPT,
    SHAMS,
    SHAPES,
    prompts,
    read,
    schedule,
)


def test_position_and_carryover_balance():
    assert Counter(PAIRS) == {"DR": 4, "RD": 4, "DD": 2}
    assert PAIRS[0] == "DR" and {0, 13} == SHAMS
    for batch in (ORDERS[1:7], ORDERS[7:13]):
        assert sorted(batch) == ["".join(p) for p in itertools.permutations("DRS")]
    for block in range(len(ORDERS)):
        by_rep = [[s for r, s in schedule(block) if r == i] for i in range(4)]
        for column in zip(*by_rep, strict=True):
            assert set(column) == set(SHAPES)
        pairs = Counter((a, b) for row in by_rep for a, b in itertools.pairwise(row))
        assert pairs == Counter(itertools.permutations(SHAPES, 2))


def test_groups_are_exact_expansions_without_seed_collisions():
    seen = set()
    for b in range(len(ORDERS)):
        for rep in range(-1, 4):
            grouped = list(prompts(b, rep, "G4"))
            assert len(grouped) == 4
            flat = [(g, j, ids, seed + j, 1) for g, _, ids, seed, n in grouped for j in range(n)]
            assert flat == list(prompts(b, rep, "U4"))
            for shape in SHAPES[:3]:
                for _, _, ids, seed, n in prompts(b, rep, shape):
                    assert len(ids) == PROMPT and n == int(shape[-1])
                    for s in range(seed, seed + n):
                        assert s not in seen
                        seen.add(s)


def stream():
    def event(**args):
        return b"data: " + json.dumps(args).encode() + b"\n"

    def child(i, length, end=False):
        return {
            "index": i,
            "token_ids": [500 + i] * length,
            "finish_reason": "length" if end else None,
        }

    yield event(choices=[child(1, 1)])
    yield event(choices=[child(0, OUTPUT, True)])
    yield event(choices=[child(1, OUTPUT - 1, True)])
    yield event(
        choices=[],
        usage={
            "prompt_tokens": PROMPT,
            "completion_tokens": 2 * OUTPUT,
            "total_tokens": PROMPT + 2 * OUTPUT,
        },
    )
    yield b"data: [DONE]\n"


def test_out_of_order_choices_count_tokens_not_text():
    done, p, total, children = consume(stream(), 2, iter(range(1, 7)).__next__)
    assert (done, p, total) == (5, PROMPT, 2 * OUTPUT)
    assert children == [
        [2, 2, OUTPUT, fingerprint([500] * OUTPUT)],
        [1, 3, OUTPUT, fingerprint([501] * OUTPUT)],
    ]


@pytest.mark.parametrize(
    "case", ["partial", "repeat", "dropped", "bad_usage", "wrong_stop", "bad_index"]
)
def test_malformed_responses_rejected(case):
    data = list(stream())
    if case == "partial":
        data.pop()
    if case == "repeat":
        data.insert(2, data[1])
    if case == "dropped":
        data.pop(0)
    if case == "bad_usage":
        data[3] = data[3].replace(b'"completion_tokens": 128', b'"completion_tokens": 127')
    if case == "wrong_stop":
        data[2] = data[2].replace(b'"length"', b'"stop"')
    if case == "bad_index":
        data[0] = data[0].replace(b'"index": 1', b'"index": 2')
    with pytest.raises((AssertionError, ValueError)):
        consume(data, 2, iter(range(1, 10)).__next__)


def sample_rows(shape):
    expected = list(prompts(0, 0, shape))
    rows = []
    for group, offset, ids, seed, n in expected:
        kids = [[90, 1000 + group * 100 + (offset + i) * 20, OUTPUT, "a" * 24] for i in range(n)]
        rows.append([group, offset, seed, fingerprint(ids), 0, 70, 1500, PROMPT, n * OUTPUT, kids])
    return rows, expected


def test_endpoints_are_means_of_prompt_minima_and_maxima():
    grouped = summarise_calls(*sample_rows("G4"))
    assert grouped == summarise_calls(*sample_rows("U4"))
    stats, outputs = grouped
    assert len(outputs) == 16 and stats["first_ms"] == 1.15 and stats["last_ms"] == 1.21
    assert stats["earliest_set_ms"] == 1.06 and stats["wave_ms"] == 1.36
    assert stats["span_ms"] == 0.06
    singleton, _ = summarise_calls(*sample_rows("G1"))
    assert singleton["span_ms"] == 0 and singleton["wave_ms"] == 1.3
    rows, expected = sample_rows("U4")
    rows[5][1] = 0
    with pytest.raises(AssertionError):
        summarise_calls(rows, expected)


def test_metric_deltas_and_errors():
    s = {k: 0 for k in COUNTERS}
    target = s | {"prompt": 16 * PROMPT, "output": 16 * OUTPUT, "queued": 16, "finished": 16}
    tags = f'engine="0",model_name="{MODEL}",finished_reason="length"'
    raw = "\n".join(f"vllm:{v}{{{tags}}} {target[k]}" for k, v in COUNTERS.items())
    raw += '\nvllm:request_success_total{finished_reason="stop"} 100.0'
    assert check_metrics(s, parse_metrics(raw), 16) == target
    with pytest.raises(AssertionError):
        check_metrics(s, target | {"output": 15 * OUTPUT}, 16)


def test_controls_never_contribute_to_estimate():
    data = {
        (b, k): {"G4": {"last_ms": (b if b not in SHAMS else 800) * (k == "R")}}
        for b in range(14)
        for k in "DRS"
    }
    assert spread(effects(data, "G4", "last_ms", "DR")) == (6.5, 3, 10)
    assert effects(data, "G4", "last_ms", "DR", controls=True) == [800, 800]


def test_wrong_budget_and_incomplete_stock_pair_fail():
    doc = read(HERE / "backend.json")
    doc["R"]["max_num_batched_tokens"] = 4096
    with pytest.raises(AssertionError):
        verify_backend(HERE, doc)
    raw = read(HERE / "ab.json")
    raw["plan"]["records"][0]["generated"] -= 1
    with pytest.raises(AssertionError):
        verify_pair(HERE, 0, raw, read(HERE / "proof/stock-00.json"))


def test_rejected_preflight_cannot_be_used_for_training():
    pre = read(HERE / "excluded/preflight.json")
    with pytest.raises(AssertionError):
        validate(pre["server"], "D", 352)
    with pytest.raises(AssertionError):
        make_corpus(pre, TRAINING)
    assert make_corpus(read(HERE / "training.json"), TRAINING) == read(HERE / "corpus.json")


def test_launch_checks_each_measurement_but_excludes_warmups():
    raw = read(HERE / where(1, "R"))
    before = launch(raw, 1, "R")
    warm = raw["waves"][0]
    assert warm["rep"] == -1
    # A slower [DONE] and length finish in warm-up must leave all endpoints unchanged.
    warm["calls"][0][6] += 1010
    warm["calls"][0][-1][0][1] += 1000
    assert launch(raw, 1, "R") == before
    # But a missing child in that same warm-up invalidates the run.
    warm["calls"][0][-1].pop()
    with pytest.raises(AssertionError):
        launch(raw, 1, "R")


def test_archive_counter_and_label_mismatches():
    raw = read(HERE / where(0, "S"))
    assert raw["arm"] == "D"
    with pytest.raises(AssertionError):
        launch(raw, 0, "D")
    raw["waves"][-1]["counters"]["finished"] -= 1
    with pytest.raises(AssertionError):
        launch(raw, 0, "S")


def test_full_archive_clocks_and_exploratory_contrasts():
    data, matches = waves(HERE)
    assert len(data) == 42
    assert matches == {"D": 708, "R": 423, "S": 721, "sham": 357}
    for launch_data in data.values():
        for row in launch_data.values():
            assert row["earliest_set_ms"] <= row["last_ms"] <= row["wave_ms"]
            assert row["span_ms"] == pytest.approx(row["last_ms"] - row["first_ms"])
    for b in range(14):
        deltas = followup(data, b)
        lhs = deltas["G4 whole wave R-D"] + deltas["G4 whole wave S-R"]
        assert lhs == pytest.approx(data[b, "S"]["G4"]["wave_ms"] - data[b, "D"]["G4"]["wave_ms"])
