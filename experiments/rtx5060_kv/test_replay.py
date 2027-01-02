"""These tests need the standard Lamport build. They never run a benchmark."""

import csv
import json
from itertools import product

import pytest

from experiments.rtx5060_kv import capture as cap
from experiments.rtx5060_kv import control
from experiments.rtx5060_kv import replay as study


def test_split_and_reversed_blocks():
    for fit, held in zip(cap.GRID["fit"], cap.GRID["heldout"], strict=True):
        assert set(fit).isdisjoint(held)
    for split, (prompts, batches) in cap.GRID.items():
        for block in range(0, cap.RUNS, 2):
            p, b = cap.design(split, block)
            q, c = cap.design(split, block + 1)
            assert sorted(p) == [cap.WARM, *prompts] and sorted(b) == batches
            assert p[1:] == q[:0:-1] and b == c[::-1]


def test_extent_for_each_of_the_64_writes():
    assert cap.STEPS == 64
    for p in cap.GRID["fit"][0]:
        assert study.padded_prompt(p) == p
    for boundary in (768, 1280):
        assert study.padded_prompt(boundary - 64) == boundary - 256
        assert study.padded_prompt(boundary - 32) == boundary - 128
        assert study.padded_prompt(boundary) == boundary
        assert study.padded_prompt(boundary - 1) == boundary - 4
    with pytest.raises(ValueError, match="outside"):
        study.padded_prompt(cap.CELLS - 63)


def fake_block():
    for pp, pl in product(*cap.design("fit", 0)):
        tokens = (pp + cap.STEPS) * pl
        yield dict(
            block=0,
            pp=pp,
            pl=pl,
            tg=cap.STEPS,
            n_kv=tokens,
            t_pp=1,
            t_tg=1,
            t=2,
            speed_pp=pp * pl,
            speed_tg=cap.STEPS * pl,
            speed=tokens / 2,
        )


@pytest.mark.parametrize(
    "key,bad",
    [
        ("block", 1),
        ("pl", 7),
        ("tg", 63),
        ("n_kv", 1),
        ("t_tg", float("nan")),
        ("t_pp", 0),
        ("speed_tg", 3),
        ("speed", -1),
    ],
)
def test_reject_invalid_benchmark_data(key, bad):
    rows = list(fake_block())
    cap.check_rows(rows, "fit", 0)
    rows[-1][key] = bad
    with pytest.raises(ValueError):
        cap.check_rows(rows, "fit", 0)


def test_jsonl_terminator_does_not_hide_corrupt_records():
    capacity = cap.CELLS * 12
    data = [json.dumps({**r, **cap.bench.EXPECTED, "n_kv_max": capacity}) for r in fake_block()]
    payload = ("\r\n".join(data) + "\r\n\r\n").encode()
    decoded = cap.parse(payload, "fit", 0, capacity)
    assert [{**r, "speed": float(r["speed"])} for r in decoded] == list(fake_block())
    with pytest.raises(json.JSONDecodeError):
        cap.parse(payload + b"broken", "fit", 0, capacity)


def test_reject_missing_duplicate_or_reordered_samples():
    rows = list(fake_block())
    for bad in (rows[1:], [*rows, rows[0]], [*rows[:-1], rows[0]], rows[::-1]):
        with pytest.raises(ValueError, match="work"):
            cap.check_rows(bad, "fit", 0)


def test_differences_are_paired_before_aggregation():
    # Difference of medians = 2. Median within-process difference = 1.
    triples = [(1, 1.5, 2), (10, 10.5, 11), (2, 3, 4)]
    times, predictions = {}, {}
    for pp, pl in product(*cap.GRID["heldout"]):
        column = {64: 0, 32: 1, 0: 2}[-pp % 256]
        times[pl, pp] = [t[column] for t in triples]
        predictions[pl, pp] = dict(fitted_s=column, diagnostic_s=2 * column)
    for pair in study.contrasts(times, predictions):
        assert pair["observed_delta_s"] == 1
        assert pair["middle_residual_s"] == 0
        assert pair["positive_pairs"] == 3


def test_equal_length_controls_cancel_slope_and_process_offset():
    prompts, batches = cap.GRID["control"]
    assert not set(batches) & set(cap.GRID["fit"][1] + cap.GRID["heldout"][1])
    for jump in (0, 10, -5):
        times = {}
        for batch, prompt in product(batches, prompts):
            level = (prompt + 256) // 256
            times[batch, prompt] = [
                3 * prompt + batch + 20 * k + jump * level for k in range(cap.RUNS)
            ]
        values = list(control.contrasts(times))
        assert len(values) == 4
        for _, _, medians, positive in values:
            assert medians == [192, 192 + jump, 192, jump]
            assert positive == (cap.RUNS if jump > 0 else 0)


def test_replay_saved_study(tmp_path):
    study.replay(cap.HERE, tmp_path, fit_only=False)
    for name, n in (("results.csv", 24), ("contrasts.csv", 8)):
        with (tmp_path / name).open(encoding="ascii", newline="") as f:
            assert len(list(csv.DictReader(f))) == n
        assert (tmp_path / name).read_bytes() == (cap.HERE / name).read_bytes()
    assert (tmp_path / "heldout.yaml").read_bytes() == (cap.HERE / "heldout.yaml").read_bytes()


def test_control_capture_is_complete_and_follows_the_scored_run():
    _, _, end = study.load(cap.HERE, "heldout")
    times, start, _ = study.load(cap.HERE, "control")
    assert start > end
    assert len(times) == 16
    assert all(len(samples) == cap.RUNS for samples in times.values())
    pairs = list(control.contrasts(times))
    assert [(b, p, n) for b, p, _, n in pairs] == [
        (6, 768, 6),
        (6, 1280, 7),
        (10, 768, 8),
        (10, 1280, 7),
    ]


def test_reject_wrong_cache_precision_or_incomplete_offload():
    log = f"""using device CUDA0 ({cap.CARD})
offloaded 29/29 layers to GPU
file type = BF16
flash_attn = enabled
kv_unified = false
n_ctx_seq = {cap.CELLS}
n_seq_max = 12
CUDA0 KV buffer size
K (bf16) V (bf16)"""
    cap.check_log(log, 12)
    for value in ("V (bf16)", "K (bf16)", "29/29", "false", "enabled", "CUDA0 KV"):
        with pytest.raises(ValueError, match="engine evidence"):
            cap.check_log(log.replace(value, "mismatch"), 12)
    with pytest.raises(ValueError, match="engine evidence"):
        cap.check_log(log, 1)
