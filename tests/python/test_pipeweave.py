"""PipeWeave fixed-batch reductions. No network or upstream checkout needed."""

from __future__ import annotations

import runpy
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from lamport import public

ROOT = Path(__file__).resolve().parents[2]
EXTRACT = runpy.run_path(str(ROOT / "experiments/pipeweave/extract.py"))


def test_fixed_batches() -> None:
    points = public.load_corpus(EXTRACT["OUT"])
    shapes = {12: (2696, 182), 48: (339, 143), 16: (2197, 41), 64: (942, 18)}
    assert len(points) == 12
    assert sorted(Counter(p.source.url for p in points).values()) == [2, 2, 4, 4]
    assert {(p.machine, p.tp, p.concurrency) for p in points} == {
        (machine, tp, c)
        for machine in ("a100x8-nvlink", "h100x8-nvlink")
        for tp, batches in ((2, (12, 16, 48, 64)), (4, (16, 64)))
        for c in batches
    }
    for p in points:
        assert p.source.url.startswith(EXTRACT["BASE"] + "/e2e/real/")
        assert p.source.evidence == "raw-file" and p.engine == "sglang"
        assert p.model == {2: "qwen3-32b", 4: "llama-3.1-70b"}[p.tp]
        assert (p.isl, p.osl) == shapes[p.concurrency]
        assert p.single_batch and (p.metric, p.statistic) == ("tpot", "median")
        assert p.weight_format == p.kv_format == "bf16"
        assert 0.01 < p.value < 0.04
        primary = p.id.rsplit("-", 1)[1] in EXTRACT["PAPER"][p.tp]
        assert primary == (p.tp == 4 or p.concurrency in {12, 48})
    by_id = {p.id: p for p in points}
    assert by_id["pw-a100-tp2-arxiv_12"].value == pytest.approx(0.02751986077055335)


def test_each_kv_length_must_advance() -> None:
    initial = dict(
        iteration=1,
        phase="prefill",
        batch_size=2,
        q_lengths=[2, 6],
        kv_lengths=[2, 6],
        num_tokens=8,
    )
    step = dict(
        iteration=2, phase="decode", batch_size=2, q_lengths=[1, 1], kv_lengths=[3, 7], num_tokens=2
    )
    workload = {"iterations": [initial, step]}
    assert EXTRACT["prompts"](workload, 2) == [2, 6]
    step["kv_lengths"] = [4, 6]  # Same total, different requests.
    with pytest.raises(ValueError, match="inconsistent step"):
        EXTRACT["prompts"](workload, 2)


def test_repeats_and_token_accounting() -> None:
    rows: list[dict[str, Any]] = [
        dict(
            iteration=i,
            batch_size=2,
            input_len=6,
            output_len=2,
            total_prefill_tokens=8,
            total_decode_tokens=4,
            prefill_latency=1,
            prefill_throughput=8,
            median_decode_latency=t,
            median_decode_throughput=2 / t,
            total_latency=1 + t,
            overall_throughput=12 / (1 + t),
        )
        for i, t in enumerate([0.03, 0.04, 0.02, 0.2, 0.01])
    ]
    reduce_rows = EXTRACT["seconds"]
    assert reduce_rows(rows, [2, 6], 2) == 0.03
    with pytest.raises(ValueError, match="repeats"):
        reduce_rows([*rows[:-1], rows[0]], [2, 6], 2)
    with pytest.raises(ValueError, match="workload/log"):
        reduce_rows(rows, [4, 4], 2)  # Same total, wrong maximum.
    with pytest.raises(ValueError, match="workload/log"):
        reduce_rows(rows, [6, 6], 2)  # Wrong total, same maximum.
    rows[0]["median_decode_latency"] *= 1000
    with pytest.raises(ValueError, match="units"):
        reduce_rows(rows, [2, 6], 2)
