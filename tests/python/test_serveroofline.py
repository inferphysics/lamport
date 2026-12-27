"""Check the SGLang H100 holdout without DuckDB, downloads or an inference server."""

from __future__ import annotations

import math
import runpy
from collections import Counter
from pathlib import Path

import pytest
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments" / "public_calibration"
CORPUS = ROOT / "calibrations" / "public" / "corpus"


def test_decode_overlap() -> None:
    overlap = runpy.run_path(str(EXPERIMENT / "verify_serveroofline.py"))["overlap"]
    # Adjacent intervals do not overlap. Idle time is outside the denominator.
    assert overlap([(0, 1), (1, 2), (20, 21)], 2) == (1, 0)
    assert overlap([(0, 1), (9, 11)], 1) == (1, 1)
    assert overlap([(2, 6), (1, 5)], 2) == pytest.approx((2, 3 / 5))
    with pytest.raises(ValueError, match="interval"):
        overlap([(2, 2)], 1)
    with pytest.raises(ValueError, match="concurrency"):
        overlap([(0, 2), (1, 3)], 1)


def test_serveroofline_is_a_separate_source_and_model_holdout() -> None:
    replay = runpy.run_path(str(EXPERIMENT / "serveroofline.py"))
    test = public.load_corpus(CORPUS / "serveroofline-test.yaml")
    prior = [p for p in public.load_corpus(CORPUS / "sglang.yaml") if p.id in replay["TRAIN"]]
    assert len(prior) == 2 and {p.model for p in prior} == {"gpt-oss-120b"}
    assert {p.source.url for p in test}.isdisjoint(p.source.url for p in prior)
    assert Counter(p.model for p in test) == {
        "gemma-4-26b-a4b": 3,
        "llama-3.1-8b": 6,
        "qwen3-32b": 3,
        "qwen3-8b": 6,
    }
    assert len({p.model for p in test if p.concurrency == 1}) == 4
    # None of the oversubscribed long-prompt, 64-stream measurements should get in.
    assert all(p.concurrency != 64 or p.isl < 1024 for p in test)
    name = replay["H100"]
    base = machine.load(ROOT / "machines" / f"{name}.yaml").data
    sp = public.space(base, (), engine="sglang")
    pr = public.Predictor(ROOT, base, sp)
    for p in test:
        assert p.machine == name and p.tp == p.dp == p.pp == 1 and not p.single_batch
        assert (p.engine, p.engine_version, p.statistic, p.metric) == (
            "sglang",
            "0.5.22",
            "median",
            "tpot",
        )
        assert p.kv_format == p.weight_format == "bf16"
        assert 0 < p.value < 0.1 and math.isfinite(pr.predict(p, sp.start))
    first = next(p for p in test if p.id == "srb-110-1k1k_conc1")
    assert first.value == pytest.approx(0.00521290324)
    # The 64-stream short prompt fits. The 64-stream long prompt does not.
    names = {p.id for p in test}
    assert "srb-113-1k1k_conc64" in names
    assert "srb-113-8k1k_conc64" not in names
    qwen = next(p for p in test if p.id == "srb-113-1k1k_conc1")
    assert qwen.value == pytest.approx(0.00674623459)
