"""Offline integrity tests for ``calibrations/public/corpus/serveroofline-a100-train.yaml``."""

from __future__ import annotations

from pathlib import Path

from lamport import public

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations" / "public" / "corpus"
TRAIN = CORPUS / "serveroofline-a100-train.yaml"
TEST = CORPUS / "serveroofline-test.yaml"
REV = "871a1817bfd58ad8d9c1c14522ca8163c10472af"


def test_a100_vllm_corpus_integrity() -> None:
    points = public.load_corpus(TRAIN)
    test_points = public.load_corpus(TEST)

    assert len(points) == 40
    assert len({p.id for p in points}) == 40
    assert not ({p.id for p in points} & {p.id for p in test_points})
    assert {p.model for p in points} == {
        "gemma-4-26b-a4b",
        "llama-3.1-8b",
        "qwen3-32b",
        "qwen3.6-35b-a3b",
    }
    for p in points:
        assert p.machine == "a100x8-nvlink"
        assert p.engine == "vllm"
        assert p.engine_version == "0.32.0"
        assert p.weight_format == "bf16"
        assert p.kv_format == "bf16"
        assert p.metric == "tpot"
        assert p.statistic == "median"
        assert p.tp in (1, 2)
        assert p.source.evidence == "raw-file"
        assert REV in p.source.url
        assert "runs/train.parquet" in p.source.url
