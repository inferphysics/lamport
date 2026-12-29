"""Offline checks for the batch 3 external test. No Parquet reader or network needed."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from lamport import public

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations/public/corpus/serveroofline-4090-test.yaml"
REV = "871a1817bfd58ad8d9c1c14522ca8163c10472af"
MODELS = {74: "llama-3.1-8b", 77: "qwen3-4b", 80: "qwen3-8b"}


def test_4090_main_sweep_and_repeats_are_disjoint() -> None:
    data = yaml.safe_load(CORPUS.read_text(encoding="utf8"))
    points = public.load_corpus(CORPUS)
    assert len(points) == 10
    assert data["request_audit"]["requests"] == 4080
    assert data["request_audit"]["retained_requests"] == 408
    assert data["request_audit"]["interval_count_mismatches"] == 54
    expected = {
        "1k1k_conc1",
        "1k1k_conc8",
        "1k1k_conc64",
        "8k1k_conc2",
        "8k1k_conc16",
        "8k1k_conc64",
        "1k8k_conc8",
    }
    for server, model in MODELS.items():
        prefix = f"srb3-{server}-"
        accepted = {p.id.removeprefix(prefix) for p in points if p.model == model}
        excluded = {r["run"] for r in data["excluded"] if r["server"] == server}
        assert not accepted & excluded
        assert accepted | excluded == expected
        assert ("1k8k_conc8" in accepted) == (model == "qwen3-4b")
    assert len(data["excluded"]) == 11
    assert all(r["required"] > r["available"] for r in data["excluded"])
    assert [(r["server"], r["run"]) for r in data["repeats"]] == [
        (83, f"repeat{i}_1k1k_conc8") for i in range(1, 4)
    ]


def test_4090_provenance_and_units() -> None:
    points = public.load_corpus(CORPUS)
    assert len({(p.model, p.isl, p.osl, p.concurrency) for p in points}) == len(points)
    for p in points:
        assert p.source.url.endswith(f"/{REV}/requests/test.parquet")
        assert p.source.evidence == "raw-file"
        assert (p.machine, p.tp, p.dp, p.pp) == ("rtx4090x4", 1, 1, 1)
        assert (p.engine, p.engine_version) == ("vllm", "0.32.0+cu129")
        assert p.weight_format == p.kv_format == "bf16"
        assert p.metric == "tpot" and p.statistic == "median"
    # The source records milliseconds. Predictions use seconds.
    by_id = {p.id: p.value for p in points}
    assert by_id["srb3-80-1k1k_conc8"] == pytest.approx(0.01965565266)


def test_4090_replay_is_blind_to_observed_times(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "experiments/public_calibration"))
    replay = importlib.import_module("rtx4090_transfer")
    points = public.load_corpus(CORPUS)
    original = replay.predictions(points)
    # A caller's own calibration directory must not change this replay.
    (tmp_path / "calibrations/public").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    perturbed = replay.predictions([replace(p, value=p.value * 2) for p in points])
    assert set(original) == {"default", "pooled", "card"}
    for name, values in original.items():
        assert values.shape == (len(points),)
        assert np.all(np.isfinite(values) & (values > 0))
        np.testing.assert_allclose(values, perturbed[name], rtol=1e-12)
    assert not np.allclose(original["default"], original["card"])
    assert not np.allclose(original["pooled"], original["card"])
