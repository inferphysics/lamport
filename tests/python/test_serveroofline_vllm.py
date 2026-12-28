"""Exercise the training-split replay with the bundled points and synthetic request times."""

from __future__ import annotations

import re
import runpy
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest
from lamport import public

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/public_calibration"
CORPUS = ROOT / "calibrations/public/corpus"
SIZES = {"l40sx8-pcie": 54, "h100x8-nvlink": 59}


@pytest.fixture(scope="module")
def points() -> list[public.Point]:
    return public.load_corpus(CORPUS / "serveroofline-vllm.yaml")


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.syspath_prepend(str(EXP))
    return runpy.run_path(str(EXP / "extract_single_gpu.py"))


def test_capacity_overlap_and_interval_boundaries(audit: dict[str, Any]) -> None:
    sample = audit["Sample"]
    select = audit["inclusion"]
    # First decode occupies [1,4); the second [2,5) gives exactly half their union.
    a = sample(0, 0, 1, 4, 12, 5, 750, True, False, 3)
    b = a._replace(index=1, start=1)
    assert select([a, b], 2, 64) == (64, 0.5, "overlap")
    together = [a, b._replace(start=0)]
    assert select(together, 2, 63) == (64, 1.0, "capacity")
    assert select(together, 2, 64) == (64, 1.0, "keep")
    assert select([a, b._replace(first=4)], 2, 64)[2] == "empty"


def test_steady_ttft_and_whole_run_checks(audit: dict[str, Any]) -> None:
    sample = audit["Sample"]
    check = audit["check_run"]
    # All three requests contribute to the decode median, just one to steady TTFT.
    a = sample(0, 0, 1, 4, 6, 4, 1000, True, False, 3)
    b = sample(1, 4, 2, 5, 6, 4, 1000, False, False, 3)
    c = sample(2, 9, 7, 10, 6, 4, 1000, False, True, 3)
    meta = dict(
        failed=0,
        requests=3,
        stalled_requests=1,
        concurrency=1,
        median_tpot_ms=1000,
        median_ttft_ms=2000,
        output_throughput=12 / 19,
    )
    assert check(meta, [a, b, c]) == [b]
    for bad in (
        b._replace(intervals=2),
        b._replace(tpot=999),
        b._replace(index=2),
        b._replace(wave=True),
        b._replace(outputs=1),
    ):
        with pytest.raises(AssertionError):
            check(meta, [a, bad, c])
    for edits in ({"failed": 1}, {"median_ttft_ms": 2100}, {"output_throughput": 1}):
        with pytest.raises(AssertionError):
            check({**meta, **edits}, [a, b, c])


def test_deduplicated_runs_and_sources(points: list[public.Point], audit: dict[str, Any]) -> None:
    assert len(points) == len({p.id for p in points}) == 339
    expected = {
        "tpot": ("median", audit["RUNS"]),
        "ttft": ("median", audit["RUNS"]),
        "throughput": ("mean", audit["RUNS"]),
    }
    seen: dict[str, set[str]] = defaultdict(set)
    for p in points:
        assert p.tp == p.dp == p.pp == 1 and not p.single_batch
        assert (p.engine, p.engine_version, p.weight_format, p.kv_format) == (
            "vllm",
            "0.32.0+cu129",
            "bf16",
            "bf16",
        )
        assert p.source.evidence == "raw-file"
        assert (p.statistic, p.source.url) == expected[p.metric]
        assert re.fullmatch(
            r"srb-vllm-\d+-(1k1k|1k8k|8k1k)_conc" + str(p.concurrency) + "-" + p.metric, p.id
        )
        seen[p.id.rsplit("-", 1)[0]].add(p.metric)
    assert len({p.source.url for p in points}) == 1
    assert all("requests/train.parquet" in p.notes for p in points if p.metric == "ttft")
    assert len(seen) == 113 and all(m == set(expected) for m in seen.values())
    assert {int(p.id.split("-")[2]) for p in points} == {56, 57, 61, 62, 65, 66, 67, 68}
    assert Counter(p.machine for p in points if p.metric == "tpot") == SIZES
    other = public.load_corpus(CORPUS / "serveroofline-test.yaml")
    assert {p.id for p in points}.isdisjoint(p.id for p in other)
    assert {p.source.url for p in points}.isdisjoint(p.source.url for p in other)


@pytest.mark.parametrize("device", list(SIZES))
def test_every_holdout_is_disjoint(
    points: list[public.Point], device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(EXP))
    exp = runpy.run_path(str(EXP / "single_gpu_transfer.py"))
    data = [p for p in points if p.machine == device]
    assert {p.model for p in data} == {"llama-3.1-8b", "qwen3-4b", "qwen3-8b", "qwen3-14b"}
    for group, count in (
        ("checkpoint", 4),
        ("family", 2),
        ("shape", 3),
        ("workload", None),
        ("streams", 2),
    ):
        partitions = list(exp["folds"](data, exp[group]))
        if count is not None:
            assert len(partitions) == count
        assert Counter(p.id for _, _, test in partitions for p in test) == Counter(
            p.id for p in data
        )
        for key, train, test in partitions:
            assert train and test and all(p.metric == "tpot" for p in train)
            assert all(exp[group](p) == key for p in test)
            assert all(exp[group](p) != key for p in train)
            if group == "family" and key == "qwen3":
                assert all(p.model == "llama-3.1-8b" for p in train)
            if group == "streams" and key == "C=1":
                assert all(p.concurrency > 1 for p in train)
