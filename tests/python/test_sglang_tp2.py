"""Offline checks. The replay script verifies the pinned raw files separately."""

from __future__ import annotations

import json
import runpy
from collections import Counter
from pathlib import Path

import pytest
import yaml
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
REPLAY = runpy.run_path(str(ROOT / "experiments/sglang_tp2/replay.py"))
NAME = "rtx-pro-6000-maxq-x2-pcie"
BASE = ROOT / "calibrations/public"
ALL = public.load_corpus(BASE / "corpus/sglang_maxq_tp2.yaml")
POINTS = [p for p in ALL if p.metric == "tpot"]


def test_checkpoint_holdouts_and_full_context() -> None:
    assert len(POINTS) == len({p.id for p in POINTS}) == 82
    assert sorted(Counter(p.source.url for p in POINTS).values()) == [12, 14, 14, 14, 14, 14]
    assert Counter(p.model for p in POINTS) == {
        "glm-4.5-air": 14,
        "gpt-oss-120b": 14,
        "llama-3.1-70b": 14,
        "qwen3-32b": 28,
        "qwen3-next-80b-a3b": 12,
    }
    for p in POINTS:
        assert (p.machine, p.tp, p.dp, p.pp, p.expert_parallel) == (NAME, 2, 1, 1, False)
        assert (p.engine, p.engine_version) == ("sglang", "0.5.24.dev2112+g4cbe4cbf4")
        assert (p.metric, p.statistic, p.single_batch) == ("tpot", "median", False)
        assert p.kv_format == "bf16"
        assert p.source.evidence == "raw-file" and p.source.date == "2026-11-26"
        assert (
            "49373db0286941c38410ec3376fdbca06eccbbac/data/raw/two_gpu/bench_raw/" in p.source.url
        )
        assert p.source.url.endswith("__tp2.jsonl")
        assert p.value > 0
    assert {p.weight_format for p in POINTS if p.model == "qwen3-32b"} == {"fp8", "bf16"}
    assert {p.isl for p in POINTS if p.model == "llama-3.1-70b"} == {127, 1023, 4095}
    assert {p.expert_format for p in POINTS if p.model == "gpt-oss-120b"} == {"mxfp4"}
    assert max(p.concurrency for p in POINTS if p.model == "qwen3-next-80b-a3b") == 64


def test_calibration_index_and_input_identity() -> None:
    doc = yaml.safe_load((BASE / f"{NAME}.sglang.calib.yaml").read_bytes())
    info = json.loads((BASE / "index.json").read_bytes())[f"{NAME}.sglang"]
    prefill = [p for p in ALL if public.prefill_point(p)]
    assert len(prefill) == info["ttft"]["points"] == 54
    fitted = POINTS + prefill if info["ttft"]["prefill_shipped"] else POINTS
    assert doc["data_sha256"] == public.corpus_sha256(fitted)
    assert doc["machine"] == NAME
    assert (info["points"], info["sources"]) == (82, 6)
    assert max(info["held_out_model"], info["held_out_run"]) < info["uncalibrated"]
    assert set(doc["tier_read_bytes_per_s"]) == {"vram"}
    assert set(doc["alpha_s"]) == {"node"}


def test_two_rank_link_and_per_card_capacity() -> None:
    base = machine.load(ROOT / f"machines/{NAME}.yaml").data
    assert base["device_count"] == 2
    assert base["device"]["tiers"][0]["capacity_bytes"] == 97887 * 2**20
    assert base["device"]["paths"][0]["read_bytes_per_s"] == 1792e9
    link = base["topology"][0]
    assert link["hop_ns"] == 6050
    assert link["bytes_per_s"] == 18723037631
    assert 2**20 * 5 / link["bytes_per_s"] + link["hop_ns"] * 1e-9 == pytest.approx(
        286.2e-6, abs=1.1e-6
    )


def test_warmups_and_queued_clients() -> None:
    post = 'POST /generate HTTP/1.1" 200 OK\n'
    batch = "Decode batch, #running-req: 112, #token: 10, #queue-req: 144\n"
    log = (
        "KV Cache is allocated. dtype: torch.bfloat16, #tokens: 4\n"
        + post
        + "Cache flushed successfully!\n"
        + post
        + batch
        + 'GET /server_info HTTP/1.1" 200 OK\n'
        + post
    )
    (window,) = REPLAY["windows"](log)
    assert REPLAY["check_batch"](window, 1) == [(112, 144)]
    with pytest.raises(ValueError, match="count/status"):
        REPLAY["check_batch"](window, 2)
    with pytest.raises(ValueError, match="decode observations"):
        REPLAY["check_batch"](window.replace("#queue-req:", "unknown:"), 1)
    with pytest.raises(ValueError, match="KV type"):
        REPLAY["windows"](log.replace("bfloat16", "float16"))


def test_prefill_queue_and_decode_queue_are_independent() -> None:
    window = (
        'POST /generate HTTP/1.1" 200 OK\n'
        "Prefill batch, #new-seq: 4, #running-req: 0, #queue-req: 12, cuda graph: True\n"
        "Prefill batch, #new-seq: 12, #running-req: 4, #queue-req: 0, cuda graph: True\n"
        "Decode batch, #running-req: 16, #token: 10, #queue-req: 0\n"
    )
    assert REPLAY["check_batch"](window, 1) == [(16, 0)]
    maximum = REPLAY["prefill_queue"]
    assert maximum(window) == 12
    assert maximum(window.replace("#queue-req: 12", "#queue-req: 0")) == 0
    with pytest.raises(ValueError, match="prefill"):
        maximum(window.replace("#queue-req: 12", "unknown: 12"))
    with pytest.raises(ValueError, match="prefill"):
        maximum(window.splitlines()[-1])


def test_metrics_share_one_workload_per_id() -> None:
    assert len(ALL) == len({p.id for p in ALL}) == 3 * len(POINTS)
    lookup = {p.id: p for p in ALL}
    for p in POINTS:
        for metric in ("ttft", "throughput"):
            q = lookup[f"{p.id}-{metric}"]
            assert q.metric == metric and q.statistic == "mean" and q.value > 0
            assert (q.model, q.source, q.concurrency, q.isl, q.osl) == (
                p.model,
                p.source,
                p.concurrency,
                p.isl,
                p.osl,
            )


def test_precision_pairs_ignore_file_order_and_reject_missing_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripts = ROOT / "experiments/sglang_tp2"
    monkeypatch.syspath_prepend(str(scripts))
    pair = runpy.run_path(str(scripts / "compare.py"))["precision_pairs"]
    held = [
        public.HeldOut(p, p.value * (2 if p.weight_format == "bf16" else 1), p.value)
        for p in POINTS
        if p.model == "qwen3-32b"
    ]
    observed, predicted = pair(list(reversed(held)))
    assert len(observed) == len(predicted) == 14
    assert min(observed) > 1
    assert predicted == pytest.approx([2 * x for x in observed])
    with pytest.raises(ValueError, match="pair"):
        pair(held[:-1])
    with pytest.raises(ValueError, match="pair"):
        pair(held + held[:1])


def test_lengths_use_client_tokens_even_when_retokenization_differs() -> None:
    bench = dict(
        completed=6,
        max_concurrency=1,
        duration=12,
        output_throughput=64,
        total_input_tokens=6138,
        total_output_tokens=768,
        total_output_tokens_retokenized=760,
        mean_ttft_ms=200,
        mean_tpot_ms=20,
        median_tpot_ms=19,
        mean_e2e_latency_ms=2740,
        random_range_ratio=1,
    )
    row = dict(bench, status="ok", rc=0, output_len=128, num_prompts=6, input_len=1024)
    assert REPLAY["lengths"](row, bench) == (1023, 128)
    with pytest.raises(ValueError, match="summary"):
        REPLAY["lengths"](row, dict(bench, median_tpot_ms=20))
    with pytest.raises(ValueError, match="identity"):
        REPLAY["lengths"](dict(row, mean_tpot_ms=19), dict(bench, mean_tpot_ms=19))
