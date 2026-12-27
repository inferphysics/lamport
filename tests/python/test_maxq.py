"""A single-card SGLang fit must exclude runs whose client cap exceeded the KV pool."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from lamport import _core, machine, pooled, public

ROOT = Path(__file__).resolve().parents[2]
NAME = "rtx-pro-6000-maxq-1"
DATA = ROOT / "calibrations/public"
REV = "49373db0286941c38410ec3376fdbca06eccbbac"


def test_maxq_settings_and_selection() -> None:
    base = machine.load(ROOT / f"machines/{NAME}.yaml").data
    # Table 4 also lists the 600 W version and sparse peaks. Neither applies here.
    dev = base["device"]
    assert base["device_count"] == 1
    assert dev["paths"][0]["read_bytes_per_s"] == 1792e9
    assert dev["tiers"][0]["capacity_bytes"] == 96e9
    assert dev["compute"]["peak_flops_per_s"]["fp8"] == 877.9e12
    assert dev["compute"]["peak_flops_per_s"]["bf16"] == 438.9e12
    pts = public.load_corpus(DATA / "corpus/maxq.yaml")
    assert Counter(p.metric for p in pts) == {"tpot": 64, "ttft": 64, "throughput": 64}
    assert sum(map(public.prefill_point, pts)) == 45
    assert len({p.source.url for p in pts}) == 5
    workloads = Counter((p.model, p.weight_format, p.isl, p.osl, p.concurrency) for p in pts)
    assert set(workloads.values()) == {3}
    for p in pts:
        assert p.machine == NAME and p.engine == "sglang" and p.tp == p.dp == p.pp == 1
        assert p.kv_format == "bf16"
        assert f"/{REV}/data/raw/main/bench_raw/" in p.source.url
        assert p.source.url.endswith("__flashinfer.jsonl")
        assert p.statistic == ("median" if p.metric == "ttft" else "mean")
        if p.model == "llama-3.1-8b":
            assert p.isl in {127, 1023, 4095}
        if p.model == "qwen3-32b" or (p.model == "qwen3-30b-a3b" and p.weight_format == "bf16"):
            assert p.concurrency <= (16 if p.isl == 4096 else 64)
    # An identical workload fits on the FP8 MoE. Don't drop it with the BF16 result.
    assert workloads["qwen3-30b-a3b", "fp8", 1024, 128, 256] == 3
    assert pts[0].value == pytest.approx(0.0107659415667)


def test_maxq_decode_transfer() -> None:
    """Hold out both precisions of the MoE. All training rows are dense models."""
    pts = [p for p in public.load_corpus(DATA / "corpus/maxq.yaml") if p.metric == "tpot"]
    resolved = public.resolve("public:sglang", NAME)
    doc = json.loads(_core.load_calibration(str(resolved.path))[0])
    assert doc["data_sha256"] == public.corpus_sha256(pts)
    assert "prefill" not in doc["efficiency"]
    assert doc["alpha_s"] == {}
    source = next(s for s in pooled.pool(ROOT, "sglang") if s.machine == NAME)
    assert set(source.offsets) == {"bw", "c0"}
    assert all(np.isfinite(v) for v in source.offsets.values())
    assert resolved.accuracy is not None
    for key in ("held_out_run", "held_out_model"):
        assert 0 < resolved.accuracy[key] < resolved.accuracy["uncalibrated"]
    train = [p for p in pts if p.model != "qwen3-30b-a3b"]
    test = [p for p in pts if p.model == "qwen3-30b-a3b"]
    assert (len(train), len(test)) == (39, 25)
    base = machine.load(ROOT / f"machines/{NAME}.yaml").data
    names = public.DECODE_PARAMS
    sp = public.space(base, names, engine="sglang")
    pr = public.Predictor(ROOT, base, sp)
    fit = public.fit_points(ROOT, NAME, train, names, engine="sglang")
    assert public.to_calibration(fit, base)["alpha_s"] == {}
    x = np.array([e.value for e in fit.estimates])
    before = np.median([abs(pr.predict(p, sp.start) / p.value - 1) for p in test])
    after = np.median([abs(pr.predict(p, x) / p.value - 1) for p in test])
    assert after < before
