"""Single-chip Trillium. Check the usable capacity and the streaming roofline.

Google Cloud TPU v6e specifications and HBM reservation note:
https://docs.cloud.google.com/tpu/docs/v6e

Independent JAX measurements (v6e-1, batch 16, 48 device steps per phase):
https://github.com/vllm-project/tpu-inference/issues/3887
The benchmark streams the Qwen3-4B projection matrices and output head.
It omits attention and KV reads, so this comparison is specific to the
projection workload. The idle interval is outside the timed device step.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

import pytest
from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
TRILLIUM = ROOT / "machines" / "tpu-v6e-1.yaml"
GIB = 1 << 30


def test_slice_and_peak() -> None:
    report = machine.check(TRILLIUM)
    assert report.ok, [str(i) for i in report.issues]
    assert report.unsourced == 0
    assert report.weakest_confidence == "assumed"
    data = report.machine.data
    assert data["device_count"] == data["topology"][0]["devices"] == 1
    assert data["topology"][0]["bytes_per_s"] == 0
    assert data["device"]["tiers"][0]["capacity_bytes"] == 31.25 * GIB

    # A second published quantity checks both units and per-chip scope.
    # The chip figure is rounded, so allow 0.1% against Google's full-pod peak.
    bf16 = data["device"]["compute"]["peak_flops_per_s"]["bf16"]
    assert 256 * bf16 == pytest.approx(234.9e15, rel=0.001)


def test_trillium_hbm_streaming_limit() -> None:
    # Reconstruct the benchmark's weight-byte convention from the shapes:
    # github.com/heavyball-research/tpu-inference, 1846ae8d25b1202e8731f0a00f6c3c4d0999440f,
    # scripts/benchmarking/kernels/hbm_sustained_bandwidth.py, lines 55-57 and 260-274.
    layers, batch, hidden, intermediate, vocab = 36, 16, 2560, 9728, 151936
    qkv, out = (32 + 2 * 8) * 128, 32 * 128
    params = hidden * (layers * (qkv + out + 3 * intermediate) + vocab)
    weight_bytes = 2 * params
    assert weight_bytes == 8_044_544_000

    device = machine.load(TRILLIUM).data["device"]
    compute = device["compute"]
    flops = compute["peak_flops_per_s"]["bf16"] * compute["efficiency"]["decode"]
    gemm = 2 * batch * params / flops
    stream = weight_bytes / device["paths"][0]["read_bytes_per_s"]
    assert gemm < stream
    assert stream == pytest.approx(0.0049112, rel=0.0001)
    # Mean effective device bandwidth at 3 ms idle, 1 ms, and back to back.
    burst, partial, busy = (weight_bytes / bw for bw in (1.61e12, 1.40e12, 1.18e12))
    assert stream <= burst < partial < busy
    assert stream == pytest.approx(burst, rel=0.05)
    # The uncalibrated roofline misses the busy measurement by about 28%.
    assert (busy - stream) / busy > 0.20


def test_bf16_projection_ordering() -> None:
    """Check the chip peaks against arXiv:2612.08656v1, Eq. 4 and Table 2.

    https://arxiv.org/html/2612.08656v1
    One unsharded chip on a v6e-4 slice. Median microseconds per independent
    projection. The two-stage block writes and rereads the intermediate.
    This uses the paper's peak roofline, without Lamport's default efficiencies.
    """
    device = machine.load(TRILLIUM).data["device"]
    peak = device["compute"]["peak_flops_per_s"]["bf16"]
    bw = device["paths"][0]["read_bytes_per_s"]
    width, output, rank = 768, 4096, 512
    tokens = [2048, 4096, 6144, 8192, 10240, 12288, 16384, 24576]
    dense_us = [35.8, 50.2, 68.1, 82.9, 98.2, 115.1, 146.5, 212.9]
    factored_us = [32.1, 52.6, 78.9, 98.3, 104.5, 123.2, 158.7, 230.5]
    errors = []
    misses = []
    for m, dense, factored in zip(tokens, dense_us, factored_us, strict=True):
        io = m * (width + output)
        params = width * output
        compressed = rank * (width + output)
        dense_bound = max(2 * m * params / peak, 2 * (io + params) / bw)
        two_stage = max(2 * m * compressed / peak, 2 * (io + compressed + 2 * m * rank) / bw)
        assert dense_bound * 1e6 <= dense
        assert two_stage * 1e6 <= factored
        if (two_stage < dense_bound) != (factored < dense):
            misses.append(m)
        errors.append(abs((two_stage / dense_bound) / (factored / dense) - 1))

    # The peak model gets the small case wrong. Its ratios are more useful
    # than the absolute times, which are optimistic by about 30% at the median.
    assert misses == [2048]
    assert median(errors) < 0.05


@pytest.mark.parametrize(
    ("reserve", "k_tokens"),
    [(0.0, 64), (0.1, 52)],
    ids=["no-extra-reserve", "ten-percent-engine-reserve"],
)
def test_usable_hbm_changes_a_real_plan(reserve: float, k_tokens: int) -> None:
    """Two long contexts can fit in physical HBM but exceed user-allocatable HBM."""
    config = ROOT / "models" / "llama-3.1-8b" / "config.json"
    calibration = json.dumps({"reserve_fraction": {"hbm": reserve}})
    cm = _core.CostModel(str(config), str(TRILLIUM), calibration)
    plan = json.dumps(
        {
            "tp": 1,
            "pp": 1,
            "dp": 1,
            "weight_format": "bf16",
            "kv_format": "bf16",
            "act_format": "bf16",
            "default_placement": {"hbm": 1.0},
            "placement": {"kv": {"hbm": 1.0}},
        }
    )

    def two_sessions(tokens: int) -> dict[str, Any]:
        state = {"contexts": [tokens, tokens], "prefill_tokens": 0, "prefill_context": 0}
        result: dict[str, Any] = json.loads(cm.step(plan, json.dumps(state)))
        return result

    small = two_sessions(k_tokens * 1024)
    large = two_sessions((k_tokens + 2) * 1024)
    assert small["feasible"]
    assert not large["feasible"]
    usable = 31.25 * GIB * (1 - reserve)
    physical = 32 * GIB * (1 - reserve)
    assert large["capacity_limit"]["hbm"] == usable
    assert usable < large["capacity_used"]["hbm"] < physical
    # 32 layers x 8 KV heads x 128 elements x K and V x two bytes per element.
    expected_delta = 2 * 2048 * 32 * 8 * 128 * 2 * 2
    assert large["capacity_used"]["hbm"] - small["capacity_used"]["hbm"] == expected_delta
