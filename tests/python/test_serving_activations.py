"""Check per-rank vLLM activation traffic and where it enters the serving timeline."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from lamport import _core, machine, public
from lamport import simulate as sim

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "serving_activations", ROOT / "experiments" / "public_calibration" / "serving.py"
)
assert SPEC and SPEC.loader
serving = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serving)

POINT = public.Point(
    id="synthetic",
    source=public.Source("https://example.org", "open-benchmark", "", "raw-file"),
    engine="vllm",
    model="llama-3.1-70b",
    machine="h100x8-nvlink",
    tp=4,
    weight_format="fp8",
    metric="tpot",
    statistic="mean",
    value=1.0,
    concurrency=2,
    isl=32,
    osl=4,
)
SHAPE: dict[str, Any] = {
    "model_type": "llama",
    "hidden_act": "silu",
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "intermediate_size": 256,
    "hidden_size": 128,
}


def test_dense_traffic_and_replicated_kv() -> None:
    # TP4: two KV heads replicated onto four ranks, one per rank. Per-token totals
    # are 4608 norm bytes plus twice (192 rotary + 128 scatter + 384 gate + 1056 FP8).
    assert serving._activation_bytes(POINT, SHAPE) == 8128
    assert serving._activation_bytes(POINT, dict(SHAPE, head_dim=None)) == 8128
    assert serving._activation_bytes(replace(POINT, tp=1), SHAPE) == 13312
    assert serving._activation_bytes(replace(POINT, kv_format="fp8"), SHAPE) == 8128 - 64
    # Per layer, 352 input channels in the four projection kernels. Each block of
    # 16 (NVFP4) or 32 (MXFP4) channels carries one additional scale byte.
    for fmt, group in (("nvfp4", 16), ("mxfp4", 32)):
        p = replace(POINT, weight_format=fmt)
        assert serving._activation_bytes(p, SHAPE) == 8128 - 2 * (176 - 352 // group)


def test_moe_traffic_depends_on_backend_and_head_width() -> None:
    cfg = dict(SHAPE, model_type="gpt_oss", head_dim=24, num_experts_per_tok=2)
    p = replace(
        POINT,
        weight_format="bf16",
        expert_format="mxfp4",
        model="gpt-oss-120b",
        engine_version="vllm/vllm-openai:v0.22.0",
    )
    # 4608 norm bytes plus twice (288 rotary + 192 scatter). Marlin also
    # reads/writes 2*3*64 gated elements and (2+1)*128 reduction elements per layer.
    assert serving._activation_bytes(replace(p, engine_version="unknown"), cfg) == 5568
    assert serving._activation_bytes(p, cfg) == 8640


def test_unmodelled_layouts_do_not_pay() -> None:
    for p in (
        replace(POINT, engine="sglang"),
        replace(POINT, expert_parallel=True),
        replace(POINT, pp=2),
        replace(POINT, dp=2),
        replace(POINT, weight_format="bf16"),
        replace(POINT, kv_format="unknown"),
    ):
        assert serving._activation_bytes(p, SHAPE) == 0.0
    assert serving._activation_bytes(POINT, {"model_type": "other"}) == 0.0


def test_replay_respects_an_explicit_prefill_fit(tmp_path: Path) -> None:
    p = POINT
    base = machine.load(ROOT / "machines" / f"{p.machine}.yaml").data
    cfg = json.loads((ROOT / "models" / p.model / "config.json").read_text())
    expected = serving._activation_bytes(p, cfg) / (public.space(base, ()).nominal_bw * 0.54)
    assert expected > 0
    path = ROOT / "calibrations" / "public" / f"{p.machine}.vllm.calib.yaml"
    doc = json.loads(_core.load_calibration(str(path))[0])
    doc["efficiency"].pop("prefill", None)
    default = tmp_path / "default.yaml"
    public.write_calibration(doc, default)
    doc["efficiency"]["prefill"] = dict(value=0.5, lo=0.4, hi=0.6, n=10)
    fitted = tmp_path / "fit.yaml"
    public.write_calibration(doc, fitted)
    for calibration, want in ((None, expected), (default, expected), (fitted, 0.0)):
        with patch.object(serving.sim, "simulate", wraps=sim.simulate) as run:
            serving.replay(p, calibration)
        assert run.call_args.args[1][0].prefill_token_s == pytest.approx(want)


def test_activation_time_holds_up_the_whole_batch() -> None:
    # Two tokens of each prompt in the first step. The remaining three of
    # the second delay the first request's last decode in the second step.
    inst = sim.Instance("colocated", "{}", 2, 4, prefill_token_s=0.25)
    a, b = sim.Req(0, 2, 2), sim.Req(0, 5, 1)
    sim.simulate(lambda *_: 1.0, [inst], [a, b], concurrency=2)
    assert a.first_token == 2.0
    assert a.finish == b.first_token == b.finish == 3.75


def test_failed_admissions_and_cached_tokens_are_free() -> None:
    def limited(plan: str, state: str) -> float | None:
        return None if json.loads(state).get("prefill_tokens", 0) > 2 else 1.0

    inst = sim.Instance("colocated", "{}", 1, 8, prefix=lambda _: 3, prefill_token_s=0.125)
    r = sim.Req(0, 8, 2)
    sim.simulate(limited, [inst], [r])
    # Retries divide five uncached tokens into 2, 1, 2. The last decode pays no extra.
    assert r.cached == 3
    assert r.first_token == 3.625
    assert r.finish == 4.625


@pytest.mark.parametrize("price", [-1.0, float("nan"), float("inf")])
def test_invalid_activation_times(price: float) -> None:
    with pytest.raises(ValueError, match="prefill_token_s"):
        sim.Instance("colocated", "{}", 1, 8, prefill_token_s=price)
