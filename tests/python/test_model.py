"""Model specs: the Rust core and the reference agree exactly on every pinned config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import model
from lamport.reference import model as ref_model

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = sorted((ROOT / "models").glob("*/config.json"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.parent.name)
def test_rust_and_reference_agree(path: Path) -> None:
    rust = model.from_hf_config(path)
    ref = ref_model.summary(json.loads(path.read_text(encoding="utf-8")))
    assert rust.summary == ref
    assert rust.name == path.parent.name


def test_unsupported_model_type(tmp_path: Path) -> None:
    d = tmp_path / "gpt2"
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "gpt2"}', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported model_type"):
        model.from_hf_config(d / "config.json")


# Published SemiAnalysis InferenceX single-node aggregated SGLang runs for Qwen/Qwen3.5-397B-A17B
# (image lmsysorg/sglang:v0.5.14-cu130, --random-range-ratio 0.8, --ignore-eos, ISL=1024, OSL=1024,
# no MTP/speculative decoding). Each tuple is:
# (machine, precision, tp, ep, concurrency, statistic, published_tpot_s, run_url).
QWEN35_PUBLISHED_LATENCY = [
    # H100 FP8 TP=8 EP=1 (2026-07-05)
    ("h100x8-nvlink", "fp8", 8, False, 1, "mean", 0.006350,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719988201/attempts/1"),
    ("h100x8-nvlink", "fp8", 8, False, 4, "mean", 0.008067,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719988201/attempts/1"),
    ("h100x8-nvlink", "fp8", 8, False, 8, "mean", 0.009975,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719988201/attempts/1"),
    # H200 FP8 TP=8 EP=8 (2026-07-04)
    ("h200x8-nvlink", "fp8", 8, True, 4, "mean", 0.008510,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719990565/attempts/1"),
    ("h200x8-nvlink", "fp8", 8, True, 8, "mean", 0.010021,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719990565/attempts/1"),
    ("h200x8-nvlink", "fp8", 8, True, 16, "mean", 0.014239,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719990565/attempts/1"),
    ("h200x8-nvlink", "fp8", 8, True, 32, "mean", 0.019997,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719990565/attempts/1"),
    # B200 BF16 TP=8 EP=1 (2026-07-04)
    ("b200x8-nvlink", "bf16", 8, False, 4, "median", 0.005938,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719974515/attempts/1"),
    ("b200x8-nvlink", "bf16", 8, False, 16, "median", 0.010129,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719974515/attempts/1"),
    ("b200x8-nvlink", "bf16", 8, False, 32, "median", 0.013069,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719974515/attempts/1"),
    ("b200x8-nvlink", "bf16", 8, False, 64, "median", 0.017051,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719974515/attempts/1"),
    # B200 FP8 TP=4 EP=1 (2026-07-05)
    ("b200x8-nvlink", "fp8", 4, False, 4, "mean", 0.006948,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719983892/attempts/1"),
    ("b200x8-nvlink", "fp8", 4, False, 16, "mean", 0.011500,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719983892/attempts/1"),
    ("b200x8-nvlink", "fp8", 4, False, 128, "mean", 0.024835,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719983892/attempts/1"),
    ("b200x8-nvlink", "fp8", 4, False, 256, "mean", 0.032200,
     "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719983892/attempts/1"),
]  # fmt: skip


def test_qwen35_published_latency_trust_check() -> None:
    """Published-number trust check for Qwen3.5-397B-A17B against SemiAnalysis InferenceX runs on
    H100, H200 and B200 using Lamport's unmodified shipped public calibrations (fitted on other
    models and vLLM, never seeing Qwen3.5). SGLang keeps Gated DeltaNet SSM state in FP32 (matching
    ``mamba_ssm_dtype: "float32"`` in the config); ``--random-range-ratio 0.8`` gives mean lengths
    0.9 * ISL and 0.9 * OSL."""
    from lamport import _core  # noqa: PLC0415

    cfg = str(ROOT / "models" / "qwen3.5-397b-a17b" / "config.json")
    isl_mean, osl_mean = 0.9 * 1024, 0.9 * 1024
    ctx = isl_mean + osl_mean / 2.0
    abs_errors: list[float] = []
    for mach, prec, tp, ep, conc, stat, published_s, _url in QWEN35_PUBLISHED_LATENCY:
        mpath = str(ROOT / "machines" / f"{mach}.yaml")
        cpath = str(ROOT / "calibrations" / "public" / f"{mach}.vllm.calib.yaml")
        plan = json.dumps(
            {
                "tp": tp,
                "dp": 1,
                "pp": 1,
                "expert_parallel": ep,
                "weight_format": prec,
                "kv_format": "fp8" if prec == "fp8" else "bf16",
                "state_format": "fp32",
            }
        )
        state_doc: dict[str, object] = {"contexts": [ctx] * conc}
        if stat == "mean" and conc > 1:
            state_doc["prefill_tokens"] = round((conc - 1) * isl_mean / osl_mean)
            state_doc["prefill_context"] = 0
        state = json.dumps(state_doc)
        unc = json.loads(_core.CostModel(cfg, mpath, "{}", None).step(plan, state))
        cal = json.loads(_core.CostModel(cfg, mpath, "{}", cpath).step(plan, state))
        assert unc["feasible"] and cal["feasible"], (mach, prec, tp, conc)
        # Uncalibrated uses datasheet peaks and minimal overheads, so it sits below measured TPOT.
        assert unc["tpot"] < published_s, (mach, prec, tp, conc, unc["tpot"], published_s)
        rel_err = abs(cal["tpot"] / published_s - 1.0)
        assert rel_err < 0.20, (mach, prec, tp, conc, cal["tpot"], published_s, rel_err)
        abs_errors.append(rel_err)
    abs_errors.sort()
    median_err = abs_errors[len(abs_errors) // 2]
    assert median_err < 0.10, f"median |error| {median_err:.1%} over {len(abs_errors)} points"


# Published SGLang Cookbook primary serving benchmarks on NVIDIA B200 (Apache-2.0, pinned at
# sgl-project/sglang commit 3babbdb3af8470f493a55ae2033abcde8aa0f999):
# - GLM-4.7 (glm4_moe): nvidia/GLM-4.7-NVFP4, TP=2, BF16 KV, SGLang 0.5.12 (§5.1.4.1, 4K/1K)
# - GLM-4.7-Flash (glm4_moe_lite): zai-org/GLM-4.7-Flash, TP=1, BF16 weights & KV, SGLang 0.5.7
#   with --attention-backend triton (§5.1, Chat 1K/1K, Reasoning 1K/8K, Summarization 8K/1K).
# Each tuple is: (model, weight_format, kv_format, tp, concurrency, mean_isl, mean_osl,
#                 published_mean_tpot_s, source_url).
_SGLANG_GLM47_URL = (
    "https://github.com/sgl-project/sglang/blob/3babbdb3af8470f493a55ae2033abcde8aa0f999"
    "/docs/cookbook/autoregressive/GLM/GLM-4.7.mdx"
)
_SGLANG_GLM47_FLASH_URL = (
    "https://github.com/sgl-project/sglang/blob/3babbdb3af8470f493a55ae2033abcde8aa0f999"
    "/docs/cookbook/autoregressive/GLM/GLM-4.7-Flash.mdx"
)
GLM4_PUBLISHED_LATENCY = [
    # GLM-4.7 NVFP4 TP=2 on B200 (SGLang 0.5.12, EOS-enabled random 4K/1K)
    ("glm-4.7", "nvfp4", "bf16", 2, 1, 8105 / 5, 2674 / 5, 0.00905, _SGLANG_GLM47_URL),
    ("glm-4.7", "nvfp4", "bf16", 2, 16, 179772 / 80, 39657 / 80, 0.02098, _SGLANG_GLM47_URL),
    ("glm-4.7", "nvfp4", "bf16", 2, 128, 1453591 / 640, 308740 / 640, 0.06594, _SGLANG_GLM47_URL),
    # GLM-4.7-Flash BF16 TP=1 on 1x B200 (SGLang 0.5.7, --attention-backend triton)
    ("glm-4.7-flash", "bf16", "bf16", 1, 1, 6101 / 10, 4220 / 10, 0.00875, _SGLANG_GLM47_FLASH_URL),
    ("glm-4.7-flash", "bf16", "bf16", 1, 16, 39668 / 80, 40805 / 80, 0.01803,
     _SGLANG_GLM47_FLASH_URL),
    ("glm-4.7-flash", "bf16", "bf16", 1, 100, 249831 / 500, 252662 / 500, 0.03226,
     _SGLANG_GLM47_FLASH_URL),
    ("glm-4.7-flash", "bf16", "bf16", 1, 1, 6101 / 10, 44462 / 10, 0.01094,
     _SGLANG_GLM47_FLASH_URL),
    ("glm-4.7-flash", "bf16", "bf16", 1, 16, 39668 / 80, 318306 / 80, 0.02036,
     _SGLANG_GLM47_FLASH_URL),
    ("glm-4.7-flash", "bf16", "bf16", 1, 64, 158939 / 320, 1301025 / 320, 0.03051,
     _SGLANG_GLM47_FLASH_URL),
    ("glm-4.7-flash", "bf16", "bf16", 1, 1, 41941 / 10, 4220 / 10, 0.01263,
     _SGLANG_GLM47_FLASH_URL),
    ("glm-4.7-flash", "bf16", "bf16", 1, 16, 300020 / 80, 41669 / 80, 0.02787,
     _SGLANG_GLM47_FLASH_URL),
    ("glm-4.7-flash", "bf16", "bf16", 1, 64, 1273893 / 320, 170000 / 320, 0.05806,
     _SGLANG_GLM47_FLASH_URL),
]  # fmt: skip


def test_glm4_published_latency_trust_check() -> None:
    """Published-number trust check for GLM-4.7 (``glm4_moe``) and GLM-4.7-Flash
    (``glm4_moe_lite``) against 12 primary SGLang Cookbook runs on NVIDIA B200 using Lamport's
    unmodified shipped ``b200x8-nvlink.sglang.calib.yaml`` (fitted on DeepSeek-R1 and
    Qwen3-235B-A22B, never seeing any GLM checkpoint, TP=1/TP=2, NVFP4, or the Triton MLA
    backend)."""
    from lamport import _core  # noqa: PLC0415

    mpath = str(ROOT / "machines" / "b200x8-nvlink.yaml")
    cpath = str(ROOT / "calibrations" / "public" / "b200x8-nvlink.sglang.calib.yaml")
    abs_errors: list[float] = []
    for name, wfmt, kvfmt, tp, conc, isl, osl, published_s, _url in GLM4_PUBLISHED_LATENCY:
        cfg = str(ROOT / "models" / name / "config.json")
        plan = json.dumps(
            {
                "tp": tp,
                "dp": 1,
                "pp": 1,
                "expert_parallel": False,
                "weight_format": wfmt,
                "kv_format": kvfmt,
            }
        )
        ctx = isl + osl / 2.0
        state_doc: dict[str, object] = {"contexts": [ctx] * conc}
        if conc > 1:
            state_doc["prefill_tokens"] = round((conc - 1) * isl / osl)
            state_doc["prefill_context"] = 0
        state = json.dumps(state_doc)
        unc = json.loads(_core.CostModel(cfg, mpath, "{}", None).step(plan, state))
        cal = json.loads(_core.CostModel(cfg, mpath, "{}", cpath).step(plan, state))
        assert unc["feasible"] and cal["feasible"], (name, wfmt, tp, conc)
        # Uncalibrated uses datasheet peaks and minimal overheads, so it sits below measured TPOT.
        assert unc["tpot"] < published_s, (name, wfmt, tp, conc, unc["tpot"], published_s)
        abs_errors.append(abs(cal["tpot"] / published_s - 1.0))
    abs_errors.sort()
    median_err = abs_errors[len(abs_errors) // 2]
    assert median_err < 0.35, f"median |error| {median_err:.1%} over {len(abs_errors)} points"
