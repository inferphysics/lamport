# Public calibrations

Calibrations fitted to **published** end-to-end measurements by `lamport calibrate public`. Use `--calibration public` before anyone has run the calibration kit on the hardware; Lamport picks the file for your machine and prints its measured accuracy from `index.json`. Method, held-out accuracy and limits: [docs/design/public-calibration.md](../../docs/design/public-calibration.md).

For a calibrated engine comparison, use `lamport plan --engine vllm --engine sglang --calibration public`.
Each engine is planned with its own file; a missing file is reported and excluded from the pick.

| File | Machine | Engine |
|---|---|---|
| `h100x8-nvlink.vllm.calib.yaml` | 8× H100 SXM, NVLink | vLLM |
| `h200x8-nvlink.vllm.calib.yaml` | 8× H200, NVLink | vLLM |
| `h200x8-nvlink.sglang.calib.yaml` | 8× H200, NVLink | SGLang |
| `h200x8-nvlink.trtllm.calib.yaml` | 8× H200, NVLink | TensorRT-LLM |
| `b200x8-nvlink.vllm.calib.yaml` | 8× B200, NVLink | vLLM |
| `b200x8-nvlink.sglang.calib.yaml` | 8× B200, NVLink | SGLang |
| `b200x8-nvlink.trtllm.calib.yaml` | 8× B200, NVLink | TensorRT-LLM |
| `mi300x8-xgmi.vllm.calib.yaml` | 8× MI300X, Infinity Fabric | vLLM |
| `mi300x8-xgmi.sglang.calib.yaml` | 8× MI300X, Infinity Fabric | SGLang |
| `mi325x8-xgmi.vllm.calib.yaml` | 8× MI325X, Infinity Fabric | vLLM |
| `mi325x8-xgmi.sglang.calib.yaml` | 8× MI325X, Infinity Fabric | SGLang |
| `mi355x8-xgmi.vllm.calib.yaml` | 8× MI355X, Infinity Fabric | vLLM |
| `mi355x8-xgmi.sglang.calib.yaml` | 8× MI355X, Infinity Fabric | SGLang |

They describe the engine as published, over the versions listed in each file's `environment`, and not your deployment. Your own `lamport calibrate fit` result takes precedence.

## Corpus and credits

`corpus/` holds the published points, one strict YAML file per publisher, each point with its source URL:

- `inferencemax.yaml` (fit, **not committed**): download it with `python experiments/public_calibration/fetch_inferencemax.py`. It comes from the public API of [SemiAnalysis InferenceMAX / InferenceX](https://github.com/SemiAnalysisAI/InferenceX), and each point links to the GitHub Actions run it came from. The code repository is Apache-2.0, but no licence is stated for its result data, so Lamport doesn't redistribute it. The fetcher pins all models to 2026-12-17 (3,552 points, [file SHA-256](../../experiments/public_calibration/README.md)). Refresh older local copies before fitting. The [MI325X](../../experiments/public_calibration/README.md#mi325x-sglang) and [MI355X](../../experiments/public_calibration/README.md#mi355x-sglang) SGLang fits use verified launch settings for Qwen3.5 and DeepSeek-R1, the [TensorRT-LLM](../../experiments/public_calibration/README.md#tensorrt-llm) fit uses verified launch settings for its selected runs, and the B200 vLLM gpt-oss-120b rows record the FP8 KV cache from their stored launch logs.
- `sglang.yaml` (fit, **committed**): 172 SGLang measurements across 5 GPUs (`b200x8-nvlink`, `h200x8-nvlink`, `mi300x8-xgmi`, `a100x8-nvlink`, `h100x8-nvlink`) and 11 models from the Apache-2.0 [SGLang Cookbook](https://github.com/sgl-project/sglang/tree/main/docs/cookbook/autoregressive) (pinned commits), the [LMSYS gpt-oss blog](https://lmsys.org/blog/2025-08-27-gpt-oss/) and GPUStack ([Qwen](https://github.com/gpustack/gpustack/blob/38cba5a24d8c946ec3ccc2ff5622add6d6821fa5/docs/performance-lab/qwen3-235b-a22b/a100.md#L115-L145) and [GLM](https://github.com/gpustack/gpustack/blob/38cba5a24d8c946ec3ccc2ff5622add6d6821fa5/docs/performance-lab/glm-4.5-air/a100.md#L115-L206)). Combined with `inferencemax.yaml`, it ships the multi-model SGLang calibrations on 8× H200, 8× B200 and 8× MI300X. The [A100 folds](../../experiments/public_calibration/README.md#a100-sglang) are evaluation-only.
- `nim.yaml` (validation only): the [NVIDIA NIM benchmarking page](https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.html).
- `amd.yaml` (validation only): the AMD ROCm blog, [*LLM Inference*](https://rocm.blogs.amd.com/artificial-intelligence/LLM_Inference/README.html).

To refit:
1. Run `python experiments/public_calibration/fetch_inferencemax.py`.
2. Run `python experiments/public_calibration/evaluate.py`. It refits every file here and reports held-out accuracy.

The NIM and AMD files come from `convert.py`, run over the collected tables.
