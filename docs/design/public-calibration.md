# Public calibration

`lamport calibrate public` fits a machine's calibration to **published** end-to-end measurements, so a plan can be calibrated before anyone has run the kit on the hardware. The repository ships the corpus, the fitted calibrations and the experiment that measures their held-out accuracy.

```sh
lamport plan --model models/llama-3.1-70b --machine machines/h100x8-nvlink.yaml \
  --concurrency 32 --context 2048 --weights fp8 --calibration public
# public calibration for h100x8-nvlink (vllm): TPOT median error 5% on held-out benchmark runs,
#   8% on a held-out model, 11% against NVIDIA NIM (never fitted)
#   TTFT (prefill calibrated): median error 12% on held-out runs, 9% on a held-out model

# refit, or fit another machine or engine
lamport calibrate public calibrations/public/corpus/inferencemax.yaml \
  --machine h200x8-nvlink --engine vllm --held-out
```

`--calibration public` (on `plan`, `size`, `pd`, `afd` and `report`) picks `calibrations/public/<machine>.<engine>.calib.yaml` from the machine file's name. The engine is the plan's first `--engine`, else vLLM; `public:<engine>` names it. Lamport prints that calibration's measured accuracy from `calibrations/public/index.json`, which `evaluate.py` writes alongside the files. A machine without a public calibration is refused, with the list of those that exist.

`--json` prints the fit as JSON on stdout instead of text: each estimate with its 95% interval, the fitted and uncalibrated errors, and, when asked for, the held-out and prefill results (schema `calib-public-v1`). The calibration file is written either way.

A public calibration describes **vLLM or SGLang as published**, on that GPU, over the corpus's models and versions. It isn't a calibration of your deployment: your own kit run (`lamport calibrate kit`/`fit`) always takes precedence.

## Why

Uncalibrated, Lamport's absolute predictions are optimistic by 39–60% on the GPUs below. The three spot checks in the [accuracy statement](../accuracy.md) showed 20–36%; the larger corpus shows the gap is wider and systematic. It comes from three things the datasheet doesn't give:

- the share of datasheet bandwidth a real decode reaches;
- the latency of a real collective;
- the host time per step.

All three are machine parameters that published results pin down.

## The corpus

`calibrations/public/corpus/` holds one strict YAML file per publisher. The InferenceMAX file is downloaded from SemiAnalysis's public API by `experiments/public_calibration/fetch_inferencemax.py`, not committed, because no licence is stated for that data. The SGLang, NIM and AMD files are committed. Every file is strict: `load_corpus` rejects unknown keys, snippet-only evidence and unit mismatches. Every point records:

- the source URL;
- the engine and version;
- the model, the machine file, TP and the formats;
- the metric, its statistic (mean or median), the concurrency and the input/output lengths.

| File | Publisher | Role | Points |
|---|---|---|---|
| `inferencemax.yaml` (downloaded) | SemiAnalysis InferenceMAX (InferenceX) public API, 39 benchmark runs (2026-12-17) | **fit** | 1,184 TPOT (vLLM, SGLang, TensorRT-LLM) |
| `sglang.yaml` | SGLang Cookbook (`sgl-project/sglang`, Apache-2.0) & LMSYS blog, 9 pages | **fit** (SGLang) | 163 (B200, H200, MI300X, A100, H100; 10 models) |
| `nim.yaml` | NVIDIA NIM benchmarking page | validation only | 438 |
| `amd.yaml` | AMD ROCm blog, *LLM Inference* (static-batch latency) | validation only | 32 |

**Selection.** The InferenceMAX points are single-node, aggregated serving on one engine instance (TP ≤ 8, GPUs used = TP), with no speculative decoding or MTP. They cover Llama-3.3-70B (Llama-3.1-70B's architecture) in FP8 and FP4, gpt-oss-120b (MXFP4 experts), DeepSeek-R1 (FP8) and Qwen3.5-397B-A17B (BF16 and FP8 on MI325X and MI355X SGLang). InferenceMAX draws input and output lengths uniformly in [0.8L, L] with `--ignore-eos`, so the corpus records the mean, 0.9L. `fetch_inferencemax.py` applies this selection to the API's records, and records the KV cache format from stored reproduce logs: both B200 vLLM gpt-oss-120b runs (v0.15.1 and v0.22.0) pass `--kv-cache-dtype fp8`; the [gpt-oss KV update](../../experiments/public_calibration/README.md#gpt-oss-kv) leaves every other format unchanged. The fetcher pins all four queries to 2026-12-17. Refresh any older copy before running `evaluate.py` or `serving.py`. The [MI325X SGLang update](../../experiments/public_calibration/README.md#mi325x-sglang) adds 90 measurements and corrects the KV format and provenance on 45 DeepSeek-R1 measurements.

For the serving fit and replay, [the Llama launchers](../../experiments/public_calibration/README.md#b200-and-mi355x-kv-precision-for-vllm) establish FP8 KV on another 180 configurations. The in-memory conversion preserves the downloaded file, IDs, measurements and source groups.

The downloaded `inferencemax.yaml` contains 1,184 measurements each of TPOT, TTFT and throughput. Its file SHA-256 is `e296636cd2171584c300657095823d318ff25d063f8d5219a6d891199730d8e1`. Each shipped calibration's `data_sha256` covers only its fitted points, including any shipped prefill fit. `convert.py` builds the NIM and AMD files from the collected tables.

`sglang.yaml` applies the same single-node, aggregated, non-speculative, no-DP-attention selection to the official SGLang Cookbook (`sglang.benchmark.server_traffic` / `sglang serve`) and LMSYS `gpt-oss` blog (`bench_one_batch_server` at batch size 1). Cookbook `random` and ShareGPT runs print exact total input tokens, generated tokens and successful requests, so the corpus records each run's exact mean ISL and OSL alongside verbatim mean TPOT, median TTFT (or mean TTFT where only mean is printed) and output throughput. It spans DeepSeek-R1-0528, gpt-oss-120b, Qwen3-Next-80B-A3B and Qwen3-235B-A22B on 8× B200; Gemma-4-12B, Gemma-4-26B-A4B and Gemma-4-31B (text-only runs, TP1/TP2) on 8× H200; DeepSeek-V3.1, Llama-4-Scout, Llama-4-Maverick, Gemma-4-26B-A4B and Gemma-4-31B on 8× MI300X; Llama-3.1-70B on 8× A100; and gpt-oss-120b batch-1 throughput on B200 and H100.

Points the uncalibrated model can't fit in memory are left out of every fit and every score, and counted (at most 3 per machine). For these, Lamport's capacity reserve says no, where the engine queues requests instead.

## Predicting a published number

Each point is predicted through the same Rust cost model `lamport plan` uses, with the published split (TP, formats), weights and KV in HBM:

- **Mean TPOT (or ITL) at concurrency C, continuous batching.** A decode step of C requests at the mean decode context `isl + osl/2`, mixed with other requests' prompts. Prompts arrive at `r = (C − 1)/osl` per step.
  - A new prompt takes the slot of a request that finished. For `r ≤ 1`, a share `r` of steps therefore has one prefill alongside **C − 1** decodes. The rest have C decodes.
  - More generally, assume evenly staggered completions. With `n = floor(r)`, a share `r − n` of steps has n + 1 replacements and the rest have n. A step with k replacements has C − k decoding contexts and `k × isl` prompt tokens. As in the [simulator](../../python/lamport/simulate.py), the step combines those tokens into one prefill. This approximates attention work when multiple prompts arrive together.
  - Counting a replacement twice can reject a feasible batch. The [synthetic capacity test](../../tests/python/test_public_calibration.py) uses 11 concurrent requests on B200. Eleven decodes fit and a prefill with ten decodes fits. A prefill with eleven decodes would exceed the memory limit.

  A median is the pure decode step. An earlier version spread prompt tokens evenly over all steps. That made every step of a mixture-of-experts model read almost every expert, and it over-predicted gpt-oss by 50–90% at 8k-token prompts. Whole prompts fixed it, and halved the error on held-out models on H100 and H200.
- **Throughput at concurrency C:** C over the mean step.
- **End-to-end latency of a static batch B:** one prefill of `B·isl` tokens, then `osl − 1` decode steps, summed by Simpson's rule as the context grows.

### Matrix shape on ROCm

When the published engine tag identifies an upstream `vllm/vllm-openai-rocm` image on a known [gfx942 device](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html) (MI300X or MI325X), the public predictor accounts for the physical MXFP4 routed matrices. vLLM [splits the intermediate width across TP](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/model_executor/layers/fused_moe/layer.py#L267) before [rounding the shard](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/model_executor/layers/quantization/mxfp4.py#L162-L177).

- v0.17.0 and v0.18.0 [round both axes](https://github.com/vllm-project/vllm/blob/v0.17.0/vllm/model_executor/layers/quantization/mxfp4.py#L337-L342) to [128 on gfx942](https://github.com/vllm-project/vllm/blob/v0.18.0/vllm/model_executor/layers/quantization/utils/mxfp4_utils.py#L119-L124).
- v0.19.0, v0.20.0, v0.21.0, v0.22.0 and v0.23.0 use [256 on that ROCm path](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py#L680-L682).

For instance a 2880 × 2880 expert projection at TP 8 gives a 2880 × 360 local matrix, physically 2944 × 384 or 3072 × 512. The estimate charges all padded elements to the existing expert format and assumes dense work over that shape. Masked tail work and transaction reuse can differ. Other engines, unreviewed tags and gfx950 (where the backend can differ) keep the logical shape. This rule has no fitted coefficient. Ordinary plans only apply it if the caller supplies [the physical alignment](cost-model.md).

### Software-dequantised MXFP4 kernels

Hopper (SM90: H100, H200) and CDNA3 (gfx942: MI300X, MI325X) lack native 4-bit matrix units, so MXFP4 MoE expert GEMMs dequantise weights to BF16 in software. The achieved compute rate depends on the engine version and dispatched kernel, so `public.py` sets `Plan.software_dequant` only for verified upstream vLLM images on those GPUs (native-FP4 GPUs — B200 and MI355X — other engines, and unreviewed tags keep 1.0):

- **Hopper (SM90) `vllm/vllm-openai` v0.17.0–v0.23.0 → `0.48`:** InferenceMAX's H100 (`v0.18.0`, `v0.21.0`) and H200 (`v0.18.0`, `v0.22.0`) gpt-oss-120b launchers (`benchmarks/single_node/gptoss_fp4_h100.sh`, `gptoss_fp4_h200.sh`) set `VLLM_MXFP4_USE_MARLIN=1`, which dispatches [vLLM Marlin](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py#L525-L533) (`MarlinExperts`). In the [vLLM Humming blog](https://vllm.ai/blog/2026-10-21-humming) (`humming-w4a16-moe-performance-en.svg`, SM90 H200 MXFP4 MoE, cold L2, `M = 2048–8192`), Humming Grouped is 1.900–2.212× (mean 2.091×) faster than vLLM Marlin (`1 / 2.091 = 0.478×`, rounded `0.48`), while Humming W4A16 reaches 0.964–1.036× (mean 0.995×) of cuBLAS BF16 (`humming-w4a16-performance-en.svg`). Starting in [vLLM v0.32.0](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/quantization/utils/humming/priority.py#L10-L43), Humming is prioritised ahead of Marlin on SM90, so v0.32.0+ keeps 1.0.
- **CDNA3 (gfx942) `vllm/vllm-openai-rocm` v0.17.0–v0.23.0 → `0.38`:** InferenceMAX's MI300X (`v0.17.0`) and MI325X (`v0.17.0`, `v0.22.0`) gpt-oss-120b runs are assumed to use Triton W4A16 MXFP4 MoE (`triton_kernels` `matmul_ogs`), because [AITER CK rejects non-gfx950](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py#L420-L426) and `AITER_TRITON_MXFP4_BF16` did not exist yet; both Triton paths decompose `tl.dot_scaled(..., "e2m1")` into a software VALU dequant chain on gfx942. On MI300X in [`ROCm/aiter#8454`](https://github.com/ROCm/aiter/pull/8454) (Triton `moe_gemm_a16w4`, `M = 8192`, TP4 and TP8, physical 256-padded shapes matching the reported 2.24 / 1.49 GiB copy sizes so padding is not double-counted with `expert_alignment`), the four `w13`/`w2` projections reach 185.8–264.5 TFLOPS (geomean 221.2 TFLOPS), which is `221.2 / 575.9 = 0.384×` (rounded `0.38`) of `hipBLASLt` BF16 at `M = 4096` on MI300X in [`ROCm/aiter#6778`](https://github.com/ROCm/aiter/pull/6778) (523.0–625.3 TFLOPS, geomean 575.9 TFLOPS across 8 shapes).
- **SGLang:** InferenceMAX has no SGLang gpt-oss-120b runs (only DeepSeek-R1 FP8). SGLang `0.5.1.post3` dispatches `triton_kernels` and `1.0.0` dispatches FlashInfer CUTLASS SM90 W4A16 / Humming W4A8, not vLLM Marlin, so SGLang keeps 1.0.

This rule has no fitted coefficient. Ordinary plans only apply it if the caller supplies `software_dequant`.

### Triton on gfx942

The public path assumes Triton W4A16 for GPT-OSS-120B with BF16 dense weights and MXFP4 experts, TP 1/2/4/8, PP = DP = 1 and no expert parallelism. It sets `triton_moe` only for the following upstream ROCm images. This uses the same plan in calibration and serving.

| vLLM image tag | InferenceX launcher | Pinned ROCm Triton | Row tile below 512 mean routes |
|---|---|---|---|
| [v0.17.0](https://github.com/vllm-project/vllm/blob/b31e9326a7d9394aab8c767f8ebe225c65594b60/docker/Dockerfile.rocm_base#L1-L3) | [MI300X](https://github.com/SemiAnalysisAI/InferenceX/blob/5261b0a2d8697e4f9f16f701fa8c5bb5f02409cb/benchmarks/single_node/gptoss_fp4_mi300x.sh#L35-L59), [MI325X](https://github.com/SemiAnalysisAI/InferenceX/blob/87250a0e220c20993c0101f4fb892eaea0ed231b/benchmarks/single_node/gptoss_fp4_mi325x.sh#L35-L52) | [57c693b6](https://github.com/ROCm/triton/blob/57c693b627fe058878ade4163a0a8df95d9fefa1/python/triton_kernels/triton_kernels/matmul_ogs_details/opt_flags.py#L54-L75) | 16, 32, 64 or 128 |
| [v0.22.0](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/docker/Dockerfile.rocm_base#L1-L3) | [MI325X](https://github.com/SemiAnalysisAI/InferenceX/blob/7022b891817cc2074f7ecbf49aeda3e969b2187e/benchmarks/single_node/gptoss_fp4_mi325x.sh#L36-L59) | [ba5c1517](https://github.com/ROCm/triton/blob/ba5c1517e6f5906761cf5783036efb587026208d/python/triton_kernels/triton_kernels/matmul_ogs_details/opt_flags.py#L66-L90) | 32 or 64 |

In [v0.17.0](https://github.com/vllm-project/vllm/blob/b31e9326a7d9394aab8c767f8ebe225c65594b60/vllm/model_executor/layers/quantization/mxfp4.py#L173-L182) dispatch depends on the Triton library being available. The v0.22.0 launch enables AITER, but the [CK check](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py#L420-L426) and [W4A8 check](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a8_moe.py#L195-L201) require gfx950. We assume the [Triton path](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/experts/gpt_oss_triton_kernels_moe.py#L439-L500) with the default tile selector. The March sweep uses the same image tag as the March launcher update. We lack its job log. None of the sweeps provide a kernel trace or a verified image digest at execution.

The old and new kernels [wrap the row index](https://github.com/ROCm/triton/blob/57c693b627fe058878ade4163a0a8df95d9fefa1/python/triton_kernels/triton_kernels/matmul_ogs_details/_matmul_ogs.py#L158-L178) or [map it back into the expert](https://github.com/ROCm/triton/blob/ba5c1517e6f5906761cf5783036efb587026208d/python/triton_kernels/triton_kernels/matmul_ogs_details/_matmul_ogs.py#L186-L238). A last partial tile still incurs [matrix work](https://github.com/ROCm/triton/blob/ba5c1517e6f5906761cf5783036efb587026208d/python/triton_kernels/triton_kernels/matmul_ogs_details/_matmul_ogs.py#L365-L386). With 1,055 tokens and four routes among 128 experts, the floored mean is 32. At 1,056 tokens it reaches 33, so both versions switch from 32 to 64 rows per tile. Each expert rounds its own load to that tile.

The 0.38 rate above uses logical routes in the numerator. [The source benchmark](https://github.com/ROCm/aiter/pull/8454) has 8,192 tokens, six routes and 384 experts. Its [selector](https://github.com/ROCm/aiter/blob/796e2fde73fb34b63d3927652ab224c78728fe9f/aiter/ops/triton/moe/moe_routing/routing.py#L303-L315) gives a 128-row tile. Under independent uniform routing its expected executed/logical row ratio is 1.476515, including the last tile of each expert. We divide target executed rows by that ratio before applying the existing rate to the matrix work. This avoids charging source padding twice. The effective speed per executed row cannot exceed BF16. See [§14](cost-model.md#14-interpretations-fixed-by-the-reference-implementation-v01) for the formula.

This transfer assumes comparable relative costs per executed row between the DeepSeek benchmark and GPT-OSS. Kernel versions, matrix shapes, routing skew and locality can all break that assumption. The H200 source instead compares two grouped kernels and does not isolate the padding cost of either one.

### Marlin on H200

For tensor-parallel GPT-OSS-120B with BF16 activations and MXFP4 experts, the InferenceX launchers set `VLLM_MXFP4_USE_MARLIN=1`. The default public calibration and replay set `Plan.marlin_moe` on H200 NVLink for the images below, with one replica, one pipeline stage, no expert parallelism and TP 1, 2, 4 or 8.

| vLLM image tag | Launcher | CUDA matrix layout | BF16 row tiles |
|---|---|---|---|
| [v0.18.0](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/model_executor/layers/quantization/mxfp4.py#L158-L169) | [H200](https://github.com/SemiAnalysisAI/InferenceX/blob/cec542a9a93c9527688569e7c01ac76e98f3d4aa/benchmarks/single_node/gptoss_fp4_h200.sh#L47-L52) | [MXFP4](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/model_executor/layers/quantization/mxfp4.py#L322-L336) | [Marlin](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/model_executor/layers/fused_moe/fused_marlin_moe.py#L308-L324) |
| [v0.22.0](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py#L525-L533) | [H200](https://github.com/SemiAnalysisAI/InferenceX/blob/f6de379efb2a7c28e4584dc36bf30d018a748d9c/benchmarks/single_node/gptoss_fp4_h200.sh#L52-L57) | [MXFP4](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py#L657-L670) | [Marlin](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py#L325-L340) |

The [model config](../../models/gpt-oss-120b/config.json) gives 128 experts with four routes per token. The hidden width grows from 2880 to 3072. At TP 1, 2, 4 and 8 the local intermediate widths become 2944, 1536, 768 and 384. The [router aligns tokens per expert](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/moe_align_block_size.py#L20-L56). The CUDA kernel [masks invalid input rows](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/csrc/moe/marlin_moe_wna16/marlin_template.h#L599-L628) and [executes tiled matrix instructions](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/csrc/moe/marlin_moe_wna16/marlin_template.h#L1407-L1425). For example, a batch of 128 tokens has 512 routes and a tile height of 8. Each nonempty expert executes a multiple of eight rows. This affects both prefill and mixed steps.

We assume independent routing between tokens and retain the existing 0.48 software rate for executed matrix work. The [effective rate](#software-dequantised-mxfp4-kernels) comes from H200 and may already include some padding cost. We have no isolated measurement of the cost of the padding or kernel traces from the benchmark images. [Cost model §14](cost-model.md#14-interpretations-fixed-by-the-reference-implementation-v01) specifies the expectation.

#### H100 without single-rank anchors

The [0.18.0 launcher](https://github.com/SemiAnalysisAI/InferenceX/blob/cec542a9a93c9527688569e7c01ac76e98f3d4aa/benchmarks/single_node/gptoss_fp4_h100.sh#L28) and [0.21.0 launcher](https://github.com/SemiAnalysisAI/InferenceX/blob/be81eacf47ae025a9b141585ae321687a19ffe50/benchmarks/single_node/gptoss_fp4_h100.sh#L35) also request Marlin on H100 NVLink. The latter uses the same [TP layout](https://github.com/vllm-project/vllm/blob/ad7125a431e176d4161099480a66f0169609a690/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py#L569-L574) and [BF16 tile rule](https://github.com/vllm-project/vllm/blob/ad7125a431e176d4161099480a66f0169609a690/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py#L323-L340). No running kernel trace is available.

H100 lacks TP 1 observations for both models. With uniform routing, charging Marlin padding there reverses the dense TP/PP order in [decision 0013](../decisions/0013-pp-stage-engine-overhead.md). Which experts are touched also changes HBM traffic, so the fit can mistake expert reuse for a higher read bandwidth. For these two launches we supply an independent workload prior for GPT-OSS-120B. The planner still uses the ordinary public calibration. Only the two matching launch configurations get this prior in prediction and replay.

The prior is adapted from [Whitebad Labs, MoE routing traces, gptoss_v1](https://huggingface.co/datasets/whitebadlabs/moe-routing-traces/tree/7dd8d9cca234d89d4a39fe714855a04beff48477/gptoss) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [aggregate](../../python/lamport/_gpt_oss_routing.py) contains counts only. For each phase, use the 905 calibration requests, count expert ids by domain and layer, sort each 128-bin row and sum the sorted rows. Divide by the 36 layers and the corresponding token count (213,078 decode steps or 292,565 prompt tokens). The first output token comes from prefill. Neither timings nor evaluation requests enter the histograms.

For a step with d decode and m prompt tokens, approximate each expert's inclusion probability by (d·p_decode + m·p_prefill)/(d + m). This preserves four routes per token and assumes equal ranks across phases. Each expert's marginal count is approximated by a binomial, including on mixed steps. An explicit state distribution takes precedence. With no prior and no explicit distribution, routing stays uniform.

**Transfer limits.** On the 295 held-out trace requests, sampling 64 independent active tokens from one domain at a time touched 75.95 experts per layer on average. The prior predicts 77.21 and uniform routing predicts 111.22. With one whole prompt plus 64 such decodes, observed touches averaged 101.61 and the prior predicts 107.56. Tokens in the same prompt are correlated. The traces use real prompts, greedy decoding, prefix caching and vLLM 0.33.0. InferenceX uses random tokens and different engine versions. This is a workload assumption. The router itself does not depend on the GPU.

Keep the H200 calibration with its TP 1 anchors. Applying the same workload prior there increased held-out-source TPOT error from 4.00% to 6.08% and held-out-model TPOT error from 8.40% to 12.74% in full two-stage development refits. On H100 the source-held TTFT error at low load falls from 25.37% to 12.41%, while source-held TPOT rises from 3.91% to 4.25%. These checks exclude each entire source before both fits. The stage-1-only figures in the table below measure a different quantity.

### MoE expert skew

- **Zipfian MoE expert popularity (`α = 1.0`, `assumed`, native-precision MoE kernels only).** Serving studies document skewed/Zipfian MoE expert activation distributions (MoE-Infinity, arXiv:2401.14361; Pre-gated MoE, arXiv:2308.12066; Lina, USENIX ATC 2023), though InferenceMAX uses synthetic random-token prompts whose exact expert histogram has not been published, so `α = 1.0` is explicitly labelled **`assumed`**. Under uniform i.i.d. expert selection, native-FP4 `gpt-oss-120b` decode runs on B200 and MI355X imply >94% of HBM3e peak bandwidth (vs 55–81% for Llama-3.1-70B on the same GPUs). `public.Predictor` applies a canonical water-filled Zipf (`α = 1.0`, summing to `top_k`) expert popularity read from each model's `config.json` **only** when the machine's `peak_flops_per_s` natively supports the expert format (or its unscaled base format). The software-dequantised MXFP4 paths use uniform routing except for the [two H100 launches](#h100-without-single-rank-anchors).

## The fit

- **Parameters,** per machine and engine (`--params`, default `bw,hop,c0`):

  | Name | Meaning | Written to the calibration file as |
  |---|---|---|
  | `bw` | achieved share of the fast tier's datasheet read bandwidth | `tier_read_bytes_per_s` |
  | `hop` | latency per hop at the machine's fabric level | `alpha_s` |
  | `c0` | host time per step | `c0_s` |
  | `layer`, `decode`, `prefill` | per-layer overhead, compute efficiencies (optional) | `overhead_layer_s`, `efficiency` |

- **Estimation.** The default is maximum a posteriori on log-ratio residuals `ln(predicted/published)`, by Levenberg–Marquardt.
  - Each parameter has a log-normal prior centred on its uncalibrated default, one sigma being a factor of 3. A parameter the data can't see stays at its default, and the result marks it.
  - Residual scale is floored at 5%, because published numbers are rounded.
  - Bounded parameters step backwards for the gradient at their cap. `bw` starts at its cap, 1.0, and a forward step into the clip would freeze it there.
- **Intervals.** 95%, from a cluster-robust (by source) sandwich covariance, with Student-t at sources − 1 degrees of freedom. Thirty rows from one benchmark run count as one witness, not thirty.
- **Why three parameters.** With all six fitted, in-sample error is lower, but predicting a model held out of the fit gets worse. On H200 the held-out error was 22% and 38%, against 18–20% with `bw,hop,c0`. The efficiencies and per-layer overhead trade off against each other and absorb model-specific effects. The default is the set that transfers.

## Held-out accuracy

`python experiments/public_calibration/evaluate.py` writes the calibrations and `results/public_calibration/summary.json`. The table reports vLLM median absolute error of mean TPOT. All vLLM rows and comparisons use the 17 December snapshot. The held-out columns measure stage 1. The in-sample column uses `in_sample_as_shipped`, including any fitted prefill efficiency. On MI300X this is 13.50% (13% rounded). The first stage alone gives 12.88% (`in_sample`).

| Machine | Points | Uncalibrated (bias) | In sample | Held-out run | Held-out model (p90) | Held-out model within 20% |
|---|---|---|---|---|---|---|
| 8× H100 SXM | 85 | 41% (−41%) | 3% | 5% | 8% (16%) | 96% |
| 8× H200 | 108 | 42% (−42%) | 4% | 5% | 8% (16%) | 97% |
| 8× B200 | 176 | 51% (−51%) | 9% | 11% | 23% (57%) | 41% |
| 8× MI300X | 112 | 55% (−55%) | 13% | 14% | 16% (35%) | 54% |
| 8× MI325X | 104 | 56% (−56%) | 17% | 27% | 27% (56%) | 40% |
| 8× MI355X | 151 | 58% (−58%) | 13% | 14% | 34% (76%) | 20% |

- **Held-out run:** each of the 5 benchmark runs per machine is predicted by a fit to the other runs.
- **Held-out model:** Llama is predicted by a fit to gpt-oss only, and gpt-oss by a fit to Llama only. This is the test that matters for planning a model nobody has measured.

**External validation**, never fitted. These are different publishers, engines or versions, and partly different models:

| Machine | Source | Points | Calibrated | Uncalibrated |
|---|---|---|---|---|
| H100 | NVIDIA NIM page (engine not stated; includes Llama-3.1-8B, absent from the fit) | 236 | **11%** (bias −7%) | 36% (−36%) |
| H200 | NVIDIA NIM page | 81 | **15%** (bias −2%) | 36% (−36%) |
| MI300X | AMD ROCm blog (vLLM 0.6.7, static batches, Llama-3.1-70B and 405B) | 32 | **5%** (bias −4%) | 55% (−55%) |

**Fitted values (vLLM):**

| Machine | Bandwidth reached | Hop latency | Host time per step |
|---|---|---|---|
| H100 | 88% [81, 95] | 24.5 µs [20.1, 29.9] | 1.3 ms [0.89, 2.0] |
| H200 | 85% [78, 92] | 15.5 µs [11.0, 21.6] | 2.1 ms [1.8, 2.5] |
| B200 | 75% [67, 83] | 20.7 µs [17.4, 24.6] | 1.3 ms [0.63, 2.6] |
| MI300X | 50% [38, 65] | 8.7 µs [2.0, 37.8] | 3.7 ms [2.8, 4.9] |
| MI325X | 63% [45, 87] | 1.6 µs [0.027, 100.6] | 6.6 ms [3.3, 13.0] |
| MI355X | 47% [40, 57] | 26.3 µs [19.8, 34.9] | 1.3 ms [0.37, 4.6] |

**How to read them.** They are *effective* values for the model as it stands, not hardware measurements. Two corroborate earlier estimates:

- H100's 88% of datasheet bandwidth matches the 80–90% that decode kernels are known to reach.
- H100's 25 µs hop latency matches the ~20 µs per small all-reduce the accuracy statement inferred from the 70B gap.

Elsewhere, a wide interval means the corpus barely constrains that value, as with hop latency on MI300X and MI325X.

### SGLang

Combining `inferencemax.yaml` (DeepSeek-R1) with `sglang.yaml` (SGLang Cookbook) provides multi-model SGLang fits on 8× H200, 8× B200 and 8× MI300X (`results/public_calibration/summary_sglang.json`). All three (`h200x8-nvlink.sglang.calib.yaml`, `b200x8-nvlink.sglang.calib.yaml` and `mi300x8-xgmi.sglang.calib.yaml`) are shipped. MI325X and MI355X ship from InferenceX alone, with Qwen3.5 as the second model on each machine. B200 was held back at 55% held-out-model error while it had only four non-DeepSeek points; nine Qwen3-235B-A22B runs (SGLang Cookbook, plain `--tp 8`) bring that to 25% (against 64% uncalibrated). Six Gemma 4 text runs on H200 (12B TP1, 26B-A4B TP1, 31B TP2; conc 1 and 100) add three non-DeepSeek models alongside InferenceMAX's DeepSeek-R1 runs, shipping H200 at 9% held-out-run and 18% held-out-model error (p90 28%, against 38% uncalibrated); four Gemma 4 text runs on MI300X (26B-A4B and 31B at TP1) bring MI300X held-out-model error from 32% (p90 78%) to 30% (p90 71%). Median absolute error of mean TPOT:

| Machine | Points (sources) | Models | Uncalibrated (bias) | In sample | Held-out run | Held-out model (p90) | Shipped |
|---|---|---|---|---|---|---|---|
| 8× H200 | 21 (4) | DeepSeek-R1, Gemma-4-12B, Gemma-4-26B-A4B, Gemma-4-31B | 38% (−38%) | 8% | **9%** | **18%** (28%) | yes |
| 8× B200 | 40 (6) | DeepSeek-R1, gpt-oss-120b, Qwen3-Next-80B-A3B, Qwen3-235B-A22B | 64% (−64%) | 15% | **19%** | **25%** (75%) | yes |
| 8× MI300X | 34 (6) | DeepSeek-R1/V3.1, Llama-4-Scout, Llama-4-Maverick, Gemma-4-26B-A4B, Gemma-4-31B | 69% (−69%) | 25% | **29%** | **30%** (71%) | yes |
| 8× MI325X | 45 (8) | DeepSeek-R1, Qwen3.5-397B-A17B | 71% (−71%) | 24% | **27%** | **27%** (53%) | yes |
| 8× MI355X | 55 (8) | DeepSeek-R1, Qwen3.5-397B-A17B | 57% (−57%) | 20% | **22%** | **13%** (46%) | yes |

**Fitted values (SGLang):**

| Machine | Bandwidth reached | Hop latency | Host time per step |
|---|---|---|---|
| H200 *(shipped)* | 75% [51, 100] | 8.7 µs [1.4, 53] *(unidentified)* | 3.6 ms [1.8, 7.2] |
| B200 *(shipped)* | 52% [35, 78] | 3.9 µs [0.2, 64] *(unidentified)* | 5.4 ms [3.5, 8.4] |
| MI300X *(shipped)* | 39% [27, 56] | 3.0 µs [0.2, 50] *(unidentified)* | 8.8 ms [2.7, 29] |
| MI325X *(shipped)* | 68% [40, 100] | 2.1 µs [0.2, 28] *(unidentified)* | 14.0 ms [8.7, 22.7] |
| MI355X *(shipped)* | 74% [48, 100] | 2.9 µs [0.2, 36] *(unidentified)* | 9.1 ms [4.7, 17.5] |

- On all three machines, fitting to `sglang.yaml` alone (never seeing InferenceMAX) already cuts error on the held-out InferenceMAX SGLang runs from 36% to 15% on H200 (`n=15`), from 66% to 19% on MI300X (`n=15`), and from 64% to 23% on B200 (`n=18`). On the never-fitted NVIDIA NIM H200 table (`n=81`, Llama-3.1-8B and 70B), the shipped H200 SGLang calibration cuts median error from 36% to 23%.
- B200 was not shipped while 27 of its 31 points were DeepSeek-R1 (61 layers, driving `c0 ≈ 5.1 ms`) and gpt-oss-120b and Qwen3-Next-80B-A3B had only two ShareGPT points each: holding out DeepSeek-R1 left four points across two disparate architectures, giving 55% held-out-model error. Qwen3-235B-A22B (94 layers, 128 experts; nine runs: standard 1k/1k at concurrency 1, 16 and 100, reasoning 1k/8k and summarization 8k/1k at 1, 16 and 64) adds a third non-DeepSeek model, so 13 of 40 points are now non-DeepSeek and held-out-model error is 25%. The 90th percentile stays high (75%), so a model unlike any in the corpus can still be far off.
- On stage-2 TTFT (concurrency ≤ 16), prefill efficiency did not beat the overhead-only baseline on both held-out tests for H200 (`n=12`, held-out run 47% vs 42%, held-out model 47% vs 50%, serving overhead 41 ms) or MI300X (`n=21`, held-out run 45% vs 37%, held-out model 51% vs 54%, serving overhead 70 ms), so prefill stays at the model default there. On B200 (`n=29` with the Qwen3-235B-A22B points; was `n=23`, 41% vs 48% and 76% vs 76%) it now does on both (held-out run 44% vs 48%, held-out model 48% vs 59%), so the B200 SGLang calibration ships prefill efficiency 0.14 [0.07, 0.28] with a 104 ms serving overhead. TTFT error stays large either way.
- On MI325X, withholding both Qwen3.5 precisions gives 30.3% median TPOT error on 30 points (71.5% uncalibrated). Withholding DeepSeek-R1 gives 22.9% on 15 points (66.0% uncalibrated). The pooled median weights Qwen twice as heavily. Across the 27 low-concurrency TTFT points, the prefill fit beats overhead alone by run (56.6% vs 59.9%) and by model (63.1% vs 72.7%). It also passes the TPOT guard (19.0% in sample including prefill). TTFT errors remain large even with that fit.
- On MI355X, holding out both Qwen3.5 precisions together gives 10.8% median TPOT error across 38 points (57.4% uncalibrated). Holding out DeepSeek-R1 gives 22.7% across 17 points (50.9% uncalibrated). These are only two model folds. Qwen3.5 dominates the pooled median and its 90th percentile is still 52.7%. The 27 low-concurrency TTFT points favour a fitted prefill efficiency by run (47.8% vs 50.3% for overhead alone) but lose by model (61.1% vs 56.6%), so prefill stays at the default.

## Prefill, from TTFT

The usual second stage estimates **prefill compute efficiency** and request overhead from median TTFT with the decode parameters fixed. Only observations at concurrency ≤ 16 enter this TTFT fit. Queueing at higher concurrency is simulated by `lamport pd`. Mean TPOT also contains mixed steps, which provide a second way to estimate prefill below.

**The prediction.** The prompt is prefilled in chunks of the engine's token budget (8,192, vLLM's online default) beside the other C − 1 requests decoding, plus `t0`.

**`t0`, the serving overhead.** This covers HTTP, tokenisation, scheduling and waiting for the step in flight. Fitting it alongside prefill efficiency keeps that efficiency from absorbing the overhead and over-predicting long prompts. We report `t0` (19–31 ms on vLLM) separately because Lamport's TTFT measures compute time.

**When prefill efficiency ships.** A published TTFT always includes serving overhead. So the baseline a fitted prefill efficiency must beat is not the bare uncalibrated model, but the default efficiency with `t0` fitted. It ships for a machine only if it beats that baseline on **both** held-out tests. When a run or model is held out, stage 1 is refitted without it too, so neither stage ever sees the data it's scored on.

**Robust to wild TTFT points.** A few published TTFTs are far off any compute model (queueing or a cold start the run didn't report), and least squares lets one of them drag `t0` and prefill efficiency for every other point. So stage 2, its held-out refits and the overhead-only baseline use a Huber loss (`fit_points(..., robust=True)`): iteratively reweighted least squares with tuning constant 1.345 on a residual scale of 1.4826 × the median absolute deviation (floored at 5%). A point more than 1.345 scales off gets weight 1.345 / |r/s|, and the sandwich covariance uses the same weights. Stage 1 (TPOT) is unchanged.

**TPOT is preserved.** Mean TPOT mixes in prefill steps, so a prefill efficiency fitted to TTFT also moves decode accuracy. Prefill efficiency therefore ships only if it is also identified (its interval narrower than half the prior's) and the file as shipped keeps stage 1's in-sample TPOT median error at or below stage 1's own held-out-run TPOT error (so any TPOT shift stays within stage 1's held-out generalization spread, with no fixed threshold). `evaluate.py` prints these numbers for each machine.

**Conditional bandwidth estimate.** Mean TPOT includes steps that also prefill new prompts. Estimating bandwidth with default prefill compute can assign part of that work to reads. If an identified prefill beats the overhead-only baseline on both nonempty holdouts but exceeds the original TPOT limit, `evaluate.py` makes one more fit of bandwidth alone to the original TPOT points. It fixes hop, host time and prefill. This applies to every machine. The number of parameters stays the same.

The conditional estimate must be identified, preserve every fitted low-concurrency TTFT prediction exactly, improve stage-1 in-sample median TPOT error and satisfy the original held-out-run bound. If this fails, test whether the mixed steps themselves identify prefill. The bandwidth interval is conditional on the fixed parameters. Stage-1 cross-validation remains a separate diagnostic. External and in-sample scores use the exported decode parameters.

On H100 and H200, adding the initial prefill estimate raises median TPOT error from 4.42% to 5.76% and from 4.49% to 5.66%. These exceed the respective 4.62% and 4.90% bounds. Refitting bandwidth alone gives 3.61% and 2.73% but changes low-load TTFT predictions on both GPUs. Both therefore use the mixed-step estimates below.

**Estimating prefill from mixed steps.** A prompt admitted alongside decoding requests changes their step time. Mean TPOT therefore carries information about prefill as concurrency and the output length vary. The alternative runs only when the initial prefill estimate is identified and beats overhead alone on both nonempty TTFT holdouts, but exceeds the TPOT ceiling and the bandwidth-only correction fails at least one acceptance test.

1. Estimate bandwidth from variation within each run. For measured TPOT `y` and prediction `p`, form `r = (p − y) / y` and `v = 1 / y` elementwise. Minimize the existing regularized objective using `r − v (vᵀr) / (vᵀv)` separately in each source. This removes an additive per-step delay, whose direction in relative errors is `v`. Fit bandwidth, hop and prefill in this step and keep only bandwidth. No per-source delay is stored or needed at prediction time.
2. Fix bandwidth. Fit hop, step overhead and prefill on the uncentered log ratios of the original TPOT points. Fit only the request overhead `t0` to low-concurrency TTFT with the usual Huber loss. The exported prefill count is the TPOT count. The latter intervals condition on the preceding estimates and omit uncertainty in the earlier fits.
3. Require identified estimates, a strict in-sample TPOT improvement over stage 1 and the original stage-1 held-out-run ceiling. Repeat the fits without each held-out run or model and require lower median absolute TTFT error than overhead alone on both pooled splits **and on each held-out model**. This guards against uneven model counts masking a regression. The alternative applies only to vLLM mean TPOT with continuous batching, at least two models, and no runs split between attempts or models. The choice uses the low-concurrency validation results, so the table gives selection diagnostics. An independent test must repeat the selection inside each training fold.

Median absolute TTFT error, concurrency ≤ 16. Each held-out column gives the error with fitted prefill efficiency, followed in parentheses by the error with default efficiency and fitted `t0`:

| Machine | Points | Uncalibrated | Held-out run | Held-out model | Prefill efficiency (95%) | `t0` | Shipped |
|---|---|---|---|---|---|---|---|
| 8× H100 | 54 | 57% | 12% (23%) | 9% (21%) | 0.48 [0.40, 0.57] | 19 ms | yes |
| 8× H200 | 68 | 59% | 12% (27%) | 20% (26%) | 0.52 [0.45, 0.61] | 24 ms | yes |
| 8× B200 | 104 | 78% | 17% (34%) | 32% (45%) | 0.31 [0.25, 0.38] | 31 ms | yes |
| 8× MI300X | 70 | 73% | 14% (35%) | 13% (45%) | 0.22 [0.19, 0.25] | 28 ms | yes |
| 8× MI325X | 64 | 70% | 17% (35%) | 14% (45%) | 0.22 [0.19, 0.25] | 19 ms | yes |
| 8× MI355X | 94 | 78% | 35% (39%) | 51% (53%) | 0.19 [0.15, 0.25] | 29 ms | no |

**What it shows:**
- On MI300X and MI325X, vLLM prefill reaches under a quarter of peak (0.22), well below the default 0.75. Calibrating it reduces TTFT error on both holdouts.
- B200’s initial prefill raises median TPOT error from 9.41% to 10.87%, above 10.84%. Refitting bandwidth alone gives 9.67% and changes low-load TTFT predictions. Estimating prefill from 176 TPOT points gives 9.18%. The TTFT holdouts cover 104 points.
- MI355X keeps default prefill. Adding the TTFT estimate gives 17.19% TPOT error and refitting bandwidth gives 14.79%, both above the 14.32% bound. The mixed-step fallback also fails its acceptance checks. The row reports the initial TTFT fit. The point fit has a 29 ms host delay. The serving replay uses its own profile.
- H100 and H200 use mean TPOT from 85 and 108 points to estimate prefill. Their final TPOT errors are 3.49% and 3.62%. The table counts the low-load TTFT points used to estimate request overhead.

On all five machines with fitted vLLM prefill, the exported TPOT median passes the stage-1 held-out-run bound. AMD's end-to-end latency check, never fitted, is 5% off. The NIM page's TTFT is 42–43% off with `t0` included, against 57–59% uncalibrated. Serving overhead can vary with the stack.

`--calibration public` prints the TTFT accuracy when prefill is calibrated, and says so when it isn't. `lamport calibrate public --prefill` runs the second stage for any corpus.

## Serving under load

`lamport pd` sizes capacity with the serving simulator: continuous batching, chunked prefill and queueing. `python experiments/public_calibration/serving.py` replays every published vLLM run at concurrency ≥ 32 with outputs up to 1,024 tokens, 192 runs on six GPUs, through that simulator. The optional one-batch lookahead applies only to the explicit replay profile. Ordinary planner calls keep their original scheduling semantics.

The replay simulates C closed-loop clients with no pacing. Each client issues its next request when the previous one finishes. It draws lengths uniformly in [0.8L, L] with `--ignore-eos`, uses the run's model, TP and formats, and assumes a shared budget of 8,192 tokens per step. This is a simplification. For example, the [MI355X MXFP4 launcher](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp4_mi355x_docker.sh#L52) sets 131,072.

**Where measurement begins.** InferenceX [requests a separate warm-up](https://github.com/SemiAnalysisAI/InferenceX/blob/770268c51c2b368e9d669096041c003520f14c3a/benchmarks/benchmark_lib.sh#L363-L375) and [waits for it to finish before starting the clock](https://github.com/SemiAnalysisAI/InferenceX/blob/770268c51c2b368e9d669096041c003520f14c3a/utils/bench_serving/benchmark_serving.py#L541-L614). The [earlier benchmark client](https://github.com/kimbochen/bench_serving/blob/85845dd0e6f03c06df3153678f71f79b883edb75/benchmark_serving.py#L669-L740) also waits for any warm-up it runs. In both cases the first measured clients can submit together. We approximate that burst as C simultaneous arrivals. Their prompts compete for the first step's token budget, so even requests arriving together can see different TTFTs.

The simulator carries no prefix cache across phases. It keeps the last 10·C requests from the same seeded 12·C draws for comparability, discarding the first 2·C before simulation. Previously those draws were served in the same loop. Filtering them out of the summary still left their decodes in the measured queue.

For native MoE kernels, both calibrated and uncalibrated replay use the same [expert popularity](#moe-expert-skew) as the public predictor. Each replay has its own step cache and a fixed distribution. Explicit per-step probabilities take precedence. This affects expected HBM reads when several tokens select the same experts. The published runs provide no measured histogram.

The [serving profile](../../experiments/public_calibration/README.md#calibrating-the-serving-replay) fits mean TPOT together with median TTFT at concurrency ≤ 16. Only vLLM data before 13 December 2026 enters this fit. The same high-load runs can supply TPOT. This limits what the throughput comparison establishes. No high-load TTFT or throughput observation enters the fit. The scorer adds the host delay once. The ordinary point calibration keeps its original host delay for the planner’s accuracy report.

The table gives median absolute percentage errors. Signed median errors appear in parentheses. Each machine contributes one median to each overall score.

| Machine | Runs | Output/GPU | Output/GPU uncalibrated | TTFT | TTFT with overhead | TPOT |
|---|---:|---:|---:|---:|---:|---:|
| 8× H100 | 22 | 3% (+0%) | 57% (+57%) | 8% (−4%) | 7% (−1%) | 5% (−0%) |
| 8× H200 | 29 | 5% (+0%) | 60% (+60%) | 15% (−14%) | 9% (−7%) | 5% (−1%) |
| 8× B200 | 48 | 5% (−2%) | 93% (+93%) | 16% (−16%) | 8% (−7%) | 6% (+2%) |
| 8× MI300X | 29 | 6% (+0%) | 113% (+113%) | 9% (−7%) | 6% (−1%) | 6% (+0%) |
| 8× MI325X | 26 | 7% (+1%) | 105% (+105%) | 20% (−20%) | 11% (−10%) | 6% (−1%) |
| 8× MI355X | 38 | 11% (−1%) | 94% (+94%) | 22% (−22%) | 12% (−6%) | 11% (+3%) |

Across all six devices the local replay gives **9.10% TTFT error** and **6.25% throughput error**. All 192 runs complete. Capacity probes use exact lengths independently of the quantized step-time cache. The largest TTFT errors by machine are on MI325X and MI355X. Relative to main at `c9df9fc`, MI355X throughput error increases from 10.29% to 10.85% and TPOT error from 10.19% to 11.39%.

**Limits of transfer.** When fitting TTFT only through eight clients and predicting at sixteen, error is 8.38%. Holding out the source as well gives 11.90%, and holding out the model gives 20.92%. The latter exercises fallback to a point fit trained on the remaining model. These are low-load cross-checks. Validate new deployments with measured traffic.

### Replay with a separate prefill calibration sample

To measure how much prefill efficiency transfers between runs of the same model, keep
a snapshot of the InferenceX corpus and pass its path to the replay. For example, to
separate the source runs within one snapshot, run these commands from the checkout.

```sh
python experiments/public_calibration/serving.py --prefill-from calibrations/public/corpus/inferencemax.yaml
python experiments/hackathon/score.py ttft
```

The optional fit uses median TTFT at concurrency ≤16. It removes **every** GitHub Actions
run used in the high-concurrency replay, including other attempts of that run, before
applying `--limit`. For a future evaluation use a saved, earlier snapshot as the argument.
The ordinary replay remains the default. Neither mode changes the scorer or the shipped files.

Only the existing prefill efficiency varies. The fit pools tensor-parallel sizes within
a machine, model, vLLM image, numeric formats, expert-parallel setting and DP/PP counts.
An empty image tag matches another empty tag, so historical rows can still mix versions.
The scorer keeps the same serving overhead. The existing public calibration supplies
decode parameters and can already include runs in the replay. The source separation
applies only to the additional prefill fit.

Fewer than two usable samples, an unidentified fit or a missing match keeps the
shipped settings. A fitted profile can have just one independent run behind it.
Compare the per-machine errors with the default before drawing conclusions. This
experiment does not qualify a profile for distribution under the held-out tests above.

See the [transfer check and MI355X kernel trace](../../experiments/public_calibration/README.md)
for the held-out results and the limits of applying a profile to another workload.

## Ranking and choices

`python experiments/public_calibration/ranking.py` asks whether the calibrated model orders configurations correctly, and what its choice is worth. InferenceMAX measures one model at several tensor-parallel sizes on one GPU, engine image, workload and concurrency. Over vLLM and TensorRT-LLM that gives 272 groups and 1,262 pairs. Every prediction is **held out**: each benchmark run is predicted by a calibration fitted to the machine's other runs.

**Ordering two configurations (TPOT), by Lamport's predicted gap:**

| Predicted gap | Pairs | Correctly ordered |
|---|---|---|
| ≤ 5% | 19 | 47% |
| 5–10% | 33 | 82% |
| 10–20% | 108 | 93% |
| 20–30% | 154 | 95% |
| > 30% | 948 | 99.8% |
| **> 10% (outside the tie band)** | 1,210 | **98.6%** |
| **> 20% (target ≥ 95%)** | 1,102 | **99.2%** |

Inside the 10% tie band, 69% of pairs are ordered correctly. Outside it, 98.6% are ordered correctly. Median paired error is 7% (90th percentile 26%), against 20% (51%) uncalibrated. The 90th percentile is 13% on H100, 17% on H200, 22% on B200, 24% on MI325X, 32% on MI355X and 39% on MI300X.

**Choosing a configuration.** The decision is the tensor-parallel size with the most output tokens per GPU whose TPOT meets a target. It is scored against the best measured choice in each group where some size meets the target:

| Rule, 20 ms TPOT target (255 decisions) | Best measured choice | Missed the target | Declined (predicted none meets it) | Output per GPU lost when it met the target |
|---|---|---|---|---|
| Lamport, calibrated | **208 (82%)** | 21 (8%) | 0 | 3.2% |
| Lamport, calibrated, 10% safety margin | 185 (73%) | **12 (5%)** | 2 | 6.9% |
| Lamport, uncalibrated | 158 (62%) | 97 (38%) | 0 | 0% |
| Always TP=8 | 16 (6%) | 2 (1%) | 0 | **56%** |
| Smallest TP that holds the model | 141 (55%) | 114 (45%) | 0 | 0% |

At a 10 ms target (173 decisions) the calibrated pick is the best measured choice in 71% of decisions and misses in 10%. At 40 ms (271 decisions) those figures are 95% and 3%. A tighter target leaves less room for the model's error. That is the case for picking with a margin, or with `lamport size --confidence`.

What this shows is a choice among configurations someone actually ran, on GPUs, for decode at fixed concurrency. It doesn't show a measured speedup of a Lamport plan over an engine's default. That is what `lamport bench ab` measures on your hardware.

## Importing furiosa-perf results

[furiosa-perf](https://github.com/furiosa-ai/furiosa-perf) is FuriosaAI's serving benchmark for RNGD (and vLLM on GPUs). Every point it measures is a self-describing `record.json`. It holds the model, the device count, the TP/PP/DP layout in cards, the backend version, the fixed input and output lengths, the concurrency, and the client's TPOT and TTFT statistics. `lamport calibrate import` turns such results into a corpus:

```sh
lamport calibrate import results/ --machine furiosa-rngd8 -o rngd.yaml
lamport calibrate public rngd.yaml --machine furiosa-rngd8 --engine furiosa-llm --held-out
```

- **What is read.** Only fixed-length baseline points (`vllm bench serve`) that furiosa-perf judged valid. Scenario points (AIPerf multi-turn traffic with think time) are skipped and listed, because the corpus predicts a fixed-length closed loop.
- **Rows per point.** As for InferenceMAX: mean TPOT (fitted), median TTFT (fitted only by `--prefill`) and output throughput (validation).
- **Models.** A Hugging Face ID maps to `models/` by dropping the organisation, lower-casing and stripping precision and instruct suffixes (`furiosa-ai/Qwen3-32B-FP8` → `qwen3-32b`), or by `--model-map HF_ID=DIR`.
- **Formats.** The weight format is taken from the name (`FP8` or BF16) unless `--weights` is given. The KV-cache format is not in the records; `--kv` sets it (default BF16).
- **Layouts.** Pipeline stages are kept: corpus points take `pp`.
- **Memory tier.** Public calibration reads weights from a machine's largest fast tier. On RNGD that is HBM, not the 256 MB of SRAM.

## Importing tt-inference-server results

Tenstorrent's [tt-inference-server](https://github.com/tenstorrent/tt-inference-server) publishes its benchmark results in `reference_config/benchmarking/benchmark_targets/model_performance_reference.json`. For each model and hardware key, the file lists sweep points (ISL, OSL, concurrency, prompt count) with targets. Some targets are `theoretical`, an analytical ceiling. Others are `measured`: what an implementation reached, which gates regressions. `lamport calibrate import --from tt-inference-server` turns the measured ones into a corpus (#125):

```sh
lamport calibrate import --from tt-inference-server model_performance_reference.json \
  --machine tenstorrent-p300x2 --spec release_model_spec.json \
  --source-url https://github.com/tenstorrent/tt-inference-server/blob/<commit>/reference_config/benchmarking/benchmark_targets/model_performance_reference.json \
  -o tt-p300x2.yaml
lamport calibrate public tt-p300x2.yaml --machine tenstorrent-p300x2 --engine vllm
```

- **Only measured entries.** `theoretical` targets are not measurements and are never read. Non-text tasks are skipped.
- **Rows per point:**
  - mean TPOT, as `1000 / tput_user` (the file's definition for vLLM), fitted;
  - mean TTFT (`ttft_ms`), read only by `--prefill`;
  - total throughput (`tput`), for validation.
- **Hardware.** `--device` names the file's hardware key. Without it, the key is the one whose Lamport machine is `--machine` (`p300x2` → `tenstorrent-p300x2`, `p150x4` → `tenstorrent-p150x4`). Keys without a machine file, such as `blackhole_galaxy`, are not imported yet.
- **Layout.** A run spans the whole device, so `tp = device_count / dp`. `dp` comes from `release_model_spec.json` (`--spec`): the matching `perf_reference` entry's `data_parallel`, else the spec's `vllm_args.data_parallel_size`. Without `--spec`, `dp` is 1.
- **Single batches.** A point that sends at most as many prompts as its concurrency, or one request at a time, has no prompt arriving during decode. It is marked `single_batch`, and predicted that way ([Serving under load](#serving-under-load)).
- **Formats.** The weight format isn't in the file: `--weights` sets it, and the default is BF16, marked assumed in each row's notes. The KV-cache format defaults to BF16 (`--kv`).
- **Models.** As for furiosa-perf, a Hugging Face ID maps to `models/` by name, or by `--model-map`. Models Lamport doesn't support are skipped with the reason.

**What it gives today.** At tt-inference-server `fb0c4be` (15 December 2026), 4 measured points are usable: Llama-3.1-8B-Instruct on p300x2. The other 29 measured p300x2 entries are models Lamport doesn't support yet, mostly Gemma 4 (16 points). A fit on the 4 points runs, but they come from one source. That leaves no held-out runs, and the hop latency and per-step overhead stay at their priors. It is a check, not a calibration to ship.

## Limits

- **Engine-specific.** Each calibration is for one engine, over the versions in the corpus (listed in its `environment` field). vLLM's host time and kernels change between releases.
- **AMD and B200 transfer poorly across models.** gpt-oss's MXFP4 experts reach a lower share of bandwidth than FP8 dense layers, and 4-bit Llama at TP1 runs about 30% slower than one shared bandwidth parameter implies. One calibration across formats is therefore off by about ±15–35% on a model it hasn't seen. If your model and format are in the corpus, the in-sample and held-out-run rows apply. If not, the held-out-model row does.
- **One node.** No disaggregated, multi-node, speculative or MTP points.
- **vLLM prefill is calibrated on H100, H200, B200, MI300X and MI325X.** MI355X keeps the default. The planner excludes per-request serving overhead.
- **SGLang and TensorRT-LLM.** SGLang is shipped for 8× H200, 8× B200, 8× MI300X, 8× MI325X and 8× MI355X (via `--engine sglang --calibration public` or `--calibration public:sglang`). B200's 25% held-out-model error rests on four models, 27 of its 40 points are still DeepSeek-R1, and its 90th percentile is 75%. H200's 18% held-out-model error rests on four models (21 TPOT points: 15 DeepSeek-R1 from InferenceMAX and 6 Gemma 4 points from one Cookbook page), with hop latency unidentified. The MI325X and MI355X model tests each have just two folds. A100 has only Llama-3.1-70B, so it lacks a held-out-model test and is not shipped yet. TensorRT-LLM calibrations aren't shipped yet either; fit any of them with `--engine`.
- **The NIM page's statistic is unlabelled.** It's read as a mean; at concurrency 1 mean and median agree.
- **InferenceMAX licence.** The code repository is Apache-2.0, and no licence is stated for its result data. So the data is downloaded, not redistributed. The shipped calibration files hold only fitted parameters, and each fitted point keeps its run's URL.
