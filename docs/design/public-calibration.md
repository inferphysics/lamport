# Public calibration

`lamport calibrate public` fits a machine's calibration to **published** end-to-end measurements, so a plan can be calibrated before anyone has run the kit on the hardware. The repository ships the corpus, the fitted calibrations and the experiment that measures their held-out accuracy.

```sh
lamport plan --model models/llama-3.1-70b --machine machines/h100x8-nvlink.yaml \
  --concurrency 32 --context 2048 --weights fp8 --calibration public
# public calibration for h100x8-nvlink (vllm): median error 5% on held-out benchmark runs,
#   10% on a held-out model, 9% against NVIDIA NIM (never fitted); fitted to published results,
#   not your deployment

# refit, or fit another machine or engine
lamport calibrate public calibrations/public/corpus/inferencemax.yaml \
  --machine h200x8-nvlink --engine vllm --held-out
```

`--calibration public` (on `plan`, `size`, `pd`, `afd` and `report`) picks `calibrations/public/<machine>.<engine>.calib.yaml` from the machine file's name. The engine is the plan's first `--engine`, else vLLM; `public:<engine>` names it. Lamport prints that calibration's measured accuracy from `calibrations/public/index.json`, which `evaluate.py` writes alongside the files. A machine without a public calibration is refused, with the list of those that exist.

`--json` prints the fit as JSON on stdout instead of text: each estimate with its 95% interval, the fitted and uncalibrated errors, and, when asked for, the held-out and prefill results (schema `calib-public-v1`). The calibration file is written either way.

A public calibration describes **vLLM, SGLang or TensorRT-LLM as published**, on that GPU, over the corpus's models and versions. It isn't a calibration of your deployment: your own kit run (`lamport calibrate kit`/`fit`) always takes precedence.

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
| `inferencemax.yaml` (downloaded) | SemiAnalysis InferenceMAX (InferenceX) public API, 49 benchmark runs (2026-12-17) | **fit** | 1,273 TPOT (vLLM, SGLang, TensorRT-LLM) |
| `sglang.yaml` | SGLang Cookbook (`sgl-project/sglang`, Apache-2.0) & LMSYS blog, 9 pages | **fit** (SGLang) | 163 (B200, H200, MI300X, A100, H100; 10 models) |
| `l40s-sessions.yaml` | [llm-serving-bench-runs](../../experiments/l40s_sessions/), two L40S | **fit** (SGLang) | 28 (median decode-window ITL, 9 sessions) |
| `pipeweave.yaml` | [PipeWeave, ISCA 2026](../../experiments/pipeweave/), A100 and H100 | separate SGLang diagnostic | 12 fixed-batch median TPOT (8 in Table IX, 4 matched checks) |
| `maxq.yaml` | rlaope, single-card sweeps on 2026-11-25 | **fit** (SGLang) | 192 (64 each of TPOT, TTFT and throughput) |
| `serveroofline-test.yaml` | [ServeRoofline-Bench](https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench/tree/871a1817bfd58ad8d9c1c14522ca8163c10472af), batch 5 | validation only | 12 (SGLang, one H100 SXM, 3 models) |
| `serveroofline-vllm.yaml` | [ServeRoofline-Bench, training split](../../experiments/public_calibration/single_gpu_transfer.md) | separate single-GPU experiment | 339 (113 runs, L40S and H100 SXM) |
| `serveroofline-h100-tp-test.yaml` | [ServeRoofline-Bench, batch 4](../../experiments/public_calibration/h100_tp.md) | validation only | 24 (vLLM, H100 SXM, 12 matched TP2/TP4 pairs on 2 models) |
| `nim.yaml` | NVIDIA NIM benchmarking page | validation only | 438 |
| `amd.yaml` | AMD ROCm blog, *LLM Inference* (static-batch latency) | validation only | 32 |

**Selection.** The InferenceMAX points are single-node, aggregated serving on one engine instance (TP ≤ 8, GPUs used = TP), with no speculative decoding or MTP. They cover Llama-3.3-70B (Llama-3.1-70B's architecture) in FP8 and FP4, gpt-oss-120b (MXFP4 experts), DeepSeek-R1 (FP8) and Qwen3.5-397B-A17B (BF16 and FP8 on B200, MI300X, MI325X and MI355X SGLang plus two MI355X mixed MXFP4 sweeps; the B200 FP8 runs use FP8 KV). For TensorRT-LLM, the fetcher keeps only runs whose launcher configures a verified checkpoint and KV format, covering 8× B200 and 8× H200. InferenceMAX draws input and output lengths uniformly in [0.8L, L] with `--ignore-eos`, so the corpus records the mean, 0.9L. `fetch_inferencemax.py` applies this selection to the API's records, and records the KV cache format from stored reproduce logs: both B200 vLLM gpt-oss-120b runs (v0.15.1 and v0.22.0) pass `--kv-cache-dtype fp8`; the [gpt-oss KV update](../../experiments/public_calibration/README.md#gpt-oss-kv) changes those 168 B200 vLLM gpt-oss-120b rows to `kv_format: fp8` without changing point counts. The fetcher pins all four queries to 2026-12-17. Refresh any older copy before running `evaluate.py` or `serving.py`. The [B200 and MI300X SGLang update](../../experiments/public_calibration/README.md#b200-and-mi300x-sglang) adds 207 measurements and the [MI355X SGLang update](../../experiments/public_calibration/README.md#mi355x-sglang) adds 60, taking the file from 3,552 to 3,819 points; the [TensorRT-LLM update](../../experiments/public_calibration/README.md#tensorrt-llm) records verified KV formats and reproduce provenance on the 873 TensorRT-LLM measurements without changing point counts; the [MI325X SGLang update](../../experiments/public_calibration/README.md#mi325x-sglang) added 90 measurements and corrected the KV format and provenance on 45 DeepSeek-R1 measurements.

The downloaded `inferencemax.yaml` contains 1,273 measurements each of TPOT, TTFT and throughput. Its file SHA-256 is `ca104b891578355449432008b0355724ed04761af682b1cb3fbe0b11a22d50a4`. Each shipped calibration's `data_sha256` covers only its fitted points, including any shipped prefill fit. `convert.py` builds the NIM and AMD files from the collected tables.

`sglang.yaml` also records GPUStack's [pending A100 bursts](../../experiments/public_calibration/README.md#pending-a100-bursts). The corpus loader reads only `points`. The three `pending_runs` records keep client measurements together by run, without a `concurrency` or `single_batch` assumption. They contribute no fit, holdout or external scoring points.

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

- **Hopper (SM90) `vllm/vllm-openai` v0.17.0–v0.23.0 → `0.48` + `expert_row_padding: "marlin"`:** InferenceMAX's H100 (`v0.18.0`, `v0.21.0`) and H200 (`v0.18.0`, `v0.22.0`) gpt-oss-120b launchers (`benchmarks/single_node/gptoss_fp4_h100.sh`, `gptoss_fp4_h200.sh`) set `VLLM_MXFP4_USE_MARLIN=1`, which dispatches [vLLM Marlin](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py#L517-L525) (`MarlinExperts`). In the [vLLM Humming blog](https://vllm.ai/blog/2026-10-21-humming) (`humming-w4a16-moe-performance-en.svg`, SM90 H200 MXFP4 MoE, cold L2, `M = 2048–8192`), Humming Grouped is 1.900–2.212× (mean 2.091×) faster than vLLM Marlin (`1 / 2.091 = 0.478×`, rounded `0.48`), while Humming W4A16 reaches 0.964–1.036× (mean 0.995×) of cuBLAS BF16 (`humming-w4a16-performance-en.svg`). Because Marlin also pads each expert's routed tokens up to `block_size_m` ([`marlin_moe.py#L325-L331`](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py#L325-L331) at vLLM v0.22.0 commit `0b3ba88f`), `public._plan` sets `expert_row_padding = "marlin"` for those CUDA `vllm/vllm-openai` Marlin tags on any non-dataflow GPU without native FP4 compute (e.g. H100 SXM/PCIe, H200, GH200, H20; gated on device capabilities rather than a machine-name list, zero fitted parameters). Starting in [vLLM v0.32.0](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/quantization/utils/humming/priority.py#L10-L43), Humming is prioritised ahead of Marlin on SM90, so v0.32.0+ keeps 1.0 and omits row padding.
- **CDNA3 (gfx942) `vllm/vllm-openai-rocm` v0.17.0–v0.23.0 → `0.38`:** InferenceMAX's MI300X (`v0.17.0`) and MI325X (`v0.17.0`, `v0.22.0`) gpt-oss-120b runs dispatch Triton W4A16 MXFP4 MoE (`triton_kernels` `matmul_ogs`), because [AITER CK rejects non-gfx950](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py#L420-L426) and `AITER_TRITON_MXFP4_BF16` did not exist yet; both Triton paths decompose `tl.dot_scaled(..., "e2m1")` into a software VALU dequant chain on gfx942. On MI300X in [`ROCm/aiter#8454`](https://github.com/ROCm/aiter/pull/8454) (Triton `moe_gemm_a16w4`, `M = 8192`, TP4 and TP8, physical 256-padded shapes matching the reported 2.24 / 1.49 GiB copy sizes so padding is not double-counted with `expert_alignment`), the four `w13`/`w2` projections reach 185.8–264.5 TFLOPS (geomean 221.2 TFLOPS), which is `221.2 / 575.9 = 0.384×` (rounded `0.38`) of `hipBLASLt` BF16 at `M = 4096` on MI300X in [`ROCm/aiter#6778`](https://github.com/ROCm/aiter/pull/6778) (523.0–625.3 TFLOPS, geomean 575.9 TFLOPS across 8 shapes).
- **SGLang:** InferenceMAX has no SGLang gpt-oss-120b runs (only DeepSeek-R1 FP8). SGLang `0.5.1.post3` dispatches `triton_kernels` and `1.0.0` dispatches FlashInfer CUTLASS SM90 W4A16 / Humming W4A8, not vLLM Marlin, so SGLang keeps 1.0.

This rule has no fitted coefficient. Ordinary plans only apply it if the caller supplies `software_dequant`.

### BF16 reference for the gfx942 W4A16 path

The 0.38 above is a ratio to **achieved** BF16 GEMM throughput. Before
fitting prefill, multiplying it by the generic 0.75 and the BF16 peak
implies 372.6 TFLOP/s. The measurements used to derive the ratio gave
221.2 TFLOP/s. The [same BF16 reference](../../experiments/public_calibration/README.md#gfx942-bf16-reference)
delivers 575.9 / 1,307.4 ≈ 0.44 of peak. With both ratios rounded we get
`1,307.4 × 0.44 × 0.38 = 218.6` TFLOP/s.

During public calibration, use **0.44 as an assumption** for the prefill
GEMMs of the verified gfx942 vLLM Triton path with BF16 main weights and
MXFP4 routed experts, without expert parallelism. Mean TPOT includes the
occasional replacement prompt. Pricing it too cheaply can make the fit
attribute that time to bandwidth, collective latency or host overhead.
Pure decode does not use the prefill rate.

This reference applies only in place of the generic machine default.
Non-default machine values, fixed and fitted prefill rates and file-backed
calibrations take precedence. The unmodified second stage still decides
whether to ship its fitted prefill. The reference is local to the kernel
profile, so a dense FP8 run or another engine image in the same fit keeps
its own assumptions.

### Decode on gfx942 with small expert batches

The software-dequantisation rate above comes from large GEMMs. A mostly empty
grid can leave a long K reduction exposed even with very few active experts.
The two [sequential Triton calls](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/model_executor/layers/fused_moe/experts/gpt_oss_triton_kernels_moe.py#L478-L502)
have different reduction lengths. Gate/up consumes the full hidden width
`h`. Down consumes the intermediate width `i` **after** TP sharding.
Both use the physical alignment described [above](#matrix-shape-on-rocm).

As an estimate of excess time, take the difference between implementations
of identical work. The [MI325X kernel sweep](https://github.com/triton-lang/triton/pull/13066)
times one token with ragged routing in a GPU graph at `h = 2880`, `i = 1440`.
Gate/up takes 115.1 versus 20.2 µs, down 61.6 versus 11.6 µs. The faster
times stand in for work already covered by the roofline. For a pure decode
step add this much time per routed layer, in seconds.

```text
1e-6 × ((115.1 − 20.2) × h / 2880 + (61.6 − 11.6) × i / 1440)
```

**Assumptions.** One exposed reduction per projection, linear scaling in K,
and comparable timing differences across builds, batch sizes and the two
gfx942 devices. The term estimates unhidden work once per layer per decode step.
It cannot establish a lower bound. At the reference shape the observed combined
difference varies from 76.1 µs at 8 tokens to 156.1 µs at 128, and falls
to 40.8 µs at 512. Large decode batches and other shapes need validation.
Prompt chunks, speculative decoding, EP, hardware FP4, explicit compute
overrides and dataflow devices do not take this term.

Only gfx942 vLLM BF16 × MXFP4 on `vllm/vllm-openai-rocm:v0.22.0` selects
`expert_decode_penalty = "gfx942_ogs"` in the public plan. Its [build recipe](https://github.com/vllm-project/vllm/blob/v0.22.0/docker/Dockerfile.rocm_base#L2-L3)
pins [a 32-row minimum tile](https://github.com/ROCm/triton/blob/ba5c1517e6f5906761cf5783036efb587026208d/python/triton_kernels/triton_kernels/matmul_ogs_details/opt_flags.py#L68-L86)
on the ordinary small-expert path. [v0.17.0](https://github.com/vllm-project/vllm/blob/v0.17.0/docker/Dockerfile.rocm_base#L2-L3)
uses [a 16-row minimum](https://github.com/ROCm/triton/blob/57c693b627fe058878ade4163a0a8df95d9fefa1/python/triton_kernels/triton_kernels/matmul_ogs_details/opt_flags.py#L64-L78).
The sweep used a different build. These defaults motivate the narrow scope
but do not establish that tiling alone caused an end-to-end timing change.

To check the effect separately from prompt mixing, run
`python experiments/public_calibration/ogs_decode.py` after fetching the corpus.
It reads the same raw Llama and GPT snapshots and repeats the folds with
median inter-token latencies as alternative **training** measurements.
Both variants score the original mean TPOT. The diagnostic also prints
median measured minus predicted ITL for the target image by TP.
It writes no calibrations. With `--early gpt-april.json` it also pairs the
MI325X cells by TP, prompt length, output length and concurrency with the
[2026-04-01 snapshot](https://inferencex.semianalysis.com/api/v1/benchmarks?model=gpt-oss-120b&date=2026-04-01).

### MoE expert skew

- **Zipfian MoE expert popularity (`α = 1.0`, `assumed`, native-precision MoE kernels only).** Serving studies document skewed/Zipfian MoE expert activation distributions (MoE-Infinity, arXiv:2401.14361; Pre-gated MoE, arXiv:2308.12066; Lina, USENIX ATC 2023), though InferenceMAX uses synthetic random-token prompts whose exact expert histogram has not been published, so `α = 1.0` is explicitly labelled **`assumed`**. Under uniform i.i.d. expert selection, native-FP4 `gpt-oss-120b` decode runs on B200 and MI355X imply >94% of HBM3e peak bandwidth (vs 55–81% for Llama-3.1-70B on the same GPUs). `public.Predictor` applies a canonical water-filled Zipf (`α = 1.0`, summing to `top_k`) expert popularity read from each model's `config.json` **only** when the machine's `peak_flops_per_s` natively supports the expert format (or its unscaled base format). Software-dequantised MXFP4 kernels on Hopper (H100/H200) and CDNA3 (MI300X/MI325X) keep uniform routing, where `gpt-oss-120b` already matches `llama-3.1-70b`'s fitted HBM bandwidth within 4–6%.

## The fit

- **Parameters,** per machine and engine (`--params`, default `bw,hop,c0`):

  | Name | Meaning | Written to the calibration file as |
  |---|---|---|
  | `bw` | achieved share of the fast tier's datasheet read bandwidth | `tier_read_bytes_per_s` |
  | `hop` | latency per hop at the machine's fabric level | `alpha_s` |
  | `c0` | host time per step | `c0_s` |
  | `layer`, `decode`, `prefill` | per-layer overhead, compute efficiencies (optional) | `overhead_layer_s`, `efficiency` |

- **Per-layer overhead on native-FP4 machines.** On machines whose machine file declares a native FP4 compute peak (`device.compute.peak_flops_per_s` contains `fp4`, `nvfp4` or `mxfp4`, i.e. 8× B200 and 8× MI355X), `public.space` fits the per-layer kernel/synchronisation overhead `layer` instead of the per-step host overhead `c0` when `bw,hop,c0` is requested by vLLM or TensorRT-LLM; every other machine and engine (including SGLang), and `dataflow` machines, keep `c0`. Native-FP4 kernels are short, so the per-layer launch/synchronisation residual dominates and transfers with model depth across models (36-layer gpt-oss versus 80-layer Llama), whereas software-dequantised MXFP4 kernels on Hopper and CDNA3 confound it. The SGLang B200 decode corpus does not pin a per-layer slope: only two models have more than two points (DeepSeek-R1, 61 layers, 28 points and Qwen3-235B-A22B, 94 layers, 9 points), which fit `layer` near the 5 us prior (6.4 us), while two-point shallow cookbook entries (36 and 48 layers) move it to 78.8 us; the layer fit raises the DeepSeek-V4-Pro TP8 concurrency-1 prediction's error from -19.4% to -20.3% (limit 20%). The gate boundary was informed by the corpus: fitting `layer` on every machine (ungated) fails the transfer guard on the 2026-12-17 snapshot (`score.py transfer` gives held-out model 22.6% and held-out run 17.2%, limit 16.9%) and gives `score.py ttft` TTFT 26.0% with throughput 13.8% (limit 14.3%).
- **Estimation.** Maximum a posteriori on log-ratio residuals `ln(predicted/published)`, by Levenberg–Marquardt.
  - Each parameter has a log-normal prior centred on its uncalibrated default, one sigma being a factor of 3. A parameter the data can't see stays at its default, and the result marks it.
  - Residual scale is floored at 5%, because published numbers are rounded.
  - Bounded parameters step backwards for the gradient at their cap. `bw` starts at its cap, 1.0, and a forward step into the clip would freeze it there.
- **Intervals.** 95%, from a cluster-robust (by source) sandwich covariance, with Student-t at sources − 1 degrees of freedom. Thirty rows from one benchmark run count as one witness, not thirty.
- **Why three parameters.** With all six fitted, in-sample error is lower, but predicting a model held out of the fit gets worse. On H200 the held-out error was 22% and 38%, against 18–20% with `bw,hop,c0`. The efficiencies and per-layer overhead trade off against each other and absorb model-specific effects. The default is the set that transfers.

## Held-out accuracy

`python experiments/public_calibration/evaluate.py` writes the calibrations and `results/public_calibration/summary.json`. The table reports vLLM median absolute error of mean TPOT. The in-sample column uses `in_sample_as_shipped`, including any fitted prefill efficiency. On MI300X this is 12.39% (12% rounded). The first stage alone gives 12.25% (`in_sample`).

| Machine | Points | Uncalibrated (bias) | In sample | Held-out run | Held-out model (p90) | Held-out model within 20% |
|---|---|---|---|---|---|---|
| 8× H100 SXM | 85 | 40% (−40%) | 4% | 4% | **8%** (18%) | 94% |
| 8× H200 | 108 | 45% (−45%) | 5% | 6% | **7%** (17%) | 95% |
| 8× B200 | 174 | 47% (−47%) | 6% | 7% | **9%** (21%) | 87% |
| 8× MI300X | 112 | 53% (−53%) | 12% | 13% | 15% (31%) | 61% |
| 8× MI325X | 104 | 57% (−57%) | 15% | 24% | 21% (54%) | 45% |
| 8× MI355X | 151 | 54% (−54%) | 9% | 10% | **8%** (23%) | 85% |

- **Held-out run:** each of the 5 benchmark runs per machine is predicted by a fit to the other runs.
- **Held-out model:** Llama is predicted by a fit to gpt-oss only, and gpt-oss by a fit to Llama only. This is the test that matters for planning a model nobody has measured.

**External validation**, never fitted. These are different publishers, engines or versions, and partly different models:

| Machine | Source | Points | Calibrated | Uncalibrated |
|---|---|---|---|---|
| H100 | NVIDIA NIM page (engine not stated; includes Llama-3.1-8B, absent from the fit) | 236 | **10%** (bias −6%) | 36% (−36%) |
| H200 | NVIDIA NIM page | 81 | **17%** (bias +5%) | 36% (−36%) |
| MI300X | AMD ROCm blog (vLLM 0.6.7, static batches, Llama-3.1-70B and 405B) | 32 | **5%** (bias −4%) | 55% (−55%) |

**Fitted values (vLLM):**

| Machine | Bandwidth reached | Hop latency | Host time per step |
|---|---|---|---|
| H100 | 82% [70, 95] | 25 µs [18, 35] | 1.2 ms [0.8, 1.9] |
| H200 | 71% [60, 83] | 12 µs [7, 20] | 2.3 ms [1.9, 3.0] |
| B200 | 68% [55, 84] | 25 µs [20, 30] | 0.4 ms [0.1, 2.3] |
| MI300X | 49% [37, 65] | 8 µs [2, 40] | 3.7 ms [2.8, 4.9] |
| MI325X | 61% [45, 84] | 1.6 µs [0, 81] | 6.6 ms [3.4, 13] |
| MI355X | 53% [43, 66] | 29 µs [22, 38] | 1.0 ms [0.2, 4.6] |

**How to read them.** They are *effective* values for the model as it stands, not hardware measurements. Two corroborate earlier estimates:

- H100's 82% of datasheet bandwidth matches the 80–90% that decode kernels are known to reach.
- H100's 25 µs hop latency matches the ~20 µs per small all-reduce the accuracy statement inferred from the 70B gap.

Elsewhere, a wide interval means the corpus barely constrains that value, as with hop latency on MI300X and MI325X.

### SGLang

Combining `inferencemax.yaml` (DeepSeek-R1 and Qwen3.5) with `sglang.yaml` (SGLang Cookbook) provides multi-model SGLang fits on 8× H200, 8× B200 and 8× MI300X (`results/public_calibration/summary_sglang.json`). All three (`h200x8-nvlink.sglang.calib.yaml`, `b200x8-nvlink.sglang.calib.yaml` and `mi300x8-xgmi.sglang.calib.yaml`) are shipped. MI325X and MI355X ship from InferenceX alone, with Qwen3.5 as the second model on each machine. On B200 and MI300X the shipped fit excludes runs keyed by engine image: B200 leaves out `lmsysorg/sglang:nightly-dev-20260216-d3bae71e`, `lmsysorg/sglang:v0.5.14-cu130` and `lmsysorg/sglang:nightly-dev-cu13-20260918-20518d85`, and MI300X leaves out `lmsysorg/sglang:v0.5.9-rocm720-mi30x` and `lmsysorg/sglang:v0.5.12-rocm720-mi30x` (the eight InferenceX Qwen3.5-397B-A17B SGLang runs on B200 and MI300X; 39 and 30 TPOT points): with them, B200 predicts DeepSeek-V4-Pro at TP8, concurrency 1, 29.7% below its published 9.84 ms (limit 20%). The 267 InferenceX Qwen3.5 measurements (89 each of TPOT, TTFT and throughput; 39, 30 and 20 TPOT points) remain in the corpus and in the evaluation tables: B200 lists all 80 TPOT points and 49 TTFT points, MI300X all 64 and 39, with the Qwen3.5 points scored under the shipped fit (median |error| 32.86% on B200, 23.71% on MI300X); the shipped calibration files themselves rest on 41 and 34 TPOT points, and their `environment` strings list the excluded engine images. H200 and MI325X are unchanged. Six Gemma 4 text runs on H200 (12B TP1, 26B-A4B TP1, 31B TP2; conc 1 and 100) add three non-DeepSeek models alongside InferenceMAX's DeepSeek-R1 runs, and four Gemma 4 text runs on MI300X (26B-A4B and 31B at TP1) add two more models. Median absolute error of mean TPOT (B200 and MI300X tables list every point; their shipped fits exclude those engine images):

| Machine | Points (sources) | Models | Uncalibrated (bias) | In sample | Held-out run | Held-out model (p90) | Shipped |
|---|---|---|---|---|---|---|---|
| 8× H200 | 21 (4) | DeepSeek-R1, Gemma-4-12B, Gemma-4-26B-A4B, Gemma-4-31B | 38% (−38%) | 8% | **9%** | **18%** (28%) | yes |
| 8× B200 | 80 (10) | DeepSeek-R1, gpt-oss-120b, Qwen3-Next-80B-A3B, Qwen3-235B-A22B, Qwen3.5-397B-A17B | 64% (−64%) | 17% | **21%** | **24%** (49%) | yes |
| 8× MI300X | 64 (10) | DeepSeek-R1/V3.1, Llama-4-Scout, Llama-4-Maverick, Gemma-4-26B-A4B, Gemma-4-31B, Qwen3.5-397B-A17B | 75% (−75%) | 24% | **26%** | **30%** (69%) | yes |
| 8× MI325X | 45 (8) | DeepSeek-R1, Qwen3.5-397B-A17B | 71% (−71%) | 24% | **27%** | **27%** (53%) | yes |
| 8× MI355X | 75 (10) | DeepSeek-R1, Qwen3.5-397B-A17B | 63% (−63%) | 14% | **15%** | **9%** (36%) | yes |
| 1× RTX PRO 6000 Max-Q | 64 (5) | Llama-3.1-8B, Qwen3-30B-A3B, Qwen3-32B | 22% (−22%) | 10% | **13%** | **14%** (26%) | yes |
| 2× L40S, PCIe | 28 (9) | Qwen3-4B, Qwen3-30B-A3B | 48% (−48%) | 2% | **4%** | **2%** (15%) | yes |

Table rule: all points stay in the rows and diagnostics (Points/sources/uncalibrated over all 80/64), the shipped B200/MI300X calibration fits exclude the newer engine images (the Qwen3.5 runs), In sample is the shipped-fit median over all points with the per-model Qwen3.5 residual line under the shipped fit, held-out run/model apply the same exclusion in every fold fit, and the calibration file and index describe only the fitted points.

**Fitted values (SGLang):**

| Machine | Bandwidth reached | Hop latency | Host time per step |
|---|---|---|---|
| H200 *(shipped)* | 75% [51, 100] | 8.7 µs [1.4, 53] *(unidentified)* | 3.6 ms [1.8, 7.2] |
| B200 *(shipped)* | 52% [35, 78] | 3.9 µs [0.2, 64] *(unidentified)* | 5.4 ms [3.5, 8.4] |
| MI300X *(shipped)* | 39% [27, 56] | 3.0 µs [0.2, 50] *(unidentified)* | 8.8 ms [2.7, 29] |
| MI325X *(shipped)* | 68% [40, 100] | 2.1 µs [0.2, 28] *(unidentified)* | 14.0 ms [8.7, 22.7] |
| MI355X *(shipped)* | 45% [34, 61] | 2.1 µs [0.2, 24] *(unidentified)* | 7.4 ms [4.1, 13.4] |
| RTX PRO 6000 Max-Q *(shipped)* | 84% [76, 92] | single device | 1.9 ms [0.92, 4.0] |
| L40S PCIe *(shipped)* | 75% [55, 100] | 4.3 µs [0.64, 29] *(unidentified)* | 3.2 ms [2.0, 5.0] |

- On all three machines, fitting to `sglang.yaml` alone (never seeing InferenceMAX) already cuts error on the held-out InferenceMAX SGLang runs from 36% to 15% on H200 (`n=15`), from 66% to 19% on MI300X (`n=15`), and from 64% to 23% on B200 (`n=18`). On the never-fitted NVIDIA NIM H200 table (`n=81`, Llama-3.1-8B and 70B), the shipped H200 SGLang calibration cuts median error from 36% to 23%.
- B200's shipped fit rests on 41 points from six sources across four models (27 DeepSeek-R1, 9 Qwen3-235B-A22B, 2 gpt-oss-120b, 2 Qwen3-Next-80B-A3B), with held-out-model error 21% (p90 61%). Its evaluation table keeps all 80 points, including the 39 Qwen3.5-397B-A17B points scored under the shipped fit (median |error| 32.86%, bias +32.86%); the pooled fit does not ship because it predicts DeepSeek-V4-Pro at TP8, concurrency 1, 29.7% below its published 9.84 ms (limit 20%). MI300X's table likewise keeps all 64 points, including 30 Qwen3.5-397B-A17B points scored at 23.71% (bias -11.05%), while its shipped fit keeps 34 points from six sources (held-out run 26%, held-out model 30% p90 69% on the table; 27.62%/34.19% on the 34 shipped-fit points).
- On stage-2 TTFT (concurrency ≤ 16), prefill efficiency ships on B200 (efficiency 0.12 [0.08, 0.17] with a 99 ms serving overhead) and not on MI300X (the 29/21 fitted points give held-out run 38% vs 35%, held-out model 48% vs 51%); the tables list all 49/39 points scored under that recipe (B200 42% vs 41% run, 43% vs 43% model; MI300X 49% vs 51% run, 52% vs 52% model). MI325X and MI355X keep the shipped prefill choices. TTFT error stays large either way.
- On MI325X, withholding both Qwen3.5 precisions gives 30.3% median TPOT error on 30 points (71.5% uncalibrated). Withholding DeepSeek-R1 gives 22.9% on 15 points (66.0% uncalibrated). The pooled median weights Qwen twice as heavily. Across the 27 low-concurrency TTFT points, the prefill fit beats overhead alone by run (56.6% vs 59.9%) and by model (63.1% vs 72.7%). It also passes the TPOT guard (19.0% in sample including prefill). TTFT errors remain large even with that fit.
- On MI355X, held-out-model error is 9% (p90 36%) across 75 points from two model folds. The 39 low-concurrency TTFT points no longer favour a fitted prefill efficiency by run (44% vs 34% for overhead alone) or by model (36% vs 32%), so prefill stays at the default; serving overhead is 122 ms.

#### SGLang on two L40S

The [L40S replay](../../experiments/l40s_sessions/) separates simulated users from running sequences. It uses 40-step decode windows with no intervening prefill. `isl` represents resident context at entry, `osl` represents steps, and the reported error is server ITL. Holding out a session keeps loads, replicas and variants together. Median error on 109 isolated **client** requests from held-out sessions is 7.46%, compared with 47.22% uncalibrated. All sessions share a box. Scope is FP8, batches 1–5 (MoE at 1 only), TP1 and TP2 without peer access. Prefill stays at the default.

#### SGLang on one RTX PRO 6000 Blackwell Max-Q

On a single 300 W Max-Q, a fit to the two dense models predicts Qwen3-30B-A3B decode with **8.5%** median absolute error, down from 25.9%. The converse is less reliable. Llama regresses by two percentage points when both of its precisions are withheld.

| Unseen model | Workloads | Default | Fit to the other two models |
|---|---:|---:|---:|
| Llama-3.1-8B | 28 | 15.7% | 17.7% |
| Qwen3-30B-A3B | 25 | 25.9% | 8.5% |
| Qwen3-32B | 11 | 23.6% | 5.2% |

One observation is **mean time per output token (TPOT)** for one fixed-length workload. The 64 observations have equal weight. Holding out a run removes an entire checkpoint and precision (one JSONL file). Holding out a model removes all its files. The five files share a host, date and software stack. The intervals quantify variation within that experiment.

**Source and scope.** [rlaope's SGLang serving benchmark](https://huggingface.co/datasets/rlaope/rtx-pro-6000-maxq-sglang-serving/tree/49373db0286941c38410ec3376fdbca06eccbbac), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), selected and reformatted for Lamport. The [machine file](../../machines/rtx-pro-6000-maxq-1.yaml) uses the Max-Q column of [NVIDIA's Table 4](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf#page=46). The neighbouring 600 W model has higher compute peaks. All data here use one GPU, resident weights, FlashInfer, BF16 KV verified in the allocation logs, and the [25 November build](https://github.com/sgl-project/sglang/commit/8fdaa8787b264d09eee3b7e1dd64edaff1b9674b). Keep BF16 and FP8 versions of the pinned architectures with standard runners. Omit Qwen3-8B (no pinned config), backend sweeps, FP4, KV overrides and multi-GPU deployments.

**Concurrency.** From each successful cache flush to the next server query, count completed requests and read the scheduler's decode batch sizes. Keep a workload only if its full request lengths fit the reported KV pool and every sampled decode batch has the requested concurrency. In 64 runs all 3,211 samples agree. The other six never reach the cap. On BF16 Qwen3-30B-A3B the observed peaks are 227, 227 and 56 for caps of 256, 256 and 64. On FP8 Qwen3-32B they are 174, 173 and 43. Client overlap alone would miss this. ISL uses the benchmark's total input tokens divided by completed requests. For Llama that gives 127, 1,023 and 4,095. These are client lengths, with possible variation after tokenisation on the server.

The corpus also carries median TTFT and output tokens/s. Throughput is never fitted. The 45 low-concurrency TTFT rows identify a prefill efficiency, but applying it raises in-sample TPOT error from 10.1% to 13.8%, beyond the 12.6% held-out-run guard. Prefill stays at the machine default. A second TP1 sweep of Qwen3-32B on another card and SGLang commit (26 November) gives 11 matched workloads with median absolute TPOT change 0.36%, maximum 1.68%. This is a repeatability check only.

`uv run python experiments/public_calibration/maxq.py` reproduces the per-model table offline from the checked-in corpus. To verify the raw measurements as well, mirror the dataset's `data/` directory at the revision above. Only the two environment JSON files, the five `__flashinfer` pairs named in `maxq.yaml` under `raw/main/{bench_raw,server_logs}`, and the `qwen3-32b-fp8__flashinfer__tp1` pair under `raw/two_gpu/` are needed. The check compares the rebuilt bytes with the committed file.

```sh
uv run python experiments/public_calibration/maxq.py /path/to/data
uv run lamport plan --machine machines/rtx-pro-6000-maxq-1.yaml \
    --model models/qwen3-30b-a3b --engine sglang --calibration public \
    --weights bf16 --kv bf16 --concurrency 16 --context 1024 -o plan.json
```

#### SGLang on a single H100 SXM, external check

[ServeRoofline-Bench](https://arxiv.org/abs/2612.25078) by Yasmin Moslem and John D. Kelleher ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) reserves these runs for testing. The file above selects and aggregates their measurements. Keep it out of training. Use `h100x8-nvlink` at TP1 for the SXM device parameters. The replay checks that reducing the node to one GPU leaves every prediction unchanged.

Of 28 measured cold-cache SGLang 0.5.22 runs, seven use Qwen3-8B. Its config was added after this holdout was defined, so the original test set stays fixed. For the remaining 21, screen before comparing TPOT. Require `C × max(input + output)` to fit in the reported KV pool and all `C` client streams to overlap for more than half the time with any stream decoding. Count each stream from first token to completion. Nine runs fail both tests. For example, the Qwen3-32B 8k/1k run at client concurrency 64 peaks at three overlapping decodes.

The 12 retained runs cover 1,064 requests with no radix cache or speculative decoding. The logs give BF16 KV and automatic weight dtype. BF16 weights are inferred from the checkpoints and [SGLang's dtype selection](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/configs/model_config.py#L2172-L2213). The revisions in the notes come from benchmark metadata. The engine does not independently confirm the commits. For each run use rounded mean input and output lengths and median request TPOT, computed as `(latency − TTFT) / (output tokens − 1)`. Chunk counts would give a different denominator for 381 requests.

Fit `bw, hop, c0` on just the two existing LMSYS H100 gpt-oss-120b throughput points. The source and all three test models are unseen. Median absolute relative error of median TPOT, weighting each run equally:

| Test slice | Runs | Default | LMSYS fit |
|---|---:|---:|---:|
| All | 12 | 22.78% | 14.13% |
| Client concurrency 1 | 3 | 18.92% | 16.11% |
| Gemma 4 26B-A4B | 3 | 41.78% | 12.14% |
| Llama 3.1 8B | 6 | 22.55% | 26.88% |
| Qwen3-32B | 3 | 22.22% | 10.73% |

Client overlap cannot establish the scheduler's batch size. Treat the concurrent rows as conditional and the three single-stream runs as the control. Only `c0` is identified. With one training model and a regression on Llama, this fit stays unshipped.

```sh
uv run python experiments/public_calibration/serveroofline.py
```

For the optional raw-data check, mirror `runs/test.parquet`, `requests/test.parquet` and `metadata/server_{110,111,112}/{settings,resolved_settings}.txt` under `$DATA` from the pinned dataset above. This regenerates and compares every point without fitting or changing the fixture.

```sh
uv run --no-project --with duckdb==2.0.1 python experiments/public_calibration/verify_serveroofline.py "$DATA"
```

### TensorRT-LLM

InferenceMAX TensorRT-LLM runs provide fits on 8× B200 and 8× H200
(`results/public_calibration/summary_trtllm.json`). Both ship
(`b200x8-nvlink.trtllm.calib.yaml`, `h200x8-nvlink.trtllm.calib.yaml`). B200 combines
Llama-3.3-70B (FP8 and NVFP4 weights), gpt-oss-120b (BF16/MXFP4 experts, FP8 KV) and
DeepSeek-R1-0528 (FP8) over 201 usable TPOT points from 7 runs; H200 combines
Llama-3.3-70B (FP8) and gpt-oss-120b (BF16/MXFP4 experts, BF16 KV) over 84 usable points
from 5 runs. Three points per machine exceed Lamport's memory reserve and are left out of
every fit and score. The verified launch formats and counts by source are in the
[TensorRT-LLM section](../../experiments/public_calibration/README.md#tensorrt-llm).
Median absolute error of mean TPOT:

| Machine | Points (sources) | Models | Uncalibrated (bias) | In sample | Held-out run | Held-out model (p90) | Shipped |
|---|---|---|---|---|---|---|---|
| 8× B200 | 201 (7) | DeepSeek-R1-0528, gpt-oss-120b, Llama-3.3-70B | 48% (−48%) | 10% | **11%** | **14%** (41%) | yes |
| 8× H200 | 84 (5) | gpt-oss-120b, Llama-3.3-70B | 31% (−31%) | 9% | **10%** | **18%** (33%) | yes |

**Fitted values (TensorRT-LLM):**

| Machine | Bandwidth reached | Hop latency | Host time per step |
|---|---|---|---|
| B200 *(shipped)* | 55% [48, 63] | 21 µs [17, 27] | 0.36 ms [0.07, 1.99] *(unidentified)* |
| H200 *(shipped)* | 84% [74, 95] | 1.9 µs [0, 238] *(unidentified)* | 4.0 ms [2.4, 6.7] |

- Both machines beat uncalibrated on both held-out tests: B200 11% held-out run and 14%
  held-out model against 48% uncalibrated; H200 10% and 18% against 31%. B200 rests on
  three models and seven runs, H200 on two models and five runs, so H200's model test has
  just two folds.
- On stage-2 TTFT (concurrency ≤ 16), the fitted prefill efficiency did not beat the
  overhead-only baseline on held-out runs on either machine (B200 102 points: 51% vs 49%
  by run, 37% vs 44% by model, `t0` 40 ms, uncalibrated 72%; H200 45 points: 77% vs 39% by
  run, 83% vs 22% by model, `t0` 46 ms, uncalibrated 55%), so prefill stays at the model
  default. TTFT error stays large on TensorRT-LLM.

## Prefill, from TTFT

Mean TPOT pins down decode, not prefill. A second stage fits **prefill compute efficiency** to published median TTFT, with the decode parameters held at their TPOT fit. Only points at concurrency ≤ 16 are used: there, TTFT is prefill compute plus serving overhead. Higher concurrency adds queueing, which `lamport pd` simulates itself.

**The prediction.** The prompt is prefilled in chunks of the engine's token budget (8,192, vLLM's online default) beside the other C − 1 requests decoding, plus `t0`.

**`t0`, the serving overhead.** This covers HTTP, tokenisation, scheduling and waiting for the step in flight. Fitting it alongside prefill efficiency keeps that efficiency from absorbing the overhead and over-predicting long prompts. We report `t0` (19–33 ms on vLLM) separately because Lamport's TTFT measures compute time.

**When prefill efficiency ships.** A published TTFT always includes serving overhead. So the baseline a fitted prefill efficiency must beat is not the bare uncalibrated model, but the default efficiency with `t0` fitted. It ships for a machine only if it beats that baseline on **both** held-out tests. When a run or model is held out, stage 1 is refitted without it too, so neither stage ever sees the data it's scored on.

**Robust to wild TTFT points.** A few published TTFTs are far off any compute model (queueing or a cold start the run didn't report), and least squares lets one of them drag `t0` and prefill efficiency for every other point. So stage 2, its held-out refits and the overhead-only baseline use a Huber loss (`fit_points(..., robust=True)`): iteratively reweighted least squares with tuning constant 1.345 on a residual scale of 1.4826 × the median absolute deviation (floored at 5%). A point more than 1.345 scales off gets weight 1.345 / |r/s|, and the sandwich covariance uses the same weights. Stage 1 (TPOT) is unchanged.

**TPOT is preserved.** Mean TPOT mixes in prefill steps, so a prefill efficiency fitted to TTFT also moves decode accuracy. Prefill efficiency therefore ships only if it is also identified (its interval narrower than half the prior's) and the file as shipped keeps stage 1's in-sample TPOT median error at or below stage 1's own held-out-run TPOT error (so any TPOT shift stays within stage 1's held-out generalization spread, with no fixed threshold). `evaluate.py` prints these numbers for each machine.

Median absolute TTFT error, concurrency ≤ 16. Each held-out column shows the fitted prefill efficiency, then the default efficiency with `t0` fitted in brackets:

| Machine | Points | Uncalibrated | Held-out run | Held-out model | Prefill efficiency (95%) | `t0` | Shipped |
|---|---|---|---|---|---|---|---|
| 8× H100 | 54 | 60% | 21% (22%) | 38% (21%) | 0.41 [0.28, 0.58] | 25 ms | no |
| 8× H200 | 68 | 62% | 18% (26%) | 31% (25%) | 0.41 [0.30, 0.55] | 25 ms | no |
| 8× B200 | 104 | 78% | 20% (33%) | 23% (45%) | 0.28 [0.24, 0.33] | 28 ms | no |
| 8× MI300X | 70 | 66% | 12% (29%) | 18% (46%) | 0.23 [0.19, 0.28] | 27 ms | yes |
| 8× MI325X | 64 | 64% | 20% (40%) | 17% (48%) | 0.23 [0.19, 0.27] | 19 ms | yes |
| 8× MI355X | 94 | 78% | 39% (40%) | 46% (51%) | 0.18 [0.14, 0.25] | 33 ms | no |

- On MI300X and MI325X, vLLM prefill reaches under a quarter of peak (0.23), well below the default 0.75. Calibrating it reduces TTFT error on both holdouts.
- B200 and MI355X beat overhead alone on both TTFT holdouts. But their in-sample TPOT errors with the prefill fit would exceed the held-out-run guard (8.9% vs 7.2% on B200 and 11.8% vs 10.4% on MI355X).
- On H100 and H200, Llama and gpt-oss call for opposite corrections. A fitted value transfers worse to the other model than the default does, so the default stays.

On both machines with fitted vLLM prefill, median in-sample TPOT error changes by less than two percentage points. AMD's end-to-end latency check, never fitted, is 5% off. The NIM page's TTFT is 47–49% off with `t0` included, against 57–59% uncalibrated. Serving overhead can vary with the stack.

`--calibration public` prints the TTFT accuracy when prefill is calibrated, and says so when it isn't. `lamport calibrate public --prefill` runs the second stage for any corpus.

## Serving under load

`lamport pd` sizes capacity with a simulator for continuous batching, chunked prefill and queueing. `python experiments/public_calibration/serving.py` replays 192 published vLLM runs on six GPUs with that simulator. The 17 December snapshot has 32–256 concurrent clients and nominal outputs of up to 1,024 tokens in this slice.

The replay simulates C closed-loop clients with no pacing. Each client issues its next request when the previous one finishes. It draws lengths uniformly in [0.8L, L] with `--ignore-eos`, uses the run's model, TP and formats, and assumes a shared budget of 8,192 tokens per step.

**Where measurement begins.** InferenceX [requests a separate warm-up](https://github.com/SemiAnalysisAI/InferenceX/blob/770268c51c2b368e9d669096041c003520f14c3a/benchmarks/benchmark_lib.sh#L363-L375) and [waits for it to finish before starting the clock](https://github.com/SemiAnalysisAI/InferenceX/blob/770268c51c2b368e9d669096041c003520f14c3a/utils/bench_serving/benchmark_serving.py#L541-L614). The [earlier benchmark client](https://github.com/kimbochen/bench_serving/blob/85845dd0e6f03c06df3153678f71f79b883edb75/benchmark_serving.py#L669-L740) also waits for any warm-up it runs. In both cases the first measured clients can submit together. We approximate that burst as C simultaneous arrivals. Their prompts compete for the first step's token budget, so even requests arriving together can see different TTFTs.

The simulator carries no prefix cache across phases. It keeps the last 10·C requests from the same seeded 12·C draws for comparability, discarding the first 2·C before simulation. Previously those draws were served in the same loop. Filtering them out of the summary still left their decodes in the measured queue.

**Time between projection kernels.** A `calib-v1` document can opt into [serial activation traffic](../../experiments/public_calibration/README.md#serial-activation-traffic-during-prefill) with `prefill_profile`. The [Rust step](../../crates/lamport-core/src/cost/activation.rs) prices the uncached prompt tokens at their selected TP width. `plan`, `size`, `pd`, the simulator and this replay all use the same step. A fitted `efficiency.prefill` already covers this work and always supersedes the profile.

The public exporter checks structured benchmark metadata when writing a calibration. It emits `vllm` for vLLM-only measurements without a prefill fit (B200 and MI355X here). When all MXFP4 expert configurations identify [Marlin](#software-dequantised-mxfp4-kernels), it emits `vllm_marlin` (H100 and H200). Mixed or unknown engines get no profile. Only the explicit field can enable the estimate. Old calibration files and uncalibrated runs keep their prior costs.

A transfer check can apply the same calibration to measurements from several engines. The predictor passes the measured engine as `source_engine` on each step. An incompatible or unknown engine excludes vLLM-specific activation work while retaining the calibration's other parameters, including any prefill efficiency. A plan without an external measurement inherits the chosen calibration.

The calibration uses mean TPOT through a simpler formula. The TTFT and throughput targets at this concurrency were never fitted.

On the [v0.5.0 replay](https://github.com/inferphysics/lamport/blob/1fe87f70155ad85d59038f3dbd2961a451b47f07/docs/design/public-calibration.md#serving-under-load), median absolute throughput error per GPU ranged from 9% to 12% with calibration and 55% to 113% without it. With serving overhead, median absolute TTFT error ranged from 14% to 39%. The table below keeps those 192 runs and includes the time between kernels.

The dated API query returned 3,924 points on 28 December (file SHA-256 `44c972753c986285162a0e25dd364fe2043c36e29fefa56ea87a6ea4ce393213`). The earlier 3,819-point file is recorded above. All 192 selected IDs, workload settings and 576 target values match. The v0.5.0 serving output reproduced byte for byte. The shipped fits were kept fixed.

Median absolute error (median signed error):

| Machine | Runs | Output tokens/s per GPU: calibrated | uncalibrated | Median TTFT: calibrated | + serving overhead | Mean TPOT: calibrated |
|---|---|---|---|---|---|---|
| 8× H100 | 22 | **6%** (+5%) | 55% (+55%) | 39% (−23%) | 19% (−2%) | 5% (−5%) |
| 8× H200 | 29 | **8%** (+7%) | 66% (+66%) | 39% (−35%) | 17% (−16%) | 7% (−6%) |
| 8× B200 | 48 | **7%** (+6%) | 73% (+73%) | 55% (−54%) | 29% (−27%) | 7% (−6%) |
| 8× MI300X | 29 | **12%** (−3%) | 113% (+113%) | 25% (−21%) | 14% (−1%) | 12% (+4%) |
| 8× MI325X | 26 | **11%** (−2%) | 105% (+105%) | 21% (−18%) | 14% (+2%) | 10% (+2%) |
| 8× MI355X | 38 | **7%** (+2%) | 87% (+87%) | 40% (−40%) | 15% (−13%) | 8% (−2%) |

- The scorer averages the six machine medians with equal weight. With the gfx942 update (#434), switching on the fallback in the same 192 runs reduces TTFT error including serving overhead from 22.5% to 18.1% and throughput error from 10.6% to 8.4%. No run was skipped. All 192 uncalibrated predictions match v0.5.0. The 55 calibrated runs on MI300X and MI325X are unchanged because those files already supply a prefill fit.
- On MI355X the `vllm` profile assumes 54% of peak HBM bandwidth. That fraction comes from [Vidur operator sweeps on A100 and H100](../../experiments/public_calibration/README.md#estimating-bandwidth-independently). Its transfer to MI355X is an assumption. Across the 38 MI355X runs, median absolute TTFT error including serving overhead falls from 20.54% to 14.65%, and median signed error moves from −20.54% to −13.30%.
- TTFT error fell on 104 runs, stayed fixed on 55 and rose on 33. The largest increases were on long prompts at TP1. With conservative KV admission (#275), a slower prefill can lengthen an already excessive wait for a free slot. On B200 run `imax-40030` the median predicted TTFT before serving overhead rose from 8.53 to 9.70 seconds. Only 50 of the 64 clients could run at once. B200 uses the default prefill efficiency since #214.
- A TTFT-bound `lamport pd` plan still needs a margin or validation with `lamport bench`.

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

The fit changes only prefill efficiency. A matched profile takes the place of the
activation estimate if the shipped file has no fitted prefill efficiency. It pools
tensor-parallel sizes within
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

`python experiments/public_calibration/ranking.py` asks whether the calibrated model orders configurations correctly, and what its choice is worth. InferenceMAX measures one model at several tensor-parallel sizes on one GPU, engine image, workload and concurrency. Over vLLM and TensorRT-LLM that gives 272 groups and 1,280 pairs. Every prediction is **held out**: each benchmark run is predicted by a calibration fitted to the machine's other runs.

**Ordering two configurations (TPOT), by Lamport's predicted gap:**

| Predicted gap | Pairs | Correctly ordered |
|---|---|---|
| ≤ 5% | 10 | 60% |
| 5–10% | 33 | 85% |
| 10–20% | 106 | 95% |
| 20–30% | 157 | 97% |
| > 30% | 974 | 99.7% |
| **> 10% (outside the tie band)** | 1,237 | **98.9%** |
| **> 20% (the cost model's target: ≥ 95%)** | 1,131 | **99.3%** |

This is the evidence for the 10% tie band: inside it, only 79% of pairs (43) are ordered correctly, against 98.9% outside. The median paired error is 6% (90th percentile 21%), against 20% (50%) uncalibrated. By machine, the 90th percentile is 12% on H100, 18% on B200 and H200, 22% on MI355X, 23% on MI325X and 37% on MI300X.

**Choosing a configuration.** The decision is the tensor-parallel size with the most output tokens per GPU whose TPOT meets a target. It is scored against the best measured choice in each group where some size meets the target:

| Rule, 20 ms TPOT target (255 decisions) | Best measured choice | Missed the target | Declined (predicted none meets it) | Output per GPU lost when it met the target |
|---|---|---|---|---|
| Lamport, calibrated | **213 (84%)** | 19 (7%) | 0 | 2.7% |
| Lamport, calibrated, 10% safety margin | 194 (76%) | **11 (4%)** | 0 | 6.0% |
| Lamport, uncalibrated | 151 (59%) | 104 (41%) | 0 | 0% |
| Always TP=8 | 16 (6%) | 2 (1%) | 0 | **56%** |
| Smallest TP that holds the model | 140 (55%) | 115 (45%) | 0 | 0% |

At a 10 ms target (173 decisions) the calibrated pick is the best measured choice in 74% of decisions and misses in 9%. At 40 ms (271 decisions) those are 95% and 3%. A tighter target leaves less room for the model's error. That is the case for picking with a margin, or with `lamport size --confidence`.

What this shows is a choice among configurations someone actually ran, on GPUs, for decode at fixed concurrency. It doesn't show a measured speedup of a Lamport plan over an engine's default. That is what `lamport bench ab` measures on your hardware.

### Comparing engines

`lamport plan --engine vllm --engine sglang --calibration public` searches each requested
engine's legal splits independently, using that machine's calibration for each engine. A missing
calibration is reported and excluded. The overall pick uses predicted TPOT; engines within the
10% tie band remain a tie. The output's A8 comparison explains differences in the selected
sharding groups, per-step host overhead and critical-stage memory-bound time. These are
side-by-side model terms, not a causal counterfactual.

Cross-engine accuracy needs paired measurements: the same machine, model, formats, prompt/output
lengths and concurrency measured on each engine. The 2026-12-17 InferenceMAX snapshot has one
same-model/same-machine vLLM–SGLang overlap (gpt-oss-120b on B200), but the SGLang points use
different workloads from the vLLM points. It therefore supplies zero exactly matched groups and
cannot support a hit-rate claim. `python experiments/public_calibration/engine_ranking.py` evaluates
held-out predictions on exact workload matches, publishes the hit rate and every miss, and reports
an empty sample as unavailable rather than treating it as success. Its score is among measured TP
configurations, not unmeasured plans. Each calibration's `environment` records the engine versions
in its measurements; these may differ from the pinned legality profiles (vLLM 0.34.0 and SGLang
1.0.0), so comparisons inherit that version-transfer assumption.

## Machines without public runs: a pooled calibration

`lamport calibrate pooled --machine M` writes a `calib-v1` file for a GPU nobody has published serving runs on ([decision 0023](../decisions/0023-pooled-calibration.md)). Each stage-1 parameter (`bw`, `hop`, and `c0` or `layer`) is the mean, over the other shipped vLLM calibrations, of its log offset from that machine's default, applied to `M`'s defaults. `--claim-tok-s` (with `--model`, `--isl`, `--osl`) adds a vendor headline as a lower bound on the best predicted per-user speed.

Holding out each of the six vLLM GPUs, median TPOT error goes from 40–58% uncalibrated to 8–25%, or 7–25% with a headline. On NVIDIA NIM's A100 rows, which no fit saw, it goes from 40.5% to 9.8%. Copying the nearest same-vendor machine's calibration does better when the two fit the same overhead parameter (6–19%) and worse when they don't (21–42%). The file's `lo` and `hi` are the spread across machines, not an interval (coverage 23–68% of a nominal 90%). It's for layerwise GPUs only: other cost kinds are refused.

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
- **vLLM prefill is calibrated on MI300X and MI325X.** Elsewhere the fit lost a holdout or exceeded the TPOT guard. The replay and supported vLLM plans estimate activation traffic on those remaining machines. Planner TTFT leaves out the 19–33 ms per-request serving overhead.
- **SGLang and TensorRT-LLM.** SGLang is shipped for 8× H200, 8× B200, 8× MI300X, 8× MI325X, 8× MI355X, two L40S over PCIe and a single 300 W RTX PRO 6000 Max-Q (via `--engine sglang --calibration public` or `--calibration public:sglang`). B200's shipped fit rests on 41 TPOT points from six sources and four models (27 of them DeepSeek-R1), with held-out-model error 21% (p90 61%) and prefill shipped; its evaluation table lists all 80 points, scoring the 39 excluded Qwen3.5-397B-A17B points at 32.86% under the shipped fit. MI300X's shipped fit rests on 34 TPOT points from six sources (held-out-model error 34%, p90 71%, no prefill); its table lists all 64 points, scoring the 30 excluded Qwen3.5-397B-A17B points at 23.71%. MI355X's 9% held-out-model error rests on 75 TPOT points from two models; its AttnFP8-V2 sweep uses a tuple that models non-expert weights as FP8 while only the checkpoint's attention projections are FP8. H200's 18% held-out-model error rests on four models (21 TPOT points: 15 DeepSeek-R1 from InferenceMAX and 6 Gemma 4 points from one Cookbook page), with hop latency unidentified. The MI325X and MI355X model tests each have just two folds. A100 has only Llama-3.1-70B, so it lacks a held-out-model test and is not shipped yet. TensorRT-LLM is shipped for 8× B200 and 8× H200 (via `--calibration public:trtllm`). B200's 14% held-out-model error rests on three models (201 TPOT points, 7 runs); H200's 18% (p90 33%) rests on two models (84 TPOT points, 5 runs) with hop latency unidentified, against 31% uncalibrated. Prefill stays at the model default on both.
- **The NIM page's statistic is unlabelled.** It's read as a mean; at concurrency 1 mean and median agree.
- **InferenceMAX licence.** The code repository is Apache-2.0, and no licence is stated for its result data. So the data is downloaded, not redistributed. The shipped calibration files hold only fitted parameters, and each fitted point keeps its run's URL.
