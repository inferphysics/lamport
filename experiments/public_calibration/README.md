# Does prefill transfer between sweeps?

The [optional prefill profile](../../docs/design/public-calibration.md#replay-with-a-separate-prefill-calibration-sample)
is diagnostic. One fitted efficiency can absorb an engine change between workloads.
Only the default replay counts toward the benchmark.

From the repository root, run the low-concurrency check on a local InferenceX snapshot.

```sh
python experiments/public_calibration/prefill_transfer.py calibrations/public/corpus/inferencemax.yaml
```

One fold withholds a whole Actions run, including all attempts. Only vLLM median TTFT
at concurrency 1–16 enters either side. For each test row the two replays use the same
request lengths and serving overhead. The existing shipped calibration stays fixed,
so only the **additional** fit is held out. Each fold discards its temporary fits.
This command never writes the high-load replay or calls its scorer.

On the 2026-12-17 snapshot (file SHA-256 `ca104b891578355449432008b0355724ed04761af682b1cb3fbe0b11a22d50a4`),
four of twelve sweeps had a usable fit from another sweep. Values are the median of
absolute relative errors over the **profiled rows** of each held-out run.

| Held-out run | Workload (nominal input/output) | Profiled / paired | Shipped | Profile |
| --- | --- | ---: | ---: | ---: |
| 18924448230 | Llama 70B 1024/1024 | 93 / 93 | 20.39% | 16.38% |
| 18924487526 | Llama 70B 8192/1024 | 93 / 93 | 15.93% | 13.07% |
| 18924543242 | Llama 70B 1024/8192 | 93 / 93 | 16.17% | 14.53% |
| 22865945355 | gpt-oss-120b 1024/8192 | 9 / 23 | 7.14% | 11.06% |

All three Llama sweeps were published on the same day with empty image tags. Each
Llama fit used the other two sweeps. The gpt-oss fit used one. Across all 454 rows,
166 used the shipped fallback. None were skipped. The pooled median went from
20.83% to 18.48%, including fallback. Pooling hides regressions. For instance,
on B200 Llama FP8 it rose from 19.00% to 21.45%, and on NVFP4 from 7.04% to
10.14%. This tests transfer across workloads at low load. It does not establish
transfer to a different image, a later date or higher concurrency.

## Which positions reach the vocabulary projection?

For ordinary vLLM generation, every token goes through the transformer. The LM head only sees
the last scheduled position of each sequence. On a step with three decodes and two 512-token
prompts this means 1,027 transformer rows and five projection rows. A prefill chunk contributes a
row even if the sampler later discards its token. In vLLM V1, the
[selection](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/worker/gpu_model_runner.py#L966-L968)
precedes the
[projection](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/worker/gpu_model_runner.py#L2101-L2102).
See also [ROCm](https://github.com/ROCm/vllm/blob/bd781f529cf8bb31c1bc843f59aeb0ed222467a2/vllm/v1/worker/gpu_model_runner.py#L1616-L1617).

The three untagged Llama runs in the 17 December snapshot
([39409](https://inferencex.semianalysis.com/api/v1/reproduce?id=39409),
[39960](https://inferencex.semianalysis.com/api/v1/reproduce?id=39960),
[40029](https://inferencex.semianalysis.com/api/v1/reproduce?id=40029)) point to
[one workflow](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/.github/workflows/70b-tmpl.yml#L42-L224).
Their checkpoint families exclude the head from quantization. See NVIDIA
[FP8](https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-FP8/blob/fde04ee76a27704c88f569542ef023b57d4d0362/hf_quant_config.json) and
[NVFP4](https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-NVFP4/blob/f792b707002f2c613e0729c6b37bbcedc4efa94e/hf_quant_config.json),
and AMD
[FP8-KV](https://huggingface.co/amd/Llama-3.3-70B-Instruct-FP8-KV/blob/48ecf9e082634419b816dad3bf9b5966affd142c/config.json) and
[MXFP4](https://huggingface.co/amd/Llama-3.3-70B-Instruct-MXFP4-Preview/blob/1d3f65e2216cafb347d121722078e2ad160245b6/config.json).
The 2,102,665,216 BF16 elements reported by the
[FP8 checkpoint](https://huggingface.co/api/models/nvidia/Llama-3.3-70B-Instruct-FP8/revision/fde04ee76a27704c88f569542ef023b57d4d0362)
match two untied 128,256 × 8,192 tables and 161 normalization vectors. We assume the
published checkpoint revisions represent the unpinned launches and both tables stay BF16.

GPT-OSS already has BF16 tables. Apply the same row count to the tagged vLLM images with
the same V1 gather in
[0.15.1](https://github.com/vllm-project/vllm/blob/v0.15.1/vllm/v1/worker/gpu_model_runner.py#L3535-L3536),
[0.17.0](https://github.com/vllm-project/vllm/blob/v0.17.0/vllm/v1/worker/gpu_model_runner.py#L3648-L3649),
[0.18.0](https://github.com/vllm-project/vllm/blob/v0.18.0/vllm/v1/worker/gpu_model_runner.py#L3822-L3823),
[0.21.0](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/worker/gpu_model_runner.py#L4152-L4153) and
[0.22.0](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/v1/worker/gpu_model_runner.py#L4266-L4267).

This calibration assumes no prompt logprobs and the V1 path. The fetcher excludes speculative
decoding. Engine tags identify source behavior, without proving which kernels actually ran.
The [sampled step](../../docs/design/cost-model.md#14-interpretations-fixed-by-the-reference-implementation-v01)
keeps the existing decode efficiency and uses the usual aggregate prefill approximation
inside layers. Other checkpoints, launchers and the planner keep the full projection.
Recheck the source before adding a new launch.

With TP, vLLM also communicates **outside** the transformer stack. The sharded
[embedding](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/model_executor/layers/vocab_parallel_embedding.py#L478-L490)
sums hidden vectors across ranks for *all* input tokens. After position selection the
[logits processor](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/model_executor/layers/logits_processor.py#L75-L100)
[all-gathers](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/platforms/interface.py#L830-L834)
vocabulary shards for just the selected rows. See also the V1 paths in
[0.10.2](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/platforms/interface.py#L478-L488)
and [ROCm](https://github.com/ROCm/vllm/blob/bd781f529cf8bb31c1bc843f59aeb0ed222467a2/vllm/platforms/interface.py#L479-L489).
For the example above, model one all-reduce of 1,027 hidden vectors, then one all-gather
of five rows of logits per step. Assume a ring for the gather, full vocabulary logits in
activation precision, no vocabulary padding and no overlap. This models the communication
dependencies, without claiming a measured collective algorithm or charging sampler kernels.

## What changed on MI355X?

The [InferenceX workflow](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/.github/workflows/70b-tmpl.yml#L215-L224)
names the AMD [MXFP4 checkpoint](https://huggingface.co/amd/Llama-3.3-70B-Instruct-MXFP4-Preview/blob/1d3f65e2216cafb347d121722078e2ad160245b6/config.json)
and a [ROCm image](https://hub.docker.com/v2/repositories/rocm/7.0/tags/rocm7.0_ubuntu_22.04_vllm_0.10.1_instinct_20250927_rc1)
with digest `sha256:7a64e2229bf5116d3c786223cfe8cdbe05c3c2fbd11234015a55f3feeeac321f`.
The installed vLLM and AITER versions identify commits `bd781f529` and `41fa6c4f7`.
The dispatch files below match the Python sources in that image.

For 1024-token inputs both the [Docker](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp4_mi355x_docker.sh#L14-L39)
and [Slurm](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp4_mi355x_slurm.sh#L21-L46)
launchers leave `VLLM_TRITON_FP4_GEMM_USE_ASM` at its
[false default](https://github.com/ROCm/vllm/blob/bd781f529cf8bb31c1bc843f59aeb0ed222467a2/vllm/envs.py#L806-L809)
through concurrency 16 and request it above 16. For 8192-token inputs they
request it at concurrency 16 or above, or at TP 1.

On [gfx950](https://rocm.docs.amd.com/en/docs-7.0.0/reference/gpu-arch-specs.html),
[vLLM reports MX support](https://github.com/ROCm/vllm/blob/bd781f529cf8bb31c1bc843f59aeb0ed222467a2/vllm/platforms/rocm.py#L387-L389).
Its [Quark layer](https://github.com/ROCm/vllm/blob/bd781f529cf8bb31c1bc843f59aeb0ed222467a2/vllm/model_executor/layers/quantization/quark/schemes/quark_w4a4_mxfp4.py#L95-L110)
selects the native path. The [flag changes the quantization and GEMM path](https://github.com/ROCm/vllm/blob/bd781f529cf8bb31c1bc843f59aeb0ed222467a2/vllm/model_executor/layers/quantization/quark/schemes/quark_w4a4_mxfp4.py#L26-L68).
The default uses [Triton scaled dot products](https://github.com/ROCm/aiter/blob/41fa6c4f73b2a032132f5be384287a05b91197a8/aiter/ops/triton/gemm_afp4wfp4.py#L151-L163).
With the flag, [AITER chooses between block-scale and assembly kernels](https://github.com/ROCm/aiter/blob/41fa6c4f73b2a032132f5be384287a05b91197a8/aiter/ops/gemm_op_a4w4.py#L72-L104)
according to shape and tuning records. The flag alone cannot identify the executed kernel.

Pair MI355X Llama rows within each low-load sweep by TP and concurrency, then
divide each MXFP4 median TTFT by its FP8 counterpart. Under the launcher rules
above, all 30 pairs in the default group were slower with MXFP4 (median ratio
2.00). All six pairs requesting the alternative were faster (0.89). Even within
the 8192/1024 sweep the two sets of six have opposite signs. The replay's single
0.043 fit came from the short-input, long-output sweep, entirely in the first
group. Every high-load Llama MXFP4 target would request the other path.

This is a confounder. The snapshot lacks per-run launch flags and kernel traces,
and workload length, TP and concurrency also vary. A causal test would repeat
the same configuration on the same image with only the kernel choice changed.
This experiment leaves the default replay unchanged.

## Pending A100 bursts

The GPUStack client completed 1,000 ShareGPT requests per run and reported a
peak of 1,000 outstanding requests. Some could have been waiting for admission.
None of the three launch commands sets `--max-running-requests` and neither
page reports how many sequences were decoding together. The peak cannot tell
us the batch size or whether arrivals overlapped decode.

| A100 run | Mean TPOT (ms) | Median TTFT (ms) | Output tokens/s |
| --- | ---: | ---: | ---: |
| Qwen3-235B-A22B, TP8 | 235.10 | 15,483.85 | 2,202.21 |
| GLM-4.5-Air, TP4 | 328.21 | 14,625.90 | 2,971.88 |
| GLM-4.5-Air, TP4 + EP4 | 309.31 | 8,321.65 | 3,013.15 |

These are raw observations in [`pending_runs`](../../calibrations/public/corpus/sglang.yaml).
`load_corpus` reads only `points`, so none of the nine values enters a fit or
score. The A100 SGLang evaluation still uses the six Llama TPOT points.
Before promoting a run, obtain the effective scheduler limit and evidence of
the running batch during decode, then check whether the workload matches
the arrival model. A server limit alone bounds the batch but cannot establish it.

* [Qwen3-235B-A22B-Instruct-2507](https://github.com/gpustack/gpustack/blob/38cba5a24d8c946ec3ccc2ff5622add6d6821fa5/docs/performance-lab/qwen3-235b-a22b/a100.md#L38-L72)
  runs SGLang 0.5.5.post1 on eight A100 SXM 80 GB GPUs.
  The [TP8 run](https://github.com/gpustack/gpustack/blob/38cba5a24d8c946ec3ccc2ff5622add6d6821fa5/docs/performance-lab/qwen3-235b-a22b/a100.md#L115-L145)
  reports 217,393 input and 196,763 generated tokens, giving rounded means of 217 and 197.
* [GLM-4.5-Air](https://github.com/gpustack/gpustack/blob/38cba5a24d8c946ec3ccc2ff5622add6d6821fa5/docs/performance-lab/glm-4.5-air/a100.md#L38-L75)
  runs SGLang 0.5.4.post2 on four A100 SXM 80 GB GPUs. Compare the
  [default TP4 run](https://github.com/gpustack/gpustack/blob/38cba5a24d8c946ec3ccc2ff5622add6d6821fa5/docs/performance-lab/glm-4.5-air/a100.md#L115-L146) with
  [TP4 plus EP4](https://github.com/gpustack/gpustack/blob/38cba5a24d8c946ec3ccc2ff5622add6d6821fa5/docs/performance-lab/glm-4.5-air/a100.md#L176-L206). Both have 214,465 input tokens,
  with 199,873 and 199,904 generated (214 and 200 per request after rounding).
  The [default EP size](https://github.com/sgl-project/sglang/blob/41c10e67fcae6ac50dfe283655bdf545d224cba9/python/sglang/srt/server_args.py#L382-L385) is one.
* BF16 is inferred from the [Qwen](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507/blob/ac9c66cc9b46af7306746a9250f23d47083d689e/config.json#L33)
  and [GLM](https://huggingface.co/zai-org/GLM-4.5-Air/blob/a24ceef6ce4f3536971efe9b778bdaa1bab18daa/config.json#L38)
  checkpoints and SGLang defaults for [Qwen weights](https://github.com/sgl-project/sglang/blob/303cc957e62384044dfa8e52d7d8af8abe12f0ac/python/sglang/srt/configs/model_config.py#L834-L866),
  [Qwen KV](https://github.com/sgl-project/sglang/blob/303cc957e62384044dfa8e52d7d8af8abe12f0ac/python/sglang/srt/model_executor/model_runner.py#L1520-L1532),
  [GLM weights](https://github.com/sgl-project/sglang/blob/41c10e67fcae6ac50dfe283655bdf545d224cba9/python/sglang/srt/configs/model_config.py#L825-L858)
  and [GLM KV](https://github.com/sgl-project/sglang/blob/41c10e67fcae6ac50dfe283655bdf545d224cba9/python/sglang/srt/model_executor/model_runner.py#L1487-L1499).
  The date records the [hardware clarification](https://github.com/gpustack/gpustack/commit/1f37f1b8bd79c6b424a0cb55c7abd08a5c2132dc).

## MI355X SGLang

Reproduce the 8× MI355X decode fit without writing any other calibration.

```sh
python experiments/public_calibration/fetch_inferencemax.py
lamport calibrate public calibrations/public/corpus/inferencemax.yaml \
  --machine mi355x8-xgmi --engine sglang --held-out -o mi355x-check.yaml
```

Expect 75 TPOT points, ten sources and no infeasible rows. Compare `data_sha256` with
[the shipped file](../../calibrations/public/mi355x8-xgmi.sglang.calib.yaml).
For the model folds and TTFT gate, `python experiments/public_calibration/evaluate.py`
refits **all** machines and writes `results/public_calibration/summary_sglang.json`.

The [InferenceX API](https://inferencex.semianalysis.com/api) supplies the measurements.
Each row's notes link to its stored launch, including the producing commit even if the
Actions page expires. Group by run URL, keeping both May 19 workloads in one fold and both
October TP sizes in one fold. The model test holds out both Qwen precisions together.
These are third-party single-node measurements. No chart interpolation or local GPU runs.

| 2026 | Checkpoint | TP | Nominal ISL/OSL | TPOT points | Example launch | Run source |
|---|---|---|---|---|---|---|
| 02-17 | Qwen BF16 | 8 | 1k/8k | 5 | [94902](https://inferencex.semianalysis.com/api/v1/reproduce?id=94902) | [8559d78](https://github.com/SemiAnalysisAI/InferenceX/blob/8559d784783ff29654a2ca1015ea7bc204b2e8b2/benchmarks/qwen3.5_bf16_mi355x.sh) |
| 02-20 | Qwen FP8 | 8 | 1k/8k | 5 | [94989](https://inferencex.semianalysis.com/api/v1/reproduce?id=94989) | [bc3e73f](https://github.com/SemiAnalysisAI/InferenceX/blob/bc3e73fd0ceb0088ef1ca8556ef1d43a212a49e1/benchmarks/single_node/qwen3.5_fp8_mi355x.sh) |
| 03-05 | R1 FP8 | 8 | 1k/8k | 5 | [95898](https://inferencex.semianalysis.com/api/v1/reproduce?id=95898) | [9d39c92](https://github.com/SemiAnalysisAI/InferenceX/blob/9d39c92ee2638bd993169e4e5f122335627ddcad/benchmarks/single_node/dsr1_fp8_mi355x.sh) |
| 05-19 | Qwen BF16 | 8 | 1k/1k, 8k/1k | 14 | [412831](https://inferencex.semianalysis.com/api/v1/reproduce?id=412831) | [d432bc5](https://github.com/SemiAnalysisAI/InferenceX/blob/d432bc560f6445d573c20eaf9c0a48ce6a5fcb97/benchmarks/single_node/qwen3.5_bf16_mi355x.sh) |
| 05-27 | R1 FP8 | 8 | 1k/1k | 5 | [415864](https://inferencex.semianalysis.com/api/v1/reproduce?id=415864) | [7a8a5ab](https://github.com/SemiAnalysisAI/InferenceX/blob/7a8a5ab133f20911b7f43d4e70787890e5dfa293/benchmarks/single_node/dsr1_fp8_mi355x.sh) |
| 07-05 | Qwen FP8 | 4 | 1k/1k | 7 | [432875](https://inferencex.semianalysis.com/api/v1/reproduce?id=432875) | [8616af6](https://github.com/SemiAnalysisAI/InferenceX/blob/8616af618d179d72117eb97dc5b97e154c02b2a1/benchmarks/single_node/fixed_seq_len/qwen3.5_fp8_mi355x.sh) |
| 07-16 | Qwen MXFP4 | 2, 4 | 1k/1k | 10 | [435804](https://inferencex.semianalysis.com/api/v1/reproduce?id=435804) | [29333759620/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/29333759620/attempts/1) |
| 09-25 | Qwen FP8 | 4 | 8k/1k | 7 | [443137](https://inferencex.semianalysis.com/api/v1/reproduce?id=443137) | [5b52e4a](https://github.com/SemiAnalysisAI/InferenceX/blob/5b52e4a44a62a32edbc12030ad0f3fee93778db0/benchmarks/single_node/srt-slurm-recipes/qwen3.5/sglang/mi355x-fp8/8k1k.yaml) |
| 09-29 | Qwen MXFP4-AttnFP8-V2 | 2, 4 | 8k/1k | 10 | [443533](https://inferencex.semianalysis.com/api/v1/reproduce?id=443533) | [36507377618/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/36507377618/attempts/1) |
| 10-22 | R1 FP8 | 4, 8 | 8k/1k | 7 | [446026](https://inferencex.semianalysis.com/api/v1/reproduce?id=446026) | [b27ceca](https://github.com/SemiAnalysisAI/InferenceX/blob/b27ceca91715492abc2ff63a823def32b430f371/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsr1/sglang/mi355x-fp8/8k1k.yaml) |

For each launch check `logs.engine.engine_args.args`. All use PP, EP and DP of one.
DeepSeek-R1-0528 specifies `kv_cache_dtype=fp8_e4m3`. Qwen3.5-397B-A17B uses `auto` except the
AttnFP8-V2 checkpoint (`fp8_e4m3`, below), modelled as BF16 from the
[text dtype](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/blob/main/config.json)
and [SGLang's fallback without KV quantization](https://github.com/sgl-project/sglang/blob/v0.5.14/python/sglang/srt/model_executor/model_runner.py#L2337-L2356).
The FP8 checkpoint has unquantized modules. A single weight format approximates it.
The two FP4 sweeps encode their mixed formats physically. The
[MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.5-397B-A17B-MXFP4/blob/main/config.json)
has `global_quant_config.weight.dtype=fp4` with no layer overrides and leaves
`kv_cache_dtype=auto`; each point records `weight_format=mxfp4`, `kv_format=bf16`. The
[AttnFP8-V2 checkpoint](https://huggingface.co/amd/Qwen3.5-397B-A17B-MXFP4-AttnFP8-V2/blob/main/config.json)
has FP8 attention projections (`*linear_attn*` and `*self_attn*`) with MXFP4 elsewhere, and
launches with `kv_cache_dtype=fp8_e4m3`; each point records `weight_format=fp8`,
`expert_format=mxfp4`, `kv_format=fp8`. That tuple models non-expert weights as FP8 while the
checkpoint's attention projections are FP8 and its other linear layers are MXFP4.
The [workflow ratio](https://github.com/SemiAnalysisAI/InferenceX/blob/8616af618d179d72117eb97dc5b97e154c02b2a1/.github/workflows/benchmark-tmpl.yml#L95)
and [length sampler](https://github.com/SemiAnalysisAI/InferenceX/blob/8616af618d179d72117eb97dc5b97e154c02b2a1/utils/bench_serving/benchmark_serving.py#L228-L235)
give a nominal mean of 0.9 times each length. The exact per-request draws are unknown.

On the 2026-12-17 file, `python experiments/public_calibration/evaluate.py` gives 75 points
from 10 sources: held-out-run error 21.06% -> 14.86% and held-out-model error 13.33%
(p90 46.30%) -> 9.33% (p90 35.76%), with in-sample error 18.74% -> 13.55%. The 39
low-concurrency TTFT points no longer ship a fitted prefill efficiency: by run it is 43.92%
against 33.81% for overhead alone, and by model 36.33% against 32.30%, with 122 ms serving
overhead.

## H100 SGLang

Keep H100 experimental. The 23 TPOT observations come from four source URLs and three
models. Leaving out one source gives 18.9% median absolute relative error, down from
26.2% uncalibrated. Leaving out one model gives **30.2%**. Qwen3.5 accounts for 18
of 23 observations. Withholding one of its two sweeps still leaves the other in the
training set. The fit also puts bandwidth at its upper bound without identifying it.

Regenerate the 2026-12-17 snapshot even if you have a 3,819-point copy. The 3,873-point
file has SHA-256 `ace30c8b1694a309af60d3eb4cd743c572a42176f98c13e1e27543ac3a898bbf`.
The 54 additions are H100 SGLang measurements. Removing those rows reproduces
the prior 3,819-point file byte for byte. The separate ServeRoofline test data
remain outside all fits.

```sh
python experiments/public_calibration/fetch_inferencemax.py
python experiments/public_calibration/evaluate.py
```

The second command refits every machine. See `h100x8-nvlink` in
`results/public_calibration/summary_sglang.json`. No H100 SGLang file ships. Each
of the 23 configurations below supplies TPOT, median TTFT and output tokens/s.
Only TPOT enters the decode fit. The 14 TTFT points at concurrency ≤ 16 do not
establish a prefill efficiency. Throughput is for validation only.

### Two InferenceX sweeps on eight H100s

Both run Qwen3.5-397B-A17B-FP8 in `lmsysorg/sglang:v0.5.14-cu130`. Check
`logs.engine.engine_args.args` at the reproduce URL in each point's notes.
These show FP8 KV (`fp8_e4m3`), TP8, PP1 and DP1, with no DP attention or
speculation. The table links to concurrency 16. Keep all nine loads in each
sweep together when holding out a source. The [length convention](#mi355x-sglang)
gives a nominal mean of 0.9 times each length.

| Run | Nominal ISL/OSL | Launch at producing commit | Stored arguments |
|---|---|---|---|
| [July 5](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719988201/attempts/1) | 1024/1024 | [2eaf828](https://github.com/SemiAnalysisAI/InferenceX/blob/2eaf828b84ebe5cac3c68fabd8a18be99fc6d924/benchmarks/single_node/fixed_seq_len/qwen3.5_fp8_h100.sh#L33-L118) | [432592](https://inferencex.semianalysis.com/api/v1/reproduce?id=432592) |
| [September 13](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/34776525730/attempts/1) | 8192/1024 | [4594ba5](https://github.com/SemiAnalysisAI/InferenceX/blob/4594ba5950f695683ef3db9f271519c044deacf3/benchmarks/single_node/fixed_seq_len/qwen3.5_fp8_h100.sh#L33-L118) | [441883](https://inferencex.semianalysis.com/api/v1/reproduce?id=441883) |

At concurrency 1, 2, 4 and 8 the launcher uses EP1. At 16, 32, 64, 128 and 256 it
uses EP8. The snapshot reports 64 decode GPUs for the latter ten points. EP partitions
the same eight ranks, as shown by [SGLang's expert TP calculation](https://github.com/sgl-project/sglang/blob/v0.5.14/python/sglang/srt/model_executor/model_runner.py#L1114-L1132)
and [InferenceX's topology](https://github.com/SemiAnalysisAI/InferenceX/blob/4594ba5950f695683ef3db9f271519c044deacf3/infx/results/topology.py#L9-L24).
Both the [July](https://github.com/SemiAnalysisAI/InferenceX/blob/2eaf828b84ebe5cac3c68fabd8a18be99fc6d924/utils/process_result.py#L108-L124) and
[September](https://github.com/SemiAnalysisAI/InferenceX/blob/4594ba5950f695683ef3db9f271519c044deacf3/infx/results/fixed_sequence.py#L147-L167)
scorers normalize output by eight GPUs here. Multiply per-GPU throughput by eight.
The exception in the fetcher is restricted to these run attempts and layouts.

### Two single-GPU sources

- [GPUStack Qwen3-8B](https://github.com/gpustack/gpustack/blob/9b562a7eb8e89e1a45741100455248f5f8d478b4/docs/performance-lab/qwen3-8b/h100-latency.md#L70-L248)
  has BF16 and FP8 launches at lines 114 and 219. Both use the configured
  concurrency of four (the printed peaks are 12 and 11) and 100 ShareGPT requests.
  Round each token total divided by completions. Keep the published mean TPOT
  and group both precisions together.
- [Winder.AI](https://github.com/winderai/llm-inference-benchmark/blob/6f181fd8a8833158c7c5322b4b6d9340c8bc8774/results/h100.json#L225-L290)
  ran Llama-3.1-8B-Instruct at concurrency 1, 10 and 50. Use the
  [published run](https://github.com/winderai/llm-inference-benchmark/blob/6f181fd8a8833158c7c5322b4b6d9340c8bc8774/README.md#L89) and group all three together.
  The harness calls its [per-request decode time divided by output tokens after
  the first](https://github.com/winderai/llm-inference-benchmark/blob/6f181fd8a8833158c7c5322b4b6d9340c8bc8774/measurement.py#L45-L49) inter-token latency. Its p50 is
  median TPOT. Record the published mean lengths, rounded to whole tokens.
  The results label the weights FP16. The [checkpoint](https://huggingface.co/api/models/unsloth/Llama-3.1-8B-Instruct/revision/4699cc75b550f9c6f3173fb80f4703b62d946aa5)
  lists 8,030,261,248 BF16 elements. In [logs.tgz](https://github.com/winderai/llm-inference-benchmark/blob/6f181fd8a8833158c7c5322b4b6d9340c8bc8774/logs.tgz),
  see `logs/h100/sglang-c{1,10,50}.log`, lines 6 and 20, for automatic weight
  dtype, the single-rank launch and BF16 KV.

### Check a different H100 source

[ServeRoofline-Bench](../../docs/design/public-calibration.md#sglang-on-a-single-h100-sxm-external-check)
reserves batch 5 for testing. The Qwen3-8B config lets the
[raw-data check](verify_serveroofline.py) include server 113. Under the
same overlap and KV screens as #399, six more runs qualify, covering
840 requests. The 8k-input, 64-stream run needs 587,136 KV tokens at
the longest observed length. The pool holds 374,602. Client overlap
peaks at 45 streams. Leave it out.

All 18 retained runs stay external. The H100 entry in
`summary_sglang.json` reports the test source against the fit on the
23 primary decode observations. This checks transfer to a new source.
Two models also appear in the fit. As an additional check, withhold
each test model's primary points too, refit the same parameters and
pool the test errors. Count each test run once. The figures below
are median absolute relative errors of median TPOT.

| ServeRoofline test slice | Runs | Default | New source | New source and model |
|---|---:|---:|---:|---:|
| All | 18 | 24.29% | 10.55% | 12.58% |
| One stream | 4 | 20.28% | 14.63% | 23.07% |
| Gemma 4 26B-A4B | 3 | 41.78% | 5.57% | 5.57% |
| Llama 3.1 8B | 6 | 22.55% | 14.43% | 30.08% |
| Qwen3-32B | 3 | 22.22% | 12.22% | 12.22% |
| Qwen3-8B | 6 | 25.01% | 10.02% | 21.63% |

Gemma and Qwen3-32B are unseen either way. Withhold the three Winder
observations for Llama and the two GPUStack observations for Qwen3-8B.
The pooled result improves over default, but Llama and the single-stream
controls get worse under the joint holdout. The single-stream comparison
uses just one run per model. In the concurrent runs the scheduler batch
is unknown. These checks add evidence against enabling a default.

Reproduce from the root after refreshing the snapshot, with the release
extension installed. The separate two-point LMSYS fit from #399 remains
available in `serveroofline.py`.

```sh
uv run --no-sync python - <<'PY'
from experiments.public_calibration import evaluate as ev
from lamport import public
from statistics import median

gpu = "h100x8-nvlink"
_, sp, pred = ev._predictor(gpu, "sglang")
data = public.load_corpus(ev.CORPUS / "inferencemax.yaml")
data += public.load_corpus(ev.CORPUS / "sglang.yaml")
pts = [p for p in data if p.machine == gpu and p.engine == "sglang" and p.metric == "tpot"]
test = public.load_corpus(ev.CORPUS / "serveroofline-test.yaml")
assert len(pts) == 23 and len(test) == 18
assert {p.source.url for p in test}.isdisjoint(p.source.url for p in pts)
assert {p.id for p in test}.isdisjoint(p.id for p in pts)

def train(rows):
    fit = public.fit_points(ev.ROOT, gpu, rows, ev.PARAMS, engine="sglang")
    return ev._x(fit)

all_fit = train(pts)
models = sorted({p.model for p in test})
folds = {m: train([p for p in pts if p.model != m]) if any(p.model == m for p in pts)
         else all_fit for m in models}

def result(label, group):
    def err(p, x):
        return abs(pred.predict(p, x) / p.value - 1)
    a = median(err(p, sp.start) for p in group)
    b = median(err(p, all_fit) for p in group)
    c = median(err(p, folds[p.model]) for p in group)
    print(label, len(group), f"{a:.2%}", f"{b:.2%}", f"{c:.2%}")

result("all", test)
result("single", [p for p in test if p.concurrency == 1])
for m in models:
    result(m, [p for p in test if p.model == m])
PY
```

### Independent stress test

`gpustack-bursts.yaml` contains six launches, each with 1,000 outstanding requests
at peak and 1,000 completions. A request can wait in a queue. Treat the peak as
a single batch only for stress testing. Keep every metric from these pages out
of the fit.

The six launch commands omit `--max-running-requests`. SGLang computes a cap from
the token budget and the request pool at runtime. See
[0.5.4.post2](https://github.com/sgl-project/sglang/blob/v0.5.4.post2/python/sglang/srt/managers/tp_worker.py#L277-L288)
and [0.5.5.post1](https://github.com/sgl-project/sglang/blob/v0.5.5.post1/python/sglang/srt/managers/tp_worker.py#L279-L290).
The reports omit the actual running batch. `single_batch: true` models one wave
of arrivals. It cannot establish how many sequences were decoding together.

| GPUStack launch | TP | Configurations | TPOT error, uncalibrated → fitted |
|---|---|---|---|
| [gpt-oss-20b](https://github.com/gpustack/gpustack/blob/9b562a7eb8e89e1a45741100455248f5f8d478b4/docs/performance-lab/gpt-oss-20b/h100.md#L116) | 1 | MXFP4 experts | 95% → 94% |
| [GLM-4.5-Air](https://github.com/gpustack/gpustack/blob/9b562a7eb8e89e1a45741100455248f5f8d478b4/docs/performance-lab/glm-4.5-air/h100.md#L119-L225) | 4 | BF16, FP8, BF16 with EP4 | 87% → 84% |
| [Qwen3-14B](https://github.com/gpustack/gpustack/blob/9b562a7eb8e89e1a45741100455248f5f8d478b4/docs/performance-lab/qwen3-14b/h100.md#L187) | 1 | FP8 ShareGPT and [128-token input](https://github.com/gpustack/gpustack/blob/9b562a7eb8e89e1a45741100455248f5f8d478b4/docs/performance-lab/qwen3-14b/h100.md#L505) | 93% → 93% |

The table gives median absolute relative error by page. Even after fitting, errors
exceed 80% on every page. These errors alone cannot separate queueing from model error.
The corpus excludes launches with ambiguous engine settings and runs the default
planner cannot fit at reported peak concurrency, including the
[984-request Qwen3-235B-A22B run](https://github.com/gpustack/gpustack/blob/9b562a7eb8e89e1a45741100455248f5f8d478b4/docs/performance-lab/qwen3-235b-a22b/h100.md#L116).
It also excludes duplicate variants that change only the kernel or graph backend.

For GPUStack, KV format is inferred. Without a KV override or separate KV
quantization, SGLang takes the model dtype. See [0.5.3.post3](https://github.com/sgl-project/sglang/blob/v0.5.3.post3/python/sglang/srt/model_executor/model_runner.py#L1552-L1564),
[0.5.4.post2](https://github.com/sgl-project/sglang/blob/v0.5.4.post2/python/sglang/srt/model_executor/model_runner.py#L1487-L1499) and [0.5.5.post1](https://github.com/sgl-project/sglang/blob/v0.5.5.post1/python/sglang/srt/model_executor/model_runner.py#L1520-L1532).
For [gpt-oss](https://github.com/sgl-project/sglang/blob/v0.5.4.post2/python/sglang/srt/server_args.py#L970-L974)
SGLang uses BF16 with MXFP4 experts.

## MI325X SGLang

Regenerate the 2026-12-17 file even if you have the earlier 3,462-point download.
The file now has 3,873 points. The vLLM rows include the [gpt-oss KV update](#gpt-oss-kv).

```sh
python experiments/public_calibration/fetch_inferencemax.py
lamport calibrate public calibrations/public/corpus/inferencemax.yaml \
  --machine mi325x8-xgmi --engine sglang --held-out -o mi325x-check.yaml
```

The CLI fits 45 TPOT points from eight sources with no infeasible rows. Its
decode-only `data_sha256` is `f7a697e9a71fb2fa7c762e3aaf9f3c243ac5939f9b8fd0b0f51f1ec1b4687d97`.

For the model folds and the TTFT fit, run `python experiments/public_calibration/evaluate.py`
from the repository root. This refits every machine and writes
`results/public_calibration/summary_sglang.json`. On MI325X the prefill fit passes both
holdouts and the TPOT guard, so the [shipped file](../../calibrations/public/mi325x8-xgmi.sglang.calib.yaml)
also includes 27 TTFT points. Its `data_sha256` covers all 72 fitted points.

Each row below represents one third-party sweep at TP8 with PP, EP and DP of one.
Each contributes five TPOT measurements at concurrency 4, 8, 16, 32 and 64.
The launch links show concurrency 4. To audit each of the other points, follow the
reproduce URL in its notes and inspect `logs.engine.engine_args.args`. The two BF16
sweeps on May 17 share a source and stay in the same fold. Both Qwen precisions
also stay together when withholding a whole model.

| 2026 | Checkpoint | Nominal ISL/OSL | Example launch | Recipe at producing commit |
|---|---|---|---|---|
| 02-27 | R1 FP8 | 1k/8k | [95533](https://inferencex.semianalysis.com/api/v1/reproduce?id=95533) | [f267602](https://github.com/SemiAnalysisAI/InferenceX/blob/f267602ff7825dc02eaf81f512f50f380d6d39f9/benchmarks/single_node/dsr1_fp8_mi325x.sh) |
| 03-02 | Qwen BF16 | 1k/8k | [95444](https://inferencex.semianalysis.com/api/v1/reproduce?id=95444) | [8128e9c](https://github.com/SemiAnalysisAI/InferenceX/blob/8128e9c1fc01944cc1b4c1f0aecf7e18582497b1/benchmarks/single_node/qwen3.5_bf16_mi325x.sh) |
| 03-02 | Qwen FP8 | 1k/8k | [95666](https://inferencex.semianalysis.com/api/v1/reproduce?id=95666) | [f065bcf](https://github.com/SemiAnalysisAI/InferenceX/blob/f065bcf00e594e60f6b3d0f4dcd0ecaf0de8a0fc/benchmarks/single_node/qwen3.5_fp8_mi325x.sh) |
| 05-17 | Qwen FP8 | 1k/1k | [409877](https://inferencex.semianalysis.com/api/v1/reproduce?id=409877) | [f0dfaca](https://github.com/SemiAnalysisAI/InferenceX/blob/f0dfacacc49e1988822508800ac17d97e5cdb31a/benchmarks/single_node/qwen3.5_fp8_mi325x.sh) |
| 05-17 | Qwen BF16 | 1k/1k | [409964](https://inferencex.semianalysis.com/api/v1/reproduce?id=409964) | [0015b0a](https://github.com/SemiAnalysisAI/InferenceX/blob/0015b0a14fa5a1c4194d3860df656a89d651379a/benchmarks/single_node/qwen3.5_bf16_mi325x.sh) |
| 05-17 | Qwen BF16 | 8k/1k | [409972](https://inferencex.semianalysis.com/api/v1/reproduce?id=409972) | [0015b0a](https://github.com/SemiAnalysisAI/InferenceX/blob/0015b0a14fa5a1c4194d3860df656a89d651379a/benchmarks/single_node/qwen3.5_bf16_mi325x.sh) |
| 05-18 | R1 FP8 | 1k/1k | [410365](https://inferencex.semianalysis.com/api/v1/reproduce?id=410365) | [72d2bce](https://github.com/SemiAnalysisAI/InferenceX/blob/72d2bce57bb73fea4aade632608a81f2be1a4b1b/benchmarks/single_node/dsr1_fp8_mi325x.sh) |
| 10-22 | Qwen FP8 | 8k/1k | [446001](https://inferencex.semianalysis.com/api/v1/reproduce?id=446001) | [f1d43ab](https://github.com/SemiAnalysisAI/InferenceX/blob/f1d43ab07566992eb0de893b3e398196f840c9a0/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/qwen3.5/sglang/mi325x-fp8/8k1k.yaml) |
| 11-05 | R1 FP8 | 8k/1k | [447209](https://inferencex.semianalysis.com/api/v1/reproduce?id=447209) | [284c92e](https://github.com/SemiAnalysisAI/InferenceX/blob/284c92ed117f50e810bcc7ebbb598c65971ea6c7/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsr1/sglang/mi325x-fp8/8k1k.yaml) |

DeepSeek-R1-0528 sets `kv_cache_dtype=fp8_e4m3` in all three sweeps. The previous
selection treated that cache as BF16. Qwen3.5-397B-A17B leaves the cache on `auto`
in both weight formats. We model this as BF16 using the same dtype assumption
and length convention documented for [MI355X](#mi355x-sglang). The nominal lengths
do not recover individual request draws. These two models offer limited evidence
about transfer to other architectures, especially for TTFT.

## gpt-oss KV

Regenerate the 2026-12-17 file even if you have the earlier 3,552-point download.
The file now has 3,873 points and SHA-256
`ace30c8b1694a309af60d3eb4cd743c572a42176f98c13e1e27543ac3a898bbf`. The 168 B200 vLLM
gpt-oss-120b rows record `kv_format: fp8` instead of `bf16`; the point keys are unchanged.

The two B200 vLLM gpt-oss-120b runs in the snapshot pass `--kv-cache-dtype fp8` in
their stored reproduce logs (`logs.engine.engine_args.args.kv_cache_dtype`), so the
fetcher keys the FP8 KV format on those run URLs:

| 2026 | Engine image | Nominal ISL/OSL | Example launch | Run source |
|---|---|---|---|---|
| 02-25 | `vllm/vllm-openai:v0.15.1` | 1k/8k | [95631](https://inferencex.semianalysis.com/api/v1/reproduce?id=95631) | [22411520603](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/22411520603/attempts/2) |
| 05-31 | `vllm/vllm-openai:v0.22.0` | 1k/1k and 8k/1k | [417466](https://inferencex.semianalysis.com/api/v1/reproduce?id=417466) | [26696226421](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/26696226421/attempts/1) |

The 10 other vLLM gpt-oss-120b runs in the snapshot (H100, H200, MI300X, MI325X and
MI355X) log their non-default arguments and omit `--kv-cache-dtype`, so they keep
the BF16 default. The 4 TensorRT-LLM runs (B200 and H200) have no logged
`engine_args`, so they stay out of scope under the per-run logged `engine_args`
rule; the B200 TensorRT-LLM launchers configure `kv_cache_config: dtype: fp8`, and
the H200 TensorRT-LLM launchers use `dtype: auto`. This change does not alter
those runs. The snapshot has no SGLang gpt-oss-120b rows. A new B200 vLLM run
gets FP8 only if its URL is added to `B200_VLLM_GPT_OSS_FP8_KV` after checking
its reproduce log.

```sh
python experiments/public_calibration/fetch_inferencemax.py
python experiments/public_calibration/evaluate.py
python experiments/hackathon/score.py transfer
```

## TensorRT-LLM

Reproduce the 8× B200 or 8× H200 TensorRT-LLM decode fit without writing any other
calibration.

```sh
python experiments/public_calibration/fetch_inferencemax.py
lamport calibrate public calibrations/public/corpus/inferencemax.yaml \
  --machine b200x8-nvlink --engine trtllm --held-out -o b200-trtllm-check.yaml
lamport calibrate public calibrations/public/corpus/inferencemax.yaml \
  --machine h200x8-nvlink --engine trtllm --held-out -o h200-trtllm-check.yaml
```

For the model folds and the TTFT gate, `python experiments/public_calibration/evaluate.py`
refits **all** machines and writes `results/public_calibration/summary_trtllm.json`.
The fetcher applies the same single-node, aggregated, non-speculative filters as the rest
of the InferenceMAX corpus: TP ≤ 8, one node, decode EP = 1 and no DP attention, no
speculative decoding or MTP, single-turn without offload, and only checkpoints, machines
and formats Lamport ships. It keeps 291 TPOT rows (plus 291 TTFT and 291 throughput rows,
873 points) from 9 Actions runs: 204 TPOT rows on 8× B200 and 87 on 8× H200. Three points
per machine cannot fit Lamport's memory reserve and are left out of every fit and score;
the fitted tables use 201 and 84 points. Qwen3.5-397B-A17B TensorRT-LLM rows are excluded
because that model is included only for the verified B200, MI300X, MI325X and MI355X SGLang
launches.
DeepSeek-R1 FP4 rows are excluded because the checkpoint differs by vendor, and MTP rows
because speculative decoding is excluded.

The API's `precision` field describes the checkpoint, not the KV cache. Each selected run
was checked against the InferenceX launcher at the run's head commit. `kv_cache_config`
sets `dtype: fp8` for Llama-3.3-70B (FP8 and NVFP4 weights), DeepSeek-R1-0528 (FP8) and
the B200 gpt-oss-120b runs. The H200 gpt-oss-120b runs leave `dtype: auto`, which follows
the checkpoint's BF16 dtype in
[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/93cb6518b6d6dbd6095748189e626db731f44545/tensorrt_llm/llmapi/llm_args.py#L2492).
The three 2025-10-29 Llama sweeps carry an empty `image` tag in the API; the
[workflow](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/.github/workflows/70b-tmpl.yml)
at that commit names `nvcr.io/nvidia/tensorrt-llm/release:1.1.0rc2.post2`. Each row below
is one producing run; the TPOT points count both precisions where a Llama run has both FP8
and NVFP4 rows. Each selected raw measurement contributes one TTFT, one TPOT and one
throughput corpus point, and each point's notes link to its `/api/v1/reproduce?id=` record.

| Machine | Date | Model / formats | TP | Nominal ISL/OSL | TPOT points | Source run | Launcher at run commit |
|---|---|---|---|---:|---|---:|---|---|
| 8× B200 | 2025-10-29 | Llama-3.3-70B, FP8/NVFP4 weights, FP8 KV | 1, 2, 4, 8 | 1k/1k | 48 | [18924448230/attempts/2](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/18924448230/attempts/2) | [fp8](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp8_b200_trt_slurm.sh), [fp4](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp4_b200_trt_slurm.sh) |
| 8× B200 | 2025-10-29 | Llama-3.3-70B, FP8/NVFP4 weights, FP8 KV | 1, 2, 4, 8 | 8k/1k | 48 | [18924487526/attempts/3](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/18924487526/attempts/3) | [fp8](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp8_b200_trt_slurm.sh), [fp4](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp4_b200_trt_slurm.sh) |
| 8× B200 | 2025-10-29 | Llama-3.3-70B, FP8/NVFP4 weights, FP8 KV | 1, 2, 4, 8 | 1k/8k | 48 | [18924543242/attempts/2](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/18924543242/attempts/2) | [fp8](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp8_b200_trt_slurm.sh), [fp4](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp4_b200_trt_slurm.sh) |
| 8× B200 | 2026-01-29 | DeepSeek-R1-0528, FP8 weights, FP8 KV | 8 | 1k/8k | 6 | [21484110885/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/21484110885/attempts/1) | [dsr1](https://github.com/SemiAnalysisAI/InferenceX/blob/ec7bafaae743babbb160a1c7ee9c2a82feaf3f5f/benchmarks/dsr1_fp8_b200_trt.sh) |
| 8× B200 | 2026-02-05 | gpt-oss-120b, BF16/MXFP4 experts, FP8 KV | 1, 2, 4, 8 | 1k/8k | 11 | [21732268348/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/21732268348/attempts/1) | [gpt-oss](https://github.com/SemiAnalysisAI/InferenceX/blob/d7dbd045b23447f2fef1fb3fe44d392c33e32679/benchmarks/gptoss_fp4_b200_trt.sh) |
| 8× B200 | 2026-05-18 | DeepSeek-R1-0528, FP8 weights, FP8 KV | 4, 8 | 1k/1k, 8k/1k | 14 | [26016874169/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/26016874169/attempts/1) | [dsr1](https://github.com/SemiAnalysisAI/InferenceX/blob/fff5373898769a8243fe7100689b41df802d9f40/benchmarks/single_node/dsr1_fp8_b200_trt.sh) |
| 8× B200 | 2026-05-18 | gpt-oss-120b, BF16/MXFP4 experts, FP8 KV | 1, 2, 4, 8 | 1k/1k, 8k/1k | 29 | [26016885799/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/26016885799/attempts/1) | [gpt-oss](https://github.com/SemiAnalysisAI/InferenceX/blob/2baba8e27be8529b4453afc953f9859ec092c73d/benchmarks/single_node/gptoss_fp4_b200_trt.sh) |
| 8× H200 | 2025-10-29 | Llama-3.3-70B, FP8 weights, FP8 KV | 1, 2, 4, 8 | 1k/1k | 24 | [18924448230/attempts/2](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/18924448230/attempts/2) | [70b](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp8_h200_trt_slurm.sh) |
| 8× H200 | 2025-10-29 | Llama-3.3-70B, FP8 weights, FP8 KV | 1, 2, 4, 8 | 8k/1k | 24 | [18924487526/attempts/3](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/18924487526/attempts/3) | [70b](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp8_h200_trt_slurm.sh) |
| 8× H200 | 2025-10-29 | Llama-3.3-70B, FP8 weights, FP8 KV | 1, 2, 4, 8 | 1k/8k | 24 | [18924543242/attempts/2](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/18924543242/attempts/2) | [70b](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp8_h200_trt_slurm.sh) |
| 8× H200 | 2025-12-15 | gpt-oss-120b, BF16/MXFP4 experts, BF16 KV | 1 | 1k/8k | 5 | [20216754736/attempts/2](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/20216754736/attempts/2) | [gpt-oss](https://github.com/SemiAnalysisAI/InferenceX/blob/0291997555a6d6f7aa58dbf19f56077162aca21a/benchmarks/gptoss_fp4_h200_trt_slurm.sh) |
| 8× H200 | 2026-05-18 | gpt-oss-120b, BF16/MXFP4 experts, BF16 KV | 1 | 1k/1k, 8k/1k | 10 | [26016892349/attempts/3](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/26016892349/attempts/3) | [gpt-oss](https://github.com/SemiAnalysisAI/InferenceX/blob/9ed26889abf1948b4ef74263d6033c9c36049cc7/benchmarks/single_node/gptoss_fp4_h200_trt.sh) |

By machine and model: 8× B200 has 144 Llama-3.3-70B, 40 gpt-oss-120b and 20 DeepSeek-R1
TPOT rows; 8× H200 has 72 Llama-3.3-70B and 15 gpt-oss-120b TPOT rows. Both machines fit
at least two models over at least five independent runs, and both clear the held-out run
and held-out model tests, so both calibrations ship. They are third-party single-node
measurements; no chart interpolation or local GPU runs.

## B200 and MI300X SGLang

Regenerate the 2026-12-17 file before fitting. It has 3,873 points. The B200 and MI300X
Qwen3.5 additions are 207 measurements (69 TPOT, 69 TTFT and 69 throughput) from eight public
InferenceX runs. They pass the same selection as the other InferenceX rows: single-node,
aggregated serving (`decode_ep == 1`, GPUs used = TP, no DP attention), no speculative decoding
or MTP, single-turn, no offload and `decode_tp <= 8`. The other Qwen3.5 SGLang runs on these
machines are excluded by that selection: MTP (`spec_method == "mtp"`), EP 4 (16 GPUs for TP 4),
FP4 checkpoints and `agentic_traces` runs.

Each row below is one Actions run. Every point keeps the run URL in `source.url`, the engine
image in `engine_version`, its `tp`, the `/api/v1/reproduce?id=<row id>` link in `notes`, and
the launch's `kv_cache_dtype` in `notes`. To audit a point, follow its reproduce URL and read
`logs.engine.engine_args.args`.

| Machine | Date | Checkpoint | Engine image | TP | Nominal ISL/OSL | TPOT rows | Example launch | `kv_cache_dtype` | Corpus `kv_format` | Run source |
|---|---|---|---|---|---:|---:|---|---|---|---|
| 8× B200 | 02-20 | Qwen3.5-397B-A17B BF16 | `lmsysorg/sglang:nightly-dev-20260216-d3bae71e` | 8 | 1k/8k | 5 | [95032](https://inferencex.semianalysis.com/api/v1/reproduce?id=95032) | `auto` | bf16 | [22212686855/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/22212686855/attempts/1) |
| 8× B200 | 07-04 | Qwen3.5-397B-A17B BF16 | `lmsysorg/sglang:v0.5.14-cu130` | 8 | 1k/1k, 8k/1k | 10 | [432495](https://inferencex.semianalysis.com/api/v1/reproduce?id=432495) | `auto` | bf16 | [28719974515/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719974515/attempts/1) |
| 8× B200 | 07-05 | Qwen3.5-397B-A17B-FP8 | `lmsysorg/sglang:v0.5.14-cu130` | 4, 8 | 1k/1k | 8 | [432700](https://inferencex.semianalysis.com/api/v1/reproduce?id=432700), [432690](https://inferencex.semianalysis.com/api/v1/reproduce?id=432690) | `fp8_e4m3` | fp8 | [28719983892/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/28719983892/attempts/1) |
| 8× B200 | 09-18 | Qwen3.5-397B-A17B-FP8 | `lmsysorg/sglang:nightly-dev-cu13-20260918-20518d85` | 4, 8 | 8k/1k | 16 | [442513](https://inferencex.semianalysis.com/api/v1/reproduce?id=442513), [442518](https://inferencex.semianalysis.com/api/v1/reproduce?id=442518) | `fp8_e4m3` | fp8 | [35317697106/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/35317697106/attempts/1) |
| 8× MI300X | 03-02 | Qwen3.5-397B-A17B BF16 | `lmsysorg/sglang:v0.5.9-rocm720-mi30x` | 8 | 1k/8k | 5 | [95491](https://inferencex.semianalysis.com/api/v1/reproduce?id=95491) | `auto` | bf16 | [22563547257/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/22563547257/attempts/1) |
| 8× MI300X | 03-02 | Qwen3.5-397B-A17B-FP8 | `lmsysorg/sglang:v0.5.9-rocm720-mi30x` | 8 | 1k/8k | 5 | [95572](https://inferencex.semianalysis.com/api/v1/reproduce?id=95572) | `auto` | bf16 | [22589203044/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/22589203044/attempts/1) |
| 8× MI300X | 05-17 | Qwen3.5-397B-A17B-FP8 | `lmsysorg/sglang:v0.5.12-rocm720-mi30x` | 8 | 1k/1k, 8k/1k | 10 | [410219](https://inferencex.semianalysis.com/api/v1/reproduce?id=410219) | `auto` | bf16 | [25984517560/attempts/4](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/25984517560/attempts/4) |
| 8× MI300X | 05-18 | Qwen3.5-397B-A17B BF16 | `lmsysorg/sglang:v0.5.12-rocm720-mi30x` | 8 | 1k/1k, 8k/1k | 10 | [410909](https://inferencex.semianalysis.com/api/v1/reproduce?id=410909) | `auto` | bf16 | [26008642156/attempts/1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/26008642156/attempts/1) |

On B200 the two FP8 runs set `kv_cache_dtype=fp8_e4m3`, modelled as `weight_format=fp8` and
`kv_format=fp8`. The BF16 runs leave `kv_cache_dtype=auto` and are modelled BF16. On MI300X all
four runs leave `kv_cache_dtype=auto`; the FP8 checkpoints are modelled with `kv_format=bf16`,
following the [MI325X/MI355X convention](#mi355x-sglang). Lengths follow the 0.9x nominal mean
convention; the exact per-request draws are unknown.

On the 2026-12-17 file, `python experiments/public_calibration/evaluate.py` fits and ships the
B200 and MI300X SGLang calibrations without the runs on the excluded SGLang engine images (the
InferenceMAX Qwen3.5-397B points): B200 excludes
`lmsysorg/sglang:nightly-dev-20260216-d3bae71e`, `lmsysorg/sglang:v0.5.14-cu130` and
`lmsysorg/sglang:nightly-dev-cu13-20260918-20518d85`; MI300X excludes
`lmsysorg/sglang:v0.5.9-rocm720-mi30x` and `lmsysorg/sglang:v0.5.12-rocm720-mi30x`. B200 has 41 TPOT
points (sources 6; held-out-run 20.21%, held-out-model 21.45%, p90 61.15%) and MI300X 34 points
(sources 6; held-out-run 27.62%, held-out-model 34.19%, p90 70.91%). The evaluation tables keep
all points: B200 lists 80 TPOT points (10 sources; held-out-run 21.35%, held-out-model 23.76%,
p90 49.03%) and 49 TTFT points, and MI300X lists 64 TPOT points (10 sources; held-out-run 26.02%,
held-out-model 30.49%, p90 69.39%) and 39 TTFT points, scoring the excluded Qwen3.5 points under
the shipped fit (B200 39 points, median |error| 32.86%, bias +32.86%; MI300X 30 points, 23.71%,
bias -11.05%). The two shipped `environment` strings list the excluded engine images. A pooled
B200 fit over all 80 predicts DeepSeek-V4-Pro at TP8, concurrency 1,
29.7% below its published 9.84 ms (limit 20%), so it does not ship. MI325X and H200 are
unchanged; the [MI355X update](#mi355x-sglang) adds 60 more points (75 TPOT points, held-out-run
14.86%, held-out-model 9.33%). B200 keeps its TTFT prefill fit on the 29 fitted points
(efficiency 0.12 [0.08, 0.17], 99 ms overhead; held-out run 44% vs 49% overhead alone, held-out
model 49% vs 56%), and MI300X keeps prefill at the default on its 21 fitted points; their
tables score all 49/39 TTFT points under that recipe (B200 held-out run 42% vs 41%, held-out
model 43% vs 43%; MI300X 49% vs 51% and 52% vs 52%). The vLLM points and calibrations do not
depend on these SGLang rows: `score.py ttft` reports 22.7% TTFT error (10.4% throughput error)
and `score.py transfer` reports 14.5% held-out-model and 14.3% held-out-run error (same as upstream main e75f9d8).

Table rule: all points stay in the rows and diagnostics (Points/sources/uncalibrated over all 80/64), the shipped B200/MI300X calibration fits exclude the newer engine images (the Qwen3.5 runs), In sample is the shipped-fit median over all points with the per-model Qwen3.5 residual line under the shipped fit, held-out run/model apply the same exclusion in every fold fit, and the calibration file and index describe only the fitted points.
