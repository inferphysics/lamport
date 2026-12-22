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

On the 2026-12-17 snapshot (file SHA-256 `525266cc876033202d5c8110ad99b938bfab602a5e86a8fc8a8647f4dd15fb39`),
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
keeps the existing decode efficiency, ignores gather overhead and uses the usual aggregate
prefill approximation inside layers. Other checkpoints, launchers and the planner keep the
full projection. Recheck the source before adding a new launch.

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

## MI355X SGLang

Reproduce the 8× MI355X decode fit without writing any other calibration.

```sh
python experiments/public_calibration/fetch_inferencemax.py
lamport calibrate public calibrations/public/corpus/inferencemax.yaml \
  --machine mi355x8-xgmi --engine sglang --held-out -o mi355x-check.yaml
```

Expect 55 TPOT points, eight sources and no infeasible rows. Compare `data_sha256` with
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
| 09-25 | Qwen FP8 | 4 | 8k/1k | 7 | [443137](https://inferencex.semianalysis.com/api/v1/reproduce?id=443137) | [5b52e4a](https://github.com/SemiAnalysisAI/InferenceX/blob/5b52e4a44a62a32edbc12030ad0f3fee93778db0/benchmarks/single_node/srt-slurm-recipes/qwen3.5/sglang/mi355x-fp8/8k1k.yaml) |
| 10-22 | R1 FP8 | 4, 8 | 8k/1k | 7 | [446026](https://inferencex.semianalysis.com/api/v1/reproduce?id=446026) | [b27ceca](https://github.com/SemiAnalysisAI/InferenceX/blob/b27ceca91715492abc2ff63a823def32b430f371/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsr1/sglang/mi355x-fp8/8k1k.yaml) |

For each launch check `logs.engine.engine_args.args`. All use PP, EP and DP of one.
DeepSeek-R1-0528 specifies `kv_cache_dtype=fp8_e4m3`. Qwen3.5-397B-A17B uses `auto`,
modelled as BF16 from the [text dtype](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/blob/main/config.json)
and [SGLang's fallback without KV quantization](https://github.com/sgl-project/sglang/blob/v0.5.14/python/sglang/srt/model_executor/model_runner.py#L2337-L2356).
The FP8 checkpoint has unquantized modules. A single weight format approximates it.
The two FP4 sweeps used different attention and cache formats and are excluded.
The [workflow ratio](https://github.com/SemiAnalysisAI/InferenceX/blob/8616af618d179d72117eb97dc5b97e154c02b2a1/.github/workflows/benchmark-tmpl.yml#L95)
and [length sampler](https://github.com/SemiAnalysisAI/InferenceX/blob/8616af618d179d72117eb97dc5b97e154c02b2a1/utils/bench_serving/benchmark_serving.py#L228-L235)
give a nominal mean of 0.9 times each length. The exact per-request draws are unknown.

## MI325X SGLang

The MI325X update grew the 2026-12-17 download from 3,462 points to 3,552.
[Refresh it for B200](#b200-sglang) even if you have that copy. The vLLM rows are unchanged.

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

## B200 SGLang

Refresh the 2026-12-17 download. It now has 3,678 points. Of the previous 3,552,
3,489 are unchanged. The other 63 change only the KV format and notes on 21
DeepSeek-R1-0528 records. The 42 new Qwen3.5-397B-A17B records add 126 points.
Each record supplies mean TPOT, median TTFT and output throughput. Only TPOT
enters the decode fit.

```sh
python experiments/public_calibration/fetch_inferencemax.py
lamport calibrate public calibrations/public/corpus/inferencemax.yaml \
  calibrations/public/corpus/sglang.yaml --machine b200x8-nvlink --engine sglang \
  --held-out -o b200-check.yaml
```

Each row below is one run attempt. The example links go to the reproduction
records. Follow the URL in each point's notes to inspect its own
`logs.engine.engine_args.args` and compare the run's `head_sha` with the recipe.
Within each run, hold out all TP degrees, lengths and concurrencies together.

| 2026 | Weights | TP | Nominal ISL/OSL | Records | Example | Recipe |
|---|---|---|---|---:|---|---|
| 02-20 | Qwen BF16 | 8 | 1k/8k | 5 | [94907](https://inferencex.semianalysis.com/api/v1/reproduce?id=94907) | [9dc87a6](https://github.com/SemiAnalysisAI/InferenceX/blob/9dc87a68c19c17bc0bd367e2ed72d3f9f95ed951/benchmarks/single_node/qwen3.5_bf16_b200.sh) |
| 03-24 | Qwen FP8 | 8 | 1k/8k | 3 | [96371](https://inferencex.semianalysis.com/api/v1/reproduce?id=96371) | [6a5dad4](https://github.com/SemiAnalysisAI/InferenceX/blob/6a5dad463efe03fca04526048d0027a47f7e20be/benchmarks/single_node/qwen3.5_fp8_b200.sh) |
| 03-25 | R1 FP8 | 8 | 1k/8k | 5 | [96742](https://inferencex.semianalysis.com/api/v1/reproduce?id=96742) | [12ba0ae](https://github.com/SemiAnalysisAI/InferenceX/blob/12ba0ae07289e3212840f8f59913ddee97b07f73/benchmarks/single_node/dsr1_fp8_b200.sh) |
| 05-22 | R1 FP8 | 4, 8 | 1k/1k, 8k/1k | 16 | [415276](https://inferencex.semianalysis.com/api/v1/reproduce?id=415276) | [6a4fe2a](https://github.com/SemiAnalysisAI/InferenceX/blob/6a4fe2a1272bcd6c9df8ea6539f593088ba90437/benchmarks/single_node/dsr1_fp8_b200.sh) |
| 07-04 | Qwen BF16 | 8 | 1k/1k, 8k/1k | 10 | [432483](https://inferencex.semianalysis.com/api/v1/reproduce?id=432483) | [9c857ae](https://github.com/SemiAnalysisAI/InferenceX/blob/9c857ae69c82784dc4c665b2e6ffdb1dd18dae3c/benchmarks/single_node/fixed_seq_len/qwen3.5_bf16_b200.sh) |
| 07-05 | Qwen FP8 | 4, 8 | 1k/1k | 8 | [432680](https://inferencex.semianalysis.com/api/v1/reproduce?id=432680) | [e13168e](https://github.com/SemiAnalysisAI/InferenceX/blob/e13168e5162caddfdc14ee3b6ce013e6d995c611/benchmarks/single_node/fixed_seq_len/qwen3.5_fp8_b200.sh) |
| 09-18 | Qwen FP8 | 4, 8 | 8k/1k | 16 | [442508](https://inferencex.semianalysis.com/api/v1/reproduce?id=442508) | [4db9e4a](https://github.com/SemiAnalysisAI/InferenceX/blob/4db9e4a2b21054237342f02b6b6412f94841be9b/benchmarks/single_node/fixed_seq_len/qwen3.5_fp8_b200.sh) |

All 63 records use one node, one engine instance, PP, EP and DP of one, and no
DP attention, speculative decode or offload. Check the model path against the
record's checkpoint name. R1 sometimes uses a local `dsr1-0528-fp8` alias.
Both R1 and FP8 Qwen set `kv_cache_dtype=fp8_e4m3`. Qwen's FP8 launch also
sets `mamba_ssm_dtype=bfloat16`. The single weight format is an approximation.
BF16 Qwen has no quantization and leaves KV on `auto`. We assume BF16 from the
[text dtype](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json)
and [SGLang's fallback](https://github.com/sgl-project/sglang/blob/v0.5.14/python/sglang/srt/model_executor/model_runner.py#L2337-L2356).
The [workflow default](https://github.com/SemiAnalysisAI/InferenceX/blob/4db9e4a2b21054237342f02b6b6412f94841be9b/.github/workflows/benchmark-tmpl.yml#L58-L61),
[benchmark command](https://github.com/SemiAnalysisAI/InferenceX/blob/4db9e4a2b21054237342f02b6b6412f94841be9b/benchmarks/benchmark_lib.sh#L957-L970)
and [sampler](https://github.com/SemiAnalysisAI/InferenceX/blob/4db9e4a2b21054237342f02b6b6412f94841be9b/infx/bench_serving/benchmark_serving.py#L265-L271)
give a nominal mean of 0.9 times each length. Individual draws are unknown.

Of the 63 B200 SGLang InferenceX TPOT points, `imax-415309` now fits in memory with FP8 KV
and `imax-415278` remains infeasible. Together with 22 Cookbook and blog points,
that gives 84 usable points from 11 sources. To reproduce both holdouts and
the prefill decision, run `python experiments/public_calibration/evaluate.py`
from the root in a clean checkout. This refits all machines and writes
`results/public_calibration/summary_sglang.json`. The [B200 SGLang file](../../calibrations/public/b200x8-nvlink.sglang.calib.yaml)
uses the 84 decode points only. Its `data_sha256` is `6bc479dd2a3eee40dc0e1f3a49ce4ed607dbbee4d2dd33ea9485434f3c9b1381`.

Why does the CLI show 16.6% on held-out sources while the index gives 16.1%?
For an even count the CLI prints the upper middle error (16.55%). The evaluator
averages the middle pair (15.56% and 16.55%). We use the evaluator below.

What happens on the **same earlier points**? Remove only B200 SGLang Qwen3.5
from the input to recover the first column, keeping the R1 correction.
For the second, include Qwen3.5 in training and score the same held-out IDs.
Values are median absolute relative TPOT error with a whole model held out.

| Held-out model | Points | Before adding Qwen3.5 | Including Qwen3.5 |
|---|---:|---:|---:|
| DeepSeek-R1 family | 29 | 21.85% | 9.08% |
| gpt-oss-120b | 2 | 104.08% | 63.93% |
| Qwen3-235B-A22B | 9 | 11.26% | 11.95% |
| Qwen3-Next-80B-A3B | 2 | 50.44% | 55.78% |
| All earlier points | 42 | 21.89% | 11.79% |

Exactly 21 of these 42 errors shrink. Both earlier Qwen models get worse.
Holding out sources instead, the median falls from 20.45% to 9.71% on these
same points but p90 rises from 30.40% to 32.76%. The new model contributes
half the expanded sample. Holding out both Qwen3.5 precisions together gives
27.34% median error and 47.82% p90 on its 42 points.
