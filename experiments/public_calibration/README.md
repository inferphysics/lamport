# Calibrating the serving replay

The default vLLM replay uses a frozen device profile where one is available. The profile
uses formats, TP and prompt length to evaluate efficiencies. Client count enters the
scheduling model. The ID still seeds the standard workload generator.
The ordinary point calibration remains available for other consumers and as a fallback.

Use a local 17 December 2026 InferenceX snapshot and a built checkout. For a
default replay the two commands from the repository root are

```sh
python experiments/public_calibration/serving.py
python experiments/hackathon/score.py ttft
```

For a vLLM refit in a disposable checkout, regenerate the point files first,
then rebuild every serving profile. The flag leaves other engines' YAML files,
index entries and summaries untouched. No SGLang corpus is required for this path.

```sh
python experiments/public_calibration/evaluate.py --vllm-only
python experiments/public_calibration/fit_serving.py --jobs 2
git diff --exit-code -- calibrations/public
```

Use a clean copy of the patch and the same numerical environment for the
byte comparison. Without an index, the first command writes only vLLM point
entries. In that case compare the six vLLM entries and their YAML files.
The normal `evaluate.py` command still refits both engines. Floating-point
differences on another platform can change the last digits of a refit.
If the point estimates differ, refit the serving profiles on that machine
and rerun the scorer. Keep the diffs for review.

The point evaluation keeps a frozen profile only if its training digest,
original point results and host delay still match. Without an existing index
it writes a point-only index. Run the second command whenever the inputs or
model change. The second command always refits, even on a matching snapshot.
Use `--output PATH` to inspect a separate index before replacing the original.
A partial refit drops profiles for devices absent from that file.

The input option `--corpus` accepts a
local, paired source file. Regeneration uses vLLM points dated before 13 December
2026, mean TPOT at any load and median TTFT at 16 or fewer concurrent requests.
It does not fit throughput. Some replay TPOT measurements enter training, so TPOT
is in sample and throughput is related to one of the training targets. The index
records a digest of each device's training points. To test transfer, remove all
measurements from the held-out model or source, including its TPOT, before fitting
the initial and replay calibrations. Restore the point calibrations on the same
training split for any fallback.

## From steps to estimates

On a colocated, closed-loop server with no external arrivals, changing the duration
of a feasible step leaves the next scheduling decision unchanged. Record the step
order once with unit durations. Use the same request generator, measured suffix,
cache, capacity probes and token budget as the replay. Each request contributes
the sum of its step times up to the first token. The two central requests give the
median. A decode interval contributes its duration divided by the request's number
of intervals and by the request count. This gives the mean per-request TPOT.

The accelerated fit is restricted to the supported single-node, HBM-only plans.
Two Rust probes isolate the part of each layer that scales with inverse prefill
efficiency. Each layer takes the larger of compute and read times. Collectives
take the faster of ring and one-shot. The implementation keeps the switching
points when computing derivatives. The fit also uses the ordinary sampled-output
TPOT predictor where the analytical batch fits. A simulated-only TPOT still gets
one observation's weight. The final replay always runs the actual simulator.

## Sharing data across formats

Hop latency, the fixed step cost and the host delay are shared within a device.
Each combination of weight, expert, KV and expert-parallel formats can have its
own bandwidth and prefill efficiency. A tensor-parallel shard changes the matrix
width. For each efficiency, multiply its central value by
`exp(slope * (log2(tp) / 3 - 0.5))` over TP 1, 2, 4 and 8. The nested fits try
constant efficiencies, a prefill slope and an additional bandwidth slope. The
prefill slope may differ between dense and expert kernels. All efficiencies
must be positive and below one throughout the range.

Start from both the point fit and a lower prefill efficiency. Estimate a common
residual scale from a Huber fit before increasing the penalty for a format
observed in one run. Apply a Cauchy loss to log errors, splitting weight equally
between TTFT and TPOT. Shrink a single-run format toward the others on the log
scale. Group uncertainty by source run. Retry disparate solutions on either side
of the collective crossover. Require a full-rank Jacobian, interior estimates,
bounded uncertainty, agreement of the two starts and improvement on TTFT with
both TPOT checks passing. Select the lowest penalized cost including the
small-sample correction for dimension.

When every base design fails, repeat this selection with a constraint on
restart ranking. A lower joint loss can worsen median decode error or land
on a parameter bound, displacing a valid local minimum. In each start's own
pool, prefer the lowest-cost solution that passes all the checks. Reject
the design if either pool lacks a valid solution or the two predictions
disagree. Use exactly the same starts, crossover probes, loss and thresholds.
This fallback preserves existing accepted profiles. It applies before the
optional shape and scheduling comparisons.

A device needs both dense and expert
observations. Unsupported devices, formats or TP widths use the point file.

The [training launch evidence](serving_launches.json) identifies a documented
alternate dense kernel. The fit can absorb its separate efficiency while sharing
the ordinary dense prefill efficiency at deployment. The alternate flag never
selects a prediction. Unknown kernels and changes in software remain a source of
uncertainty. This calibration does not establish transfer to unseen architectures.

## Queue discipline and interpolation

vLLM can submit a batch before collecting previous outputs. See the batch queue
in [v0.15.1](https://github.com/vllm-project/vllm/blob/1892993bc18e243e2c05841314c5e9c06a80c70d/vllm/v1/engine/core.py#L410-L496)
and [v0.22.0](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/v1/engine/core.py#L469-L557).
With one pipeline stage, the v0.22.0 [multiprocess executor](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/v1/executor/multiproc_executor.py#L475-L478)
and [single-process executor](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/v1/executor/uniproc_executor.py#L77-L78)
allow two outstanding batches with asynchronous scheduling. Which runs used
that path is unknown. The mixture probabilities below are model assumptions.

After choosing the format model, try one centered prefill feature at a time.
Candidates describe prompt length, the activation footprint per shard or
curvature over log TP. Each new fit must pass the original checks and improve
the corrected information criterion on the training data.

When a client completes a request, a busy engine may have queued an
additional batch before processing its replacement. The client's clock
still starts at completion. On an idle engine the replacement can be
scheduled immediately. Compare the ordinary queue with one-batch
lookahead, an equal mixture and a competing-rates model with a lookahead
probability of `(C - 1) / (C + 7)`. This last assumption gives equal rates
at eight other clients. Eight is the geometric center of the usual
4, 8 and 16 client training levels. These are whole-run hypotheses.
Replay identical requests for each path, average latency statistics and
divide the token count by expected elapsed time to estimate throughput.
The analytic TPOT path is independent of the scheduling choice.

A final optional fit allows efficiencies to vary smoothly over shard widths.
It uses first derivatives of the two simulated metrics and analytical TPOT
with respect to logit efficiency. A Matérn 3/2 covariance puts a one-octave
scale on prompt length and TP. Prefill uses both coordinates. For bandwidth
compare no adjustment, a device-wide TP adjustment, separate format curves
over TP and separate format surfaces over TP and prompt length. Formats of
the same architecture may share half of the variance. A Gaussian intercept
for each source and measurement type accounts for correlated errors in
training. Deployment discards the intercepts. Use a prior logit standard
deviation of a quarter of the original log-scale prior. Require positive
linearized log evidence relative to no correction, full column rank,
bounded cluster uncertainty and lower penalized Cauchy loss on the
nonlinear predictions. Check training median TTFT and both TPOT guards
again before selecting the largest accepted evidence gain.

The replay uses the profile for single-node TP 1, 2, 4 or 8 only. Neither
the identity of the source nor any measured value selects a correction.
The training coordinates in the index are defined by the physical inputs.
They contain no measured response or run ID. A new model sharing a format
can still have different kernels. A held-out-model check remains important.

The index stores the original point overhead alongside the new profile. Only one
host delay per device enters the TTFT comparison. The scorer adds it to raw
calibrated TTFT. It does not enter simulated time, TPOT or throughput. An explicit
`--prefill-from` keeps its separate point-file experiment, including the fallback
for unmatched groups, with the same indexed host delay.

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

On the 2026-12-17 snapshot (file SHA-256 `e296636cd2171584c300657095823d318ff25d063f8d5219a6d891199730d8e1`),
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

Regenerate the 2026-12-17 file even if you have the earlier 3,462-point download.
The file now has 3,552 points. The vLLM rows used by the transfer check above are unchanged.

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
The file SHA-256 is now
`e296636cd2171584c300657095823d318ff25d063f8d5219a6d891199730d8e1`. Point counts and
keys are unchanged; the 168 B200 vLLM gpt-oss-120b rows now record
`kv_format: fp8` instead of `bf16`.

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

## B200 and MI355X KV precision for vLLM

The InferenceX precision column describes weights. Check the cache separately.
All five run attempts below set `kv-cache-dtype: fp8`. The three Llama runs
share the same scripts. Their API image fields are empty. The two GPT-OSS
runs also have the flag in the non-default vLLM arguments recorded by
InferenceX.

| InferenceX reproduction record | Pinned B200 launcher | Cache |
|---|---|---|
| Llama [39410](https://inferencex.semianalysis.com/api/v1/reproduce?id=39410), [40031](https://inferencex.semianalysis.com/api/v1/reproduce?id=40031), [39960](https://inferencex.semianalysis.com/api/v1/reproduce?id=39960) | [FP8](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp8_b200_docker.sh#L27) and [NVFP4](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp4_b200_docker.sh#L33) | FP8 |
| GPT-OSS [95631](https://inferencex.semianalysis.com/api/v1/reproduce?id=95631) | [vLLM 0.15.1](https://github.com/SemiAnalysisAI/InferenceX/blob/d2c2acb19f0509f8ef0b72f3368f581d6ebe1079/benchmarks/single_node/gptoss_fp4_b200.sh#L33) | FP8 |
| GPT-OSS [417466](https://inferencex.semianalysis.com/api/v1/reproduce?id=417466) | [vLLM 0.22.0](https://github.com/SemiAnalysisAI/InferenceX/blob/1786ed468864e5feef6a7218f3d3d57be6147688/benchmarks/single_node/gptoss_fp4_b200.sh#L38) | FP8 |

The same three Llama attempts on MI355X request FP8 KV for MXFP4 in
both [Docker](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp4_mi355x_docker.sh#L49)
and [Slurm](https://github.com/SemiAnalysisAI/InferenceX/blob/9596d23d74e9e1e4f4bcdb27572c87cafb746a02/benchmarks/70b_fp4_mi355x_slurm.sh#L57).
FP8 Llama already had FP8 KV there. The GPT-OSS override is B200 only.

The published file includes FP8 KV for the two B200 GPT-OSS runs.
For the default replay and both vLLM fits, `serving_data.normalize_formats`
adds the documented Llama settings in memory. This updates only
`kv_format` for 540 points (120 B200 and 60 MI355X configurations
times three metrics). On the earlier download with BF16 in the two
GPT-OSS runs it also restores those 168 points after checking each
run URL, image, machine and format. The two paths produce identical
inputs for the serving profiles. IDs, measurements, source groups and
the downloaded file are unchanged. Other runs keep their original
settings. Cache precision alone cannot identify the kernel.
