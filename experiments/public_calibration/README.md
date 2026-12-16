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

On snapshot SHA-256 `ef299d1d6b9c969f6f82c64a2c9a33df532fde4e7c1bddfdaed756560f5b0c46`,
four of twelve sweeps had a usable fit from another sweep. Values are the median of
absolute relative errors over the **profiled rows** of each held-out run.

| Held-out run | Workload (nominal input/output) | Profiled / paired | Shipped | Profile |
| --- | --- | ---: | ---: | ---: |
| 18924448230 | Llama 70B 1024/1024 | 93 / 93 | 21.17% | 16.38% |
| 18924487526 | Llama 70B 8192/1024 | 93 / 93 | 19.76% | 12.60% |
| 18924543242 | Llama 70B 1024/8192 | 93 / 93 | 19.23% | 14.55% |
| 22865945355 | gpt-oss-120b 1024/8192 | 9 / 23 | 7.68% | 12.03% |

All three Llama sweeps were published on the same day with empty image tags. Each
Llama fit used the other two sweeps. The gpt-oss fit used one. Across all 454 rows,
166 used the shipped fallback. None were skipped. The pooled median went from
23.28% to 19.41%, including fallback. Pooling hides regressions. For instance,
on B200 Llama FP8 it rose from 19.00% to 21.45%, and on NVFP4 from 7.04% to
10.14%. This tests transfer across workloads at low load. It does not establish
transfer to a different image, a later date or higher concurrency.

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
