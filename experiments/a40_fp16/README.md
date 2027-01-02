# One A40, resident FP16

The [machine file](../../machines/a40-fp16-1.yaml) combines NVIDIA's specifications
with published kernel timings from Microsoft Vidur. It covers one GPU with
local weights, KV and scratch. At both [reserved prompt lengths][entry],
the predicted total time for four projections and causal attention is within
9% of the published operator sum. Attention alone misses by about 23%.

## Reproduce on CPU

Run from the repository root in the [Lamport development environment](../../CONTRIBUTING.md#setup).

```sh
lamport check machines/a40-fp16-1.yaml
python experiments/hackathon/score.py machine machines/a40-fp16-1.yaml
python -m experiments.a40_fp16.replay
python -m pytest -q experiments/a40_fp16
```

The default replay is offline. To verify against the full tables and check
all comparable sizes, run `python -m experiments.a40_fp16.replay --upstream`.
It downloads about 12 MB in memory. Alternatively use `--source-dir DIR`
with Vidur's original [mlp.csv][mlp] and [attention.csv][attention] in DIR.
[The reader](vidur.py) checks both SHA-256 digests and compares every selected
row, including line numbers and the original decimal strings.

## Where the numbers come from

- [NVIDIA A40 datasheet, page 1][a40] gives **48 GB** GDDR6 with ECC and
  **696 GB/s**. Both are nominal, in decimal units. Check free memory on the
  target system before deployment. The FP16 Tensor Core row with FP16
  accumulation lists **149.7 TFLOP/s** dense and 299.4 with structural
  sparsity. The profile uses the dense reference. The profiler code identifies
  FP16 operands. The tables do not specify each kernel's accumulator type.
- [Vidur, MLSys 2024][paper] describes the profiling method. The A40 numbers
  come from the authors' [published data][data], marked `paper` here.
  Their [hardware table][coverage] lists an eight-A40 host. Only
  `num_tensor_parallel_workers=1` rows enter this single-device profile.
  There is no peer traffic in this allocation. The zero link and hop fields
  say nothing about the physical NVLink connections.
- The [projection profiler][dtype] and [attention profiler][attn] use FP16.
  The [projection trace][trace] and [attention timer][timer] convert to
  milliseconds. Links to profiler code use the [revision that added the
  tables][original]. The CSV excerpts retain the authors' operator medians
  in ms. See the [Vidur license](VIDUR-LICENSE.txt).

### Derivation

For one Llama-2-7B layer, `h = 4096`, `f = 11008` and 32 query and KV heads.
[QKV and output][proj] have `4h²` weights. [Gate, up and down][mlpcode]
have `3hf` weights because the first two are fused. Together they have
`W = 202,375,168` weights. At `n` rows their useful work is `2nW` FLOPs.
For one empty-cache prompt with FlashAttention the two causal products
use `4h × n(n+1)/2` FLOPs, including the diagonal. This follows the
[resident projection convention](../rtx5060_laptop_bf16/protocol.py).

| Efficiency | Rows | Work (FLOPs) | Time (ms) | Vidur source lines | Fraction of dense peak |
| --- | ---: | ---: | ---: | --- | ---: |
| Decode projection proxy | 128 | 51,808,043,008 | 0.908 | [mlp](mlp.csv) 244 | 0.381144 |
| Prefill projections | 1024 | 414,464,344,064 | 3.946 | [mlp](mlp.csv) 132 | 0.701630 |
| Causal attention | 1024 | 8,598,323,200 | 0.522 | [attention](attention.csv) 12687, 12753 | 0.110033 |

Each efficiency is `work × 1000 / (ms × 149.7e12)` rounded to six decimals.
Vidur's overlapping [projection][grid1] and [attention][grid2] grids include
both endpoints at some boundaries. Keep both rows, take the median per
operator at each size and sum the four projection medians. A sum of medians
is an operator comparison. It excludes sampling, normalization, activation,
RoPE, cache management, launch overhead and scheduling.

## Trust check against published timings

The [registration][entry] set aside 512 and 2048 tokens. Use the rounded
machine efficiencies, scaling linear work with `n` and causal work with
`n(n+1)`. Signed error is `prediction / published − 1`.

| Prompt | Component | Predicted ms | Vidur ms | Error |
| ---: | --- | ---: | ---: | ---: |
| 512 | Projections | 1.973001 | 2.051000 | −3.80% |
| 512 | Attention | 0.130627 | 0.170000 | −23.16% |
| 512 | **Sum** | **2.103628** | **2.221000** | **−5.28%** |
| 2048 | Projections | 7.892003 | 7.459250 | +5.80% |
| 2048 | Attention | 2.086974 | 1.700000 | +22.76% |
| 2048 | **Sum** | **9.978977** | **9.159250** | **+8.95%** |

Check the 512 values at lines 196 and 11567 of the respective original
tables. For 2048 use lines 67 and 68 of the first and 13689 of the second.

**Sensitivity to shape.** A further diagnostic uses all 75 distinct common
sizes above 128 rows except the 1024 anchor. The sum has median absolute
relative error 9.43%, reaching 42.58% at 160 rows. At smaller batches
a single read of the FP16 projection weights at rated bandwidth takes
0.581538 ms. Take the larger of that and the decode projection compute time.
Across the 18 distinct sizes below 128, median absolute relative error is
25.49%. At 1 and 32 rows the published totals are 0.727 and 0.8035 ms.
Rated bandwidth is optimistic here. No secondary check changes the fit.
These measurements do not establish serving latency.

## Planner smoke test

```sh
lamport plan --model models/llama-3.1-8b --machine machines/a40-fp16-1.yaml --weights fp16 --kv fp16 --compute fp16 --context 8192 --concurrency 16
```

The [model config](../../models/llama-3.1-8b/config.json) gives 32 layers,
8 KV heads and 128 values per head. At 8192 tokens the K and V arrays
take 1 GiB per request. On `eedca57` the planner reports 25.28 GiB of KV
room, admits 16 requests and rejects the same command with `--concurrency 32`.
This checks the capacity calculation without running an inference engine.

[entry]: https://github.com/inferphysics/lamport/issues/36#issuecomment-8298840796
[a40]: https://images.nvidia.com/content/Solutions/data-center/a40/nvidia-a40-datasheet.pdf
[paper]: https://arxiv.org/abs/2405.05465
[data]: https://github.com/microsoft/vidur/tree/abae7f63aa857300f5cdc6f5e0d27860cd24721b/data/profiling/compute/a40/meta-llama/Llama-2-7b-hf
[coverage]: https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/README.md#L25-L29
[mlp]: https://raw.githubusercontent.com/microsoft/vidur/abae7f63aa857300f5cdc6f5e0d27860cd24721b/data/profiling/compute/a40/meta-llama/Llama-2-7b-hf/mlp.csv
[attention]: https://raw.githubusercontent.com/microsoft/vidur/abae7f63aa857300f5cdc6f5e0d27860cd24721b/data/profiling/compute/a40/meta-llama/Llama-2-7b-hf/attention.csv
[original]: https://github.com/microsoft/vidur/commit/e26eb8f79fa9a6a7c38eac0f5291302402b20364
[dtype]: https://github.com/microsoft/vidur/blob/e26eb8f79fa9a6a7c38eac0f5291302402b20364/vidur/profiling/mlp/mlp_wrapper.py#L45-L55
[attn]: https://github.com/microsoft/vidur/blob/e26eb8f79fa9a6a7c38eac0f5291302402b20364/vidur/profiling/attention/attention_wrapper.py#L38-L55
[trace]: https://github.com/microsoft/vidur/blob/e26eb8f79fa9a6a7c38eac0f5291302402b20364/vidur/profiling/utils/record_function_tracer.py#L74-L94
[timer]: https://github.com/microsoft/vidur/blob/e26eb8f79fa9a6a7c38eac0f5291302402b20364/vidur/profiling/common/cuda_timer.py#L69-L77
[proj]: https://github.com/microsoft/vidur/blob/e26eb8f79fa9a6a7c38eac0f5291302402b20364/vidur/profiling/mlp/mlp_impl.py#L28-L52
[mlpcode]: https://github.com/microsoft/vidur/blob/e26eb8f79fa9a6a7c38eac0f5291302402b20364/vidur/profiling/mlp/mlp_impl.py#L82-L113
[grid1]: https://github.com/microsoft/vidur/blob/e26eb8f79fa9a6a7c38eac0f5291302402b20364/vidur/profiling/utils/__init__.py#L17-L37
[grid2]: https://github.com/microsoft/vidur/blob/e26eb8f79fa9a6a7c38eac0f5291302402b20364/vidur/profiling/utils/__init__.py#L46-L61
