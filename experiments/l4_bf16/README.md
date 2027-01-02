# One NVIDIA L4 for resident BF16 inference

For a small decode batch with weights, KV and scratch on one card. In an independent
SGLang trace, the median signed error on 17 batch-one intervals was **−3.37%**.
Substituting the advertised 300 GB/s gave **−16.33%**. These intervals cover
only three short stretches of one run. The M=64 decode rate breaks down at
large batches. At 256 rows it overpredicts projection time by 258%.

## Run on CPU

Run these from the repository root with Lamport built and its development environment active.

```sh
lamport check machines/l4-bf16-1.yaml
python experiments/l4_bf16/replay.py
python experiments/hackathon/score.py machine machines/l4-bf16-1.yaml
python -m pytest -q tests/python/test_l4_bf16.py
lamport plan --model models/qwen3-4b/config.json --machine machines/l4-bf16-1.yaml \
  --engine sglang --concurrency 1 --context 2048 --weights bf16 --kv bf16 --devices 1 -o l4-plan.json
```

The last command writes a plan. On the version used here it predicts 32.925 ms
per token, limited by local reads in all 36 layers. No checkpoint, GPU or
network connection is required. The planner reserves additional space by
default. The total in the machine file is not an allocation guarantee.

## How the numbers enter the machine file

This entry replays public, third-party hardware measurements on CPU.
`measured` on the path and tier refers to the original authors' measurements.
[observations.json](observations.json) contains the published numerical inputs.
[sources.py](sources.py) extracts them from the publications. The Colab sources
publish summaries. The individual CUDA event samples and original GPU capture
programs are not part of this entry.

- [NVIDIA's L4 specifications](https://www.nvidia.com/en-us/data-center/l4/)
  give 242 TFLOP/s for sparse BFLOAT16. The footnote halves this for dense
  math, giving **121 TFLOP/s**. One GPU is a supported configuration. Neither
  PCIe nor a peer is on the data path.
- [shubhamk1729's L4 sweep](https://huggingface.co/datasets/shubhamk1729/gpu-microbench/tree/365a15373a4b808d4e8db6917cce35fb608102cf/data/nvidia_l4_colab)
  (Apache-2.0, Colab, PyTorch 2.11.0+cu130, 19 October 2026) reports
  `sum` at size 1024 in 4.146687984466553 ms. Its published 258.9 GB/s
  agrees with 2³⁰ input bytes divided by that time. Use the largest reduction
  to avoid small cached inputs and counting both reads and writes. The
  separate 256 MiB row gives 253.3 GB/s. This is an effective read rate,
  86.3% of the 300 GB/s specification.
- [WeiGao's experiment](https://www.weigao.cc/ai-systems/gpu-computing/cross-architecture-roofline-benchmark/)
  and [data](https://www.weigao.cc/labs/accelerator-roofline/) report
  22.03 GiB for the L4 (`hardware.total_memory_gib`, rounded). Keep that
  figure distinct from the same run's 23,034 MiB in `nvidia-smi` and NVIDIA's
  24 GB specification. The source doesn't explain the difference.
  This run used SM 8.9, driver 580.82.07 and PyTorch 2.14.1+cu130 on Colab,
  26 November 2026.

Use the largest projection labelled Decode, first labelled Prefill and
shorter causal attention case. The FFN projections have K = 4,096 and
N = 14,336. Each efficiency is operations divided by the published median
time and the dense peak, rounded to six decimal places.

| Operation | Count | Median μs | Efficiency |
| --- | --- | ---: | ---: |
| Decode M=64 | 2 M K N | 625.664 | 0.099282 |
| Prefill M=1024 | 2 M K N | 1470.464 | 0.675893 |
| Causal GQA S=2048 | 2 × 32 × 128 × S² | 531.456 | 0.534315 |

For attention the source and Lamport both count S²/2 causal pairs, with
two matrix products per pair. There are 32 query heads, 8 KV heads and
128 channels per head. No inference timing enters these rates.

### Where the simplification fails

The isolated checks in [replay.py](replay.py) take the larger of read and
compute time. Charge the BF16 weight matrix once, or the existing K and V
once each. No prefix exists in the causal prefill. This omits launch gaps,
activation traffic and output writes. All unused projection and GQA sizes
are printed, including both interpretations of the M=256 transition.

| Selected unused case | Observed μs | Predicted μs | Signed error |
| --- | ---: | ---: | ---: |
| Decode M=1 | 582.14 | 453.61 | −22.1% |
| M=256 as decode | 698.88 | 2502.66 | +258.1% |
| M=256 as prefill | 698.88 | 453.61 | −35.1% |
| Causal S=8192 | 9882.62 | 8503.29 | −14.0% |
| Decode B=16, KV=16384 | 4687.87 | 4147.32 | −11.5% |

The M=64 projection is itself memory limited. Treating its achieved rate
as a fixed compute ceiling is conservative above that batch. Avoid sizing a
large decode batch from this profile. The two Colab runs can also differ
in clocks and power limits.

## Independent serving check

The serving data come from [hoangphu7122002ai, llm-serving-bench-runs, session 4](https://huggingface.co/datasets/hoangphu7122002ai/llm-serving-bench-runs/tree/b4d3044243627e101327b3bb75efd7fba77607e2/runs/20261009-1254_session4_quant-cache/probe),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We select the
base BF16 variant and reduce the server log to context starts and rates.
The probe ran on an L4 on Lightning GCP with FlashInfer, TP1 and BF16 KV.
[Setup](https://github.com/hoangphu7122002/llm-serving-bench/blob/d44dd01241491b27011b71a69c58c1e5976f453a/scripts/vendors/lightning/setup_studio.sh#L20)
defaults to SGLang 0.5.20. The installed version is unconfirmed. The
[checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/config.json)
has the same cost dimensions as `models/qwen3-4b`. Maximum positions and
RoPE theta differ. All observed contexts fit the shorter limit.

We use [the existing SGLang extractor](../l40s_sessions/README.md) on the
entire BF16 process, including drain. The probe has no per-level epoch
boundaries. Of 196 decode reports, 62 end intervals with the same batch and
zero queue at both ends, no logged prefill and the expected KV growth. Radix caching
can share prefixes, so discard all 45 multi-request intervals. The remaining
17 cover three stretches. They fall below the five-stretch calibration
threshold and stay out of the calibration corpus.

Each interval spans 40 steps. Observed ms/step = 1000 / logged tokens/s
at batch one. Compare the uncalibrated Lamport cycle at the entry context
plus 20, then change only bandwidth to 300 GB/s. Errors are predicted /
observed − 1. The table gives medians within each stretch.

| Initial KV | Intervals | Observed ms | Profile ms | 300 GB/s ms |
| ---: | ---: | ---: | ---: | ---: |
| 1263 | 6 | 33.681 | 32.546 | 28.181 |
| 1350 | 9 | 33.772 | 32.630 | 28.253 |
| 1357 | 2 | 33.698 | 32.554 | 28.188 |

Client timings include mixed traffic. The replay prints the four published
levels separately. For instance, at concurrency 32 the median inter-event
gap is 61.8 ms and the median per-request time per output token is 120 ms.
The [harness](https://github.com/hoangphu7122002/llm-serving-bench/blob/d44dd01241491b27011b71a69c58c1e5976f453a/src/measure/domain/metrics.py#L19-L29)
weights gaps and requests differently. A batch-one cycle is unsuitable for
an end-user latency target at these loads.

## Optional source verification

To check the published inputs, download five public files into one directory.
The script verifies the SHA-256 of the embedded roofline JSON and compares
all extracted numbers with the offline snapshot.

```sh
d=$(mktemp -d)
hf=https://huggingface.co/datasets
bw=$hf/shubhamk1729/gpu-microbench/resolve/365a15373a4b808d4e8db6917cce35fb608102cf/data/nvidia_l4_colab
run=$hf/hoangphu7122002ai/llm-serving-bench-runs/resolve/b4d3044243627e101327b3bb75efd7fba77607e2/runs/20261009-1254_session4_quant-cache/probe
curl -fsSL https://www.weigao.cc/labs/accelerator-roofline/ -o "$d/roofline.html"
curl -fsSL "$bw/bandwidth.csv" -o "$d/bandwidth.csv"
for f in metadata.json probe.json bf16.server.log; do curl -fsSL "$run/$f" -o "$d/$f"; done
python -m experiments.l4_bf16.sources "$d"
```
