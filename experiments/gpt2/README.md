# GPT-2 on one Tesla T4

The planner underestimates all eight reported FP16 runs. For GPT-2 Large
with SDPA it gives 19.26 ms for prefill against 21.69 ms measured, then
6.65 ms per decode step against 19.56 ms. The table keeps both attention
implementations and both releases. No coefficients were fitted to these runs.

## Reproduction

From the repository root with a release extension installed, run

```sh
cargo test --locked -p lamport-core --test models gpt2
python -m pytest -q tests/python/test_gpt2.py tests/python/test_model.py
python experiments/gpt2/checkpoint.py
python experiments/t4_fp16/replay.py
python experiments/gpt2/latency.py
```

The two GPT-2 scripts fetch public data. The checkpoint script reads only
the headers listed in [pins.json](pins.json). The latency script also accepts
the saved [T4 CSV](https://huggingface.co/datasets/optimum-benchmark/llm-perf-leaderboard/resolve/94a9713e1842c87029a1dcc829e0003533a6d275/data/perf-df-pytorch-cuda-unquantized-1xT4.csv)
as its sole argument and verifies its SHA-256.

## Published runs and uncalibrated estimates

Hugging Face's Optimum Benchmark ran PyTorch 2.4.1+cu124, batch 1, a
256-token prompt and 64 generated tokens, with 10 warmups. All eight rows
set `no_weights=True`. These are synthetic-weight architecture timings.
They do not establish checkpoint accuracy or the speed of a production
server. The export provides no exact weight revision or driver version.

Measured cells show mean ± population standard deviation in milliseconds
over the raw samples, with one prefill and 63 decode intervals per generation.
Record numbers start at one after the CSV header. Four further FP16 rows
(41, 93, 550, 1126) lack both timings. They have no numeric score.

| Record | Model | Transformers | Attention | Generations | Prefill measured | Predicted | Decode measured | Predicted |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 551 | distilgpt2 | 4.45.2 | sdpa | 36 | 6.242 ± 0.174 | 2.822 | 4.336 ± 0.183 | 1.160 |
| 553 | distilgpt2 | 4.45.2 | eager | 29 | 7.594 ± 0.122 | 2.822 | 5.500 ± 0.135 | 1.160 |
| 558 | gpt2-large | 4.44.2 | eager | 10 | 28.891 ± 0.285 | 19.258 | 26.345 ± 0.386 | 6.652 |
| 610 | gpt2 | 4.44.2 | eager | 16 | 11.511 ± 0.161 | 3.859 | 10.006 ± 0.224 | 1.528 |
| 1127 | gpt2 | 4.45.2 | eager | 16 | 11.835 ± 0.169 | 3.859 | 9.880 ± 0.204 | 1.528 |
| 1130 | gpt2 | 4.45.2 | sdpa | 21 | 9.147 ± 0.194 | 3.859 | 7.583 ± 0.260 | 1.528 |
| 1187 | gpt2-large | 4.44.2 | sdpa | 10 | 21.691 ± 0.645 | 19.258 | 19.556 ± 0.469 | 6.652 |
| 1239 | gpt2 | 4.44.2 | sdpa | 21 | 8.842 ± 0.411 | 3.859 | 7.678 ± 0.227 | 1.528 |

The export pairs Transformers 4.44.2 with Optimum Benchmark 0.4.0, and
4.45.2 with 0.5.0.dev0. [The 0.4.0 tracker](https://github.com/huggingface/optimum-benchmark/blob/65fa416fd503cfe9a2be7637ee30c70a4a1f96f1/optimum_benchmark/trackers/latency.py#L309-L378)
records CUDA events at logit processing, with adjacent events delimiting
decode. The exact development build is unverified. The comparison uses its
published intervals as reported. Both [4.44.2](https://github.com/huggingface/transformers/blob/174890280b340b89c5bfa092f6b4fb0e2dc2d7fc/src/transformers/models/gpt2/modeling_gpt2.py#L1337)
and [4.45.2](https://github.com/huggingface/transformers/blob/53fad641cfdb5105e2470bcf3ef17ea8e25cc300/src/transformers/models/gpt2/modeling_gpt2.py#L1338)
project the full prefill output. The script checks Rust against NumPy on
that step and at every decode length from 257 to 319. The hardware model
has no separate eager and SDPA rates. Dispatch, mask construction, sampling
and the surrounding generation loop are outside this comparison's cost
terms. The residual alone cannot identify their individual contributions.

## Physical check

The [single-card profile](../../machines/t4-fp16-1.yaml) uses
[recorded T4 kernel measurements](../t4_fp16/README.md). The peak in the
profile comes from [NVIDIA, page 1](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf),
“Mixed-Precision (FP16/FP32) 65 TFLOPS”. The memory specification on the
same page says “300 GB/sec”. For a single stream of the FP16 projection
matrices and the tied output matrix, `2(12nh² + vh)` bytes at that bandwidth
take 0.540, 0.824 and 5.147 ms for DistilGPT2, GPT-2 and GPT-2 Large.
This conditional calculation omits cache reuse, biases, KV traffic, attention
and non-matrix work. The measured profile and the published runs used
different software stacks. No new T4 execution is claimed.
