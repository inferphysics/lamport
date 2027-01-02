# Does a GPT-OSS-20B calibration transfer to dense models on one RTX 4090?

Yes, for all ten workloads in this test. The existing RTX 4090 calibration
reduced median absolute relative error in decode time per output token
(TPOT) from **9.56% to 3.21%** without refitting. The pooled prior predicted
slower decoding than observed on every workload.

| Median absolute relative error | Runs | Default | Pooled | RTX 4090 |
|---|---:|---:|---:|---:|
| All | 10 | 9.56% | 44.75% | 3.21% |
| One client | 3 | 5.34% | 53.41% | 2.14% |
| Multiple clients | 7 | 11.56% | 42.69% | 4.70% |
| Llama 3.1 8B Instruct | 3 | 8.85% | 45.10% | 3.06% |
| Qwen3-4B | 4 | 10.96% | 45.68% | 4.47% |
| Qwen3-8B | 3 | 11.56% | 40.54% | 4.70% |

Across the ten runs, p90 absolute relative errors were 13.15%, 53.79% and
6.99% in column order. Signed median errors were −9.56%, +44.75% and −2.56%.
For example, Qwen3-8B with eight clients took 19.656 ms per token.
Predictions were 17.384 ms by default, 27.625 ms with pooling and 18.732 ms
with the card calibration.

The six data center machines in the pool imply 679 GB/s of effective
memory bandwidth here. The [card fit](../rtx4090x4_calib/rtx4090x4.vllm.calib.yaml)
reports 927 GB/s against a nominal 1,008 GB/s. Host terms also differ, so
this comparison cannot isolate the effect of bandwidth. The unchanged
file reports a negative host slope whose interval includes zero. The
[standard loader](../../crates/lamport-core/src/calibrate.rs#L452-L454)
clamps that slope to zero when applying the calibration.

The original fit used vLLM 0.34.0. This test changes the host, model and
vLLM version together. It covers one test host, three checkpoints and at
most eight clients. It says little about longer queues, prefill or multiple GPUs.

## How to reproduce

With Lamport built, run from the repository root. The replay needs neither a GPU
nor network access. It prints measured and predicted median TPOT in milliseconds
for each workload, then errors by model and concurrency.

```sh
python experiments/public_calibration/rtx4090_transfer.py
python -m pytest -q tests/python/test_rtx4090_transfer.py
```

Each workload gets one vote. Relative error is `prediction / measurement - 1`.
The [replay](rtx4090_transfer.py) uses the [scorer's file-backed predictor](../hackathon/score.py)
for every column and the statistics from [evaluate.py](evaluate.py).
It compares the default [RTX 4090](../../machines/rtx4090x4.yaml), the
[pooled vLLM prior](../../docs/decisions/0023-pooled-calibration.md) without a
headline or any measurements on this GPU, and the unchanged
[Miniswarm calibration](../rtx4090x4_calib/README.md) from
[#220](https://github.com/inferphysics/lamport/pull/220). TP1 uses one card of
the four in the machine file. The other cards do not participate.

## Which measurements count?

The [corpus](../../calibrations/public/corpus/serveroofline-4090-test.yaml)
is a validation set. It uses batch 3 of Yasmin Moslem and John D. Kelleher's
[ServeRoofline-Bench](https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench/blob/871a1817bfd58ad8d9c1c14522ca8163c10472af/README.md)
([paper](https://arxiv.org/abs/2612.25078v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The authors reserve this batch for testing. These points do not enter any fit or
the shipped calibration index. The source date is the dataset revision date.

The [launch records](https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench/tree/871a1817bfd58ad8d9c1c14522ca8163c10472af/metadata)
give one GeForce RTX 4090 (450 W, driver 595.91.07), vLLM 0.32.0+cu129,
torch 2.13.0+cu129, TP/PP/DP 1, BF16, no quantization, no speculation and
no prefix caching. Async scheduling, context 12,288, max batched tokens
8,192, max sequences 1,024, GPU memory utilization 0.9.
[Automatic KV dtype follows the model](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/cache.py#L122-L123).
We check the checkpoint revisions in the launch settings and Parquet, since
the resolved engine log says `revision=None`. The [Qwen configs](../../models/README.md)
match those revisions. Lamport uses the existing mirrored Llama 3.1 8B Instruct
configuration for the Meta checkpoint.

| Server | Checkpoint | KV tokens | Measured runs | Kept |
|---|---|---:|---:|---:|
| 074 | Llama 3.1 8B Instruct | 32,320 | 7 | 3 |
| 077 | Qwen3-4B | 84,352 | 7 | 4 |
| 080 | Qwen3-8B | 24,688 | 7 | 3 |

The [audit](verify_rtx4090.py) reconciles the
[runs](https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench/blob/871a1817bfd58ad8d9c1c14522ca8163c10472af/runs/test.parquet)
with the [requests](https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench/blob/871a1817bfd58ad8d9c1c14522ca8163c10472af/requests/test.parquet)
by server ID and run. It omits warm-ups and applies the
[existing single-GPU screens](single_gpu_transfer.md) before predicting:

1. Check all 4,080 measured requests. Require consecutive request IDs, zero
   failures, consistent timings and agreement with the published run medians.
   In 54 requests the number of streaming intervals differs from the number
   of token gaps. Check the sum of intervals against elapsed time minus TTFT.
   Divide that duration by output tokens minus one, then take the median of
   request TPOTs. Include the first wave and apply no stall-based filter.
   All 140 requests marked as stalled were in the runs excluded for KV
   capacity below. Five of the 54 interval-count mismatches remain among
   the 408 scored requests. Use rounded mean lengths in the predictor.
2. Multiply client concurrency by the longest request (input plus output,
   rounded up to a 16-token boundary). Eleven runs exceed the reported KV
   capacity. For example, eight long generations need up to 73,344 tokens.
   Only Qwen3-4B passes that bound. Keep the rejected runs under `excluded`.
3. Require all clients to overlap in decode for over half of active decode
   time. All ten remaining runs pass, covering 408 requests. This client-side
   check cannot establish how many sequences the engine scheduled together.

Server 083 repeats the Qwen3-8B short run with eight clients three times
(216 requests). The medians range from 19.654 to 19.670 ms, near the main
run's 19.656 ms. These repeats stay outside the score. They only characterize
repeatability for this one setting.

## Optional audit of the published files

Download the pinned files with Bash and the Hugging Face CLI. The verifier
checks both Parquet digests and the twelve metadata files, then compares
the regenerated data with the checked-in YAML.

```bash
data=$(mktemp -d)
hf download --repo-type dataset --local-dir "$data" \
  --revision 871a1817bfd58ad8d9c1c14522ca8163c10472af \
  ymoslem/ServeRoofline-Bench runs/test.parquet requests/test.parquet \
  metadata/server_{074,077,080,083}/{settings,resolved_settings,gpu}.txt
uv run --no-project --with duckdb==2.0.1 --with pyyaml python \
  experiments/public_calibration/verify_rtx4090.py "$data"
```
