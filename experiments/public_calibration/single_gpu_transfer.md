# Predicting decode time on a single L40S

A fit on three models cut median absolute relative error in time per output
token (TPOT) from **20.23% to 3.81%** when predicting the fourth. We rotated
the held-out checkpoint and counted each measured run once. The p90 error
after fitting was 9.81%. Time to first token (TTFT) remained poorly predicted.

These are internal cross-validation results on the **training split** of
[ServeRoofline-Bench](https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench/tree/871a1817bfd58ad8d9c1c14522ca8163c10472af).
Each device type has one host in this sample, and all measurements come from one publisher. All fits
stay local to this experiment. The shipped calibrations and the separate
[H100 SGLang test](../../docs/design/public-calibration.md#sglang-on-a-single-h100-sxm-external-check)
are unchanged.

## Reproduce offline

From the project root with the [development environment](../../CONTRIBUTING.md)
built, run

```sh
uv run --no-sync python experiments/public_calibration/single_gpu_transfer.py
uv run --no-sync pytest -q tests/python/test_serveroofline_vllm.py
```

[The replay](single_gpu_transfer.py) reads [339 points](../../calibrations/public/corpus/serveroofline-vllm.yaml)
from 113 workloads. Each workload has a median TPOT, a steady-state median
TTFT and an aggregate output rate. Only TPOT enters the fit. Each device is
fitted separately with [evaluate.py](evaluate.py), `ship=False`, the usual
`bw, hop, c0` parameters and no exclusions. All retained decode points fit
the planner. The script cross-checks the checkpoint median against
`evaluate()`. It also reduces each machine description from eight GPUs to one
and requires identical predictions in every comparison. The measurements
are all TP1. They cannot identify interconnect latency.

### What was held out?

Median absolute relative error in median TPOT. Each column refits from
scratch. All metrics for a held-out group stay outside that fit.

| One GPU | Runs | Default | Checkpoint | Family | Length pair | Length pair and concurrency | Checkpoint p90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L40S | 54 | 20.23% | 3.81% | 3.70% | 4.38% | 4.13% | 9.81% |
| H100 SXM | 59 | 24.47% | 7.52% | 5.85% | 5.93% | 5.80% | 12.41% |

- **Source.** Keeping the published run table as the common source URL
  leaves zero training rows in a leave-one-source-out fold. The standard
  score falls back to the default column. All three metrics share one
  source URL to keep the same observations together in future fits. No prefill stage is fitted.
- **Checkpoint.** One server launch per checkpoint on each device. Leaving
  out an entire launch also leaves out that model. L40S errors were 5.18%
  on Llama 3.1 8B, and 3.07%, 5.01% and 3.39% on Qwen3 4B, 8B and 14B.
- **Family.** With all three Qwen checkpoints out, the Llama-only fit
  predicted 40 L40S Qwen runs at 3.38% median error. In the opposite
  direction 14 Llama runs had 5.18% error. The 3.70% in the table pools
  those 54 predictions, giving each run equal weight.
- **Workload.** Hold out a whole nominal length pair (1k/1k, 8k/1k or
  1k/8k), or a length pair and client concurrency, across all checkpoints
  at once. Device-specific capacity and the original sweep determine which
  runs remain. Use the H100 as a check of the method. Comparing these
  aggregates does not rank GPU speed.
- **One stream.** Training on concurrent runs only and predicting all 12
  L40S single-stream runs gave 9.40% versus 15.38% by default. The 7.17%
  printed for the single-stream subset of the checkpoint test answers a
  different question, since it can train on other models' single streams.

### Does a decode fit fix the rest?

Median absolute relative errors, default → held-out checkpoint. These are
diagnostics on the same runs. The fit never sees TTFT or throughput.

| One GPU | Output tokens/s | Steady-state TTFT |
|---|---:|---:|
| L40S | 27.71% → 2.95% | 58.66% → 58.84% |
| H100 SXM | 30.03% → 4.56% | 56.31% → 56.25% |

The client throughput includes first-token waits. With one stream, the
planner estimates the reciprocal decode step. That difference matters most
for long prompts. The table includes every retained concurrency. The stock
prefill eligibility filter (at most 16) sees 48 TTFT points
on each device, all from one source.

As a separate check, the project's existing H100 vLLM calibration, fitted to
other data, scores **4.8% vs 24.5%** on these 59 H100 decode runs. Use the
file-based scorer for this check, without fitting or submitting that file.

```sh
uv run --no-sync python experiments/hackathon/score.py calibration \
  calibrations/public/h100x8-nvlink.vllm.calib.yaml \
  calibrations/public/corpus/serveroofline-vllm.yaml
```

## Which observations count?

We used [Yasmin Moslem and John D. Kelleher's *Estimating LLM Serving Latency Near and Beyond the Training Data*](https://arxiv.org/abs/2612.25078)
and their [training runs](https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench/blob/871a1817bfd58ad8d9c1c14522ca8163c10472af/runs/train.parquet)
and [request records](https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench/blob/871a1817bfd58ad8d9c1c14522ca8163c10472af/requests/train.parquet).
The [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) data were
selected, aggregated, rounded and reformatted. The date in the corpus is the
dataset revision date. The authors' test split stays untouched.

Use measured, dense BF16, single-GPU runs of the same four checkpoint
revisions on both devices. This leaves 72 of the 139 L40S runs before
timing checks. The other 67 used two GPUs or a hybrid architecture. The H100
shares batch 2 with the L40S. Only this batch enters the corpus.

| Device | Driver | Power limit | Llama 3.1 8B | Qwen3 4B | Qwen3 8B | Qwen3 14B |
|---|---|---:|---:|---:|---:|---:|
| L40S | 595.91.07 | 350 W | 057 | 066 | 068 | 062 |
| H100 SXM | 595.91.07 | 700 W | 056 | 065 | 067 | 061 |

Numbers are server IDs in the pinned [metadata](https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench/tree/871a1817bfd58ad8d9c1c14522ca8163c10472af/metadata).
vLLM 0.32.0, torch 2.13.0+cu129, async scheduling, no prefix caching or
speculation, max length 12,288, 8,192 batched tokens, 1,024 sequences and 90%
GPU memory utilization. The logs resolve BF16 with no quantization.
[Automatic KV dtype follows the model](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/cache.py#L122-L123).
The benchmark records the precise revision in the launch metadata, even
where vLLM logs `revision=None`. The [Qwen3 configs](../../models/README.md)
are pinned to those revisions. The Llama runs use the existing 8B Instruct
architecture. We do not load any weights.

1. Reconcile 22,480 requests from 140 runs. Require consecutive request
   indices, no failed requests, consistent counts and raw medians. Check
   each streaming interval sum against elapsed time minus TTFT. Require a
   positive decode interval for every request in a retained run.
2. Multiply the longest input plus output in each run, rounded up to
   16 tokens, by client concurrency. This conservative bound exceeds the
   reported KV pool in 18 L40S and 9 H100 runs. Exclude them.
3. Following the [existing overlap check](verify_serveroofline.py), require
   all client streams to be decoding for more than half of active decode
   time. No additional run fails this check. Client intervals cannot reveal
   the scheduler's actual iteration batches.
4. Retain 11,512 requests. For TPOT take the median of
   `(elapsed − TTFT) / (output tokens − 1)`. For steady TTFT use 10,186
   requests after dropping the authors' first-wave and stall flags. Record
   rounded mean input and output lengths for each metric's own population.
   Keep the published output throughput and check it against tokens divided
   by the observed client span to within 0.1%.

## Optional audit of the original files

Mirror the two training Parquet files and the three metadata files per
server using Bash and the Hugging Face CLI (about 981 MB). The [extractor](extract_single_gpu.py)
checks both file digests before reading them, reports exclusions and compares
the entire regenerated corpus with the checked-in file. DuckDB is needed
only for this audit.

```bash
DATA=./serve-roofline
hf download --repo-type dataset \
  --revision 871a1817bfd58ad8d9c1c14522ca8163c10472af --local-dir "$DATA" \
  ymoslem/ServeRoofline-Bench runs/train.parquet requests/train.parquet \
  metadata/server_{056,057,061,062,065,066,067,068}/{settings,resolved_settings,gpu}.txt
uv run --no-project --with duckdb==2.0.1 python \
  experiments/public_calibration/extract_single_gpu.py "$DATA"
```
