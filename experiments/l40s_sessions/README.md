# What a 1,434-user run tells us about one decode step

[Machine](../../machines/l40sx2-pcie.yaml) · [Corpus](../../calibrations/public/corpus/l40s-sessions.yaml) · [Calibration](../../calibrations/public/l40sx2-pcie.sglang.calib.yaml) · [Offline checks](../../tests/python/test_l40s_sessions.py)

A user in this benchmark can be thinking, waiting for prefill, or decoding.
Using the user count as concurrency would charge the machine for hundreds of
sequences that aren't running. SGLang logs both the running batch and the
generation rate. Use the intervals in which the batch can be reconstructed.

## What transfers

Fit the usual bandwidth, hop time and step overhead on **28 median decode
cycles**. Each row has equal weight. Leave out an entire session directory
(both replicas, all loads, both all-reduce settings), an entire model, or
all observations at one tensor-parallel degree. The last split tests the
risk of carrying a one-card fit to two cards and vice versa.

| Held out | Observations | Default median | Fitted median | Fitted p90 |
|---|---:|---:|---:|---:|
| Session | 28 | 47.82% | 3.89% | 10.00% |
| Model | 28 | 47.82% | 2.03% | 15.49% |
| Qwen3-4B | 21 | 47.87% | 2.03% | 15.55% |
| Qwen3-30B-A3B | 7 | 46.72% | 0.40% | 3.84% |
| TP1 | 17 | 46.02% | 8.86% | 24.26% |
| TP2 | 11 | 49.95% | 2.08% | 2.17% |

These are absolute relative errors on **server ITL**. The 20 single-stream
cells span both models and TP degrees. The eight cells at batch 2–5 are
dense TP1 only. All nine sessions use one shared host and two related FP8
models. The estimates cover low-batch resident decode. They give no test of
large batches, end-to-end service capacity, TTFT or another host.

The full fit puts effective reads at 648 GB/s (95% interval 472–864) and
step overhead at 3.15 ms (1.98–5.01). Hop latency is **unidentified**
(4.32 µs, interval 0.64–29.00). A small model holdout error can coexist
with a wide interval. For example, the TP1 stress test has 24% p90 error.

### Check on whole requests

[client.csv](client.csv) is a separate readout of the same experiments.
Client rows never enter a fit. The corresponding session, model or TP
degree is absent while scoring each row. For example, a replica on the
same host cannot train a session fold for its peer. Median errors weight
requests equally.

| Held out | Requests | Default | Fitted | Fitted p90 |
|---|---:|---:|---:|---:|
| Session | 109 | 47.22% | 7.46% | 11.20% |
| Model | 109 | 47.22% | 7.01% | 11.17% |
| Qwen3-4B | 22 | 46.57% | 2.66% | 5.62% |
| Qwen3-30B-A3B | 87 | 47.71% | 7.73% | 11.32% |

Require no overlap with **any** other recorded request on the box, including
short or rejected-by-selection streams. Exclude the first and last 10 seconds
of observed starts and each canary from send through 10 seconds after its
first token. Canary end times aren't recorded. Require at least 16 requested
tokens and exactly one more content event than requested tokens. The
[harness](https://github.com/hoangphu7122002/llm-serving-bench/blob/6d741cb4aeec9132b14f2fda96c03f2a252b11be/src/measure/metrics.py#L19-L24)
divides the span of those events by the number of gaps. Dropping the first
event (possibly an empty delta) gives 4.85% fitted session median error.
Lengths are [workload targets](https://github.com/hoangphu7122002/llm-serving-bench/blob/6d741cb4aeec9132b14f2fda96c03f2a252b11be/src/measure/users.py#L124-L132).
The check is selective, with 83 requests from session 44a alone. It cannot
establish the absence of unrecorded traffic.

## Reconstruction

The source is [llm-serving-bench-runs by hoangphu7122002ai](https://huggingface.co/datasets/hoangphu7122002ai/llm-serving-bench-runs/tree/b4d3044243627e101327b3bb75efd7fba77607e2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected,
filtered and aggregated here. The licence applies to the dataset.
Only numeric measurements, configuration and provenance are retained.

1. Take the FP8 weight / FP8 KV FlashInfer parity, TP2, two-replica length,
   PCIe and MoE runs (40a, 40b, both 40c, both 40i arms, 44a, 44b).
   Add the cache-disabled 41c and 41d controls for multi-sequence windows.
   Keep each server separate. Exclude dtype, other cache and other engine
   experiments. Require a complete nonempty level without failures or
   rejections. This excludes the empty `U=1` level in the first 40c.
2. Match the metadata UTC offset to each level's epoch window. Keep both
   endpoint seconds entirely inside the same window. Break at prefill,
   warnings, retractions, unrecognised decode lines or other discontinuities.
   Both endpoints must have CUDA graphs, zero queue, the same running
   batch `C` and a resident-pool increase of exactly `40 × C` tokens.
3. SGLang [counts generated tokens](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L950-L953)
   and [divides by time since the last report](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/managers/scheduler_components/metrics_reporter.py#L856-L873).
   With no speculation, the **ending** rate `r` gives `1000 × C / r`
   ms per decode step. Require the implied 40-step duration to agree with
   second-resolution timestamps within 1.01 s. This is a consistency
   check. The timestamp difference itself is too coarse to measure ITL.
4. [Pool usage](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/managers/scheduler_components/pool_stats_observer.py#L221-L232)
   excludes evictable cache. With radix sharing, the same prefix can be
   counted once across requests. Keep only `C=1` unless radix is disabled.
   At one token per page, approximate entry context by initial usage
   divided by `C`. Overlap scheduling can move this proxy by a step.
   The corpus describes a decode window. Its `isl` is entry context,
   `osl` is 40 and `single_batch` suppresses replacement prefills.
   Original prompt lengths and request identities are unknown to this log.
5. Group by server, batch and context below 1,024, from 1,024 through
   4,095, or at least 4,096 tokens. Require 10 windows from at least five
   separate stretches per cell. Use rounded median context and median cycle
   time. Stretches may share a request and are never scored as independent
   folds. Of 29,161 reports, 4,080 pass the window checks, 1,910 risk
   shared prefixes and 87 have insufficient support. That leaves 2,083
   windows across 28 cells.

## Configuration and provenance

- [Host notes](https://github.com/hoangphu7122002/llm-serving-bench/blob/6d741cb4aeec9132b14f2fda96c03f2a252b11be/docs/ops/l40s-box.md)
  report two L40S behind a PCIe host bridge with peer access unavailable.
  Both `nvidia-smi.txt` rows give 46,068 MiB and driver 580.178.04.
  `metadata.json` says one GPU even for TP2. Use the two GPU inventory
  rows, server `tp_size`, rank tags and per-rank KV allocations instead.
  TP2 has either a failed peer check or custom all-reduce explicitly
  disabled. Link generation, width, efficiency and host memory are
  [machine assumptions](../../machines/l40sx2-pcie.yaml). The model
  uses Lamport's L40S device specification and the observed one-token page.
- SGLang 0.5.20 is the [setup pin](https://github.com/hoangphu7122002/llm-serving-bench/blob/376ae439205d494642709076bf528258b7f7081d/src/ops/lightning/setup_studio.sh#L33).
  The sessions have no per-process version dump. An installation override
  cannot be ruled out. The extractor checks the actual startup arguments,
  FP8 checkpoint detection, E4M3 KV allocation, 40-step counter, no
  speculation, DP/PP/EP 1, FlashInfer attention and sampling, mixed 256-token
  chunks and the cache and collective flags.
- [Qwen3-4B-Instruct-2507-FP8](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507-FP8/blob/8591804019c8b22094c3b5b4454e0edc05dffc98/config.json)
  and [Qwen3-30B-A3B-Instruct-2507-FP8](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8/blob/5a5a776300a41aaa681dd7ff0106608ef2bc90db/config.json)
  match the bundled layer counts, widths, head counts, vocabulary and
  expert dimensions. These configs identify the architecture. The source
  does not publish a hash of the weights on disk.

## Replay

From a built checkout, the following uses only committed data.

```sh
uv run python experiments/l40s_sessions/score.py
uv run lamport calibrate public calibrations/public/corpus/l40s-sessions.yaml \
  --machine l40sx2-pcie --engine sglang --held-out --json -o /tmp/l40s.yaml
uv run lamport plan --model models/qwen3-4b --machine machines/l40sx2-pcie.yaml \
  --engine sglang --concurrency 1 --context 2048 --weights fp8 --kv fp8 \
  --calibration public -o /tmp/l40s-plan.json
uv run pytest -q tests/python/test_l40s_sessions.py
```

The JSON report and evaluator take the midpoint of the two middle errors
for even counts (3.89% session median). The [plain-text CLI](../../python/lamport/cli.py#L698-L703)
selects the upper middle error and prints 4.0%. Both use the same predictions.

The optional raw replay takes about 238 MB. To check just the corpus,
set `clients=False` and omit `--clients` on the final command (197 MB,
standard library only after download). The client check reads timing and
length columns plus canary timing. The answer parquet files are excluded.
The commands run the local extractors. Python 3.12 was used for the replay.

```sh
DATA=$(mktemp -d)
RUN=experiments/l40s_sessions/extract.py
uv run --no-project --with huggingface_hub==2.8.0 python - "$RUN" "$DATA" <<'PY'
import runpy, sys
from huggingface_hub import snapshot_download
src = runpy.run_path(sys.argv[1])
snapshot_download(src["REPO"], repo_type="dataset", revision=src["REV"],
                  allow_patterns=src["paths"](clients=True), local_dir=sys.argv[2])
PY
uv run --no-project --with pyarrow==27.0.0 python "$RUN" "$DATA" --clients
```

This regenerates the data in memory and compares bytes. Pass `--write` to
update fixtures. [evaluate.py](../public_calibration/evaluate.py) rebuilds
the calibration and accuracy index as part of the full public run.
