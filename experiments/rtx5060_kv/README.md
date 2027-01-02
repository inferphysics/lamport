# A 64-token change across a 256-cell KV boundary

**The calibrated planner reduced median absolute relative error from 76.9% to
15.9% across 24 held-out workloads.** It still missed a large change in latency.
At 9 concurrent sequences, for example, moving the prompt from 704 to 768
tokens added a median **5.44 ms** per decode step within the same process.
The calibration predicted **0.18 ms**. Allowing for the rounded cache extent
raised the prediction to **0.74 ms**.

This [Challenge 2](https://github.com/inferphysics/lamport/issues/33#issuecomment-8297327968)
entry uses Qwen3-0.6B-Base on one RTX 5060 Laptop GPU with llama.cpp b13708
(CUDA 13.5), BF16 weights and KV, flash attention and separate KV streams.
The [protocol](protocol.md) gives the engine sources, workload design, assumptions
and a failed collector invocation before the first retained fit run.

## Reproduce the score on CPU

From the repository root, use the [development build](../../CONTRIBUTING.md#setup).
After activating the environment, run the commands below. The first command
validates the capture order, timing identities and GPU start conditions, then
rebuilds the fit, forecasts and evaluation in a temporary directory. It checks
all six generated files byte for byte.

```sh
python -m experiments.rtx5060_kv.replay check
python experiments/hackathon/score.py calibration experiments/rtx5060_kv/rtx5060-laptop-bf16-1.calib.yaml experiments/rtx5060_kv/heldout.yaml
python -m experiments.rtx5060_kv.control
python -m pytest -q experiments/rtx5060_kv
```

```text
rtx5060-laptop-bf16-1: 24 held-out points; median |error| 15.9% calibrated, 76.9% uncalibrated
```

For exact replay use Lamport [eedca57](https://github.com/inferphysics/lamport/commit/eedca573a3d997ead3d87f99b2c1fc0f9608babe)
with this experiment, Python 3.12.16, NumPy 2.5.5 and PyYAML 6.0.4.
The experiment uses the scorer's own predictor. A change to that predictor
can break the byte check. To inspect the fit independently, run the following
with an unused output path and compare with [the submitted fit](rtx5060-laptop-bf16-1.calib.yaml).
On Windows the CLI may write CRLF line endings. The replay writes LF.

```sh
lamport calibrate kit machines/rtx5060-laptop-bf16-1.yaml
lamport calibrate fit experiments/rtx5060_kv/measurements.yaml -o rebuilt.calib.yaml
```

## What transferred

The [nine fit medians](measurements.yaml) determine just the step intercept
(1.4113 ms) and per-sequence slope (2.3059 ms). Bandwidth stays at the
[machine file](../../machines/rtx5060-laptop-bf16-1.yaml) value. Both batch
sizes and prompt lengths change between fit and evaluation. Each point in
[heldout.yaml](heldout.yaml) is a median of eight processes, using `t_tg / 64`
seconds per step. Each step advances every sequence by one token.

| Prompt relative to boundary B | Points | Stock | Calibrated | Rounded extent diagnostic |
| --- | ---: | ---: | ---: | ---: |
| B − 64, ends at B | 8 | 75.709% | 15.943% | 15.451% |
| B − 32, crosses B | 8 | 77.499% | 12.633% | 12.428% |
| B, all writes beyond B | 8 | 78.862% | 17.287% | 17.287% |
| **All points** | **24** | **76.938%** | **15.943%** | **15.451%** |

All 24 [point errors](results.csv) decreased from stock. The largest remaining
absolute relative error was 28.69%. Omitting each held-out process in turn
gave medians from 15.745% to 16.139%. Only the calibrated column at the
original prompt lengths enters the competition.

The diagnostic uses the mean rounded extent minus the 256-cell offset shared
by every fit prompt. It improved eight errors, worsened eight and left eight
unchanged. The small change in aggregate error hides a much larger local miss.

## How much did crossing cost?

For each batch and boundary, subtract the latency at `B − 64` from that at
`B` **within each process**, then take the median of the eight differences.
All 64 differences were positive. The [eight group medians](contrasts.csv)
have a median of 5.0803 ms. The corresponding predictions are 0.1642 ms
(calibrated) and 0.6568 ms (rounded). Latency at `B − 32` landed close to
the midpoint of the two ends, with a median paired residual of +0.0372 ms.

A separate [follow-up](https://github.com/yeliuben-cloud/lamport/commit/1dc1068d2b69d7c2b90c1754054c52e9ee2901dc)
after scoring used two new batch sizes. All three changes below add 64 tokens.
The outer two keep the same rounded extent. Within each process, subtract
the mean of those two changes from the middle one. Each column reports its
own median in ms, so the medians need not add up.

| Sequences | B | Before | Across | After | Excess across B | Positive excess |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 768 | −0.1620 | 3.1080 | 0.3357 | 2.5686 | 6/8 |
| 6 | 1280 | −0.2068 | 4.0099 | 0.8368 | 3.8089 | 7/8 |
| 10 | 768 | −0.3398 | 5.6485 | 0.5011 | 5.7199 | 8/8 |
| 10 | 1280 | −0.4417 | 6.7109 | 0.5367 | 6.1088 | 7/8 |

All four group medians were positive, with four exceptions among the 32
individual comparisons. Groups share processes. These counts describe
observations and do not constitute independent trials. No control enters
the fit or the score.

**Limitations.** A single display GPU ran each split at a different time.
Clocks and temperature were sampled before and after each process. Even
within the fit, 1024 tokens took longer than 1536 at every batch size.
The measurements cannot isolate a particular kernel, memory traffic or
dispatch policy. They describe synchronized batched decode with supplied
token IDs, excluding prefill and sampling.

## Inspect or repeat collection

All times below are UTC on 2027-01-02. The CSVs keep every timing row from
each retained process, including the prompt-32 warm-ups. Each GPU file has
one pre-run and one post-run observation per process.

| Split | UTC | Processes | Timed | Warm-up | Timings | GPU |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Fit | 03:14:46–03:18:10 | 8 | 72 | 24 | [fit](fit.csv) | [samples](fit-gpu.csv) |
| Held out | 03:19:18–03:28:04 | 8 | 192 | 32 | [heldout](heldout.csv) | [samples](heldout-gpu.csv) |
| Follow-up | 03:37:08–03:43:27 | 8 | 128 | 16 | [control](control.csv) | [samples](control-gpu.csv) |

[The predictions](https://github.com/yeliuben-cloud/lamport/blob/3b4b9e457ffebafeefae7ca4a79cb6fa53271b3b/experiments/rtx5060_kv/forecast.csv)
were committed at 03:18:35 and published before held-out collection.
The [scored observations](https://github.com/yeliuben-cloud/lamport/blob/7f922d52a7384e92e98531fe1dfec25efbabe71b/experiments/rtx5060_kv/heldout.csv)
were committed separately at 03:29:59.
SHA-256 of `forecast.csv` is `aace4bc57e9bff7063cf1e8dc67140e39f9fc22131b35acd5a38658339f648e8`.

For a new measurement on the same Windows GPU and driver (596.36), verify
the [three downloads](downloads.json) by SHA-256. Put the GGUF in `../assets`
and extract both ZIPs to `../assets/build` with `llama-batched-bench.exe` and
its DLLs together. Start with a new, empty output directory. The launcher
checks placement and engine settings and reuses the [5060 Ti collector](../rtx5060ti/collect.py).
Keep new measurements separate from the submitted captures.

```sh
python -m experiments.rtx5060_kv.capture fit ../assets ../measurements
python -m experiments.rtx5060_kv.replay fit ../measurements
# Save the forecast independently before measuring the held-out shapes.
python -m experiments.rtx5060_kv.capture heldout ../assets ../measurements
python -m experiments.rtx5060_kv.replay evaluate ../measurements
python experiments/hackathon/score.py calibration ../measurements/rtx5060-laptop-bf16-1.calib.yaml ../measurements/heldout.yaml
python -m experiments.rtx5060_kv.capture control ../assets ../measurements
python -m experiments.rtx5060_kv.control ../measurements
```
