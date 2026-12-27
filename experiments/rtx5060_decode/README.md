# RTX 5060 Laptop GPU · Qwen3 decode calibration

[Protocol](protocol.md) · [Fit measurements](fit.json) · [Input to the fitter](measurements.yaml) · [Calibration](rtx5060-laptop-bf16-1.calib.yaml) · [Freeze](freeze.json)

On 18 held-out configurations, the median absolute error in time per
output token fell from **55.49% to 5.16%**. The largest miss was 12.80%.
The fitted overhead improves the estimate on every held-out configuration,
yet it overpredicts all six medians at 640 input tokens. The length
of the prompt matters even when the batch size is known.

The [grids](https://github.com/inferphysics/lamport/issues/33#issuecomment-8112655867) were declared
before collection. [This public checkpoint](https://github.com/luxujing0/lamport/tree/c97c6c7117f00fe1cdbe48aa60dd60ca7d0fdf95/experiments/rtx5060_decode)
contains the protocol, analysis code, raw fit records, calibration and
hash manifest from before the first held-out or boundary measurement.

This is synchronous greedy decoding with static BF16 KV and a CUDA graph,
one GPU and one batch. Prefill produces the first token. Each timing covers
the next 64 steps, including feedback of the selected tokens. No user text,
weights, system inventory or local paths are part of the data. OpenAI Codex
implemented and ran this experiment for @luxujing0.

## What changes outside the fit grid?

[All predictions and residuals](evaluation.json) ·
[Held-out raw measurements](heldout.json) · [Boundary measurements](boundary.json)

The challenge score uses the [18 held-out points](heldout.yaml). Each
process measures all shapes in one split, in a seeded order. Each point
uses the median of seven wall times divided by 64. The metric is the
median of |prediction / measurement − 1|, giving each shape one vote.
All 217 timed trajectories across 21 processes were retained. There
were no skipped configurations or retries.

| Split | Shapes | Uncalibrated | Calibrated | Worst | Omit one process index and refit |
|---|---:|---:|---:|---:|---:|
| Held out | 18 | 55.49% | 5.16% | 12.80% | 3.45–5.59% |
| Boundary | 4 | 54.16% | 14.43% | 37.87% | 13.95–14.94% |
| Combined | 22 | 54.99% | 5.76% | 37.87% | 5.12–6.88% |

For a single run the error can be larger. Scoring the 126 individual
held-out timings against the same fixed predictions gives a median
absolute error of **6.40%** and a maximum of **22.97%**. Calibration
reduces the error in every timing. At 640 tokens, 35 of the 42 timings
fall below the prediction. The competition score uses the 18 medians.

The [four boundary cases](boundary.yaml) extend both axes beyond the fit.
For batch 26 at 384 input tokens the model predicts 23.04 ms against
16.71 ms observed. At 1,280 input tokens the same batch takes 32.47 ms
against a prediction of 30.51 ms. A single batch correction cannot
capture that change of slope. Omission ranges show sensitivity to removing
the same index in each split. They have no confidence level. The primary
fit always uses all seven processes.

### A prompt-length penalty the fit misses

This is an exploratory check after scoring. At 640, 896 and 1,024 input
tokens the median signed errors are **+10.48%, −2.37% and −4.41%**.
Positive means the model predicts more time than the GPU took.

Compare 1,024 with 640 at fixed batch size within each held-out process.
Subtracting the predictions cancels the fitted batch overhead. In every
one of the 42 pairs, the increase in wall time exceeds the predicted
increase. Each row below takes the median of the seven paired differences.

| Batch | Predicted increase, ms/token | Measured increase, ms/token | Pairs above prediction |
|---:|---:|---:|---:|
| 10 | 1.231 | 3.596 | 7/7 |
| 12 | 1.478 | 4.312 | 7/7 |
| 14 | 1.724 | 4.402 | 7/7 |
| 18 | 2.217 | 5.013 | 7/7 |
| 20 | 2.463 | 5.697 | 7/7 |
| 22 | 2.709 | 5.555 | 7/7 |

Could this come just from running the longer prompts later? In 13 pairs
the 640-token prompt ran first. The median observed increase exceeded
the prediction by **2.445 ms/step** in that group. In the 29 pairs with
1,024 tokens first the excess was **2.828 ms/step**. CUDA-event timings
also give a positive excess in all 42 pairs, at least **0.438 ms/step**.
Both timers cover the same work. The order split is uneven and other
shapes can run between the two measurements.

The pattern survives changes in process and batch. The pairs share a GPU
and processes, so counting them as independent trials would overstate the
evidence. Prompt tokens vary with the seeds. Static KV length, attention
implementation, cache traffic and clocks could all affect the difference.
Use new data to evaluate any proposed correction.

Across the 126 held-out timings, wall time exceeded CUDA-event time by a
median **1.66 µs/step**, with a maximum of 46.46 µs/step. This gap is small
relative to the millisecond differences in the table. Both timers can
include stalls. Post-run GPU temperatures ranged from 64.78 to 75.50 °C,
graphics clocks from 2,242 to 2,752 MHz and memory clocks from 9,001 to
12,001 MHz. These are snapshots outside the timed interval. They cannot
establish energy, throttling or the cause of the length effect.

## What the fit says

Seven fresh processes each measured all nine fit configurations.
The median absolute relative error across configurations changes from **55.35% to 7.27%**. The worst calibrated
miss is **18.49%**. The official fit adds 3.9293 ms plus 0.46785 ms per sequence
to the predicted device time. The [measured machine](../../machines/rtx5060-laptop-bf16-1.yaml)
provides the bandwidth. Only the two overhead coefficients are fitted.
They absorb everything missing from the model, including kernel costs.
They do not measure the CPU scheduler directly.

| Prompt length left out of the fit | Median absolute error on those three configurations |
|---:|---:|
| 512 | 23.46% |
| 768 | 3.54% |
| 1,152 | 14.17% |

The six remaining configurations train each fold. Batch overhead alone
cannot explain the prompt-length dependence. The intercept's fit interval
also includes zero. These diagnostics use only the initial nine configurations.
See [every residual and fold](fit-report.json).

## Reproduce without downloading weights

From the repository root after the [standard build](../../CONTRIBUTING.md#setup),
run with the project Python environment active.

~~~sh
d=experiments/rtx5060_decode
python "$d/checks.py"
python "$d/audit_checks.py"
python "$d/audit.py"
python "$d/replay.py" fit local-fit
python "$d/replay.py" verify
python "$d/replay.py" evaluate local-eval
python -m lamport.cli calibrate fit "$d/measurements.yaml" -o local-fit/from-cli.yaml
python experiments/hackathon/score.py calibration "$d/rtx5060-laptop-bf16-1.calib.yaml" "$d/heldout.yaml"
python experiments/hackathon/score.py calibration local-fit/from-cli.yaml local-eval/heldout.yaml
~~~

Use new output directories. Both scores should be **5.2% calibrated,
55.5% uncalibrated** after rounding. [The audit](audit.py) regenerates
both YAML tables in temporary storage, compares the bytes, checks each
field of both reports and verifies the capture order across splits.
It separately calls the uncalibrated Rust step for every shape and
recomputes all eight fits by ordinary least squares from integer timings.
It prints the paired and telemetry diagnostics above. The post-collection
hashes detect accidental changes. The earlier [public freeze](freeze.json)
only covers the protocol, fit and inputs used before testing.
The model config comes from [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).

### Optional data collection

Capture used Windows, CPython 3.13.14, NVIDIA driver 621.24, PyTorch
2.15.0+cu132, Transformers 5.27.0 and AC power. It requires the exact
local checkpoint identified by the revision and SHA-256 in [plan.py](plan.py).
The [two correctness probes](check.json) compared full greedy trajectories
with poisoned future cache entries and checked the first token against a
separate no-cache path. All seven fit processes used the same capture scripts as the probes.

The original scripts log `rtx5060-laptop-bf16`. The scoring files use
`rtx5060-laptop-bf16-1` as requested in [the hardware review](https://github.com/inferphysics/lamport/pull/390#issuecomment-8112657225).
The old label stays in the original raw records and manifest keys.
`stage.py` copies the same frozen bytes into a fresh scratch directory
under the filenames the unchanged scripts read. It checks all ten digests
and leaves the public machine and calibration files alone.

~~~powershell
$d = 'experiments/rtx5060_decode'
$script = python "$d/stage.py" offline-copy
# Replace CHECKPOINT with the directory containing config.json and model.safetensors.
python $script CHECKPOINT check 0 offline-copy/check-new.json
~~~

For each timed grid use a fresh process per index 0 through 6. Pass
`fit`, `heldout` or `boundary` in place of `check` and a unique output path.
Keep partial runs if interrupted. Never mix new timings into this submission.
For the complete method and predeclared splits see [protocol.md](protocol.md).
