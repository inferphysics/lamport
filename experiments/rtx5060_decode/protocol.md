# How far does a decode calibration travel?

The fixed split was announced on [issue 33](https://github.com/inferphysics/lamport/issues/33).
This document fixes the collection and analysis before fit timings. Only the two
correctness probes have been run so far. Use the measured machine from
[#390](https://github.com/inferphysics/lamport/pull/390), including its 357.62 GB/s read rate.

| Phase | Batch sizes | Input lengths | Purpose |
|---|---|---|---|
| Check | (3, 77), (6, 193) as (batch, input) pairs | | eager versus replay |
| Fit | 8, 16, 24 | 512, 768, 1152 | nine medians |
| Held out | 10, 12, 14, 18, 20, 22 | 640, 896, 1024 | 18 unseen combinations |
| Boundary | 4, 26 | 384, 1280 | four extrapolations |

Take the Cartesian product in each timed phase. Both axes change across phases.
Use seven new Windows processes per phase, numbered 0 to 6. Each measures all
points once in the order from `plan.order`. Each point uses a seeded uniform
prompt of regular token IDs from `plan.seed`. No text data, padding or stopping.
Keep all completed blocks, including outliers. If a process aborts, preserve the
partial log and document the cause before restarting that entire process. No
replacement of a completed run.

## Workload

One RTX 5060 Laptop GPU on AC, default automatic clocks. Require a start
temperature at or below 68 °C and enough free memory for the full KV plus
384 MiB. Save temperature, clock, power and memory observations. Power samples
are instantaneous and cannot measure energy per token. Stop on an AC failure.
Use [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
with the pinned config, exact safetensors digest and all weights and KV in BF16.
Prefill in chunks of 64 with explicit causal visibility. Retain the last logits.
Token one comes from prefill. Capture one step in a CUDA graph for this shape,
then use greedy feedback for 64 steps. Allocate a static cache of prompt length
plus 64. An earlier rewind resets positions and tokens while leaving future
cache entries masked. The off-grid probes must match eager decoding for the
whole trajectory even with poisoned future cache entries, and must match first
tokens from the stock no-cache path.

Warm up a full trajectory, rewind, synchronize, then measure a full trajectory
with a synchronized wall clock and two CUDA events. Check greedy output hashes
against warmup and verify cache lengths. Divide wall time by 64 for TPOT. Report
CUDA timings separately. Prefill, graph creation, host verification and log
writes are outside the measured interval. This is one simultaneous batch
(`osl=65`), with no arrivals, tokenization or request scheduling.

## Evaluation

For each point, use the median of seven process TPOTs. Obtain uncalibrated
predictions through the same loader as the official scorer. Give the nine
(batch, measured seconds, predicted device seconds) triples to
`lamport calibrate fit`. Fit only the step overhead. Do not adjust the device
figures, select parameters on the validation grid or replace measured points.
Check generalization by withholding a whole prompt length at a time in the fit
grid. Inspect the residuals and the official loader's fitted coefficients.
If the fit fails, report the failure and keep the other grids unseen.

Before the first held-out or boundary run, publish the protocol, code, fit
inputs, calibration and a manifest of hashes. Keep those files immutable.
Use the official median absolute relative error, computed over the 18 held-out
points. Also report all signed errors, the maximum absolute error, the four
boundary cases, the combined 22-point result and the range after omitting each
process index in turn. An omission removes that index from fit and evaluation
and refits the calibration for sensitivity only. Never use the omission
analysis for the primary score. Report any skipped points.
