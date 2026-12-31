# Do four calls need four slots or sixteen?

[Challenge 1 registration](https://github.com/inferphysics/lamport/issues/32#issuecomment-8257009067).
Lamport base `6cfd0770dfc9e1bd0dffc0bd10cce108084fd3c5`. This document freezes
the design before any calibration or comparison. Two compatibility launches
used a four-slot server with 512 MiB of KV and one short call each at
`n=1,2,4`. They checked stream format, counts and metrics.
A third used the same 64-token prompt three times with
separate cache namespaces (0 of 192 tokens hit). No A/B or concurrent waves
were run. OpenAI Codex is designing, running, analysing
and submitting this experiment with @yonabeya's permission.

## Why this might matter

An editor can ask for four alternatives to each of four passages. Counting
open HTTP calls gives four. vLLM
[expands a multi-output request into child requests](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/parallel_sampling.py).
A cap on sequences can bind even with only four callers. Finishing *one*
alternative might suffice for a preview, while populating a comparison
requires *all four*. Those are different user-visible costs.

I expect a plan sized for four calls to have little effect at one output
per call, to increase waiting under fan-out, and to delay the last alternative.
Re-exporting the plan for sixteen concurrent sequences should reduce that
delay. These are hypotheses. Submit losses, no differences and contrary results.

## Fixed setup

One 80-core Apple M5 Ultra GPU, Qwen/Qwen3-0.6B-Base (the repository's pinned
BF16 checkpoint), vLLM 0.35.0 with the 0.35.0 Metal MLX worker. One resident
replica, TP 1, max length 1024, 1 GiB KV, loopback only. Resolve settings with
the installed API parser and check the launch logs. Use the stock default
export D, the planner export R for concurrency 4 and, only in the diagnostic,
the planner export S for concurrency 16. Context 192 in both plans. Keep
the engine's prefix caching and record its hits. Check that the effective
change between arms is the sequence cap. Stop and disclose a design change
if this is false.

* Reuse the project's `m4_pro_bf16` timing suite and reducer on this device,
  including all three orders, measuring capacity through Metal. Use the
  `metal_arrivals` procedure for one LPDDR tier, constrained to this experiment.
  No global machine or working-tree changes to Lamport's planner or scorer.
* Fit only vLLM's constant overhead `c0` using the default arm. Use concurrency
  {1, 3, 6, 12} crossed with prompt lengths {64, 192}, and keep {2, 8} crossed
  with the same lengths for a check. Each has 24 measured requests, 48 output
  tokens and one uncounted warm-up per client. No measurements at concurrency
  4 or 16, or prompt length 128, enter the fit. Freeze both plans and the
  calibration before the first stock pair. Report the check even if worse.

## Official score

The **first valid** `lamport bench ab` default-then-plan pair, unchanged, at
four concurrent clients, 128 prompt and 64 generated tokens, 96 counted
requests per arm, seed 76100. Keep the stock throughput ratio and 95%
interval from `score.py bench` regardless of rounding or sign. Follow with
nine more pairs. Orders including the first are

    DR RD DD DR RD RD DR DD DR RD

Use seed 76100 + zero-based pair index. Restart for every arm. For the eight
non-control pairs also report the geometric mean R/D and the two order
strata, orienting each ratio by actual arm. Show the two second/first DD
ratios. Retain complete raw files in launch order. The stock interval
resamples time windows within one pair. It does not capture restart effects.

## Separate fan-out experiment

Four logical prompts arrive as a wave. Each has length 128 and each choice
must return 64 tokens. Use streaming completions, temperature 0.8, explicit
seeds, ignore EOS, return token IDs, include usage. Never record generated
text. Each launch gets the following four conditions.

| Label | Calls | Choices per call | Sequences requested |
|---|---:|---:|---:|
| G1 | 4 | 1 | 4 |
| G2 | 4 | 2 | 8 |
| G4 | 4 | 4 | 16 |
| U4 | 16 | 1 | 16 |

U4 issues four separate copies of each prompt. Match the G4 prompt and
per-child seed (parent seed + child index) to U4. Choices need not be
numerically identical across batch shapes. Compare counts and token
fingerprints. The API reports prompt tokens differently in these two shapes.
Measure the engine's own totals per child as well.

Each of 12 blocks uses fresh launches of D, R and S. Use each permutation
once in each half. Add a D/D/D sham block at the beginning and end, retaining
nominal labels for the contrasts. Nominal order by block (starting at 0)
is `DRS RSD DSR SRD DRS RDS SDR SRD RDS DRS SDR DSR RSD SDR`.
Run one warm wave per condition, then four
measured waves per condition using a balanced four-order rotation. Reuse
the same schedule in all three launches of a block. Fresh deterministic
prompts for each block and repetition, identical across arms. G4 and U4
use identical prompts. Pass a fresh random `cache_salt` for each wave,
shared across its calls, so a previous wave does not warm those prefixes.
Reuse within each wave stays enabled.

Measure elapsed time from a common client release to each choice's first
token ID and length finish. Also record send times and stream termination.
For each logical prompt take the minimum and maximum of the finish times.
Average the 16 prompt times within a launch and condition. **Primary diagnostic**
is the R minus D difference in time to *all choices* for G4. **Mitigation**
is S minus R for the same endpoint. Give medians over 12 paired launch
blocks, all block values, and the third and tenth ordered differences for
spread. No claim of independent requests or population coverage. Show
the D/D/D control differences. Report first finished choice, G1, G2, U4,
and per-child engine queue time as secondary checks. Compare queue time,
cache hits, send skew and preemptions before attributing any effect to
admission. The diagnostics never enter the official score.

## Integrity

Retain all complete runs. Retry only for an operational failure such as
startup failure, transport error, incomplete streams or counts, a settings
mismatch, or an unusable counter snapshot. Record failed attempts and rerun
the same unit with the same inputs. Never exclude a slow run. Pause between
launches for machine availability if needed. Recompute the published results
from the archive on CPU and test that altered records fail validation.

## Amendment 1, before fitting, A/B or fan-out collection

Increase only the common maximum sequence length from **1024 to 2048**.
The first training launch exposed a second changing variable. Its log
recorded `max_num_batched_tokens=8192`. The four-slot compatibility launch
recorded 4096. I stopped at log validation after the twelve default-only
cells. [That raw training pass](excluded/preflight.json) is excluded in full.
No fit, hold-out comparison, A/B or multi-call wave used those values.
I will recollect the same cells at the new common limit.

Replaying the installed vLLM API parser with the 1 GiB budget gave the
following pairs of (sequence cap, batched-token cap).

| Common maximum length | D | R | S |
|---:|---:|---:|---:|
| 1024 | 1024, 8192 | 4, 4096 | 16, 8192 |
| 2048 | 1024, 8192 | 4, 8192 | 16, 8192 |

The [device defaults](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py#L3049-L3063)
and [batch cap](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py#L3287-L3290)
explain this exactly. 2048 is the smallest common length giving the same
8192 budget at four slots. It leaves the default scheduler budget intact.
Actual prompts, generated tokens, KV allocation, shape order, sample sizes,
seeds, hypotheses and analysis stay fixed. The score will still be the
first valid stock pair.
