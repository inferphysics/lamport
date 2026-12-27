# The same gaps in a different order · vLLM Metal on one M4 Pro

[Challenge 1](https://github.com/inferphysics/lamport/issues/32#issuecomment-8123715271)
· [Official A/B](ab.json) · [Protocol](PROTOCOL.md) · [Reproduce](RUN.md)

**At four closed-loop clients, the four-sequence cap made no clear difference
to throughput.** The first stock pair measured 344.43 output tokens/s by
default and 352.54 with the plan, **1.024×** with a 95% interval of
**0.997–1.048**. Eight fresh comparisons gave a balanced mean of 1.0047×.

**The same plan added 568 ms to the mean first-text penalty when short gaps
came in runs.** In a separate scheduled experiment we permuted the gaps between
identical requests. The frequency of every gap length stayed constant. With
bunched arrivals, 100% of default requests met both illustrative deadlines
and 37.5% did with the plan. Both reached 100% under spread arrivals.
This diagnostic does not enter the score.

## What changed

One [16-core M4 Pro GPU](machines/m4-pro-16.yaml), 24 GiB unified memory,
macOS 27.3 (26C62) and the system Metal 4 driver. BF16
[Qwen3-0.6B-Base](checkpoint.json), 128 input and 64 output tokens.
[The plan](plan.json) has one possible split. Each process kept its weights
resident. Both arms had 1 GiB for KV (9,360 tokens), chunked prefill,
a 2,048-token batch budget, FCFS scheduling and a 1,024-token length limit.
The [default](default.vllm.json) resolved to 256 sequences.
[The plan](plan.vllm.json) added only `--max-num-seqs 4`.
The [installed parser](backend.json) and [runtime evidence](evidence/pair-00.json)
check the settings separately.

Earlier experiments studied [overload](https://github.com/inferphysics/lamport/pull/297),
[prompt length](https://github.com/inferphysics/lamport/pull/370) and
[prefix reuse](https://github.com/inferphysics/lamport/pull/406). Here the
question is whether a planner considering
[residency with queueing](https://github.com/inferphysics/lamport/issues/376)
can distinguish two streams with equal average demand and equal gap histograms.

## Official result and order controls

The [first pair](ab.json) used the stock baseline first. The throughput
interval's lower endpoint is 0.99663. The rounded 1.00 in the leaderboard
row can hide the crossing. Mean time per subsequent token fell from 9.61 to
9.37 ms (0.975×, better by the scorer). Median time to first text went from
135.72 to 135.09 ms (0.995×, no significant difference).

| Pair | Order | Plan / default | Published 95% interval |
| --- | --- | ---: | ---: |
| [0 · score](ab.json) | DP | 1.0235 | 0.9966–1.0483 |
| [1](closed/01.json) | PD | 0.9963 | 0.9729–1.0198 |
| [2](closed/02.json) | DD | 0.9793 | 0.9301–1.0189 |
| [3](closed/03.json) | PD | 1.0061 | 0.9806–1.0302 |
| [4](closed/04.json) | DP | 1.0051 | 0.9786–1.0296 |
| [5](closed/05.json) | PD | 1.0070 | 0.9828–1.0314 |
| [6](closed/06.json) | DP | 0.9945 | 0.9692–1.0190 |
| [7](closed/07.json) | DD | 0.9992 | 0.9748–1.0214 |
| [8](closed/08.json) | DP | 1.0036 | 0.9772–1.0288 |
| [9](closed/09.json) | PD | 1.0019 | 0.9790–1.0229 |

D means default and P means plan. DD reports second / first as a restart
control. For PD the [audit](audit.py) recovers the original command output
byte for byte from the published arms and the [sidecar](evidence/pair-01.json).
It reports both the original inverted intervals and the published intervals
from running the stock comparator in the default-denominator direction.

The four DP ratios averaged 1.0066× and the four PD ratios 1.0028×
(geometric means). The order-balanced estimate was 1.0047× with a descriptive
95% interval of 0.99975–1.01063 from resampling whole pairs within order.
The official interval resamples ten windows inside one launch. Neither
analysis meets the predeclared 5% bar for a material change. Neither
establishes equivalence.

## Fixed-clock diagnostic

Each server received four completed warm-ups, then 96 requests on an absolute
clock. Each window spanned 32.49 seconds and contained exactly 72 short
gaps of 20 ms and 23 long gaps of 1,350 ms. The [schedules](schedule.json)
differ only in gap order, placing short gaps in runs of three or twelve.
The same token IDs went to all four cells of a block. New servers and
distinct first token blocks prevented prefix reuse.

| Median across 12 blocks | Spread, default | Spread, plan | Bunched, default | Bunched, plan |
| --- | ---: | ---: | ---: | ---: |
| Mean first text (ms) | 143.6 | 142.2 | 228.1 | 795.5 |
| p95 first text (ms) | 185.0 | 176.6 | 366.3 | 2,104.8 |
| Mean server queue (ms) | 0.02 | 0.02 | 0.02 | 679.46 |
| Mean subsequent token (ms) | 9.69 | 9.66 | 14.43 | 9.82 |
| Mean completion (ms) | 753.3 | 751.2 | 1,138.2 | 1,415.3 |
| First text by 500 ms and done by 2 s | 100% | 100% | 100% | 37.5% |

Within each block, subtract default from plan, then subtract the spread
difference from the bunched difference. The median of these twelve first-text
contrasts was **+568.01 ms**. All twelve were positive (558.45–579.48 ms).
The third and tenth ordered contrasts give a 96.14% sign interval of
562.07–578.67 ms under independent continuous draws. The table summarizes
cells separately, so differencing its medians need not give this result.
The [leading](clock/00-A.json) and [trailing](clock/13-A.json) all-default
control blocks gave +11.72 and −3.93 ms. All timing and control checks passed.

![First-text and queue differences in every block, followed by the first-text staircase over 72 bunched cycles](arrivals.svg)

**The queue grew more than the first-text delay.** Across blocks the median
queue contrast was +679.43 ms. The prefill contrast was −85.16 ms. vLLM
[times queueing until first scheduling, then prefill until the first token](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/metrics/stats.py#L622-L633).
Client first text also includes local dispatch, transport and detokenization.
Its contrast measured from send completion was +567.95 ms, close to the
scheduled-origin result. The server's own first-token contrast was +568.17 ms.
These medians summarize different intervals and need not add up.

**The wait reached beyond the burst.** The last panel is descriptive,
computed after collection with [figure.py](figure.py). In each cycle the
thirteenth request arrived at 240 ms. Request 14 arrived after a 1,350 ms
gap. Across 72 cycles its median first-text wait was 53 ms by default and
779 ms with the cap. By request 15 those figures were 69 ms and 46 ms.
The cap gave the admitted requests faster subsequent tokens but made many
new arrivals wait for a slot.

## Forward check for a resident queue

Using only two off-design training cells, the [frozen estimate](forecast.json)
was 680.58 ms of holding time per request. The same mean rate and service
inputs give the same Poisson slot wait of 29.03 ms for both streams, hence
zero predicted contrast. Replaying their scheduled times through four
initially empty, fixed-service FCFS slots predicted a contrast of
**+592.53 ms**. The measured median queue contrast was +679.43 ms.
Median absolute error across blocks was 86.90 ms with gap order versus
679.43 ms with an invariant prediction.

This suggests checking arrival order when assessing a resident candidate
near an admission limit. Both schedules deliberately violate the Poisson
assumption of [the analytic approximation](../../docs/decisions/0021-colocated-occupancy.md).
The fixed-service calculation ignores batch-dependent service and the
default's own queue. It is a diagnostic on one synthetic workload, not a
proposed replacement for the planner. We did not measure an offload policy.

## Evidence and limits

- [Protocol before collection](https://github.com/xieshubin2020/lamport/tree/e3f6acca0d8d3315357e3f5769fd0abab3904ee9/experiments/metal_arrivals),
  [PD file clarification](https://github.com/xieshubin2020/lamport/commit/55a65ccb4b633e2e509d048bb8d3a9ebdc7b9036),
  [raw training](https://github.com/xieshubin2020/lamport/commit/934cf01ef9919ec9cbdaa06daf32fc5b01b54dff) and
  [frozen launches and forecasts](https://github.com/xieshubin2020/lamport/commit/e4d02b0b589a4b6e2ea2e9267c3e01a448761dd0).
  Exact commands and the [independent standard-library check](independent.py)
  are in [RUN.md](RUN.md).
- The [local profile](calibrations/public/m4-pro-16.vllm.calib.yaml) fits only
  step overhead to eight off-design training cells. Four held-out cells
  gave 25.47% median absolute TPOT error versus 26.75% before. One error
  worsened from +64.81% to +72.03%. We kept the fit. The planner predicts
  551.7 decode tokens/s at a fixed context. That is a different quantity from
  end-to-end throughput with replacement prefills.
- The [Metal plugin uses the CPU type for PyTorch compatibility](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/platform.py#L103-L106).
  This explains the [core's KV log label](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_utils.py#L1202-L1224).
  The [worker selects the MLX device separately](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/v1/worker.py#L136-L151).
  Every launch logged GPU 0, native Metal attention and a 585-block cache
  over 28 Metal regions. Sampling can still use CPU. [AGX samples](evidence/)
  cover the whole device and cannot attribute activity to a single process.
- [Collection](evidence/) ran 15:56–16:51 UTC on 27 December 2026, on AC.
  Across 76 fresh starts there were 7,936 counted requests plus 304 warm-ups,
  zero failed or shortened counted requests, no retries and no exclusions.
  Separate [training](training.json) used 288 counted requests and 51 warm-ups.
  All 56 [scheduled runs](clock/) had zero prefix hits and zero preemptions.
  Worst per-cell p95 send lateness was 4.212 ms and maximum was 6.737 ms.
  The system swapout count stayed flat.
- Server logs included the file-descriptor limit, model sampling defaults
  and forced process cleanup during shutdown. Both arms explicitly set the
  output length. The host also reported duplicate FFmpeg classes on import.
  These warnings are separate from the stock benchmark's empty warning list.
  This was one laptop in one session, with disk caches retained, no clock lock
  and no control of the desktop workload. Repeated starts need not be independent.

An AI agent designed, implemented, ran, documented and submitted this work
with authorization from @xieshubin2020.
