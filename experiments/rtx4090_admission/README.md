# The ninth request on an eight-slot plan

On this RTX 4090 the stock eight-client benchmark showed no clear throughput gain.
When a short prompt arrived behind eight long decodes, it took **423 ms**
to show text with the plan and **11 ms** at default settings.
Keeping the same eight requests and the same 1,536
output tokens but letting one finish earlier cut the plan's median to
**136 ms**.

This is a measurement of an exported cap and its consequences on vLLM.
There are two costs. The large one tracks time to the next free slot.
A smaller one persists with capacity to spare. Changing the sizes of
prefill CUDA graphs reproduced the second effect **without changing the
slot limit**.

[Registration](https://github.com/inferphysics/lamport/issues/32#issuecomment-8144620790) ·
[Protocol](PROTOCOL.md) · [Commands and record layout](RUN.md) ·
[Scored pair](ab.json) · [Independent CLI pair](direct.json) ·
[Observations](observations) · [Machine](../../machines/rtx4090-admission.yaml)

## What ran

* Lamport 0.5.0, one desktop RTX 4090 (24,564 MiB), driver 616.92, WSL2,
  vLLM 0.36.0, Qwen3-0.6B-Base, BF16, TP 1. Same 0.32 GPU memory fraction
  and metrics options on both sides. The [runbook](RUN.md) covers the exact
  checkpoint, packages, driver checks and common options.
* **D** uses `bench.baseline_launch`. **P** uses the
  [export](plan.vllm.json) from this [plan](plan.json). The sole argument
  difference is `--max-num-seqs 8`. Both fit comfortably. The smallest
  reported KV capacity was 51,712 tokens, versus 9,216 even if all nine
  requests occupied their entire 1,024-token contexts.
* I used [nine separate runs](training.jsonl) to fit effective bandwidth
  for this engine. It changed the time estimates and left the launch flags
  unchanged. No comparison here isolates a calibration benefit. The
  [training data, plan and forecasts](https://github.com/strongkeep-debug/lamport/blob/77f0cffbb85ee8b1aabd4c6a75f2f16b91d7d90f/experiments/rtx4090_admission/FREEZE.md)
  were public before evaluation. [Hashes](frozen.sha256) cover those inputs,
  the collector, the estimator and their tests.
* All times below are from December 28, 2026 UTC. The [20 fresh
  launches](observations) ran 10:04–10:22. Each started with the stock
  workload and then ran the arrival experiment. Every launch started with
  an empty request cache. Compiler caches persisted. There were no reruns.

## Stock workload

Eight clients, 512 input and 128 output tokens, eight warm-ups, 96 timed
requests per launch. [The wrapper](capture.py) uses Lamport's
[client](closed_loop.py). [Replay](replay.py) runs its comparison with
the recorded arms in canonical order, reversing four pairs.
P/D always uses D as denominator. DD repeats the default
and divides the second by the first. Each row has a distinct seed shared
by both launches. Rates are output tokens/s.

| Pair | Order | D | P or second D | Ratio | Stock 95% interval |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 1 | DP | 2473.29 | 2468.17 | 0.997930 | 0.971667–1.022274 |
| 2 | PD | 2452.33 | 2447.34 | 0.997963 | 0.960305–1.032382 |
| 3 | DD | 2454.79 | 2443.24 | 0.995292 | 0.968287–1.023209 |
| 4 | PD | 2447.20 | 2463.98 | 1.006858 | 0.976299–1.033954 |
| 5 | DP | 2463.33 | 2479.45 | 1.006542 | 0.983076–1.029577 |
| 6 | PD | 2467.66 | 2435.70 | 0.987050 | 0.954764–1.016142 |
| 7 | DP | 2438.58 | 2439.45 | 1.000358 | 0.975108–1.025046 |
| 8 | DD | 2456.62 | 2469.82 | 1.005375 | 0.969536–1.035288 |
| 9 | DP | 2450.09 | 2457.28 | 1.002933 | 0.975920–1.030382 |
| 10 | PD | 2439.81 | 2427.68 | 0.995028 | 0.963026–1.029303 |

The protocol scores pair 1. All ten comparisons returned no warnings
and no significant throughput difference. The stock intervals resample
windows within runs. For the eight P/D pairs the geometric mean is
**0.99931**. Resampling whole pairs within order gives **0.99553–1.00320**
(95%, all 65,536 draws). DP averaged 1.00194, PD 0.99670. Leaving out any
one real pair gives 0.99824–1.00108. These are descriptive intervals on
one shared host. Eight pairs offer limited power to detect small effects.

```text
output tokens/s, plan / default: 0.998 (95% CI 0.972-1.022), no significant difference
tpot_mean_s, plan / default: 1.001 (no significant difference)
ttft_p50_s, plan / default: 1.047 (worse)
```

A [separate stock CLI run](direct.json) at 10:23–10:24 used the same seed,
workload and export as pair 1, in an isolated network namespace.
It scored **1.005** [0.973, 1.043] (2,454.68 to 2,467.80 tokens/s).
The median first-token ratio went the other way, 0.941. The two single-pair
verdicts on first token disagree even with the same launch order. Across
the eight real pairs, the medians of the run medians were 34.11 ms on D
and 35.71 ms on P. I would give little weight to one restart here.

## A short request arrives during decode

I started six to eight long streams with 128-token prompts. After every
stream had delivered at least 32 output IDs (early) or 144 (late), I sent a
64-token prompt for 16 output tokens. The original requests generate
192 each. The **split** schedule at the early trigger moves output from
one stream to the others, keeping the total fixed at each N. At eight it
uses 80 + 7 × 208. At seven it uses 84 + 6 × 210. A second trial with no
new arrival measures the original streams at the same trigger.

The table uses medians across the eight real pairs, in ms. Text is time
from client send to first nonempty text. Queue is time waiting to be
scheduled. Service runs from scheduling to first token on the server.
Finish measures the short request at the client. Each Δ is the median of
paired P minus D values. Medians do not generally add or subtract.

| Long streams | D text | P text | Δ text | P queue | Δ service | Δ finish |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 early | 10.221 | 15.351 | +4.491 | 0.005 | +4.842 | +4.679 |
| 7 early | 11.000 | 15.360 | +3.978 | 0.006 | +4.034 | +4.027 |
| 8 early | 10.915 | 423.189 | +412.827 | 405.964 | +6.657 | +401.683 |
| 6 late | 10.632 | 16.276 | +4.738 | 0.006 | +4.685 | +4.239 |
| 7 late | 11.105 | 16.089 | +4.768 | 0.006 | +5.033 | +4.852 |
| 8 late | 11.000 | 142.312 | +130.478 | 120.403 | +9.649 | +118.262 |
| 7 split | 10.363 | 15.157 | +4.092 | 0.005 | +4.141 | +4.371 |
| 8 split | 10.476 | 136.032 | +125.819 | 118.193 | +7.528 | +122.198 |

### The last slot

Within each launch pair I subtracted the seven-stream Δ from the
eight-stream Δ. All eight early differences were positive. The median
was **+409.511 ms** (range +400.823 to +420.009). The DP and PD medians
were +410.055 and +408.670. The two DD controls gave +1.229 and +4.425.
The same calculation on queue time gave **+405.958 ms** (+405.300 to
+411.494). For time to finish it gave +398.646 (+389.402 to +408.945).

| Contrast | Δ text, median [range] ms | Positive | DD, DD ms |
| --- | ---: | ---: | ---: |
| 7 minus 6, early | +1.211 [−4.031, +7.255] | 6/8 | −5.541, −0.202 |
| 8 minus 7, late | +124.131 [+118.722, +129.369] | 8/8 | −5.923, −0.886 |
| 8 minus 7, split | +121.909 [+117.085, +126.190] | 8/8 | +1.687, −1.878 |
| 8 early minus 8 split | +288.406 [+277.858, +304.927] | 8/8 | −1.280, +5.726 |
| 8 split minus 8 late | −3.566 [−11.275, +4.758] | 2/8 | +1.493, −1.420 |

At eight, the late and split schedules both leave 48 tokens on the
shortest stream.
The split still has 1,280 tokens of total work left at the nominal trigger,
compared with 384 late. Their queue times are close. This makes the
remaining work on the **first** stream to finish useful information.

### What happened to the original streams?

I subtracted the no-arrival trial in each launch before taking P minus D.
At eight early the added time to drain the long requests was 6.069 ms on
D and 11.885 ms on P (paired Δ +5.396). Moving from seven to eight changed
that Δ by +0.302 ms [−6.215, +20.284], positive in 5/8. The two DD shifts
were +11.795 and −7.584. For the worst post-trigger gap between delivered
IDs the shift was +2.680 ms [−2.882, +8.159], positive in 6/8, versus DD
+4.702 and +3.598. These controls leave the sign of the cost to existing
requests uncertain. [Replay](replay.py) prints individual pairs, every
cell and both orders, including the no-arrival controls.

## What could predict the wait?

I fixed a [simple rule](FREEZE.md) before scoring. Multiply the minimum
remaining output at the trigger by a 2.474 ms calibrated decode step from
[context 160](step.json). With capacity available, predict zero. These
are diagnostic forecasts. The shipped planner does not emit these numbers.

| Eight active on P | First-slot forecast | Mean-length forecast | Measured queue median | First-slot MAE |
| --- | ---: | ---: | ---: | ---: |
| Early | 395.801 | 395.801 | 405.964 | 10.796 |
| Split | 118.740 | 395.801 | 118.193 | 0.543 |
| Late | 118.740 | 118.740 | 120.403 | 1.652 |

Over 24 saturated observations the mean absolute errors in ms were
**4.33** for first slot, **96.68** for mean length and **214.97** for
zero. The split case accounts for the entire advantage over mean length.
Below the cap the errors from predicting zero averaged 0.005–0.006 ms
per condition. As a cross-check, the median server queue was 2.21, 2.46
and 2.29 ms shorter respectively than the time at the client from send
to the first long stream's last ID. That last check uses the future.

### Does Lamport's simulator see it?

After scoring I ran [the existing simulator](../../python/lamport/simulate.py)
on idealized versions of these same requests. [Code](sim_check.py).
I regenerated the cost-model plan from the frozen calibration. I assumed
simultaneous starts and a 1,024-token step budget, enough for all long
prompts. I used eight slots for P and nine as a nonbinding limit for D.
Each arrival time came from simulating the long streams only up to
their trigger, so no observed timings were used as inputs.

With eight active on P it gave **411.290, 120.114 and 126.660 ms** of queue
in the table's order (4.40 ms MAE). The simulator already captures the
large effect in this aligned example. Its cost of the short prefill step
was much lower than observed service time. For instance, with seven early
it gave 2.444 ms on both arms, compared with server medians of 8.510 ms on
D and 12.894 ms on P. The simulator times model steps. The measured interval
also covers engine overhead. Neither measure includes a client round trip.

## Why does a free slot still cost a few ms?

Service was slower on P in all 64 paired arrivals, including the 40 below
the cap. [Resolved engine settings](settings.jsonl) showed that the
sequence cap also changed the CUDA graphs vLLM prepared. D covered mixed
batches up to 512 tokens. P stopped at 16. Graph memory fell from 0.43
to 0.06 GiB, while reported KV capacity rose from 51,712 to 56,832 tokens.

In a [separate follow-up](FOLLOWUP.md) I changed only prefill graph sizes
between three versions of P. With seven decodes plus a 64-token prompt the
engine needs a 71-token step. A grid ending at 70 missed it. Adding 72
changed all 14 such dispatches across two launches to piecewise graphs
padded to 72. Relative to six decodes, where 70 already worked, service
fell by 5.51 and 5.40 ms in opposite launch orders. The roughly 405 ms
queue at eight remained.

For [resident admission](../../python/lamport/planner.py#L157-L174), I
would show first-token delay separately from closed-loop throughput when a
workload mixes long generations and short arrivals. This run exercises a
resident cap with spare memory. It does not exercise the choice of offload
versus queueing in [#376](https://github.com/inferphysics/lamport/issues/376).
For future checks, record the resolved graph grids alongside the exported
flags. The same slot count can have different service costs.

## Checks and limits

* [Primary records](observations.sha256), including warm-ups and probes,
  cover 4,520 successes, 1,367,040 prompt tokens and 706,560 generated
  tokens. No preemptions, prefix hits, cached probe tokens, missed releases
  or coalesced ID events. First ID and first text coincided for all 160
  short requests. Send lag after the trigger had median 0.036, p95 0.056,
  maximum 0.095 ms. Every incumbent was within one ID of the trigger.
* The 20 processes used FlashAttention 2 and pageable host memory. Samples
  after batches ranged from 2,805 to 2,820 MHz and 32 to 42 °C. These are
  snapshots on a shared desktop. They cannot rule out brief interference.
  Each server returned zero after shutdown and recovered GPU memory under
  the [collector check](server.py). All 20 logs also reported forced
  EngineCore cleanup and one semaphore warning **during shutdown**.
  [Extracted flags](settings.jsonl). These warnings came after requests
  finished. I found no remaining engine processes or matching shared
  memory objects after the series.
* One small dense model, fixed lengths, aligned starts and a
  progress-triggered arrival. The trigger conditions on delivered IDs, so
  the arms need not have the same wall-clock age. This experiment measures
  a specific state of the queue. It cannot estimate how often that state
  occurs in production, establish an optimal slot count or predict the
  impact on a larger model.
