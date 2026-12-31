# Four callers, sixteen choices on one M5 Ultra

**Challenge 1** · [Registration](https://github.com/inferphysics/lamport/issues/32#issuecomment-8257009067) · [Protocol](PROTOCOL.md) · [Replay on CPU](RUN.md) · [Official A/B](ab.json) · [Export](plan.json) · [Machine](machines/m5-ultra-80.yaml)

An editor requests four rewrites of each of four passages. Should the
operator plan for four or sixteen? I measured the stock single-output
benchmark first and then changed how the same number of candidates arrived.

**Keep room for the live choices when you need the whole set.** In the
stock test R scored **1.121×** but its eight-pair geometric mean was
**0.997×**. In four-call bursts, the four-slot plan barely moved the
mean time to a full set per prompt. It did change **which prompt waited**.
The first of four sets finished about a second sooner, the last about a
second later. Exporting for sixteen removed that last delay. This last
observation is a [separately recorded follow-up](EXPLORATION.md).

**What if four slots are all you have?** In a [new test](ORDER-RESULTS.md)
every choice used a separate call. When people wanted two answers
to compare, sending two per person in turn took 1.08 s for the mean caller
versus 1.40 s sending one per person. The last caller still waited
about 1.4 s either way. For a single preview send one each, and for
complete sets send four together. The [prediction](ORDER.md) survived
all twelve blocks on R. On the default and sixteen-slot exports,
all six ordering differences stayed below 100 ms in magnitude.
These are fixed-length bursts. Generated answers could differ even
with matched seeds. The original results below are unchanged.

**What if you cannot ask how many they need?** The next
[forecast](DECISION.md) put the cost of guessing at 695 ms under a
simple randomized order and 634 ms under a new one. We measured a
[60 ms reduction](DECISION-RESULTS.md) in worst extra mean wait on R.
People wanting just one answer gained 234 ms, people wanting two lost
227 ms. There was little change in time to finish all sixteen.

## What Lamport actually changed

One resident, tensor-parallel size one, Qwen3-0.6B-Base with BF16 weights and
KV. vLLM 0.35.0 and vLLM Metal 0.35.0 ran MLX 0.32.5 on the 80-core Apple
M5 Ultra GPU, macOS 27.3 (26C62), 96 GiB unified memory. Both the API and
client ran on the host over loopback. The macOS core wheel has a `+cpu`
suffix. The server logs record the MLX GPU device, BF16 and the native
Metal paged-attention kernels. See the [settings](backend.json) and
[first pair checks](proof/stock-00.json).

| Server | Export | Planner concurrency | Effective `max_num_seqs` |
|:--|:--|--:|--:|
| D | [Lamport baseline derived from R](default.vllm.json) | — | 1,024 |
| R | [One slot per caller](plan.vllm.json) | 4 | 4 |
| S | [One slot per candidate](sequences.vllm.json) | 16 | 16 |

The sequence cap is the only differing launch argument. A cap is an upper
bound. D never needs 1,024 live sequences here. All used a 2,048-token
model limit, chunked prefill, prefix caching, FCFS, a 1 GiB KV budget and
8,192 batched tokens. D is the engine default **under these common
constraints**. S only appears in the separate diagnostic.

The [initial attempt](excluded/preflight.json) exposed a trap. With a
1,024-token maximum, R also changes the automatic batched-token budget
from 8,192 to 4,096. I excluded the entire default-only training pass,
[amended the protocol](https://github.com/yonabeya/lamport/commit/9576933f772df2d4b717b3df1630e072f2a23002)
before fitting or comparing, and collected all twelve cells again. Increasing
the maximum length to 2,048 equalised the budgets. The actual prompts and
output lengths stayed fixed.

## Stock A/B and the restart check

The [first valid pair](https://github.com/yonabeya/lamport/commit/56264e5e913ebcc24de555cc8f93636241f84bfd)
is the official result. Four closed-loop clients, 128 input and 64 output
tokens, temperature zero, 96 measured requests after four warm-ups per arm.
Both arms used seed 76100. No change to `lamport bench ab` or its scorer.

| Metric | D | R | R/D [stock 95% interval] |
|:--|--:|--:|--:|
| Output tokens/s | 674.14 | 755.38 | **1.121 [1.013, 1.238]** |
| Mean time per output token (ms) | 5.511 | 4.906 | 0.890 [0.858, 0.925] |
| Median time to first token (ms) | 29.975 | 28.278 | 0.943 [0.843, 1.010] |
| p99 time to first token (ms) | 48.935 | 43.595 | 0.891 [0.788, 0.980] |

The stock throughput interval resamples [ten time windows within
each run](../../python/lamport/bench.py#L294-L311). It says little about
the next two server launches. The same protocol fixed nine more pairs
with fresh servers. In the raw files the fields `baseline` and `plan`
always mean *first* and *second* in time. The last column below consistently
places R in the numerator, except for DD.

| Pair | Order | First tok/s | Second tok/s | R/D or second/first for DD |
|--:|:--:|--:|--:|--:|
| 00 | DR | 674.1 | 755.4 | 1.1205 |
| 01 | RD | 646.0 | 643.3 | 1.0043 |
| 02 | DD | 620.2 | 662.6 | 1.0684 |
| 03 | DR | 658.0 | 677.3 | 1.0294 |
| 04 | RD | 631.5 | 647.3 | 0.9755 |
| 05 | RD | 678.7 | 672.3 | 1.0094 |
| 06 | DR | 767.9 | 708.5 | 0.9226 |
| 07 | DD | 731.6 | 677.5 | 0.9260 |
| 08 | DR | 771.0 | 685.2 | 0.8887 |
| 09 | RD | 693.7 | 664.0 | 1.0448 |

R won five of eight. Geometric mean R/D **0.99712**, with **0.98616**
when D started first and **1.00819** when R started first. Omitting one
active pair at a time gives 0.98064–1.01364. The first comparison gave the
largest R/D. Even two identical configurations moved by about 7% between
starts in each direction. I would not budget for a throughput gain here.
These few pairs also cannot establish equivalence.

## What happens when every caller wants four outputs?

vLLM [creates a child per choice](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/async_llm.py#L565-L590).
In this version the [running limit](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L148-L157)
is in sequences. A client pool sized to HTTP requests can understate demand.

Each wave starts four 128-token prompts together. Each alternative must emit
64 tokens at temperature 0.8. G1, G2 and G4 send four calls, each asking
for one, two or four alternatives. U4 sends sixteen one-output calls.
Each of its four copies of a prompt matches G4's IDs and [child seed](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/parallel_sampling.py#L74-L92).
Connections open before a common barrier. A new salt isolates each wave.
The engine can reuse prefixes within it.

For one prompt the **first** alternative is the earliest completed choice.
The **last** is the moment its full set is ready. Both measure elapsed time
from the wave's release to a streamed length finish. Time to the first
*token* is a separate quantity. For each shape average four prompts × four
measured waves per launch. Subtract launches in the same block and report
the median of twelve paired differences. Brackets for this experiment give
the third and tenth ordered values, descriptive spread only. All six launch
orders occur once per half. Blocks 0 and 13 run D under every label.

### My primary prediction failed

I expected four slots to delay a caller's last alternative, on average.
**G4 last R−D was −36.12 ms [−61.60, −4.28]**. Changing to sixteen slots
gave **S−R +14.13 ms [−7.48, +59.67]**. Neither is a persuasive improvement
at this scale. The two DDD shams gave R−D +42.61 and +55.52 ms, S−R −55.66
and −71.59 ms. Those are real restart differences with identical settings.
Two controls cannot estimate the full noise distribution.

| Paired R−D (ms) | First completed choice per prompt | All choices per prompt | Engine queue per child |
|:--|--:|--:|--:|
| G1 · 4 × 1 | −28.93 | −28.93 | <0.01 magnitude |
| G2 · 4 × 2 | −35.20 | −32.16 | +340.20 |
| G4 · 4 × 4 | −45.23 | −36.12 | +1,036.60 |
| U4 · 16 × 1 | −833.64 | +787.44 | +1,026.85 |

The queueing was measurable. The median G4 queue was 0.02 ms per child
on D, 1,036.62 ms on R and 0.02 ms on S. The mean time to the first
**token** per child rose too, by 988.74 ms for R−D. How can that coexist
with almost unchanged completion time averaged over prompts?

![Empirical distributions. D and S deliver nearly all prompt sets around 1.8 seconds. R produces four steps. Splitting the calls spreads alternatives within each prompt.](finishes.svg)

### Look at the finish order

With R and G4, four choices of one prompt tend to finish close together,
but the four prompts finish in succession. Early and late completions
offset one another in the mean. On R, splitting each prompt into four
calls spreads completions **within** a prompt instead. A caller can often
preview an alternative earlier even while waiting longer for the rest.

| Launch medians (ms) | First full set in wave | Mean of four full sets | Last full set in wave | Within-prompt last minus first |
|:--|--:|--:|--:|--:|
| D · G4 | 1,777.81 | 1,777.97 | 1,778.11 | 0.03 |
| R · G4 | 702.59 | 1,742.82 | 2,766.72 | 9.51 |
| S · G4 | 1,761.74 | 1,761.91 | 1,762.05 | 0.03 |
| R · U4 | 2,150.06 | 2,546.87 | 2,750.98 | 1,601.71 |

Each cell is the median of twelve launch means. Paired differences use
the opposite order of operations, subtracting before taking the median.
The figure pools the 192 prompt clocks per curve to show timing structure.
They share waves and servers.

I saw the pattern in [block 2](waves/02-R.json), repetition 1. Before
collecting blocks 5–12 I [wrote down four directional checks](https://github.com/yonabeya/lamport/commit/5fac3322065a7a4aebf158bee66a90912f09042b).
All four held in **each** of those later eight blocks. These checks are
exploratory. They do not replace the G4 mean or contribute to the score.

| Paired difference (ms) | Blocks 1–12 | Later 5–12 | DDD blocks 0, 13 |
|:--|--:|--:|--:|
| G4 first full set, R−D | −1,077.89 | −1,084.96 | +42.57, +55.54 |
| G4 last full set, R−D | +1,006.74 | +1,006.74 | +42.65, +55.51 |
| G4 last full set, S−R | −1,006.41 | −1,006.41 | −55.71, −71.57 |
| R within-prompt span, U4−G4 | +1,592.60 | +1,600.00 | +0.54, +0.51 |
| G1 last full set, R−D (control) | −28.94 | −23.54 | +23.69, −2.14 |
| R last full set, U4−G4 (control) | −9.72 | −9.72 | +3.66, −47.15 |

<details>
<summary>Every G4 block, differences in milliseconds</summary>

Links open the nominal R launch. [All launches](waves/) contain the
corresponding D and S records. Orders are nominal in the DDD controls.

| Block | Order | Mean full set R−D | Mean full set S−R | Last full set R−D |
|--:|:--:|--:|--:|--:|
| [0](waves/00-R.json) | DRS (DDD) | 42.61 | -55.66 | 42.65 |
| [1](waves/01-R.json) | RSD | -42.06 | 59.67 | 965.93 |
| [2](waves/02-R.json) | DSR | 70.54 | -107.81 | 1128.48 |
| [3](waves/03-R.json) | SRD | -92.23 | 109.37 | 941.61 |
| [4](waves/04-R.json) | DRS | -6.63 | -7.35 | 1047.64 |
| [5](waves/05-R.json) | RDS | -61.60 | 10.01 | 966.32 |
| [6](waves/06-R.json) | SDR | -58.62 | 57.89 | 990.28 |
| [7](waves/07-R.json) | SRD | -15.48 | 29.31 | 1004.32 |
| [8](waves/08-R.json) | RDS | -4.28 | 0.64 | 1009.17 |
| [9](waves/09-R.json) | DRS | -43.67 | 59.83 | 1012.33 |
| [10](waves/10-R.json) | SDR | 17.26 | -7.48 | 1043.37 |
| [11](waves/11-R.json) | DSR | -100.03 | 18.26 | 918.23 |
| [12](waves/12-R.json) | RSD | -30.19 | -37.32 | 1017.14 |
| [13](waves/13-R.json) | SDR (DDD) | 55.52 | -71.59 | 55.51 |

</details>

### Cache, release and sampling checks

* Both G4 and U4 generate 1,024 output tokens per wave. API usage
  counts 512 prompt tokens for four grouped calls and 2,048 for sixteen
  individual calls. The engine counted 2,048 per wave for **both**. Each
  arm recorded 64,512 prefix hits over 98,304 queried tokens in each of
  G4 and U4. There were zero preemptions in the measured waves.
* In active blocks the last client write returned within 0.32 ms of
  release for every measured G4 wave and 4.75 ms for U4. The queue and
  first-token shifts are consistent with the cap binding. These counters
  and client timestamps do not uniquely identify engine scheduling order.
  Connection count, client concurrency and API overhead also change in U4.
* Matched seeds did not guarantee identical completions. G4/U4 token
  fingerprints agreed on 708/768 D, 423/768 R, 721/768 S and 357/384 sham
  children. The same intended sampling workload can generate different
  IDs. Treat U4 as a diagnostic for how calls are grouped, with no claim
  of interchangeable outputs.

## Calibration and limits

* I reused the [M4 Pro timing suite](../m4_pro_bf16/) from
  [#371](https://github.com/inferphysics/lamport/pull/371) for
  [three](device-0.json) [different](device-1.json) [orders](device-2.json)
  on this machine. The reducer gave 764.7 GB/s of logical input reads
  and 104.78 TFLOP/s on the best dense BF16 case. These are measured
  kernel rates. The memory budget for the machine file is Metal's
  recommended working set. The server's KV allocation is smaller.
* Eight [default-only cells](corpus.json), concurrencies {1, 3, 6, 12} × input
  lengths {64, 192}, output length 48, fit a single [constant
  overhead](calibrations/public/m5-ultra-80.vllm.calib.yaml) of 3.200 ms.
  [Four checks](heldout.json) at concurrencies {2, 8} reduced median absolute
  relative TPOT error from 53.59% to 6.82%. These are interleaved cells on
  one server. Concurrency 4 or 16 and input length 128 never entered the
  fit. R's step estimate at context 192 is 5.034 ms, compared with 4.906 ms
  in the first planned arm. The CLI workload starts at 128 tokens and grows.
  Planner estimates of steady decode omit much of the HTTP wave.
* [#285](https://github.com/inferphysics/lamport/pull/285) and
  [#430](https://github.com/inferphysics/lamport/pull/430) informed the
  single-tier LPDDR selection. The [fitter](choice_fit.py) scopes this
  adaptation to `public._fast_tier` while constructing the calibration.
  No changes to the planner, exporter, runner or scoring code. I reused
  #430's checkpoint manifest, API configuration resolver, summary checks
  and restart design. [Prompt length](https://github.com/inferphysics/lamport/pull/370),
  [cache reuse](https://github.com/inferphysics/lamport/pull/406),
  [arrival spacing](../metal_arrivals/) and
  [an extra request](https://github.com/inferphysics/lamport/pull/459)
  are complementary tests. This one varies choices **inside** four calls
  and compares the same candidates split across calls.
* The stock runner uses greedy sampling and closed-loop clients. The
  separate client uses seeded sampling and one burst at a time. Compare
  arms **within** each experiment. Neither measures quality or load from
  long, heterogeneous production requests. No SLA follows from these traces.
* The additional client completed 5,880 HTTP calls and 9,240 child sequences
  over 42 server starts, including warm-ups. No retries, missing records or
  post-hoc removals. In the 63 retained server starts across training, stock
  and waves, each log recorded failure to raise a file limit of 2,048, a
  default generation limit override (the requests supplied explicit lengths)
  and two shutdown warnings about terminating the remaining engine process
  **after** all responses. Local stderr also noted duplicate FFmpeg classes,
  unavailable Triton and Gloo falling back to loopback. No HTTP or logged
  server error occurred in these runs.
* This was a shared, unpinned host. System-wide swap-out counters moved
  in stock pairs 01, 04 and 05 and wave launches 00-D, 01-R and 10-R.
  The source of that activity is unknown. As a sensitivity check only,
  keeping the five active stock pairs and ten active wave blocks without
  movement gives 0.99762× stock and G4 per-prompt last R−D −36.93 ms,
  S−R +14.13 ms. All results above use the complete data.

The [protocol](https://github.com/yonabeya/lamport/commit/a7cde8b039608843f0a3ecca4d2e52192e3d4131),
[training](https://github.com/yonabeya/lamport/commit/8f796774fba5c370a86c1690d64f67302b117b02),
[frozen plans](https://github.com/yonabeya/lamport/commit/f7bdd67e111652c9b350263a451bcf5abe1f9211),
[wave collector](https://github.com/yonabeya/lamport/commit/3f3eab72aed1dd11d54d7d1cef07c8a1204615de)
and [restart archive](https://github.com/yonabeya/lamport/commit/99451e7f59ee82ffe6ae8862ca0ea0103437e5ab)
record the sequence of decisions. See [RUN.md](RUN.md) for the exact
commands and record layout. OpenAI Codex designed, executed, analysed,
wrote and submitted this entry with @yonabeya's authorisation.
