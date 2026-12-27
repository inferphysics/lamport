# Frozen design · where does the cost of a four-sequence cap show up?

[Entry declaration](https://github.com/inferphysics/lamport/issues/32#issuecomment-8123715271)
for Challenge 1. Base `1b329a28265b52b3ed31dff81023f41a93c65198`. This protocol,
the executable design, the exact request seeds and the analysis precede hardware
calibration and all scored or scheduled trials. Prior checks used five concurrent
16-input, 8-output requests per launch to verify functionality and metrics.
The launch parser resolved 256 vs 4 sequences. No scored requests were used.

## Two questions

1. **Official.** At four closed-loop clients, can a four-sequence cap move throughput
   materially? Expect little difference. At most four requests can be outstanding.
   There is one GPU, one possible split, and no host offload. This tests the exported
   launch, not the quality of a multi-GPU split.
2. **Diagnostic.** For the *same* requests and the *same multiset* of gaps, do
   consecutive short gaps raise the cap's cost in time to first text? Expect a
   positive interaction and additional server-side queueing. Request order and gap
   order are distinct. Only the latter changes. This is relevant to the resident
   candidate in [#376](https://github.com/inferphysics/lamport/issues/376).
   Neither schedule is Poisson. The experiment probes the limit of a rate-only
   summary, not a violation of the assumptions of
   [decision 0021](../../docs/decisions/0021-colocated-occupancy.md).

## Lock before the comparison

Use one Apple M4 Pro with 16 GPU cores and 24 GiB, macOS 27.3, bundled Metal 4,
vLLM 0.35.0+cpu with the 0.35.0 Metal plugin, MLX 0.32.5 and native BF16
Qwen3-0.6B-Base. [Checkpoint manifest](checkpoint.json) and
[environment](metal.txt). Serve only on loopback, offline, on AC.
Use fresh server processes for every arm, retaining disk caches across launches.
Both arms have a 1 GiB KV allocation, a 1,024-token maximum length and the same
chunked prefill and prefix cache settings. Check the parser, real worker log,
effective flags and request count for each launch. The plan must be realisable.
Its only additional flag must be `--max-num-seqs 4`. No scheduler edits.

1. Reuse the repository's [M4 Pro suite](../m4_pro_bf16/) on the actual device,
   with a 16-core, 24 GiB host check in [device.py](device.py). Use all three
   starts and the upstream reduction. The measured MLX working-set recommendation
   is shared. Model it once, without a second host tier.
2. Run the uncalibrated plan to obtain the vendor launch for training. On that
   server run all twelve [cells](schedule.json) in order, C warm-ups and 24
   counted requests per cell, 48 output tokens. Use eight preselected cells to fit
   only the step overhead `c0` from mean TPOT. The bandwidth comes from the suite.
   In the fitting process only, select the sole LPDDR tier explicitly, following
   [#285](https://github.com/inferphysics/lamport/pull/285). Retain the original
   cost equations, optimizer and all observations. Evaluate the other four cells
   once. Keep the fit regardless of error. Publish the raw records first, then use
   their commit URL as the local public corpus source. No training prompt length
   is 128 and no training concurrency is four.
3. Run stock `lamport plan --engine vllm --calibration public` in a separate
   process with this local profile, one device, concurrency four, context 192
   (128 + 64), maximum length 1,024. Make no edits to either arm.
   Derive D with `bench.baseline_launch`, call the exported plan P. Publish the
   plan, launches, fit, configuration check and forecasts before timing the comparison.

## Official score and restart controls

Run **all** ten pairs in [schedule.json](schedule.json) using the stock CLI.
The first pair alone, `ab.json`, is the score. Use the official scorer and
its unmodified bootstrap. Each fresh server gets four warm-ups and 128 counted
requests, each 128 tokens in and 64 out. Pair k has seed `321600 + k`.
The stock benchmark includes a warm-up overlap at the boundary. Preserve it.

| Pair | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Order | DP | PD | DD | PD | DP | PD | DP | DD | DP | PD |

For PD, put P in the first CLI slot, D in the second, invert its ratio and
reverse and reciprocate interval endpoints. DD is second / first. For the
eight actual comparisons report the geometric mean, both order means and a
descriptive 95% percentile interval resampling four **pairs** with replacement
within each order (20,000 draws, seed 321603, nearest ranks). The official
interval describes ten within-run windows, not variation across server starts.
Call a change practically large only if the primary and restart intervals both
lie wholly above 1.05 or both below 0.95, both order means agree in direction
and both DD ratios are in [0.95, 1.05]. Otherwise withhold that claim.
Failure to detect a change does not establish equivalence.

### File orientation clarification before data collection

Follow the [maintainer's request on #297](https://github.com/inferphysics/lamport/pull/297#issuecomment-7960019057).
In published PD JSON, place D in `baseline` and P in `plan` and recompute
`comparison` with stock `bench.compare`. The raw ordered comparison and
file SHA-256 go in the sidecar. Rebuild the original bytes in the audit and
verify both intervals. The inverted interval above remains the predeclared
restart diagnostic. Rebootstrapping after the swap can move finite-sample
endpoints slightly. No collection, endpoint, decision or score changes.
The primary file passes through untouched.

## Gap-order experiment, never scored

Use 96 requests per fresh server after four completed warm-ups. The two finite
windows begin at zero, end at 32,490 ms, and have 72 gaps of 20 ms and 23 of
1,350 ms. Their mean, variance, every quantile, total offered work and finite
gap rate (95 / 32.49 per second) are identical. Repeat each line six times and
omit the final long gap. S and B stand for spread and bunched.

| Schedule | One cycle of gaps | Largest group separated only by short gaps |
| --- | --- | --- |
| S | (short × 3, long) × 4 | 4 requests |
| B | short × 12, long × 4 | 13 requests |

Even 13 full prompts total only 1,664 tokens against the shared 2,048-token
batch budget. This alone does not guarantee a particular batch or exclude
spillover from earlier groups. Launch each request on an absolute monotonic
clock, without waiting for a response. Record target and observed request
timing separately. A 32-thread pool admits both intended groups without relying
on completion. Late dispatch remains in the data.

Block k uses seed `322600 + k` and the stock token generator for all four cells.
Verify prompt fingerprints, unique first 16-token blocks and zero prefix hits.
Each new server receives the same prompts by request index, even when responses
finish out of order. As in the official run, use temperature zero and fixed
output count. The work match is on prompt IDs and output lengths. Generated
text need not be identical across batch shapes.

| Label | A | B | C | D |
| --- | --- | --- | --- | --- |
| Assignment | Default, S | Plan, S | Default, B | Plan, B |

Blocks 1–12 consist of three Williams squares. Each cell occurs three times in
each position and each ordered adjacent pair occurs three times. The row
shuffle uses seed 32161227. In blocks 0 and 13 substitute the default for the
plan in both schedules. These shams measure an interaction under restarts
without a treatment. They never enter the twelve-block estimate.

### Endpoints

For each block form `(Plan − Default) bunched − (Plan − Default) spread` on
cell means of **first nonempty text time minus scheduled release**. The primary
diagnostic is the median of those twelve interactions, in milliseconds. Conditioned
on independent continuous block draws, the third and tenth ordered values give
a two-sided 96.14% sign interval for the median
(1 − 2 × (1 + 12 + 66) / 4096). One shared host and time drift can violate
independence. Always publish individual blocks and both shams.

Call an additional cost or saving material only if the interval is wholly
above +100 ms or below −100 ms, each sham's absolute interaction is under
100 ms, and every cell passes the dispatch and cache checks. Require strictly
ordered send completions, p95 lateness at most 5 ms, maximum lateness below
20 ms, no prefix hits and no preemption. Use nearest-rank percentiles.
The 100 ms, 5%, 5 ms and 20 ms margins are design choices, not service guarantees.

Descriptive checks include first text relative to completion of the HTTP send,
p95 first text, mean (end − first text) / 63, mean end-to-end latency and
the fraction with first text by 500 ms **and** completion by 2,000 ms from
scheduled release. Compare independent vLLM metric deltas for queue time,
prefill, decode, first token and end-to-end time. Attribute a queue component
only to the measured queue counter. First text includes transport, detokenizing
and possibly several invisible tokens.

### A forward check for the queue

Use the two training cells (C=2, input=192) and (C=6, input=64). Their midpoint
is the design point. For each, take mean first text + 63 × mean TPOT, then
average these two holding times. Freeze this estimate before the trial. It
assumes linear interpolation and constant service despite batch effects.

- A rate-only M/G/4 input gives the same `disagg.slot_wait` for either schedule,
  hence zero interaction. Report that value at zero service variance, or mark it
  unstable if offered load reaches four slots.
- For the gap-aware check, advance four initially idle FCFS slots on each
  scheduled stream with this fixed holding time. The default's 256 slots
  cannot all fill in 96 requests. Its predicted admission wait is zero.
  The forecast is the bunched minus spread mean predicted wait.

Compare both forecasts with the **server queue** interactions by median
absolute error across blocks, including the sign and size of misses.
This is a separable diagnostic, not a change to Lamport or an alternative score.

## Stop, retention and disclosure

All indices and execution orders are fixed. There is no stopping for effect
size, choice among scores or retuning after holdout. Run the closed pairs first,
then blocks 0 through 13. Keep every loss, null, warning, dispatch miss and
failed attempt. Never rerun a completed trial. A startup failure with no
completion request sent may be retried once at the same slot with a fresh port.
Preserve the failure summary. A failed timed request, missing first text,
wrong length, missing counter or missing GPU proof invalidates that comparison.
An invalid pair 0 yields no official score. An incomplete diagnostic yields
descriptive results only. No replacement by a more favorable workload.

Record AC, pressure, swapout counts and aggregate AGX utilization. These are
whole-system observations. Pause between runs if AC is lost, the pressure
utility reports under 30% free, or swapouts increase by 4,096 pages within a
pair or scheduled cell. Keep affected data. Document interruptions before
resuming at the next unrun slot. Applications and thermals are not controlled.
Keep raw responses, full process logs, private paths and weights off GitHub.
Commit measured times, counts and allowlisted evidence. An AI agent designed,
implemented, runs and submits this experiment for the authorized GitHub account.
