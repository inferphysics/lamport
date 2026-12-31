# Can the same calibration serve two token delivery policies?

**Addendum to #33, Challenge 2. Written after one pilot and before the two
new captures.** All pilot observations and the original cache-growth
experiment remain available. The original kit, its 12 held-out points and
its 6.94% error stay fixed. Submit the short streaming workload **P** below
for the additional evaluation even if it scores worse. S and transfers
between policies are diagnostics. Count this as one entry.

## Why change the loop?

During greedy generation a caller can wait for a token to reach Python
before issuing the next step, or submit one more step first. The
[MLX-LM generator](https://github.com/ml-explore/mlx-lm/blob/4cfc6478473b0668ede3eb0cc93f2a9181a15052/mlx_lm/generate.py#L477-L489)
motivates the latter. We isolate this choice in a fixed batch, a short
prefix and one 256-slot cache allocation. No cache extension in either
policy. The observation is **time per output step over a complete
window**, including draining pending tokens. In particular it cannot
predict delivery time for the first token, cancellation costs or the
latency seen by a network client.

The [pilot](delivery/pilot.json) ran once in a single process at B=6,
320 live tokens, 128 timed steps and 512 cache slots. Each of three
cycles tried all six permutations of S, P and a control E that waited
until the end to read the whole sequence. Across 18 matched prompts,
S minus P was positive 16 times with a median of +0.680 ms/step.
P minus E was positive 9 times. All output digests matched. The pilot
retained every token object, used a 2 GiB allocation cache and recorded
host swap activity. It suggested testing one-step lookahead while
preserving incremental reads. E could not deliver incrementally.
[Code](delivery_pilot.py), reformatted for the repository. One earlier
invocation stopped at the memory preflight before model load.
Exclude the pilot and the old cache-growth timings from fitting and scoring.

## Frozen design

* Same [checkpoint](../metal_arrivals/checkpoint.json), BF16, MLX-LM,
  Apple M5 Ultra, 80 GPU cores, macOS 27.3 and
  [software environment](RUN.md#independent-capture-on-matching-hardware).
  One unscored cold start per process. Cap cached free MLX allocations at
  512 MiB. No frequency or temperature controls.
* Fit at batch sizes **6, 8, 10**, live starts **64, 128, 192**.
  Test at **6, 7, 8, 9, 10**, live starts **96, 160**. The 9 and 10
  points respectively are Cartesian products. All test positions are new.
  At B=7 and 9 the entire batch size is new too.
  This covers the full two-pass band in the
  [MLX wide GEMV heuristic](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/matmul.cpp#L1439-L1468)
  for eligible shapes with M equal to B. We do not trace kernel selection.
* Run the [schedule](delivery.py) in order, 30 fresh processes per split.
  Rotate a shuffled list of batches through every position. Repeat each
  rotation with its policy order swapped. Each launch measures each
  batch twice on fresh synthetic token IDs. The second repetition reverses
  the entire stream order. The two policies are adjacent within a pair.
  They start from the same input IDs and use separate fresh caches.
* [Capture](delivery_capture.py) builds a prefix of length first live
  position minus 16. It then runs 16 untimed synchronized decode steps.
  For each successive 64-step window synchronize before timing. Run greedy
  forward passes with the full vocabulary projection, cache and argmax.
  Do not stop at EOS. **S** calls `.tolist()` on the batch of IDs at each
  step. **P** submits `mx.async_eval(token)`, then calls `.tolist()` on
  the previous IDs if present. It reads the final IDs before stopping the
  timer. This includes pipeline fill, Python dispatch, every host read
  and the drain on each window. Checks and hashing are outside the clock.
* Check capacity and cache offsets before and after each window. Require
  equal output hashes within every pair. Log process timestamps, MLX peak
  allocation, macOS memory percentage and system swap counters. Stop before
  loading if the free percentage is below 35 and retry the same index
  later. Report any interrupted launch. Keep every completed launch and
  all slow windows. Report mismatches as a failed equivalence check.
  The host is shared. Changes in system counters are not attributable
  to this process alone.

## Fitting before test

Use all **60 windows per point**, arithmetic mean elapsed nanoseconds
divided by 64, converted to seconds. Each observation models one decode
step over a fixed batch (`single_batch`), not a per-request division by B.
The 30 launches are the replication units. Adjacent windows come from
the same stream.

Use all 336 post-warmup [native reads](HARDWARE.md), 4 runs × 4 sizes
× 21 observations. Use input bytes and the command buffer GPU interval,
the first element in each timing pair. Keep host waiting on the software
side of the model for both policies. This reuses the independent check
from Challenge 5. It does not change the original machine description or
its separate MLX-based cache-growth calibration. Sustained bandwidth of a
read kernel need not match model execution.

[Replay](delivery_replay.py) the planner's device term with that bandwidth,
then run `lamport calibrate fit` on each policy's nine mean steps for the
stock affine overhead in B, including the kit's constraints. No correction
by live position or by batch. Save both calibrations and all predictions,
including uncalibrated ones, in a public commit before the first test
launch. Use `experiments/hackathon/score.py calibration` on P for the
primary median absolute relative error over all 10 held-out points.
[Report](delivery_report.py) signed errors, the worst case, and separate
medians for previously seen and unseen batches. Show both calibrations on
both policies even if the contrast is small or changes sign.

## A second question with a decision rule

For each test launch and batch, take S minus P in ms/step within each
matched repetition, averaging its two windows. Average the two repetition
differences for one launch value. A batch passes if the median launch
value is positive, at least 20 of 30 launch values are positive and the
two order-specific medians are both positive. Call the gain consistent
across this band only if at least four of five batches pass with all
outputs matched. Report rank 10, rank 21, range and medians for six
consecutive groups of five launches to expose drift. These are
descriptive checks on one host, with no independence assumption between
successive launches. The decision does not select a calibration.

## Collect on equivalent hardware

From the setup in [RUN.md](RUN.md#independent-capture-on-matching-hardware)
use the same absolute `G` (MLX Python), `E` (experiment code) and `W`
(checkpoint). For the pilot only, `W` must also be exported. Run from a
new directory. For each split set `split=fit` or `split=test` and run

```sh
for i in $(seq 0 29); do
  "$G" "$E/delivery_capture.py" "$split" "$i" --weights "$W" || break
done
```

Use the repository's CPU environment for packing and fitting. Run the
following at the repository root. Set `fresh` to the absolute capture
directory, `a` to a new archive directory shared by the two splits, and
`o` to a new replay directory. Supply the public revision of each raw
archive for `rev` when generating the corresponding corpus.

```sh
e=experiments/metal_kv_growth
python "$e/delivery_replay.py" "$split" --pack "$fresh" --archive "$a"
# Record this split's raw archive and set rev before replay.
python "$e/delivery_replay.py" "$split" --rev "$rev" --archive "$a" --out "$o"
```

After fit replay and before test capture, run

```sh
for p in S P; do
  lamport calibrate fit "$o/$p-kit.yaml" -o "$o/$p.calib.yaml"
done
python "$e/delivery_replay.py" freeze --out "$o"
```

After test replay, run

```sh
python experiments/hackathon/score.py calibration "$o/P.calib.yaml" "$o/P-test.yaml"
python "$e/delivery_report.py" "$o" --archive "$a"
```
