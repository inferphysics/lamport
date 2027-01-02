# Can a sequence cap change how many prompts fit?

This is the decision rule for the 250 W admission experiment. It was recorded locally. The [earlier public protocol](https://github.com/AutoclickerI/lamport/blob/cd4e4e72c102b8bc5ba8fb0db5b68275f6f2ef65/experiments/rtx3090_slots/PROTOCOL.md) describes a different 350 W device and input. That pilot and a separate replication on another 250 W card had no completed throughput pair when this study started. No results from those devices enter the score, workload selection or controls here.

## Capacity first

Sixteen clients each wait for a completion before sending their next request. They can never offer a seventeenth simultaneous request. D uses Lamport's engine default. P adds only the planner's cap of 16 simultaneous sequences. The cap could change graph capture and the memory available to store keys and values.

Start new engines for D then P, then P then D. Use planning context 1,024 and check readiness with two eight-token generations each time. Ignore pilot performance. Require the reported token capacity to equal 64 times the extended block count. Denote the largest observed default block count by d, and the smallest plan block count by p.

Reserve one block per client for output and an extra block per client for uncertainty. Fix output at 64 tokens. Choose the largest whole-block total length at most 6,144 tokens that fits with the reserve. If the 16 prompts alone do not exceed d, use total length 4,096 and classify the boundary as untested.

| Quantity | Calculation from the four starts |
|---|---|
| Total blocks per client | min(96, floor((1,472 − 16) / 16)) = 91 |
| Input and output | 90 × 64 = 5,760 input and 64 output |
| All prompts together | 1,440 blocks, above 1,400 |
| All sequences including outputs | 1,456 blocks, 16 below 1,472 |
| Common-budget control | min(1,400, 1,472) − 16 = 1,384 blocks |

These calculations assume simultaneous distinct prompts with no prefix sharing. Clients can finish as the engine admits later requests. Arithmetic alone cannot establish overlap.

## Fresh launches

Use the same model snapshot, server options, warm on-disk compilation cache and synthetic token generator in both arms. Start a fresh engine per arm. Run 96 requests with 16 closed-loop clients. The official client discards the first 16 by index. Their execution may overlap counted work. The two arms use the same seed. Always divide P by D regardless of launch order. In DD divide the second default by the first.

| Purpose | Order | Seeds |
|---|---|---|
| Primary, then repeats | DP, PD, PD, DP | 320301 to 320304 |
| Restart control | DD | 320305 |
| Short input, 512 tokens | DP, PD | 320311, 320312 |
| Same block budget | DP, PD | 320321, 320322 |
| Reserved confirmation | PD, DP | 320401, 320402 |

Use the first complete valid DP pair for seed 320301 as the primary score. Preserve every complete result, including an unfavorable or noisy one. Discard a partial pair in full after interruption and restart both arms with the same seed. In the common-budget experiment require the effective block count to match the requested count in both arms. Mark an ignored override unsupported. Freeze the analysis before the last two pairs.

## Clocks and interruptions

Use one GPU with no other client, the same two physical CPU cores for both arms, and low scheduling priority. Check GPU ownership and limits throughout, including startup. Stop on a foreign client, a change of power limit or identity, a load of at least 19.85 cores on the 24-core host, a monitor failure, or a 1,500-second timeout. Poll around every 400 ms. Yield if competing time on either selected core exceeds 75% in any interval or 25% averaged over five consecutive intervals. Competing time includes normal-priority user, interrupt and steal time. It misses other low-priority work and cannot attribute all system time.

Record the outer clock boundaries of the entire official client call, including prompt generation and warm-up. Include intervals straddling those boundaries. Require consecutive interval numbers spanning the call with no gap over one second. Mark a comparison noisy if either core has mean competing time above 9%, a 12-interval mean above 14%, or an absolute difference between arm means above five percentage points. Preserve that result.

## Interpreting the measurements

Report the official 95% throughput interval from the primary pair. It resamples within-run windows. Use all four initial ratios and their geometric means by order to check variability between starts. Show the last two separately. Require all of the following to claim a stable direction.

* The primary interval excludes one and the restart-control interval includes it.
* Both orders, both confirmation pairs and all four initial comparisons agree in direction.
* In each order the magnitude of the mean log ratio exceeds the magnitude of the sham log ratio.
* All of those comparisons passed the timing checks.

One restart control cannot characterize the distribution of noise. An inconclusive result is informative.

For the admission hypothesis require a recorded 16 running requests and 16 overlapping client streams after the first token under P, a lower peak under D with waiting or preemption, and loss of the overlap advantage under the common budget. Check the actual block counts, prefix hits, all 96 HTTP completions, and monotone counters with gaps at most two seconds. Report missing evidence explicitly. Polling gives a lower bound on peaks. The last poll can precede completion. Neither the client clock nor the gauges reveal the allocation time of each individual request.

## Correction after the first two pairs

The original memory check rejected 320302. It applied an interval rule to an instantaneous reading. In both launches, the monitor recorded a poll after the client returned. The planned engine showed 0 MiB at a timestamp 322 ms past return, the default 3 MiB at 240 ms. Their preceding polls showed 21,735 and 21,727 MiB. See [device intervals](observations/320302-device.tsv) and [client durations](observations/320302.json). The timestamps are taken just after reading the driver. They cannot establish the exact instant at which an allocation was released.

Before scoring that pair, I recorded the following correction. Preserve the original verdict and keep the completed run. Check CPU pressure on both straddling intervals. Check every memory reading with a right timestamp inside the call, including the first, and require at least 12 fully enclosed intervals. Retain the later reading and print the original verdict for each arm. Apply both checks to all pairs. Neither a directional throughput claim nor a causal claim can be obtained by dropping the original failure. The separate overlap result under the corrected rule is descriptive. Earlier measurement errors and interrupted attempts remain in the attempt ledger.
