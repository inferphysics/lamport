# A short request reaches a busy decoder

[Challenge 1 registration](https://github.com/inferphysics/lamport/issues/32#issuecomment-8144620790).
This design precedes calibration and evaluation. A compatibility check on one
default server tested authentication, metric availability, 93/23 token counts
and the stock client at 73/19. Those requests stay out of all results.

## Question and prediction

Eight busy streams can be a good match for eight closed-loop clients. What
happens when a short request arrives during decode? We expect a step in wait
when the last slot fills. At saturation, moving just one completion earlier
should reduce that step **at the same number of active requests and the same
total scheduled output**. This tests what information an admission model for
[#376](https://github.com/inferphysics/lamport/issues/376) might need. No
offloading or memory pressure is required to create the queue in this test.

## Fix before measurement

* Lamport [0dde64e14a](https://github.com/inferphysics/lamport/tree/0dde64e14a047a09db50c14a8dd5f6b3499b442a).
  Single desktop 4090, WSL2, vLLM 0.36.0, local
  [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd),
  BF16 weights and KV, one replica, tensor parallel 1, context and maximum
  model length 1024. Plan for C=8. The context is a sizing input. Report actual
  lengths separately. Use the guest's memory from detection with the physical
  card and topology. The uncalibrated plan sets `--max-num-seqs 8`.
* Calibrate effective bandwidth alone on a separate default server. Cross three
  prompt/output shapes (160/64, 672/96, 320/160) with C=3,6,10. Order, seeds
  and sample counts are in [design.py](design.py). Use exactly the nine mean
  times per subsequent token. Report leave-one-run-out error. No threshold,
  model switch or refit based on evaluation. Also predict a decode step at
  context 128+32 for the eight-stream residual-time check below, before scoring.
* Use the resulting local public-format calibration and stock plan export.
  Stop for a protocol revision if the plan does not yield just the expected
  cap relative to `bench.baseline_launch`. Keep stock defaults for scheduling
  otherwise. Both arms have a common memory fraction of 0.32 for desktop
  headroom, identical metrics and log options, loopback only and a fresh
  authentication key. Check KV capacity and preemptions. Reuse disk caches.
  Start a **new process and empty request cache** for each arm.
* Publish training records and the frozen plan before evaluation. Include
  the command line, package versions and the actual request timing records.
  The unit of replication is a pair of launches on this machine.

## Official comparison first on each launch

D = default, P = plan. Run **DP PD DD PD DP PD DP DD DP PD** in that order.
Each pair gets a different seed. Both arms see the same synthetic prompts,
request lengths and trial order. DD uses the second default as numerator.
Each launch begins with unmodified `bench.requests_from` and `bench.measure`
at eight clients, 512 input and 128 output, 8 warm-up plus 96 measured.
Use `bench.compare` with its default seed and the normal D denominator even
on PD. A thin process wrapper permits authentication, reverse order, checking
server counters and keeping the server for the probes.

* Score **pair 1** with `score.py bench ab.json`, including a loss or a tie.
  Report all ten ratios, stock intervals and warnings. The stock throughput
  interval resamples ten time windows per arm. It cannot see restart effects.
* Separately report the geometric mean ratio across eight real pairs, by
  order too. For a descriptive 95% interval resample whole pairs within
  order, enumerating all 4^4 × 4^4 ordered bootstrap draws with replacement.
  Use linear-interpolated percentiles. Report both DD results separately.
  Small sample, one shared host, possible drift and serial dependence.

## Secondary test after the scored workload

Start N long requests together, each with 128 input tokens. Use one stream
per connection. Issue one 64/16 request when **all** have delivered at least
the specified number of output token IDs to the client. Record the actual
send time and how many were still streaming. The no-arrival control marks
the same threshold and lets the batch finish undisturbed.

| N | Generated lengths | Trigger | Total output before adding the short request |
|---:|---|---:|---:|
| 6 | 6 × 192 | 32 and 144 | 1152 |
| 7 | 7 × 192 | 32 and 144 | 1344 |
| 8 | 8 × 192 | 32 and 144 | 1536 |
| 7 | 84 + 6 × 210 | 32 | 1344 |
| 8 | 80 + 7 × 208 | 32 | 1536 |

Each of the eight cells gets a matched pair of trials with and without
the newcomer. Rotate cells across launch pairs, and alternate which trial
runs first. Fresh random prompt IDs for every request within a launch
avoid shared prefixes. Hold prompt IDs fixed across D and P. Rotate which
client finishes early. Audit observed generated lengths, cached tokens,
counter deltas, trigger-to-send lag and progress at send. Preserve unusual
observations and give counts. An ID may produce no text. Time to first text
is measured by the client. Record first ID and server queue time separately.

### Estimands

1. Main diagnostic, in ms. In each launch pair compute P minus D for the
   short request's time to first text. Take the eight-stream minus seven-stream
   difference of those costs at trigger 32 with equal lengths. Do the same
   for server queue time. Repeat at trigger 144 and with staggered lengths.
   Six streams provide an extra below-cap check.
2. Mechanism. At eight streams, how much of the early added wait disappears
   with staggered lengths? Compare against the late equal-length case.
   For each of the three saturated cells predict queue time in advance as
   (minimum output length − trigger) × the same calibrated step time. Predict
   zero with spare capacity. Compare absolute errors to predicting zero and
   to a rule using **mean** remaining length instead of the minimum.
   These are simple probes of queueing, separate from Lamport's predictions.
   Also compare queue time to time from send to first observed incumbent last
   ID, clipped at zero. This last check requires observing the completion.
3. Incumbent cost. Within a launch and cell subtract the no-arrival trial
   from the arrival trial for the time from trigger to last incumbent ID and
   for the worst gap between successive ID-bearing events ending after the
   trigger. Contrast these differences across arms. Report newcomer finish
   time too. No composite score or service deadline.

Report medians of within-pair contrasts, their signs and ranges. Show DD
contrasts separately and expose individual pairs. Check both launch orders.
This measures the response to a progress-triggered intervention. A natural
arrival process and a production service may behave differently.

## Failure policy

Start only on a quiet card with memory headroom. Defer when busy. Pause for
resource or health alarms. A client or engine failure, wrong lengths, missing
measurement or a failed integrity check invalidates the pair. Archive and
disclose any partial observations, correct the fault and repeat that pair
from its first arm with unchanged seeds. Do not repeat on the basis of
timings, cache behavior, clock changes, preemptions or poor separation.
If an arrival misses its intended window, keep it in the main analysis and
flag it. Report a sensitivity check excluding misses if any occur.
