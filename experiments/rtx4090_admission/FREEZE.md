# Calibration and forecasts fixed before the comparison

* [Workloads and protocol](https://github.com/strongkeep-debug/lamport/commit/eb1d5239d1b51f2b6fabb728ce183ea689cae10c).
  [Estimator and control tests](https://github.com/strongkeep-debug/lamport/commit/2d527af5b67c13ce61962293fd25f914315a0088).
* [Data revision](https://github.com/strongkeep-debug/lamport/commit/37a93d2aa5b6a2e178de69f258cc54f8d93a365f).
  Nine runs on the same default server, December 28, 2026,
  09:38–09:39 UTC. 342 requests including 57 warm-ups. The counted 285 had
  no errors or short outputs. Counters showed no preemptions or prefix hits.
  See [training.jsonl](training.jsonl) and [training-host.json](training-host.json).
* The only other engine starts before the fit were compatibility checks.
  In addition to the initial API check in the protocol, an instrument check
  after writing the collector tested 79/24 at C=2 and a three-stream trigger
  at 46 IDs, with and without an arrival. These checked plumbing only.
  Neither used a scored shape or a plan server.

## Fit

The [corpus](corpus.yaml) links to one run per line. The public fitter calls
each URL a source. These are nine shapes measured on **one host**, so treat
its uncertainty estimates as conditional. The [leave-one-run-out fit](fit.json)
reports median absolute relative error of 17.47% before and 2.82% after,
with 9.06% worst held-out error after calibration. No points were dropped.
Effective bandwidth was 0.7475 of nominal. This includes software costs.
It is not a measurement of peak GDDR bandwidth.

[Local calibration](calibrations/public/rtx4090-admission.vllm.calib.yaml),
SHA-256 `4ad0f754a3f98939b96df8952dcac622e3ee5f27870c13b5df48f9ef759f458a`.
The stock file header is boilerplate. These are our own published measurements.
There is no local accuracy index, hence the CLI's "no measured accuracy
recorded" message. The calibration digest in [plan.json](plan.json)
identifies what the planner loaded.

## What changes

The [calibrated export](plan.vllm.json) has exactly the same arguments as
[the uncalibrated export](uncalibrated.vllm.json). The only flag difference
from the default is `--max-num-seqs 8`. This comparison cannot establish a
serving benefit from calibration. Both launches use less of the card than
the planner's memory budget. The measured training server reported room for
51,712 KV tokens. Even 9 × 1,024 tokens would be well below that. Check the
measured capacity again on each run.

## Predictions to check

The stock planner reports 3.526 ms/token at the 1,024-token sizing context.
Use [step.json](step.json), 2.473755 ms/token at context 160, for the short
arrival calculation in [the protocol](PROTOCOL.md). With eight streams,
the first-slot rule gives 395.80 ms of queue time early and 118.74 ms late.
With one early finisher at the same total output, the rule gives 118.74 ms
even at the early trigger. The mean-length rule still predicts 395.80 ms.
Both predict zero below capacity. See [predictions.json](predictions.json).

These guesses assume aligned progress, a constant step time and no
preemptions. Neither rule is fitted to observed wait times. No server
performance result outside the training runs appears in the fit.
