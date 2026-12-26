# 0022: An opt-in robust pick for the fleet solve, judged on missed targets

- **Status:** accepted, 2026-12-26. Issue #361.
- **Context:**
  - The outer fleet solve ([decision 0018](0018-heterogeneous-graph.md)) returns one plan, the best at the model's nominal step times. On a model with no published runs, those step times are off. Held-out-model median TPOT error is 7–34% on the shipped public calibrations (`calibrations/public/index.json`), and plans predicted within 10% of each other are ordered correctly only 71% of the time ([accuracy](../accuracy.md)).
  - #361 proposed two things. The first was a **bracket**: solve at the slow and fast corners of the calibrated parameter intervals and report the premium. Its kill gates were a premium usually above 30%, or coverage 10 points short. The second was a **regret pick**: draw shared scenarios and keep the plan with the smallest worst-case shortfall. Its kill gate was a cut in held-out mean regret below 20%, or the same choice as the point plan over 90% of the time.

## What the tests found

Both scripts are in `experiments/robust_fleet/`, on the public TPOT corpus. Every prediction comes from a fit that never saw the model (leave-one-model-out). The summaries hold no per-point measurements.

**The parameter bracket fails** (`coverage.py`, six vLLM machines):

| Bracket | Coverage of held-out points | Median width (slow ÷ fast) |
|---|---|---|
| Corners of the 95% parameter intervals | 100% | 15–42× |
| Joint 90% band (delta method on the fit's covariance) | 33–69% | 1.21–1.37× |
| Residual 90% band (other machines' held-out-model errors) | 85–100% on five machines, 46% on MI325X | 1.6–2.2× |

Parameter uncertainty explains little of the error on an unmeasured model. Most of the error comes from the model's own structure, so the corners are either useless or too narrow.

**The regret pick fails its regret gate but cuts missed targets** (`regret.py`). A decision is one model on one machine and engine (12 units, 32 model-machine clusters), at one prompt and output length and one of five TPOT targets (15–80 ms). The candidates are the measured configurations, and each is scored by measured output tokens per second per device within the target. A pick that misses the target counts as a full loss.

| Policy (484 decisions) | Mean regret | Missed TPOT target |
|---|---|---|
| Nominal (best predicted) | 17.2% | 14% |
| A fixed slow-down quantile, chosen without the held-out unit | 18.9% | 14% |
| Minimax shortfall over 5 scenarios | 17.7% | 1% |

Against nominal, the minimax pick cuts misses by 13.2 points (cluster-bootstrap 90% interval 8.9 to 18.1). Mean regret changes by +0.5 points (−4.4 to +5.3). Five scenarios do as well as 19 (17.7% against 18.2% mean regret, 1.2% misses for both).

## Decision

1. **The pick ships opt-in, as `pd --deployment-graph --robust-pick`, and is claimed only on missed targets.** It was proposed to cut mean regret by 20%, and it doesn't. The miss rate became the criterion only after the regret test. The policy itself is the one #361 specified, untuned: minimax shortfall over shared scenarios.
2. **Scenarios are a common factor on predicted TPOT.** The factors are the 5th, 27.5th, 50th, 72.5th and 95th percentiles of measured ÷ predicted on held-out models, pooled over every unit: ×0.76, ×0.91, ×1.01, ×1.12 and ×1.61 (`calibrations/public/robust.json`, written by `regret.py`). The factor is shared because the error on an unmeasured model is systematic rather than per configuration.
3. **Candidates are the nominal solve and one solve at `target ÷ k` per scenario.** A plan with a fixed layout and batch meets the target in scenario `k` when `k ≤ target ÷ its nominal TPOT`, its headroom. Its throughput scales by `1/k`, like every other plan's. So its shortfall in a scenario is `1 − value ÷ the best value among plans that meet the target there`, or 1 where it misses. Value is the rate, or `1 ÷ cost` at a target rate. The pick has the smallest worst-case shortfall.
4. **The report shows both plans.** It says whether the pick is the nominal plan, and the headroom and worst shortfall of each. With `--deployment`, the record is the pick's.
5. **Out of scope:**
   - TTFT, which has its own error (#360).
   - Uncalibrated machines: the scenarios come from calibrated public machines, and an uncalibrated machine's error is larger.
   - `--tail` and `--simulate`, which are refused with `--robust-pick` for now.
   - Errors the model has no parameter for, which no scenario can repair.

## Consequences

- A robust solve costs about four more outer solves: a scenario within 1% of nominal reuses the nominal solve.
- The test treats every configuration as slowed by the same factor. Real errors also vary by configuration (TP degree, concurrency), and the 1% residual misses come from that. A per-configuration error model would need disaggregated serving measurements, which the public corpus doesn't have.
- Building this surfaced a solver crash on near-parallel configurations (#384), fixed separately, because every scenario solve lands on a different TPOT target.
