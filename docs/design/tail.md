# Planning to P99 targets

`lamport pd --tail` treats the TTFT and TPOT targets as **P99 targets**. It accepts a layout at a request rate only on simulated evidence that both P99s meet them, with a stated confidence.

`lamport pd` alone plans to mean targets with an analytic queue (M/G/1 on prefill). Means hide the tail. In the example below:
- A colocated layout meets an 8 ms mean TPOT at 126 req/s, but its P99 TPOT misses 8 ms above 15 req/s: prefill chunks interleave with decodes.
- Planning to the mean would pick that layout at roughly 8× the rate its tail allows.


**Calibration.** `--calibration FILE|public` calibrates every cost model the command builds; the output says whether the model is calibrated ([public calibration](public-calibration.md)).

## Method

1. **Screen.**
   - The analytic sizer finds every colocated and disaggregated layout on the machine.
   - In order of analytic rate, the first `--candidates` of each kind that pass at their floor rate go on (#340). The floor rate is the lowest rate the bisection tries (1.5 times the analytic rate over 2^12), where queues are empty, so a P99 there is the layout's own latency: its longest prompts' prefill, the hand-off and its steps. A layout rejected there certifies at zero at any rate, so skipping it loses nothing. The result's `method.skipped_at_floor` counts them.
   - The screen ranks and brackets; it never accepts.
2. **Replications.** At a rate, `--replications` independent runs of `--requests` requests each.
   - **Workload file:** seeded lengths, with Poisson arrivals, or gamma with coefficient of variation `--cv`.
   - **`--trace`:** consecutive windows of a timestamped trace, each scaled in time to the rate. This keeps its bursts and sets its mean rate.
   - The first `--warmup` share of each run is dropped.
   - Each run yields one P99 TTFT and one P99 TPOT. TPOT is per request: the time from the first token to the last, divided by the output tokens after the first, as engines' benchmarks report it.
3. **Acceptance.** A rate is accepted when:
   - every run is stable;
   - the one-sided upper confidence bound of the runs' P99 TTFT and P99 TPOT meets each target. The bound is Student t over the replications, at level `1 − (1 − confidence)/2` per metric (Bonferroni).
4. **Rate search.**
   - Start at 1.5× the analytic rate: a P99 target is at least as hard as a mean target.
   - Double while accepted, or halve until accepted (at most 12 halvings).
   - Then bisect `--iterations` times.
   - Every rate uses the same random numbers, with arrival times scaled by the rate, so rates are compared on the same requests.
   - Prefill and decode pools are judged together in one simulation, not phase by phase.
5. **Verdict.** Disaggregate when the best certified disaggregated rate beats the best certified colocated rate by more than the tie band (10%). With `--engine`, the launch files are for that layout.

Traces load from:
- BurstGPT CSV (`Timestamp, Request tokens, Response tokens`);
- Azure LLM inference CSV (`TIMESTAMP, ContextTokens, GeneratedTokens`);
- Mooncake JSON lines (`timestamp` in ms, `input_length`, `output_length`);
- generic JSON lines or CSV (`arrival_s, prompt_tokens, output_tokens`).

Requests with no prompt are dropped. Prompts are capped at `--max-model-len`. Lamport ships no traces; `experiments/fit_workloads.py` names the pinned public sources.

## Mixed machines

With `--decode-machine`, `lamport pd --tail` certifies paired layouts: prefill instances on `--machine`, decode instances on the other machine, the KV crossing the link.
- **Screen.** Every paired layout (prefill pool size by decode pool size) is ranked by its analytic rate, fewer devices first on ties. The first `--candidates` that pass at their floor rate go on, as above.
- **Simulation.** Each instance runs on its own machine's cost model. Each request waits for its KV hand-off on the link, including any connector overhead, re-blocking and layer-wise overlap ([cost model](cost-model.md)).
- **Queued link** (#310). The link is a shared resource, not a fixed delay. Each hand-off crosses the prefill instance's lanes and the decode instance's lanes (its devices times the link's bandwidth per device), and transfers in flight together share them max-min fairly. A hand-off alone takes exactly the delay it took before, so the link only matters when it is busy. The decode instance is chosen when the prompt finishes, as engines' routers do. Layer-wise hand-offs keep their overlap as a credit on the transfer's time, but all their bytes cross after the prompt finishes, which overstates contention slightly, never understates it.
- **Each machine alone.** Each machine is tail-planned on its own, as above, and its best certified rate (colocated or disaggregated) is kept.
- **Verdict.** Pair the machines when the best certified paired rate beats the sum of the two machines' certified rates by more than the tie band (10%); otherwise run each separately. This compares the same devices, so it needs no prices.

`--tail` doesn't yet combine with `--simulate`, `--deployment` or `--target-rps`, and says so.

## Deployment graphs

`lamport pd --deployment-graph FILE --tail` certifies the outer solve's highest-rate deployment (#310). Every instance it runs is simulated on its own pool's cost model. Each prefill instance hands its KV to its configuration's decode instances over its pool pair's queued link, and the graph link's `bytes_per_s` is shared by every hand-off crossing it. Requests go to the instance that would drain its outstanding work soonest at its rated speed. The solve ranks by mean targets, so a deployment it ranks lower can certify higher (#322). Beside its answer, `--tail` certifies up to `--candidates` re-solves, each leaving out something that can make a tail worse than its mean, in this order:
- the busiest link the answer hands KV over;
- every link (each pool alone);
- the prefill configurations the answer hands off from (other sizes, or larger decode instances whose hand-offs spread over more lanes);
- each pool the answer uses (a pool whose own latency misses the tail);
- colocated instances (prefill chunks interfering with decode).

Re-solves that find nothing, or a deployment already listed, are skipped. Each candidate is reported with its certified rate, and the pick is the highest, the solve's answer on ties.

Measured (`llama-3.1-8b`, `azure-code-2023`, P99 TTFT 300 ms, TPOT 20 ms, 4 replications of 80 requests, on the lognormal workload shipped before 0.5.0): since the solve counts the link's queue (#319), its answer has certified highest on every case we ran.
- #318's 10 GB/s case (H100 prefill, SN40L decode, one machine each): the answer, handing off to one 8-device decode instance, certifies at 156.4 req/s; before #317 and #319 the solve's answer certified at no rate.
- H100 and SN40L each also serving whole requests (50 GB/s): the answer certifies at 91.5 req/s; H100 alone at 30.7; SN40L alone at no rate (its 1-device prefill misses the P99 TTFT).

The candidates are a guard for deployments the mean-target solve still ranks wrongly, and they show which re-solves fail. With 2 replications the Student t bound has one degree of freedom and is wide enough to reject deployments that pass with 4; use at least 4 near a target. `--tail` with `--target-rps` or `--deployment` is refused.

## What the confidence covers

It covers **sampling noise in the simulated P99s**, under Lamport's cost model and simulator. It does not cover:
- the model's error against real hardware ([accuracy statement](../accuracy.md));
- the simulator's approximations ([simulate.py](../../python/lamport/simulate.py) lists them);
- whether the traffic will look like the arrivals used.

Bisection assumes that a layout meeting its targets at one rate meets them at every lower rate.

## Example: Poisson against a real trace

Setup:
- Llama-3.1-8B on 8× H100 (`machines/h100x8-nvlink.yaml`), lengths from `workloads/azure-code-2023.yaml` (its lognormal fit, shipped before 0.5.0), prompts capped at 8,192 tokens.
- Targets: P99 TTFT ≤ 300 ms, P99 TPOT ≤ 8 ms.
- Search: 8 replications × 1,000 requests, 95% confidence, two candidates of each kind.

Certified rates, in requests per second:

| Layout | Analytic (mean targets) | Poisson arrivals | Azure code trace (2023), replayed |
|---|---|---|---|
| Colocated, 4 × 2 GPUs | 126 | 14.6 | 1.15 |
| Colocated, 2 × 4 GPUs | 118 | 14.0 | 0.74 |
| Disaggregated, 7 × 1 prefill + 1 × 1 decode | 141 | **132** | **11.4** |
| Disaggregated, 6 × 1 prefill + 1 × 2 decode | 135 | 128 | 9.7 |

What the table shows:
- **Tails decide the layout.** Colocated layouts lose about 88% of their mean-target rate to the P99 TPOT target, while disaggregated pools keep about 94%. The mean-based verdict already favoured disaggregation, but it put the two within 12% of each other. At P99 the gap is about 9×.
- **Real arrivals cut capacity about 12×.** Inter-arrival gaps in the Azure code trace have a coefficient of variation of 11–19, against 1 for Poisson. At the same mean rate, its bursts push P99 TTFT far past the target. Planning to Poisson arrivals, as simulators commonly do, would overstate this deployment's P99 capacity about twelvefold.
- **A burstiness number is not a trace.** Gamma arrivals with CV 10 certify no layout, even at 0.05 req/s. Such a process puts most of a run's requests within a few clumps whatever the mean rate. Replay the trace when you have one.
- **The joint check can re-rank layouts.** In a smaller run (6 replications × 600 requests), the analytic favourite certified 106 req/s and the second 120 req/s. Close candidates can swap order, so check more than one.

Reproduce, with the trace in `data/traces/`:

```
uv run lamport pd --model models/llama-3.1-8b --machine machines/h100x8-nvlink.yaml \
  --workload workloads/azure-code-2023.yaml --ttft-target-ms 300 --tpot-target-ms 8 \
  --max-model-len 8192 --tail --trace data/traces/AzureLLMInferenceTrace_code.csv
```

This took about four minutes on a laptop, at 432 simulations.

## Limits

- **The candidates come from a mean-target screen.** Layouts that can't pass at any rate are skipped, but among the rest a layout the screen ranks low is not checked, so increase `--candidates` when the leaders are close. The certified answer is exact over the candidates checked, not over every layout. Deployment graphs (`--deployment-graph --tail`) don't use the floor screen yet.
- **Engine settings are fixed:** the colocated token budget (`--budget`) and the prefill chunk (`--chunk`). A smaller budget may rescue colocated tails (Sarathi-Serve's argument), but it isn't searched yet.
- **Stability is a heuristic:** every request must complete, and late TTFTs must not be far above early ones. A burst at the end of a trace window can trip it.
- **The replications must be alike.** Trace windows are scaled to the same mean rate, but they still differ in their bursts. The bound treats them as draws from one process.
