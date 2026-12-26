# 0021: Colocated instances are priced at the batch they actually run

- **Status:** accepted, 2026-12-25. Issue #357.
- **Context:**
  - `lamport pd` sizes a colocated instance (chunked prefill beside decodes) analytically. Until now it priced every step as if all `b` batch slots were decoding, charged each prompt whole steps of its own, and held the batch to `λ · E[output] · TPOT ≤ b`. [Decision 0019](0019-prefix-reuse-planning-input.md) noted that this check runs slots full and leaves out the time a request holds its slot while it prefills.
  - Against the serving simulator (Llama-3.1-8B on 8x H100, five shipped workloads, batch 8, 32 and 128, TTFT 2 s, TPOT 50 ms, 4,000 simulated requests), the old sizing was wrong in both directions. At batch 8 the simulator sustained as little as 0.76 of the planned rate (Mooncake tool-and-agent with its prefix cache; 0019's 0.88x was on the lognormal lengths shipped before 0.5.0). At batch 128 it understated it by up to 28%, because at that batch only 30–45 requests decode on long-prompt traces, so steps are faster than a full batch's.

## Decision

1. **Steps are priced at the occupied batch.** At arrival rate `λ`, the requests decoding on average are `n = λ · E[output] · TPOT` (Little's law). TPOT and the prefill time both depend on `n`, so `n` is solved as the least fixed point in `[0, b]`. Steps are costed at powers of two up to `b` and interpolated linearly between them; the plan is still the one searched for batch `b`.
2. **TPOT is the pure decode step stretched by prefill's share of time.** Every step gives each decode one token, whatever prefill it carries, so `TPOT = T_dec(n) / (1 − λ · E[work])`. Here `work` is a prompt's prefill time less the decode cost of the steps it rode in. This holds however prompts pack into steps.
3. **Prompts pack into each step's token budget.** A prompt's prefill service time is its own work plus its tokens' share of the step's fixed cost (weights and decodes), not whole steps per chunk. A prompt's own time to its first token is still its prefill alone.
4. **A request holds a slot while it prefills and decodes.** With `b` slots and holding time `E[S] + E[output] · TPOT`, it waits for one as in an M/G/c queue: Erlang C with the Allen-Cunneen correction for the spread of holding times (`slot_wait`). Once admitted, it queues for prefill only among admitted requests. So TTFT takes the larger of the two waits, not their sum.
5. **Disaggregated decode pools are unchanged.** They run at full batch by design, and their rate `b / (TPOT · E[output])` is already the saturated rate.

## Evidence

The grid and the script that reproduces it are in `experiments/slot_residency/check.py`. "Simulated ÷ analytic" is the highest simulated rate meeting both mean targets over the analytic rate (below 1: the plan promises too much). "Binding metric" is the simulated TTFT or TPOT at the analytic rate as a share of its target (1: exactly at the target).

| Workload, cache, batch | Simulated ÷ analytic, before | After | Binding metric, before | After |
|---|---|---|---|---|
| Tool-and-agent, cache, 8 | 0.76 | 1.06 | 1.31 | 0.55 |
| Tool-and-agent, cache, 32 | 1.03 | 1.02 | 0.76 | 0.83 |
| Tool-and-agent, cache, 128 | 1.28 | 1.07 | 0.38 | 0.74 |
| Tool-and-agent, 8 | 0.83 | 1.06 | 1.40 | 0.56 |
| Tool-and-agent, 32 | 0.93 | 1.06 | 0.51 | 0.63 |
| Tool-and-agent, 128 | 1.25 | 1.05 | 0.38 | 0.70 |
| Mooncake conversation, cache, 8 | 0.80 | 0.87 | 3.95 | 1.02 |
| Mooncake conversation, cache, 32 | 1.02 | 0.83 | 0.83 | 1.03 |
| Mooncake conversation, cache, 128 | 0.99 | 0.81 | 0.37 | 0.94 |
| Mooncake conversation, 8 | 0.80 | 0.87 | 3.95 | 1.04 |
| Mooncake conversation, 32 | 1.04 | 1.01 | 0.77 | 0.94 |
| Mooncake conversation, 128 | 1.00 | 1.02 | 0.36 | 0.90 |
| Azure conversation, 8 | 1.02 | 1.08 | 0.32 | 0.12 |
| Azure conversation, 32 | 0.96 | 0.98 | 0.19 | 0.19 |
| Azure conversation, 128 | 0.99 | 0.99 | 0.40 | 0.40 |
| Azure code, 8 | 0.97 | 1.03 | 0.32 | 0.33 |
| Azure code, 32 | 1.06 | 0.96 | 0.76 | 0.86 |
| Azure code, 128 | 1.16 | 0.94 | 0.62 | 0.85 |
| BurstGPT, 8 | 0.90 | 1.00 | 0.19 | 0.12 |
| BurstGPT, 32 | 0.96 | 0.97 | 0.19 | 0.19 |
| BurstGPT, 128 | 1.22 | 1.13 | 0.36 | 0.40 |

- **Within 10% of the simulator:** 16 of 21 cases after, 13 before. The worst overstatement moves from 0.76 to 0.81, and the worst understatement from 1.28 to 1.13.
- **Where TTFT binds** (Mooncake and Azure code), the simulated TTFT at the analytic rate is now 0.90–1.04 of the target on Mooncake conversation and 0.85–0.86 on Azure code at batch 32 and 128. Tool-and-agent sits at 0.55–0.83: still conservative, since the simulator serves it faster. Before, the range was 0.36–3.95: Mooncake conversation at batch 8 promised a 2 s TTFT that the simulator serves in 7.9 s.
- **Where slots bind** (Azure conversation, BurstGPT), metrics sit well under target. The rate is within 3% at batch 32 and 128 and 0–8% under at batch 8, except BurstGPT at batch 128, understated by 13% (see limits).
- **The simulator's rate is noisy near capacity on heavy-tailed traces.** Its stability check compares late with early TTFT, and a queue at 0.86 utilisation with Mooncake's prompts settles slowly. With 1,500 requests the simulated rates were up to 30% higher than with 4,000. Mooncake conversation with and without its cache (4–5% hit) is the same physics, yet reads 0.81–0.83 against 1.01–1.02, while its binding metric is 0.94–1.03 in both. So read the two columns together.

## Limits

- **TPOT has two meanings, and the model uses one.** Little's law needs the per-token average. The simulator's (and benchmarks') mean TPOT is the mean over requests, which on BurstGPT is about twice the per-token figure (21.8 ms against 11.7 ms at the analytic rate). That's because short outputs decode right after their own prefill, when mixed steps are common. A plan whose TPOT target binds on short-output traffic may therefore still be optimistic. A request-mean term is future work.
- **Packed steps are not full steps.** On BurstGPT at batch 128, mixed steps in the simulator carry about 1,070 tokens of a 1,940-token budget. Pricing prefill from full-budget steps made the result worse (1.34 and 0.82 on two cases), so packing is credited per token, and the remaining 13% understatement there is open.
- **The prefix cache is the free KV beside the full batch `b`.** That's a lower bound when fewer requests decode.
- **This is checked against Lamport's own simulator, not hardware.** The simulator shares the cost model, so the check isolates the queueing and batching approximations, not the cost model's error.

## Reopen when

- a request-mean TPOT term is added (the first limit); or
- measured serving runs at batch 64 and above, where occupancy pricing matters most, can be replayed.
