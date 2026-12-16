# 0012: Search independent replicas (DP) for dense models

- **Status:** accepted, 2026-12-13. Closes #81. (Numbered 0012 because #61 proposes 0011.)
- **Context:** the split search enumerated data parallelism only for MoE models, where it means attention data parallel inside one engine instance. For dense models `dp` was always 1. The cost model already prices dense `dp` as independent replicas: `rank_contexts` deals requests round-robin, each replica holds the full weights, and the step is the busiest replica's. `engine.rs` already launches dense `dp` as `dp` engine replicas. Only the search left it out, and nothing documented why.

## Evidence

Measured on 4× H100 SXM (NVLink), vLLM 0.32.0, 64 closed-loop clients on `workloads/azure-conv-2023.yaml`. Arms were alternated A-B-B-A, with 320 measured requests per run and no errors. Run summaries with exact flags: [`experiments/hardware/2026-12-13-h100.json`](../../experiments/hardware/2026-12-13-h100.json).

| Model | Mean TPOT, TP4 (vLLM default) | Mean TPOT, DP4 (4 replicas × 16 clients) | Cost model's ordering |
|---|---|---|---|
| Gemma-3-1B | 5.11–5.19 ms (8,700 tok/s) | **3.02–3.03 ms** (12,900 tok/s): DP4 1.70× faster | DP4 2.50 ms vs TP4 3.61 ms: **right** |
| Llama-3.1-8B | **8.30–8.35 ms** (5,525 tok/s) | 9.54–9.58 ms: TP4 1.15× faster | TP4 5.94 ms vs DP4 8.23 ms: **right** |

Without dense DP in the search, Lamport chose PP4 for Gemma-3-1B. PP4 measured 12.2–12.7 ms, 2.4× slower than the default. With it, Lamport chooses DP4 for Gemma-3-1B and keeps TP4 for Llama-3.1-8B, the measured winner in both cases.

## Decision

`SplitSpace.allow_dp` now enumerates `dp | devices/tp` for every model, in the Rust search (`cost/search.rs`) and the NumPy reference (`reference/search.py`).
- For MoE models `dp` keeps its meaning: attention data parallel, with EP over `tp·dp`.
- For dense models `dp` means `dp` independent engine replicas of `tp·pp` devices each, as `engine.rs` already launches them.

## Consequences

- Dense plans can now come out as replicas (`N x M devices` in the launch summary), with `--max-num-seqs` per replica. Clients must spread requests over the replicas: `lamport bench` takes one `--url` per replica.
- The search space for dense models grows by the divisors of `devices/tp`, at most a few more splits per search, and pruning keeps the cost small.
- What this decision doesn't fix:
  - Absolute TPOT: the steady-decode figure reads 30–40% low against this traffic because it leaves out prefill inside the steps. The serving simulator replayed on the same requests is within 8% for Llama-3.1-8B, but 18–41% optimistic for Gemma-3-1B (`experiments/hardware/replay.py`, [accuracy statement](../accuracy.md#measured-on-hardware)).
  - Pipeline-parallel decode is predicted far too fast: PP4 on Gemma-3-1B was predicted at 2.9 ms and measured at 12.4 ms.
  
  Both are separate work. Until the PP term is corrected, a PP split can still appear among a dense model's ties.
