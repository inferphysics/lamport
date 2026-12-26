# 0019: Prefix reuse is a planning input

- **Status:** accepted, 2026-12-24 (#347). Issue #93.
- **Context:**
  - Engines keep recent prompts' KV in free KV memory and serve a new prompt's longest cached prefix from it. vLLM and SGLang do this by default, so on agent and multi-turn traffic much of each prompt is never prefilled. Lamport priced every prompt in full, which overstated prefill cost on that traffic.
  - [Decision 0009](0009-narrow-to-planner.md) dropped prefix reuse along with the other *runtime* inputs (arrivals, sessions, priorities), because Lamport stopped running traffic. Reuse still changes what a plan needs, so it comes back as a *planning* input. That doesn't reopen 0009: Lamport still doesn't route or cache anything.
  - How much hits depends on the plan. On the pinned Mooncake traces, an LRU cache of 512-token blocks serves this share of prompt tokens (whole trace, one cache):

    | Cache (M tokens) | 0.5 | 1 | 2 | 4 | 8 | 17 | 34 | unbounded |
    |---|---|---|---|---|---|---|---|---|
    | tool and agent | 0.35 | 0.36 | 0.39 | 0.45 | 0.52 | 0.56 | 0.57 | 0.57 |
    | conversation | 0.05 | 0.06 | 0.09 | 0.19 | 0.27 | 0.34 | 0.37 | 0.37 |

    1M tokens of Llama-3.1-70B KV is about 335 GB, roughly what an 8x H100 has free after weights and its batch. So a plan's free KV sits on the steep part of the curve, and a choice that frees KV (FP8 KV, fewer replicas of the weights) also changes how much prefill is skipped.

## Decision

1. **The workload says how prompts reuse prefixes.** `workload-v1` takes an optional `prefix_cache`. It is either a fixed `hit_rate` (a share of every prompt), or a curve measured on a trace:
   - per bin of prompts (16 bins of equal counts, in order of length);
   - the share of the bin's prompt tokens that an LRU block cache serves;
   - at each of a range of cache sizes, in **seconds of the trace's prompt-token traffic** (tokens held over prompt tokens arriving per second).

   `experiments/fit_workloads.py` writes the curve for the Mooncake workloads (one pass over the trace, with LRU stack distances). Azure and BurstGPT have no prefix data, so they get none, and a workload without `prefix_cache` plans exactly as before.
2. **A prompt is read at its rank in length, not at its length.** The shipped workloads' lengths are lognormals fitted to the trace. A lognormal's long tail puts more prompt tokens into the trace's long-prompt bins, which hit least. On the tool-and-agent trace, reading by length gave 0.15–0.43 where the trace itself gives 0.31–0.55. Reading by rank gives 0.30–0.54, within 0.015 at every size on both traces.
3. **Cached tokens are not prefilled.** A prompt's cached prefix is skipped and its suffix is prefilled, attending to the cached context. This is the step model's existing `prefill_context`, so there is no new cost term. At least one token is always computed. Prefill times are computed at 16 shares of the prompt and interpolated between them.
4. **The cache is the plan's free KV, sized per instance.** An instance's cache is the free bytes of its KV tier, on its fullest device, beside the state it serves. That is the decode batch for a colocated instance, or one mean prompt for a prefill instance. It's divided by one token's KV bytes there and multiplied by its DP ranks.
   - An instance serving `r` requests/s of mean prompt `P` with cache `C` sees `C / (r · P)` seconds. That falls as `r` grows, so the instance's rate and its hit rate are solved together (`prefix.solve_rate`: the largest cache size whose rate still leaves at least that cache).
   - A prefill instance's hit rate is taken at the most it could serve alone. Its planned load is lower, so this is a lower bound on its hit rate.
5. **The router is assumed prefix-aware.** Sessions stay on the instance that holds their prefix, as llm-d's prefix-cache scorer (which Lamport's llm-d export configures) and Dynamo's KV router do. Then `k` instances of cache `C` serve what one cache of `k · C` would, which is why seconds per instance is the right unit.
6. **The record says what was assumed.** `pd` output and graph records carry `assumptions.prefix_cache`: the source, the router assumption, and that the whole prompt's KV is handed to decode. `pd --no-prefix-cache` ignores the workload's curve, for engines run with prefix caching off.
7. **The simulator honours the cache.** A colocated or prefill instance starts each prompt's prefill after the share the curve gives at that instance's cache and offered rate. For trace replays, requests carry their prefix blocks, and instances keep an LRU `BlockCache`. Replayed requests are routed by the least work after the hit (outstanding tokens plus uncached prompt tokens), as Dynamo's KV router weighs overlap against load.

## Evidence

- **Router assumption** (`experiments/prefix_cache/check_affinity.py`, first 4,000 requests of each trace). We replayed them through `k` simulated Llama-3.1-8B instances on one H100 each, every instance holding its plan's own free KV (0.39M and 0.33M tokens), and compared with one cache of `k · C`:

  | trace | k | replay | one cache of k·C | curve |
  |---|---|---|---|---|
  | tool and agent | 1 | 0.322 | 0.322 | 0.320 |
  | tool and agent | 8 | 0.385 | 0.406 | 0.396 |
  | conversation | 1 | 0.039 | 0.039 | 0.039 |
  | conversation | 8 | 0.102 | 0.115 | 0.114 |

  Splitting the cache across instances costs up to 0.013 of the hit share at 8 instances, so the curve is slightly optimistic there.
- **Effect on plans** (8x H100, TTFT 2 s, TPOT 50 ms, best colocated layout, analytic; rerun for 0.5.0 with the trace's own lengths, which replaced lognormal fits, and with colocated sizing at the occupied batch, [decision 0021](0021-colocated-occupancy.md)):

  | model, trace | without | with | hit |
  |---|---|---|---|
  | Llama-3.1-8B, tool and agent | 23.92 req/s | 31.55 req/s (+32%) | 35% |
  | Llama-3.1-70B, tool and agent | 1.99 req/s | 2.99 req/s (+50%) | 41% |
  | Llama-3.1-8B, conversation | 13.44 req/s | 13.80 req/s (+3%) | 5% |
  | Llama-3.1-70B, conversation | 1.09 req/s | 1.27 req/s (+16%) | 14% |

  On the lognormal workloads first used here the gains were +29%, +52%, +3% and +19%.

- **Without `prefix_cache`, results are bit-for-bit those of main**, simulation included, on three cases.

## Limits and next steps

- **The colocated batch check runs slots full.** It holds the batch to `λ · E[output] · TPOT ≤ b`, which allows decode slots to be full on average and leaves out the time a request holds its slot while it prefills. On Llama-3.1-8B with the tool-and-agent curve, the colocated answer uses 7.88 of 8 slots on average. The simulator then sustains 0.88x the analytic rate, against about 0.97x without the cache. This predates the cache, which exposes it. It needs its own fix, because the fix changes results without a cache too. Fixed by [decision 0021](0021-colocated-occupancy.md) (#357).
- **The hand-off sends the whole prompt.** The KV handed to a decode instance is the whole prompt's, even when the decode side could hold the prefix. A decode-side cache tier, possibly on another machine, is #337.
- **Random routing isn't modelled.** Without prefix-aware routing, each instance sees every session, and its hit share is about `1/k` of the affinity figure, less for prefixes shared across users. Lamport's Dynamo export doesn't yet set Dynamo's KV router; until it does, the assumption holds for llm-d exports and hand-configured routers.
- **The curve extends a trace to other rates.** It assumes more traffic comes from more sessions with the trace's reuse pattern. Faster sessions, or a different user mix, need their own trace.
- **Not yet measured on hardware.** #93's H100 A/B, at 0/25/50/75% shared prefix with vLLM's `prefix_cache_hits/queries` metrics, is still the target (prefill time within 15%).
