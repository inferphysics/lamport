# 0024: A prefix-cache curve says which engine cache it measures

- **Status:** accepted, 2026-12-30. Issue #469.
- **Context:**
  - Prefix-cache curves ([decision 0019](0019-prefix-reuse-planning-input.md)) and the tiered cache ([decision 0020](0020-prefix-cache-tiers.md)) assume one cache: 512-token blocks, LRU. Engines differ on both, as raised in [LMCache discussion 7483](https://github.com/LMCache/LMCache/discussions/7483).
  - The engines' settings, read from source at pinned versions:

    | Engine | Block / page | Eviction |
    |---|---|---|
    | vLLM v0.36.0 | 64 tokens (`CacheConfig.DEFAULT_BLOCK_SIZE`; the attention backend may choose another) | LRU; a request's blocks are freed tail first |
    | SGLang v1.0.1 | 1 token when unset on most backends; 64 on some MLA and MHA backends (e.g. `trtllm_mha`, `hpc_ops`) and platforms (MUSA, ROCm AITER's vectorized layout) | `lru` by default; also `lfu`, `slru` (protected from 2 hits), `priority`, `tlru` and others. Only leaves of the radix tree are evicted |
    | LMCache v0.5.9 | 256-token chunks | none by default: `LRU`, `ARC`, `IsolatedLRU` or `noop` must be set. Eviction runs in batches: at 80% usage, 20% of the held keys go |

  - #469's kill criterion: if the hit share moved by less than 0.01 at every cache size across the engines' actual settings, keep the fixed defaults.

## What the measurement found

`experiments/prefix_cache/block_policy.py` replays each setting on the pinned Mooncake traces at every cache size of the shipped curves (0.25 s to 4,096 s of prompt-token traffic). Results are in `block_policy.json` beside it.

As a check, the direct LRU replay gives exactly the shipped stack-distance curve at every size on both traces. SGLang's leaf-only LRU gives exactly the same hits as LRU: a block is never more recent than its parent, so the least recent block is always a leaf.

**Eviction policy, at 512-token blocks** (hit share minus LRU's, highest and lowest over sizes):

| Policy | Conversation | Tool and agent |
|---|---|---|
| SGLang `lfu` | +0.054 / −0.048 | +0.122 / −0.033 |
| SGLang `slru` | +0.068 / −0.048 | +0.065 / −0.033 |
| LMCache ARC | +0.018 / −0.025 | +0.121 / −0.015 |
| LRU with LMCache's 0.8/0.2 batch eviction | 0 / −0.048 | 0 / −0.034 |

LFU and ARC gain at small caches, where shared system prompts outlive one-off turns, and lose at large ones, where they keep old frequent blocks instead of recent turns. LFU crosses over at about 64–90 s, SLRU at about 128–181 s and ARC at about 181–362 s (`block_policy.json`). At the same byte budget, batch eviction never gains: it holds 64–80% of the cache instead of all of it.

**Block size.** The traces hash 512-token blocks, so they can't show a match inside a block, and every engine's block is finer. The experiment estimates one case: the first block a prompt misses has a cached sibling that ends an earlier prompt part way, as when a later turn continues that prompt. A finer cache would then serve the earlier prompt's whole blocks. Added share over 512-token blocks, at most:

| Engine block | Conversation | Tool and agent |
|---|---|---|
| 1 token | +0.038 | +0.047 |
| 64 tokens | +0.035 | +0.044 |
| 256 tokens | +0.021 | +0.026 |
| 1 token, earlier output also cached | +0.055 | +0.060 |

This assumes the later prompt continues the earlier one. The hashes can't confirm that: a prompt that shares only the earlier one's leading blocks is counted too.

Both effects exceed the 0.01 kill threshold, so a curve now records the cache it measures.

## Decision

1. **A curve records its cache.** `workload-v1`'s `prefix_cache` curve takes optional `eviction` (`lru`, `lfu`, `slru`, `arc`; absent means LRU), `watermark` (`trigger`, `ratio`) and `adjusted`, beside the existing `block_tokens`. They describe how the curve was measured; the planner reads the curve as before.
2. **The policies follow the engines' source** (`lamport.eviction`):
   - `lfu` and `slru` evict leaves only, by (uses, last use) and by (uses ≥ 2, last use). A block's uses count once per request that stores it, as SGLang counts them.
   - `arc` is LMCache's: it evicts from the recent list when that list is at or above its target size.
   - A watermark evicts its ratio of the held blocks once the cache is fuller than its trigger.
   - Ties go to the earlier use, so every replay is deterministic.
3. **LRU stays the default and stays exact.** LRU curves are measured with stack distances in one pass, and the shipped workloads are byte-for-byte unchanged. Other policies are replayed at each size (under 45 s for both Mooncake traces together).
4. **A curve never falls as the cache grows.** LFU, SLRU and ARC can hit less in a bigger cache. The planner's rate-and-cache solve (decision 0019) needs a non-decreasing curve, so each size takes the lowest share at that size or any bigger one. That is never more than the policy serves there, so the plan errs toward fewer hits. `adjusted` records the largest such cut. On the Mooncake traces it is at most 0.0021 (ARC).
5. **A block can be coarser than the trace's hashes, not finer.** `curve_from_trace(block_tokens=…)` groups the trace's hashes into blocks that are a multiple of the hash size, exactly. A finer block is refused, because the trace can't show it. On the shipped traces this leaves the finer-block gain out: the shipped curves understate what vLLM's, SGLang's and LMCache's finer blocks hit, by up to the estimate above. Plans therefore err toward fewer hits, more prefill and more capacity.
6. **The simulator replays the same policy.** `simulate.BlockCache(eviction=…, watermark=…)` serves exactly what the curve's replay of that policy serves. A tiered cache (decision 0020) stays LRU, so another policy is accepted only for a single tier.

## Consequences

- An operator running SGLang with `lfu`, or LMCache with ARC, can fit a matching curve with `experiments/fit_workloads.py --eviction lfu --out DIR`, and plan and simulate with it.
- The block-size gap stays open until a public trace hashes finer blocks, or carries tokens. Such a trace would be fitted with its own `hash_tokens`, and this decision's estimate checked against it.
- Session structure, a later turn's prompt containing the earlier turn's output, is #364's to model. The `+output` row above sizes how much it could matter.
