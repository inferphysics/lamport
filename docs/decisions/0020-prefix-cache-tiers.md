# 0020: The prefix cache spans a machine's tiers; no decode-side session tier yet

- **Status:** accepted, 2026-12-24. Issue #337.
- **Context:**
  - [Decision 0019](0019-prefix-reuse-planning-input.md) sizes each instance's prefix cache from its plan's free KV in the KV tier. Engines can extend that cache into a lower tier: vLLM's CPU offloading, LMCache, SGLang HiCache and NVIDIA Dynamo's KV block manager all keep evicted blocks in host memory and read them back on a hit.
  - #337 asked whether a machine with a large lower tier on the decode side (SN40L: 1.5 TB of DDR per socket) should hold sessions' KV, so returning turns skip prefill on the GPUs and the link. It set two kill criteria: the decode-side tier saves under 10% of prefill machines over a prefill-side tier, or restore plus suffix prefill on the decode machine costs more than recompute.
  - On the Mooncake tool-and-agent trace, the hit share for Llama-3.1-70B is 0.36 in free H100 HBM (1.3M tokens), 0.49 with an 8x H100 server's host memory (6.5M) and 0.57 in SN40L-16's DDR (78M), the trace's ceiling. Under 0.1% of requests are fully cold.

## Decision

1. **A plan's prefix cache may extend into one lower tier** of its machine file (`pd --prefix-cache-tier TIER`, `--decode-prefix-cache-tier` for the decode machine, `prefix_cache_tier` per pool in a deployment graph). The cache is the KV tier's free bytes plus the lower tier's capacity that holds KV. The hit share comes from 0019's curve at the total size.
2. **LRU splits exactly between the tiers.** An LRU cache is a stack, so the share served from the fast part is the curve at the fast size, and the rest of the hits come from the lower tier (`CacheTiers`). Blocks are touched tail first, so a prefix's head stays most recent, as vLLM evicts.
3. **A hit in the lower tier costs its read time, as TTFT.** The extra cached tokens times one token's KV bytes, over the tier's read bandwidth, delay the prompt's first token; they don't occupy compute. Naming the plan's own KV tier adds nothing.
4. **The simulator keeps a two-level cache** per instance and delays a prompt by its lower-tier blocks' read time before prefill. It equals LRU at the total size, and its fast part equals LRU at the fast size, block for block.
5. **No decode-side session tier.** Lamport does not route returning turns to a decode machine's tier, or prefill their suffix there. The measured kill criteria below say it doesn't pay on public traces with today's machine files.

## Evidence

Llama-3.1-70B, `mooncake-toolagent` (the trace's own lengths, from 0.5.0), TTFT 2 s, TPOT 30 ms, 8x H100 with public calibration.

- **The lower tier helps GPUs.** With the host tier, 8x H100 serves 2.36 req/s against 1.87 with HBM alone (+26%), at a 57% hit share against 41%, the trace's ceiling. 3.36M tokens are cached, 91% of them in host memory, and the mean read-back is 2.7 ms (colocated sizing per [decision 0021](0021-colocated-occupancy.md)).
- **Kill criterion 1: met.** A graph of up to 20 H100 servers (host tier) and 2 SN40L-16 racks over 50 GB/s per device gives the same answer with and without SN40L's DDR tier: 59.2 req/s at most (both racks decoding), and at 10 req/s the cheapest fleet is 3 H100 servers and 1 rack (H100 = 1, rack = 2). The tier saves no prefill machines, because SN40L serves no whole requests in either answer.
- **Kill criterion 2: met.** SN40L-16 alone, with or without its DDR tier, meets no layout on this trace even at TTFT 5 s. Restoring the cached prefix doesn't save it: the uncached suffixes (agent prompts average about 10k tokens) still take too long to prefill on SN40L.
- **Caveat.** SN40L is uncalibrated, and its published speeds (198 tok/s per user on DeepSeek-R1 on one SN40L-16) suggest the model understates it. A prototype that kept session KV on SN40L and sent only the uncached suffix over the link gave 1.5x at 50 GB/s and 2.0x at 2 GB/s over a GPU-HBM cache, but it ignored attention over the cached prefix and was never compared with a host-memory tier.

## Reopen when

- a public session trace with heavier reuse than Mooncake's (coding-agent traces report about 96% of input tokens) can be shipped as a curve; or
- SN40L, or another decode machine with a large lower tier, is calibrated from measured prefill runs; or
- slow links (2–10 GB/s per device) matter to a user, where keeping KV on the decode side avoids re-sending it.

Then the next step is #337's third: route each request by how much of it is cached, prefilling the suffix on the machine that holds the prefix.
