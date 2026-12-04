# Runtime KV policy, admission and workload estimation

Version 2, 2026-12-05. Fixes review findings F3, F9, F17, F18, F25 and F26 (priority, feedback stability).

## 1. What matters at runtime

In a decode step, all requests in a batch wait for the same step. For **dense attention**, step time depends on how many bytes are read from each path, not on which request's bytes they are. With MoE, sliding windows or sparse attention, the bytes read depend on the state (`cost-model.md` §2), but the principle holds.

The runtime decisions are therefore:

| Decision | Where | Section |
|---|---|---|
| Inactive KV: keep, offload or drop (prefixes, finished turns, preempted requests) | engine KV cache policy | §2 |
| Admission and priority | Lamport router or llm-d scorer | §3 |
| Pool choice and session affinity | Lamport router or llm-d scorer | §4 |
| Pool sizes | controller | §5 |
| Moves in HAL mode (promotion, prefetch) | backend worker | §6 |

## 2. Engine KV cache policy (S1 and up)

### Where it runs (F17)
- **vLLM:** a `CachePolicy` class loaded through `cache_policy_module_path`. It works with the built-in `TieringOffloadingSpec`, which already moves blocks across tiers (CPU, storage, object store) since RFC #38260 landed.
- **SGLang:** a HiCache storage backend and eviction policy.
- **Language: pure Python.** It is called per block event, not per element, and it is written to be **contributed upstream** as an alternative policy. Its cost is measured against N3 (< 100 µs per step). It moves to native code only if measurements fail.
- **Request metadata:** if the engine's policy interface doesn't expose it (tenant, session, priority), the first upstream contribution is "pass request metadata to cache policies". Until then the policy uses block hashes and access events only.

### Policy: rate-based value per byte-second (F9)
A block group (a prefix node) `g` has value per byte-second:
```
V(g) = λ(g) · S(g) / size(g)
```
- `λ(g)`: estimated reuse rate in hits/s, from decayed hit counts. Session hints add to the prior only if the session id is verified (`security.md`).
- `S(g)`: the saving per hit = recompute time − restore time from the tier where the block would live, using the cost model.
- `size(g)`: bytes.

This is a **GDSF-style** rule (Greedy-Dual-Size-Frequency) with an inflation clock `L`:
```
H(g) = L + V(g)
```
- Evict the lowest `H`.
- On eviction, set `L = H(evicted)`, so old entries age out.

**Prefix trees:**
- Values are computed on **prefix-tree nodes**. A parent is evicted only after its children, because evicting it would invalidate them.
- A child's saving includes the parent's restore cost if the parent isn't resident.

**Tier choice on eviction:** move to the next tier if `V(g)` there is still above that tier's threshold; otherwise drop.

**Per-tenant quotas:** no tenant's blocks may exceed its quota share of a tier's capacity. This prevents cache-pinning attacks.

**No optimality claim.** Online caching with unknown reuse has no tractable optimum. The policy is **evaluated**, on public traces (Azure, BurstGPT, Mooncake) and synthetic multi-turn traces, against:
- vLLM's LRU and ARC;
- LMCache defaults;
- an **offline size-aware Belady oracle**, which gives the gap to the best possible.

## 3. Admission (S2 router, S3 llm-d scorer) (F3, F7, F18)
- **S1 has no runtime admission.** vLLM has no documented hook for it, and Lamport doesn't use `scheduler_cls`. In S1, Lamport sets `max_num_seqs` and the token budget per step **statically** from the plan at launch.
- In S2/S3, admission happens **before** the engine, per instance:

```
admit(r, i) if  sim_table_i[ state_i + r ].p99_TPOT ≤ target(r.class)
           and  sim_table_i[ state_i + r ].p99_TTFT ≤ ttft_target(r.class)
```
- **Simulator tables.** `sim_table` comes from the event simulator and includes the prefill interference of `r` (`cost-model.md` §8). It is indexed by (batch bucket, Σc bucket, max-c bucket, pending prefill tokens).
- **Priority classes:** `critical` / `standard` / `sheddable`, using the same names as the Gateway API Inference Extension.
  - Sheddable requests are rejected first.
  - Critical requests may use reserved headroom.
- **Fairness, so long requests aren't starved:**
  - a request's priority rises with its waiting time (aging);
  - each pool reserves a share of KV capacity for long requests (from the plan).
  - Pure throughput-maximising admission would starve long contexts, so it is **not** used.
- **When not admitted:** try another instance in the pool → spill to another pool if it meets the target → queue with a deadline → **reject with HTTP 429** and `retry-after`. Rejections are counted. Once a request is admitted, it is never dropped (A9).

## 4. Pools, sessions and length estimation (F25)
**Expected context** of a request = prompt length + expected output.
- **Prompt length:** estimated from request bytes and the model's bytes-per-token ratio. No tokenisation in the router (N15). Only pool membership needs this, and errors near pool boundaries are cheap.
- **Expected output:** learned per **route class**, where route class = (model, tenant, endpoint, declared task class).
  - Use `max_tokens` only when present and below the learned p90.
  - **Reasoning models** have their own class, with thinking tokens included.

**Session affinity:**
- A verified session id keeps a session on its instance.
- A session moves to another pool only when its context passes the boundary by a hysteresis margin (e.g. 20%).
- When it moves, its KV travels through the **shared KV store** (LMCache/Mooncake/HiCache storage tier, or NIXL), so the prefix isn't recomputed.

**Instance choice within a pool (F11):**
- Candidates = the instances holding the longest matching prefix (text-level prefix tree, per tenant), plus `d` random instances (power-of-d).
- Pick the lowest predicted TPOT after admission, with a prefix-hit bonus.
- Prefix affinity is **bounded by load**: an instance over `(1+ε)×` average load is skipped (bounded-load consistent hashing).
- `d` is chosen from the staleness × request-rate product (Mitzenmacher, "the power of old information").

## 5. Pool sizing (controller) (F3, F15)
- **Pool sizing**, not plan merging, is the real problem. The planner sizes instance counts per plan with a queueing model (multi-class M/G/c approximation), checked by the event simulator.
- It reports regret against a per-cell oracle.
- It always compares against **one pool with context-aware admission**. Separate pools are used only if they win after the pooling loss: two half-size pools need more capacity for the same tail.
- **Standby capacity** is warm, not slept:
  - pre-launched idle instances, or scaled-to-zero instances with warm compile caches;
  - managed by process control (S2 launcher; Kubernetes replica counts in S3).
- Standby host memory is charged against the host KV tier.
- Dev-mode sleep endpoints are not used.

## 6. HAL mode moves (backend worker)
1. Fill order:
   - weights per plan;
   - then active KV in the fast tier up to its budget, with newest blocks fast (they are written every step);
   - then the next tier.
2. Admission: streaming is allowed only within the feasibility bound `X_max` (`cost-model.md` §7).
3. Promotion: when blocks are freed, promote slow-tier blocks as best-effort traffic (no deadline). They use only the bandwidth left after demand and prefetch (`cost-model.md` §6).
4. Prefetch: per layer, `prefetch_layers` ahead, as deadline traffic.
5. Static-schedule chips: moves are submitted with dependencies and windows (`hal.md`); admission uses measured completion times.

## 7. Workload estimation and feedback stability (O5, F26)

| Statistic | Method | Windows |
|---|---|---|
| Arrival rate per route class and pool | decayed counts | 1 min, 10 min, 1 h |
| Prompt/output length distributions | log-bucket histograms aligned with pool buckets | same |
| Prefix reuse rate | decayed hit counts per prefix-tree node | 10 min |
| Expert popularity | engine EPLB statistics | 10 min |
| Measured/predicted step time | per instance, pushed every second | 1 min, 1 h |

**Stability rules:**
- Live settings (admission tables, spill rules) change every second, but by at most a bounded step.
- Pool sizes change only if the new size has held for ≥ 10 minutes and the gain exceeds the change cost.
- Recalibration is damped and bounded (`cost-model.md` §10).
- If measured error exceeds 25% for 5 minutes, freeze all automatic changes and alert.
- Re-plan when the 1-hour distributions move beyond a threshold or calibration changes by > 10%. A new plan applies to new or standby instances; running instances keep theirs.

## 8. Open items
- The exact metadata available to vLLM `CachePolicy` and SGLang HiCache policies (to verify against current source).
- How much the value-per-byte policy gains over ARC, measured in the headroom test's trace runs.
