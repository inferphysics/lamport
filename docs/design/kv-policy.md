# Runtime KV policy, admission and workload estimation

Version 3, 2026-12-05. Rewritten against the **verified** engine and llm-d interfaces (second review R2-11, R2-13, R2-15, R2-17, R2-18, R2-20).

## 1. What matters at runtime

All requests in a decode batch wait for the same step. So the runtime levers are:
- the fast-tier split;
- batch composition (admission);
- which requests share an instance (pools, affinity);
- moves;
- which inactive KV stays in offload tiers.

| Lever | Where it acts | Section |
|---|---|---|
| Eviction order in the engine's CPU offload tier | vLLM `CachePolicy`; SGLang HiCache | §2 |
| Admission, priority, pool choice, affinity, per-tenant KV quotas | llm-d filter + scorer + flow control (S3); Lamport router (S2, v0.3) | §3–4 |
| Pool sizes | controller | §5 |
| Moves and promotion | HAL worker (HAL mode) | §6 |

## 2. Engine KV policy (S1 and up) (R2-11, R2-18)

### What the interface actually allows
**vLLM** (verified 2026-12-05, `vllm/v1/kv_offload/cpu/policies/base.py`):
- `CachePolicy` orders **eviction in the CPU offload tier** only.
- Its inputs are `insert(key, chunk, req_context)` and `on_request_finished(...)`. `req_context` exposes only offload-key positions: no tenant, session, priority or request class.
- Methods run under the tiering manager's lock in the scheduler process, so they sit on the critical path of every step.
- What gets offloaded at all is set by the connector's store settings, which Lamport generates at launch.
- GPU prefix-cache eviction isn't pluggable.

**SGLang:** a HiCache storage backend and its eviction policy (scope to be verified the same way before coding).

### What Lamport provides
1. **Launch settings** for the offloading connector: which tiers, sizes and store thresholds, derived from the plan.
2. **An eviction order for the CPU tier**, GDSF-style, using only what the interface exposes:
   ```
   H(g) = L + λ(g) · S(len(g), tier) / size(g)
   ```
   - `g` = a radix-compressed prefix path (one node per request path, not per block).
   - `λ(g)` = the decayed hit rate.
   - `S(len, tier)` = the saving per hit (recompute − restore), **looked up in a table** that the controller publishes from the cost model. So there's no second cost model in the engine (one cost model, principle 2).
   - On eviction, `L` = the evicted `H` (aging).
   - Deletion from the heap is lazy.
3. **Request metadata upstream (first upstream deliverable):** a PR adding `req_context.tags` (a dict filled from the request's `extra_args`) to vLLM's cache policies.
   - With it, the policy can use tenant, session and priority.
   - Until it lands, it can't, and Lamport claims nothing that depends on it.

### Budgets, to be benchmarked before committing to pure Python
- **Time:** < 100 µs added per scheduling step at the p99, measured at **1M blocks and 128k-token requests**. A finished 32k request is one radix-path update, not 2,048 block updates.
- **Memory:** ≤ 64 bytes per tracked block + 300 bytes per radix node. For example, 500k blocks ≈ 60 MB. The budget is stated per block, not as a fixed total.
- **Fallback:** if the benchmark fails, the same policy moves to a small native extension (Rust via PyO3), keeping the same interface. This is named now, so it isn't improvised later.

### Evaluation
- On public traces (Azure, BurstGPT, Mooncake) and synthetic multi-turn traces.
- Against vLLM LRU, ARC, LMCache defaults and an offline size-aware Belady oracle.
- **The gain from the CPU-tier policy alone is reported as measured, not promised.** N9's PCIe gain is expected mainly from admission, pools and sizing (§3–5).

## 3. Admission and priority (R2-13, R2-15)

### S3: inside the llm-d scheduler (v0.2)
llm-d scheduling has filters, scorers (0–1, weighted per profile) and a picker, plus Gateway API Inference Extension **flow control** (priority queues, saturation detection, shedding of negative-priority requests). Lamport fits into these pieces and doesn't run its own queue:

| Lamport piece | llm-d extension | Behaviour |
|---|---|---|
| Pool filter | filter | Keeps instances of the pool for the request's context bucket (with session hysteresis). Never empties the set: if the pool is empty, it passes all instances |
| SLO filter | filter | Removes instances where the simulator table predicts p99 TPOT/TTFT over target. If none remain, it passes the least-violating instance and marks the request "at risk", leaving the queueing to flow control |
| TPOT scorer | scorer | Score from predicted TPOT after admission (higher = more headroom) |
| Saturation signal | flow control's saturation detector, if it can be extended (to verify); otherwise exported as a metric the detector reads | Saturation means no instance has SLO headroom for the request's priority band |
| Tenant KV accounting | filter | Enforces per-tenant KV quotas at admission (moved here from the engine, R2-11) |

- **Priorities:** GIE integer `priority` (higher = more critical; negative = sheddable). Lamport's route classes map to integer bands. Flow control does the queueing and shedding; Lamport supplies the signals.
- **Fairness:** aging is applied through flow control's ordering within a band if it supports that (to verify); otherwise through a per-pool KV reservation for long requests, set in the plan.
- **Plugin packaging:** llm-d plugins appear to be compiled into the scheduler image. Lamport ships a **pre-built scheduler image** that includes its plugins, plus the Go module for operators who build their own. Registration is to be verified before coding (architecture §12).

### S2: the Lamport router (v0.3)
For deployments without a gateway. Admission across router replicas uses **leases**:
- the controller grants each replica a bounded share of each instance's headroom (tokens of KV and batch slots);
- leases are renewed every second from engine deltas;
- a replica admits only within its lease.
- The admission error is bounded by the lease size, not by R × rate × staleness. The 1,000-instance scale test checks it.

## 4. Pools, sessions and affinity (R2-15, R2-20)

**Expected context** = prompt length + expected output.
- **Prompt length:**
  - from the request body: bytes × bytes-per-token for text;
  - per-part rules for images (encoder tokens per image from the model config), tool schemas and base64 (decoded size).
  - The body is **buffered** up to the size limit, because fields can appear anywhere in the JSON.
- **Expected output:** learned per route class = (model, tenant, endpoint, declared task class). Reasoning models get their own class.

**Instance choice across many router or scheduler replicas:**
- **Rendezvous hashing with bounded load** over (tenant, first prefix chunk) gives the same affinity candidate on every replica. No shared prefix tree is needed.
- Candidates = that instance + `d` random instances. Choose by predicted TPOT with a prefix-hit bonus. Instances over `(1+ε)×` average load are skipped.
- In S3, llm-d's own prefix scorer can be used instead. Lamport's TPOT scorer is combined with it by profile weights.

**Sessions:**
- A verified session id keeps a session on its instance.
- It moves to another pool only when its context passes the boundary by a hysteresis margin.
- When it moves, its KV goes through the shared store **only if the source and destination KV layouts are compatible** (same TP, page size and format, or a store that re-lays out KV). Otherwise the prefix is recomputed and the cost is charged.

## 5. Pool sizing (controller) (R2-17, R2-20)
- **Model:** the event simulator, with a state-dependent processor-sharing approximation for fast sweeps. Continuous batching doesn't fit M/G/c.
- Regret is reported against a per-cell oracle, and pools are always compared with one pool plus context-aware admission.
- **Asymmetric hysteresis:**
  - scale **up** when predicted SLO attainment falls below target for 30–60 s;
  - scale **down** only after ≥ 10 minutes of surplus.
- **Drain protocol** (N7):
  1. De-register the instance from routing.
  2. Stop admission to it.
  3. Wait for in-flight requests up to `max_drain_s` (default 600 s).
  4. Hand remaining sessions' KV to the shared store where layouts are compatible.
  5. Then stop the process (Kubernetes `terminationGracePeriodSeconds` ≥ `max_drain_s`).
- **Standby:** warm pre-launched instances, charged against the host KV tier. No dev-mode endpoints.

## 6. HAL mode moves
1. Fill order:
   - weights per plan;
   - active KV in the fast tier up to its budget, newest blocks fast;
   - then the next tier.
2. Admission within the streaming bound `X_max^overlap` (`cost-model.md` §8).
3. Promotion as best-effort traffic; prefetch as deadline traffic.
4. Static-schedule chips: moves are submitted with dependencies and windows (`hal.md`); admission uses measured completion times.

## 7. Workload estimation and stability

| Statistic | Method | Windows |
|---|---|---|
| Arrival rate per route class and pool | decayed counts | 1 min, 10 min, 1 h |
| Prompt/output length distributions | log-bucket histograms aligned with pool buckets | same |
| Prefix reuse rate | decayed hit counts per radix node | 10 min |
| Expert popularity | engine EPLB statistics | 10 min |
| Measured/predicted step time | per instance, pushed every second | 1 min, 1 h |

**Stability:**
- Tables change by bounded steps.
- Pools change under asymmetric hysteresis (§5).
- Recalibration is damped, with freeze and recovery as in `cost-model.md` §11.
- A new plan applies to new or standby instances only.
