# Runtime KV policy and workload estimation

Status: draft, 2026-12-05. This is the runtime core: what Lamport decides about KV, batches and requests while serving.

## 1. Key observation

In decode, every request in a batch waits for the same step, and each step reads **all** weights and **all** KV of that batch. For dense attention:
- **step time depends on how many bytes sit in each tier, not on which request's KV sits where;**
- so moving request A's KV to the slow tier instead of request B's costs the same per step.

The decisions that matter are therefore:
1. **The fast-tier split**: weights vs KV vs scratch (from the plan).
2. **Batch composition**: how many requests, with how much total context, share an instance (admission + routing).
3. **Which requests share an instance**: pools by context length (routing).
4. **Moves**: what to move between tiers and when, without hurting demand reads (prefetch, promotion, offload).
5. **Inactive KV**: what to keep, offload or drop: finished turns, preempted requests, shared prefixes.

Per-request placement matters only when attention is sparse (HiSparse-style), when requests have different priority classes, or when only part of the batch is processed in a step. Those are later extensions.

## 2. Policy by mode

### 2.1 Engine mode (capacity tiering, v0.2)

Active requests' KV must be on the GPU. Lamport steers the engine through the plugin:

| Decision | Rule | Applied through |
|---|---|---|
| **Admission cap** | Admit while predicted p99 TPOT(batch, Σctx) ≤ target and active KV fits in GPU. Table lookup from the plan | Router (S2); plugin cap on running requests (S1) |
| **Inactive KV: offload vs drop** | Value per byte = P(reuse within horizon) × (recompute time − restore time) / bytes. Keep the highest values in GPU memory, then host memory, then NVMe; drop the rest | vLLM `CachePolicy`; SGLang HiCache storage backend |
| **Reuse probability** | Per prefix: counts of hits in sliding windows, plus session signals (multi-turn chats with a conversation id). Finished turns of active sessions get a high probability for a few minutes | Plugin, from the policy table's weights |
| **Preemption victim** | When KV runs out: preempt the request with the most latency slack. Swap to host if restore time < recompute time (cost model); otherwise recompute | Engine preemption hooks where available; otherwise admission caps prevent it |
| **Prefetch on resume** | Restore a preempted or returning request's KV layer by layer ahead of its first step, when the connector supports layer-wise loading | Connector load hooks |

Baseline to beat: the engine default (LRU offload, recompute on preemption).

### 2.2 HAL mode (streaming tiers, v0.2 GPU backend / v0.3 vendors)

Active KV may live in slow tiers and is read during decode.

1. **Fill order:** weights per plan → KV of active requests in the fast tier, up to the KV budget → the rest of active KV in the next tier (the newest blocks of each request stay fast, because they are written each step).
2. **Admission:** admit while `step_time(bytes per tier)` ≤ TPOT target, using the closed form for the current bytes per tier (table + one multiply-add per tier).
3. **Promotion:** when a request finishes and frees fast-tier blocks, promote slow-tier blocks of other requests. Promote only within the link budget left after demand reads, using `move_async` with low priority.
4. **Prefetch:** per layer, issue reads of slow-tier KV one or more layers ahead (`prefetch_layers` from the plan). If the prefetch would exceed the link share, read on demand instead.
5. **Static-schedule chips:** moves are requested with a window; the backend runs them at its next free slot. Admission uses the measured move completion times.

## 3. Hot-path budget (O9, N3)
- Plugin and worker decisions use only precomputed tables plus O(1) arithmetic: < 100 µs per scheduling step.
- Value-per-byte scores are updated incrementally on block events, not recomputed over all blocks.
- The controller updates tables at most every second; heavier analysis runs in its background worker.

## 4. Workload estimation (O5, P4)

| Statistic | How | Windows |
|---|---|---|
| Arrival rate per pool | Counts | 1 min, 10 min, 1 h (exponential decay) |
| Prompt-length and output-length distributions | Histograms on log-spaced buckets aligned with switch-table buckets | same |
| Output length per request | `min(max_tokens, p90 of the route's history)`; no learned model in v0.2 | — |
| Prefix reuse | Hit counts per prefix hash; session ids | 10 min |
| Measured vs predicted step time | Ratio per instance, feeds calibration | 1 min, 1 h |

**Acting on drift** (follows the switching hierarchy in `architecture.md` §3.6):
- **Live settings** (admission caps, spill rules, offload weights): updated every second from the 1-minute window.
- **Pool sizes:** recomputed from the 10-minute window. A wake/sleep happens only if the new size has held for ≥ 10 minutes and the predicted gain exceeds the cost (wake time + lost KV).
- **Re-plan** (new plan library): the background worker re-runs the planner when the 1-hour length distribution moves past a threshold (distance between histograms) or calibration changes by > 10%. New plans apply at the next planned restart, or to standby instances as they wake.

## 5. Open points
- Whether the vLLM/SGLang preemption hooks can be steered from a plugin without `scheduler_cls`. Verify against v0.34 / v0.5.23.
- The size of the gain from the value-per-byte offload policy vs LRU. It is measured in the headroom test's trace runs.
- Extending per-request placement to sparse attention and priority classes.
