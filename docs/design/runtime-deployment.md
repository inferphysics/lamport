# Runtime deployment, router and safety

Status: draft, 2026-12-05. Covers where Lamport's runtime pieces run, how they talk, the router, and how Lamport stays safe and can be turned off.

## 1. Processes

```
 clients (OpenAI API)
        │
 ┌──────▼───────────┐   policy tables, pool actions   ┌───────────────────────┐
 │ lamport-router   │◀───────────────────────────────▶│ lamport-controller    │
 │ (stateless, N×)  │        load snapshots           │ (one per deployment)  │
 └──┬─────┬─────┬───┘                                 │ plan library, switcher│
    │     │     │  HTTP (OpenAI API, streaming)       │ workload estimator,   │
 ┌──▼──┐┌─▼──┐┌─▼──┐                                  │ pool manager, feedback│
 │eng 1││eng2││eng3│◀── policy pull / metrics ───────▶│ background re-planner │
 │+plug││+plg││+plg│                                  └───────────────────────┘
 └─────┘└────┘└────┘   pool "short-ctx": eng1, eng2 · pool "long-ctx": eng3
```

| Process | Runs where | Job | Must never |
|---|---|---|---|
| **Engine plugin** (`lamport` installed in the engine's env) | Inside each vLLM/SGLang process | Applies the current policy table (KV offload policy, admission caps); exports metrics | Run a solver; raise into the engine; block a step |
| **Controller** | Separate process, one per deployment group | Owns the plan library and switch table; estimates the workload; decides pool sizes, sleeps/wakes instances; pushes policy tables; runs the re-planner in a background worker | Sit on the request path |
| **Router** | Separate process, stateless, any number of replicas | OpenAI-compatible front door; picks pool and instance per request; admission | Hold state that can't be rebuilt in seconds |
| **Planner** | CLI / library, offline or in the controller's background worker | Builds plans and plan libraries | Run on the hot path |

## 2. Deployment shapes

| Shape | What runs | Activation |
|---|---|---|
| **S1 Lite** (one engine, one host) | Plugin only, with an embedded controller thread; no router | `pip install lamport` + one flag (vLLM `--lamport-config auto` via general plugin; SGLang equivalent). Covers A1 |
| **S2 Pools** (several instances, one or more hosts) | Router + controller + plugins | `lamport serve --config deploy.yaml` launches or attaches to engines |
| **S3 Cluster** (Kubernetes, llm-d, Dynamo) | Controller + plugins; routing through the cluster's router via a Lamport scorer | Helm chart; scorer plugin for the cluster router (v0.3) |

S1 gives only engine-local gains (KV offload policy, admission caps, launch config). Pools and context routing need S2.

## 3. Communication

| Channel | Mechanism | Rate | If it fails |
|---|---|---|---|
| Controller → plugin: policy table | Plugin pulls a versioned table over HTTP (S1: in-process). Swapped atomically | on change; poll every 1 s | Plugin keeps the last good table until its TTL (default 60 s), then falls back to engine defaults |
| Plugin → controller: metrics | Plugin exposes Prometheus metrics; controller scrapes | 1 s | Controller marks the instance "unknown" and stops routing new load to it |
| Controller → router: switch table, pool membership, latency tables | Router pulls a versioned snapshot | on change; poll 1 s | Router keeps the last snapshot; if older than TTL, plain least-load routing |
| Router → controller: request stats (lengths, latencies) | Batched push | 1 s | Controller estimates from engine metrics only |
| Controller → engine admin | Engine HTTP admin APIs: vLLM sleep/wake; SGLang release/resume memory occupation; process launch | on pool change | Retry, then mark the instance failed |

All tables carry `(plan_library_id, version, created_at, ttl)`. Every component logs which version it is using.

## 4. Router

**API:** OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/models`, streaming pass-through. Implementation: **Rust** (tokio + hyper), with a target of < 1 ms added latency at p99 and ≥ 10k requests/s per replica. The routing logic is the `lamport-route` crate, also exposed to Python. See `architecture.md` §8a.

**Per request:**
1. **Lengths.** Count prompt tokens with the model's tokenizer (cached; falls back to a byte-based estimate if the tokenizer is too slow). Expected output = `min(max_tokens, learned p90 for this route)`.
2. **Pool.** Look up the switch table by expected total context → pool.
3. **Instance.** For each instance in the pool, score = predicted TPOT after adding this request, from the latency table indexed by (batch, Σ context) − prefix-cache bonus (hash of the first blocks, like SGLang's cache-aware router). Pick the lowest.
4. **Admission.**
   - If the best predicted p99 TPOT meets the target: admit.
   - If not:
     - spill to the next-best pool if it would meet the target;
     - else queue (bounded queue, deadline from the TTFT target);
     - else return HTTP 429 with a `retry-after` value.
   - Every decision is logged with its reason (A8).

**Load state with many router replicas:**
- Each replica counts its own in-flight requests and tokens per instance exactly.
- Every second it adds the engine-reported totals, which include other replicas' traffic.
- Between updates, replicas don't see each other's choices. If every replica sends to the single "best" instance, they all pile onto it.
- **Fix: power-of-two-choices.** Each replica samples two (or `d`) candidate instances in the chosen pool, weighted by free capacity, and picks the better of the two. This is a well-known result: it keeps load nearly even with stale information and no coordination between replicas.
- Prefix-cache affinity is applied inside the sampled set, so cache hits don't override balance.

This keeps the router stateless and horizontally scalable: add replicas behind any load balancer.

**Coexisting with cluster routers** (A7):
- In S3, Lamport doesn't run its own router.
- The routing logic (steps 2–4) is a **library with no I/O**, `lamport.route`. It is wrapped as:
  1. the Lamport router (S2);
  2. a Rust **endpoint picker** speaking the **Kubernetes Gateway API Inference Extension** Endpoint Picker Protocol (Envoy ext_proc). That protocol is the Kubernetes SIG standard that llm-d builds on, so one integration covers any gateway that implements it;
  3. a scorer for the NVIDIA Dynamo router.
- The same logic in every wrapper means the same decisions everywhere.
- *To verify before v0.3:* the current plugin interfaces of the endpoint picker and Dynamo.

## 5. Safety and fallback

**Invariants:**
- **Outputs:** Lamport changes placement, batching and routing, never model math. One caveat: a different split (e.g. TP 4 vs 8) changes the order of floating-point sums, so outputs can differ in the last bits, exactly as with any engine config change. The docs say this plainly; A9 is read as "no numeric changes beyond the engine's own config-to-config variation".
- **No dropped requests:** an instance is slept or restarted only after it is drained. A spilled request is never retried after any tokens were streamed.

**Turning it off (A9):**
- `lamport off`, or the controller API, sets the **pass-through** policy:
  - the router does least-load routing;
  - plugins revert to the engine's default KV policy;
  - admission caps are removed.
- No restart is needed.
- A plugin that hits any internal error reverts to engine defaults for that call and reports it; it never raises into the engine.

**Never worse than default (A2):**
- **Prediction guard:** if measured step time drifts from predicted by more than 25% for 5 minutes, the model is "untrusted". The controller freezes plan changes and reverts to pass-through until recalibrated.
- **Canary** (S2 with ≥ 2 instances per pool): optionally keep one instance on the engine default and compare latency-target attainment per token. If Lamport is worse for 15 minutes, fall back and explain why.
- **Version gate:** the plugin checks the engine version against the compatibility matrix (A10). On an untested version, it loads in pass-through mode with a warning.

## 6. Multi-host and failures
- One controller per deployment group (a set of pools serving one model). The controller is restartable: on start, it rebuilds state from engine metrics within seconds.
- Engine instance failure → router stops sending to it after the first failed health check; the controller wakes a standby or shrinks the pool.
- Controller HA (two replicas with leader election) is v0.3.
- **Scale:**
  - one controller handles up to 1,000 engine instances (1 s loop, table-based decisions);
  - larger fleets use one controller per deployment group;
  - a fleet view across groups (weight residency, O6) is v0.3.

## 8. Engine plugin footprint
- The plugin runs in the engine's scheduler/connector process. Under TP, worker processes need nothing from Lamport except what the connector already moves.
- Dependencies: a thin Python shim + the `lamport-core` native wheel (Rust). It does not import the planner or the solver.
- Import time < 200 ms; memory < 50 MB.
- With no config, it does nothing (pass-through), so installing it is always safe.

## 7. HAL mode
- In HAL mode (our GPU backend, vendor backends), there is no engine. The plugin's role is taken by **lamport-worker**, which runs the backend's `run()` loop with Lamport's batcher and KV block table.
- The router and controller are unchanged. See `gpu-backend.md`.
