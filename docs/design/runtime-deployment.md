# Runtime deployment, router, controller and safety

Version 2, 2026-12-05. Fixes review findings F10, F11, F13, F14, F16, F18, F19, F23, F24, plus rolling upgrades from F26. Security is in `security.md`.

## 1. Components

| Component | Language | Runs where | Job | Never |
|---|---|---|---|---|
| **Engine KV policy** | Python (upstream-able) | inside each vLLM/SGLang process, via `CachePolicy` / HiCache | keep/offload/drop decisions for inactive KV (`kv-policy.md` §2) | block a step; raise into the engine |
| **Launch config generator** | Rust core, via the Python API | CLI / controller | engine flags from the plan: TP, uneven PP, offload, `max_num_seqs`, token budget | — |
| **Controller** | Rust | separate process, 2 replicas with leader election | plan library, pool sizing, workload estimation, table publishing, process control, re-plan worker | sit on the request path |
| **Router** (S2) | Rust | stateless replicas behind any load balancer or gateway | admission, pool choice, affinity, proxy | tokenise; hold state that can't be rebuilt |
| **llm-d scorer** (S3) | Go | inside the llm-d inference scheduler | the same decisions as the router, as a scorer/filter plugin | — |
| **Planner** | Rust core + Python API | CLI, or the controller's re-plan worker | plans, pool sizes, simulator tables | run on the request path |

The decisions are defined once, in `lamport-route` (Rust). The Go scorer is a port of the table-lookup part only, about 300 lines. Both must reproduce the shared golden vectors exactly.

## 2. Deployment shapes

| Shape | Components | What the user gets |
|---|---|---|
| **S1 Single engine** | engine KV policy + launch config | Better offload decisions; a planned config (TP/PP, offload, batch caps). Activated by one flag (A1). **No runtime admission** (F18) |
| **S2 Pools, no Kubernetes** | + controller + router + Lamport launcher (process control) | Context pools, admission, priorities, session affinity, pool sizing |
| **S3 Kubernetes** | engine KV policy + controller + **llm-d scorer plugin**; pools are Kubernetes Deployments | Same as S2, inside the operator's existing llm-d scheduler (F16). Dynamo: once a scoring hook exists upstream (proposed) |

## 3. Communication (F13)

| Channel | Mechanism | Failure behaviour |
|---|---|---|
| Controller → router / scorer / engine policy: tables | Versioned, **signed** snapshots (plan library id, version, hash). Router and scorer subscribe over gRPC with mTLS. The engine policy reads them from a local file the controller updates (S1/S2) or from a ConfigMap (S3) | **Last-good tables never expire into a different policy.** When stale, they raise alarms only. Revert to pass-through only on operator action or a version incompatibility |
| Engine metrics → controller | Compact **push deltas** every second (gRPC stream, protobuf) from a small sidecar, or from the engine's stat-logger plugin. Prometheus endpoints remain for humans | Instance marked "unknown" after 3 missed intervals; no new load routed to it |
| Router → controller: request statistics | Batched push every second | Controller uses engine metrics only |
| Controller → instances: pool sizes | S2: Lamport launcher starts and stops engine processes. S3: patches Deployment replica counts (or drives an autoscaler) | Retry with backoff; pool marked degraded |

**Controller high availability (O10, N16):**
- Two replicas.
- Leader election through a Kubernetes Lease (S3) or a lock file / etcd (S2).
- State is rebuilt from the table store + metrics in < 10 s.
- The standby takes over in < 10 s.

**Scale:**
- One controller handles 1,000 instances: 1,000 small deltas/s, all decisions by table lookup.
- Larger fleets use one controller per deployment group.

## 4. Router (S2) (F10, F11)
- **API:** OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/models`, with streaming pass-through.
- **Recommended placement:** behind an existing gateway that terminates TLS and authenticates clients (`security.md`).
- **Request handling:**
  1. **Parse only what's needed:** model, `max_tokens`, priority/class headers, session id. The body is streamed and not re-serialised.
  2. **Length estimate** from body bytes × the model's bytes-per-token ratio. No tokenisation (N15).
  3. **Pool choice** from the switch table, which is a sorted array of length-bucket boundaries per (model, route class). Binary search, with session hysteresis (`kv-policy.md` §4).
  4. **Candidates:** instances with the longest text-prefix match (per-tenant prefix tree over 256-byte chunks) + `d` random instances; instances over `(1+ε)×` average load are skipped.
  5. **Admission** from simulator tables (`kv-policy.md` §3).
  6. **Proxy** the response stream, with stream count and idle timeouts per tenant.
- **Targets (N15):**
  - < 1 ms added p99 excluding body transfer;
  - ≥ 1 GB/s of request bodies per 8-core replica.
- **Load state:** each replica keeps exact counts of its own in-flight requests and tokens, and merges engine-reported totals every second.
- **Decision logging (F14):**
  - counters for every decision;
  - full logs only for non-default decisions, rate-limited, with a sample of the rest.

## 5. Safety and "never worse than default" (F23, F24)
**Definitions:**
- "Never loses an admitted request" (A9).
- "Rejection at admission" is allowed (HTTP 429) and counted.
- "Never worse" = SLO-attained tokens/s not below the default arm beyond the test margin (A2).

**Turning it off:** `lamport off` (authenticated, `security.md`) publishes a pass-through table:
- the router and scorer route by least load;
- the engine policy uses the engine's default eviction;
- launch configs are unchanged until the next planned restart.

**Enforcing A2:**
- **S2/S3, randomised canary:** requests are hash-assigned to a default arm (default routing, default cache policy, on a small share of instances) or the Lamport arm. A sequential test (e.g. mSPRT) compares SLO-attained tokens/s per token. If Lamport loses beyond the margin, it falls back and explains why. Assignment doesn't depend on Lamport's routing, so it isn't confounded.
- **S1, time-sliced A/B:** the engine policy alternates with the default in time windows, with the same test.
- **Prediction guard (separate from A2):** if measured vs predicted error exceeds 25% for 5 minutes, freeze automatic changes and alert.

**Error handling:**
- Any internal error in the engine policy falls back to default eviction for that call and is counted. It never raises into the engine.
- On an untested engine version (A10), the policy loads in pass-through with a warning.

## 6. Upgrades and version skew (F26)
- Router, scorer, controller and engine policy support **N−1 versions** of each other's table and protocol versions.
- Upgrade order: controller → router/scorer → engine policy.
- Tables carry their schema version. An unknown major version keeps the last-good table and alerts.

## 7. HAL mode
- There is no vLLM/SGLang in HAL mode: the GPU validation backend or a vendor runtime runs the model.
- A `lamport-worker` drives the backend through the HAL. The router and controller are unchanged.
- For vendor chips in production, the vendor's own engine plugin (e.g. their vLLM platform plugin) keeps serving. Lamport connects through HAL L0 (describe, metrics, estimate), and through L1/L2 if a pilot adds them. See `hal.md`.

## 8. Engine policy footprint
- Pure Python; standard library only.
- Import time < 100 ms; memory < 20 MB.
- With no config, it acts exactly like the engine default.
