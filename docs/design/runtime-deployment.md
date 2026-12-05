# Runtime deployment, controller and safety

> **Dropped by decision 0009 (2026-12-05).** Only `lamport serve` survives, as a launcher (`python/lamport/serve.py`): it runs the plan's `engine-launch-v1` settings as an argv array with allow-listed, range-checked flags and environment (`security.md` §4). The engine KV policy, the controller and the llm-d plugins are not built (Q3-GPU and Q3-HAL failed their bars; `headroom-report.md`).

Version 3, 2026-12-05. Fixes the second review's R2-12, R2-13, R2-15, R2-16, R2-17, R2-19, R2-20 and R2-22. Security is in `security.md`; KV, admission and pools are in `kv-policy.md`.

## 1. Components

| Component | Language | Runs where | Job |
|---|---|---|---|
| **`lamport serve`** (launcher) | Rust core, Python CLI | wraps the engine command | Generates the engine's official config from the plan: a vLLM `--config` YAML, a `kv_transfer_config` JSON, environment such as `VLLM_PP_LAYER_PARTITION`, or the SGLang equivalents. Then it execs the engine. Only allow-listed flags and variables (`security.md`) |
| **Engine KV policy** | Python (upstream-able), native fallback named | inside the engine, through `CachePolicy` / HiCache | CPU-tier eviction order (`kv-policy.md` §2) |
| **Controller** | Rust | separate process; 2 replicas with leader election | Plan library, pool sizing, workload estimation, table publishing, scaling and drain, re-plan worker |
| **llm-d plugins** (S3) | Go | compiled into a Lamport build of the llm-d Router (endpoint picker) | Pool filter, SLO admitter, TPOT scorer, tenant KV accounting, optional saturation detector (`kv-policy.md` §3) |
| **Router** (S2, v0.3) | Rust | stateless replicas | For deployments without a gateway; admission leases |
| **Planner** | Rust core + Python API | CLI, or the controller's worker | Plans, pool sizes, simulator tables |

The decision logic lives once, in `lamport-route` (Rust). The Go plugins port the table-lookup part, and the golden vectors keep them identical.

## 2. Deployment shapes (R2-12, R2-22)

| Shape | Release | Components | What the user gets |
|---|---|---|---|
| **S1 Single engine** | v0.2 | `lamport serve` + engine KV policy | **One command**, `lamport serve --plan plan.json -- <engine args>`: a planned config (TP/PP, offload settings, batch caps, token budget) and a better CPU-tier eviction order. No runtime admission |
| **S3 Kubernetes with llm-d** | v0.2 | controller + Lamport build of the llm-d Router + engine KV policy; pools are Deployments | Context pools, SLO admission (HTTP 429), TPOT scoring, priority bands, per-tenant KV quotas, pool sizing and drain. Flow-control queueing if the operator enables it |
| **S2 Pools without Kubernetes** | v0.3 | + Lamport router (leases) + process launcher | Same as S3, without a gateway |

## 2a. Packaging the llm-d plugins (decision 0006)
- **Image:** `lamport-epp` is built from llm-d-router's runner. `main.go` registers Lamport's plugins (Beta stability, so no experimental flag is needed) and then runs the stock runner.
- **Releases:** one image release per llm-d-router minor release. It is tested in the compatibility matrix (A10).
- **Go module:** for operators who build their own picker, `go/llmd-plugins`, registered with one call: `lamport.RegisterAll()`.
- **Config:** an `EndpointPickerConfig` snippet that adds the Lamport plugins to a scheduling profile, with weights, next to llm-d's own plugins.
- **Isolation:** every plugin entry point recovers from panics.
- **Upstream track:** propose the table-driven predictor (and possibly the pool filter) upstream. Once accepted, operators need no custom image.

## 3. Communication and realistic latencies (R2-19)

| Channel | Mechanism | Update latency | On failure |
|---|---|---|---|
| Controller → llm-d plugins / router: admission, switch and saturation tables | gRPC stream, mTLS, signed snapshots | < 1 s | Keep the last-good table; staleness alarm |
| Controller → engine KV policy: savings table `S(len, tier)`, settings | node-local file written by the controller's agent (S1/S2), or a ConfigMap (S3) | file: < 1 s; ConfigMap: ~10–90 s (kubelet sync) | Keep last-good. These tables change on calibration timescales (minutes), so ConfigMap latency is acceptable |
| Engines → controller: metrics deltas | stat-logger plugin or sidecar, gRPC push every second | 1 s | Instance "unknown" after 3 misses; no new load |
| Controller → Kubernetes: replica counts, drain | Deployment patches, scoped RBAC | seconds | Retry with backoff; pool marked degraded |

**Tables never expire into a different policy.** Version numbers are monotonic and kept in the table store. A rollback is issued as a new version.

**Controller high availability:**
- **S3:** a Kubernetes Lease; failover < 10 s.
- **S2:** etcd-backed. A lock-file mode exists but is labelled **single-host, no HA**.

## 4. Turning Lamport off (R2-17)
Every component has a **local** off switch that doesn't depend on the controller:

| Component | Local switch | Effect |
|---|---|---|
| Engine KV policy | `LAMPORT_OFF=1` or a file `/etc/lamport/off`, checked every second | Falls back to the engine's built-in policy order |
| llm-d plugins | Plugin config flag, or the same file on the endpoint-picker pod | Filters pass everything; the scorer returns a neutral constant; the admitter admits |
| Router (v0.3) | Admin endpoint on a Unix socket, or the file | Least-load routing |
| Controller | `lamport off` (authenticated) | Publishes pass-through tables and stops scaling |

**A9 for launch settings:**
- Turning Lamport off doesn't revert launch settings (TP, PP, batch caps) without a restart.
- Those settings are guarded **before** deployment by `lamport bench` (§5), not live.

## 5. "Never worse than default" (A2) (R2-16)
- **Launch settings** (S1 and all shapes):
  - `lamport bench` runs an offline A/B before the settings are applied: the generated config vs the engine's default config on the user's hardware and a replayed or synthetic trace.
  - The settings are applied only if Lamport wins or ties.
- **Live policies, S3 (randomised canary):**
  - **Unit:** the session (or tenant when there's no session), hash-assigned to arm A (default scheduling profile + engine default eviction) or arm B (Lamport).
  - **Capacity:** equal-capacity arms during a bounded canary window (e.g. 1 hour per day). Outside the window, the result is extrapolated, and the canary is re-run after every plan or version change.
  - **Statistics:** per-request SLO attainment and goodput, with a cluster-robust variance per session, and a sequential test (mSPRT on request-level outcomes).
- **Live policies, S1 (switchback):**
  - The KV policy alternates with an exact re-implementation of the engine's default order, in windows of ≥ 30 minutes.
  - The first 10 minutes of each window are a **washout**, excluded from the test, so cached content from one arm doesn't bias the next.
- **Prediction guard (separate from A2):** if measured error is above 25% for 5 minutes, automatic changes freeze (with recovery, `cost-model.md` §11).

## 6. Drain and scaling
- Defined in `kv-policy.md` §5: asymmetric hysteresis (up in 30–60 s, down after ≥ 10 min) and a 5-step drain with `max_drain_s`.
- An admitted request is never lost.
- Rejections at admission (HTTP 429 from the gateway or router) are counted.

## 7. Upgrades and version skew
- Components support **N−1** versions of each other's table schemas and protocols.
- Upgrade order: controller → llm-d plugins/router → engine KV policy.
- An unknown major version keeps the last-good table and alerts.

## 8. HAL mode
- Without vLLM/SGLang, a `lamport-worker` drives the backend through the HAL (the GPU validation backend or a vendor runtime).
- For vendor chips in production, the vendor's own engine plugin keeps serving. Lamport connects at HAL L0 (describe, metrics, estimate), and adds L1/L2 only if a pilot wants them (`hal.md`).

## 9. Engine KV policy footprint
- Pure Python plus `cryptography` (for verifying signed tables; `security.md`).
- Import time < 200 ms.
- Memory per tracked block as in `kv-policy.md` §2.
- With no config, it behaves exactly like the engine default.
