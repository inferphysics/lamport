# Lamport architecture

Version 3, 2026-12-05. Revised after the independent design review (findings F1–F30); every finding is resolved here or in the linked design documents.

- **Requirements:** `requirements.md`.
- **Rules for every choice:** `engineering-principles.md`.
- **Decisions:** `decisions/`.

Lamport is a memory-aware **planning, sizing and orchestration layer** for LLM inference under vLLM and SGLang:
- **Offline**, it decides what lives where (weights and KV across memory tiers), how the model is split across devices, and how many instances of each plan to run.
- **At runtime**, it keeps those decisions right as traffic changes: KV cache policy, admission, routing across pools, pool sizes.

It never compiles, never writes kernels (except a small attention-merge kernel) and never changes model math.

**Primary target: memory-centric accelerators**, chips whose speed is set by where bytes live across on-package tiers (SRAM, stacked DRAM, LPDDR). Examples: d-Matrix, Fractile, SambaNova. Their memory tiers are where multi-tier placement and sizing pay off most (`cost-model.md` §7).

**GPUs under vLLM/SGLang** are where Lamport is validated and adopted first. There, its value is capacity tiering, admission, pools and sizing (decision 0003).

---

## 1. Design principles
1. **Lamport decides memory and placement; others execute.** Engines and vendor runtimes run kernels and own physical layouts.
   - In engine mode, Lamport **steers** the engines through documented extension points.
   - In HAL mode, it **owns** regions and the logical KV block table.
2. **One cost model.** Planner, admission tables, pool sizing and the simulator all use it. A calibration improvement helps every part.
3. **Heavy work offline, lookups online.** No solver on the request path (O9).
4. **Specs are the contract:** plan IR, machine file, HAL and policy tables, each versioned (§9).
5. **Machines are data.** A new chip is a file; a new model family is one adapter module.
6. **Measured never worse than default** (A2), enforced by a randomised canary.
7. **Production-grade from day one.** Choices are optimal and scalable, backed by evidence and benchmarks, recorded as decisions (`engineering-principles.md`).
8. **Honest claims.** "Exact" only with a proof or a stated relaxation. Heuristics are measured against baselines and oracles. Differences inside the model's error band are ties.

---

## 2. Design qualities

### Optimal, stated precisely (F3, F6)

| Decision | Method | What is guaranteed |
|---|---|---|
| Tier placement for a fixed split and state | LP over access-weighted bytes (`cost-model.md` §2) | Exact for the continuous relaxation. A MILP (HiGHS) when page granularity, whole-tensor realisability or rules bind; its gap is reported |
| Split per topology level | Exhaustive enumeration of the **declared space**: TP/PP/EP/DP degrees per level, DP-attention + EP-MoE, uneven PP, prefill/decode pools | Exact within the declared space. The space is published with every result |
| Uneven PP boundaries | DP over layer groups, with per-stage placement solved in each transition. Separate DPs for the latency objective (Σ stages) and the throughput objective (max stage) | Exact for each objective under the cost model. Cost O(G²·S) placement solves for G layer groups, S stages |
| Collective algorithm per level | Enumeration by α-β cost | Exact over the algorithm set |
| MoE experts | Access-weighted tier placement; EP degree from the split search; runtime balance by the engine's EPLB | Placement exact for the relaxation, given popularity |
| Pool sizing (instances per plan, prefill:decode ratio) | Multi-class queueing model, checked by simulation | Regret against a per-cell oracle reported; always compared against one pool with context-aware admission |
| Admission | Simulator tables with prefill interference; priority classes; aging to prevent starvation | No optimality claim; evaluated on traces |
| KV cache policy | GDSF-style value per byte-second on prefix-tree nodes | No optimality claim; gap to an offline size-aware Belady oracle reported |

**Ties:** plans within the calibrated model error are ties, broken by robustness under parameter uncertainty, then by operational simplicity (P17).

**Lower bounds:** per objective and valid for the whole declared space (`cost-model.md` §9). Every plan reports its gap.

### Scalable

| Dimension | Target | How |
|---|---|---|
| Planner | 1T-parameter MoE, 1,000+ devices, < 10 s on a laptop CPU | Rust core; identical layers collapse into groups; per-level enumeration; replica groups replicated |
| Controller | 1,000 instances per controller, failover < 10 s | Push deltas, table decisions, leader election (`runtime-deployment.md` §3) |
| Router | < 1 ms p99 added excluding body; ≥ 1 GB/s of bodies per 8-core replica | Rust; no tokenisation; affinity candidates + power-of-d; stateless replicas |
| Engine policy | < 100 µs per scheduling step | Per-event updates on prefix-tree nodes; measured |
| Fleet | many deployment groups | One controller per group |

### Adoptable

| Mechanism | Detail |
|---|---|
| One flag | S1: engine KV policy + planned launch config (`runtime-deployment.md` §2) |
| Documented extension points only | vLLM `CachePolicy`/`OffloadingSpec`, SGLang HiCache, llm-d scorer plugins. No `scheduler_cls`, monkey-patching or dev-mode endpoints (A4) |
| Upstream-first | Engine policies in Python, as PRs to vLLM/SGLang; a request-metadata PR if needed; a Dynamo scoring-hook proposal |
| Fits existing clusters | Go scorer plugin inside the llm-d scheduler; the standalone router only where there's no gateway |
| Vendors | Start at HAL L0 + sizing + plan export (≤ 1 engineer-week); L1/L2 only when wanted (`hal.md`) |
| Trust | Measured never worse (canary), explainable decisions, security by default (`design/security.md`), no telemetry |

---

## 3. System overview

```
                  ┌────────────────────────────────────────────────────────────┐
  OFFLINE         │ PLANNER AND SIZING (lamport-core, Rust; Python API)        │
  machine file ──▶│ specs → cost model → split search × placement LP/MILP      │
  HF config    ──▶│        → bounds, ties → pool sizing (queueing + simulator) │
  workload     ──▶│ outputs: plans (IR), pool sizes, admission tables, reports │
                  └──────────────────────────────┬─────────────────────────────┘
                                                 │ signed table snapshots
  RUNTIME         ┌──────────────────────────────▼─────────────────────────────┐
                  │ CONTROLLER (Rust, 2 replicas, leader election)              │
                  │ workload estimation · pool sizing · tables · process control│
                  └───────┬─────────────────────┬──────────────────────┬────────┘
          tables (gRPC/mTLS)│        tables (file/ConfigMap)│       push deltas  │
  ┌───────────────────────▼──────┐  ┌────────────▼─────────────┐  ┌────┴─────────┐
  │ Lamport router (S2, Rust) or │  │ vLLM / SGLang instances   │  │ metrics       │
  │ llm-d scorer plugin (S3, Go) │─▶│ + Lamport KV cache policy │─▶│ sidecar/plugin│
  │ admission · pools · affinity │  │   (Python, upstream-able) │  └───────────────┘
  └──────────────────────────────┘  └───────────────────────────┘
  HAL MODE: lamport-worker ─▶ HAL ─▶ GPU validation backend · simulator · vendor runtime
```

---

## 4. Components

### 4.1 Specs
- **Machine file:** `design/machine-file.md`. Covers paths, tiers, KV formats, compute, topology, shared stores, capabilities, provenance.
- **Model:** built from a Hugging Face config as layer groups. Each group has:
  - tensor classes (bytes, format, shardable axes);
  - **state-dependent read functions**: dense, MoE expert activation, sliding window, sparse attention, MLA;
  - active-parameter FLOPs;
  - sync ops per split type;
  - speculative/MTP settings.
  - Adapters: `dense_gqa`, `moe`, `mla`, `mtp` [v0.1]; `sliding` [v0.2]; `hybrid_ssm`, `lora`, `multimodal` [v0.3].
- **Workload:** length distributions, arrivals, sessions and prefix reuse, expert popularity, priority classes, route classes, targets, goal.

### 4.2 Cost model
Specified in `design/cost-model.md`:
- state-dependent bytes;
- path model;
- PP latency vs throughput;
- speculative decode;
- deadline-based contention;
- the streaming feasibility bound;
- simulator-based tails;
- per-objective lower bounds;
- calibration with damping and confidence intervals.

### 4.3 Planner (`lamport-core`)

| Module | Job |
|---|---|
| `placement` | LP/MILP over access-weighted bytes per tier, with realisability per target |
| `split` | Enumerate the declared split space; uneven-PP DPs; placement inside |
| `collectives` | α-β algorithm choice per level and message size |
| `pools` | Pool sizing and prefill:decode ratio (queueing + simulator); regret reporting |
| `tables` | Admission tables from the simulator; switch tables (sorted length-bucket arrays per model and route class) |
| `bounds` | Per-objective lower bounds; brute-force checks on small cases |
| `baselines` | Common engine practice, vendor rules, even split, best static budget (sweep) |
| `sim` | Event simulator of engine scheduling (token budget, chunking, preemption, restores) |
| `lower_to` | Shardy, DTensor, engine flags |

### 4.4 Plan IR (F30)
Versioned JSON (`schemas/plan-v1.json`):
- **Structured, no strings to parse:**
  - devices as (level, index ranges);
  - layer groups as `[start, end)` ranges;
  - tensor classes as enums.
- **Realisability per field per target.** Example: `"tiers": {"hbm": 0.85, "host": 0.15}` with `"realisable": {"vllm": "layer", "hal_l1": "exact"}`. Engines can only realise whole layers or named parameters, so the plan records the rounded realisation used for the prediction.
- **Provenance block:**
  - Lamport version;
  - machine and calibration hashes;
  - engine name and version;
  - number formats;
  - the workload cell or distribution optimised for;
  - the declared split space;
  - the bound and the gap.
- **Bindingness:**
  - the split and stage boundaries are binding everywhere;
  - tier placement is binding in engine mode (as realised) and in HAL L1+;
  - for external compilers (`lower_to`) it is advisory.

### 4.5 Runtime
- **KV policy, admission, pools, sessions, workload estimation:** `design/kv-policy.md`.
- **Processes, router, controller, HA, safety, upgrades:** `design/runtime-deployment.md`.
- **Security:** `design/security.md`.

### 4.6 Execution modes
**Engine mode (GPUs, v0.2).** What Lamport controls, and how:

| Lamport decision | How it is applied |
|---|---|
| Split | Generated launch config. One TP size per instance; uneven PP via `VLLM_PP_LAYER_PARTITION` / `SGLANG_PP_LAYER_PARTITION`; only combinations in the tested matrix (A10) |
| Weight tiers | The engine's prefetch offloader settings (group size, number in group, prefetch step, named params). The plan is rounded to what these can express |
| Inactive KV | The Lamport cache policy in the engine's tiered offloading (vLLM `TieringOffloadingSpec` + `CachePolicy`; SGLang HiCache). The cost model charges restore before compute |
| Batch caps, token budget | Static launch settings from the plan (S1); runtime admission is done before the engine (S2/S3) |
| Pools, admission, affinity | Lamport router (S2) or llm-d scorer (S3); pool sizes through process control |

**Plans in space:**
- Pools of instances with different plans, routed by context length, with session affinity and hysteresis.
- They are used only where they beat a single pool with context-aware admission.

**Switching hierarchy:**
1. Table updates: milliseconds.
2. Pool resizing with warm standby instances: seconds to minutes; changes hold ≥ 10 minutes.
3. New plans for new or standby instances only.

**Gain claims by interconnect class** (decision 0003):
- On PCIe GPUs, Lamport's value is capacity tiering, admission, pools and sizing.
- Streaming decode from host memory is for NVLink-C2C and sparse attention (`cost-model.md` §7).

**HAL mode** (GPU validation backend in v0.2; vendor pilots from v0.3):
- A `lamport-worker` drives a backend through the HAL.
- For vendor chips in production, the vendor's own engine plugin keeps serving, and Lamport connects at HAL L0 (and at L1/L2 if a pilot adds them).

**Upstream track:**
- vLLM/SGLang cache policies and request metadata for policies;
- a Dynamo scoring hook;
- generalising HiSparse-style streaming to dense attention for C2C systems.

### 4.7 HAL
`hal.md`:
- **Levels:** L0 (describe, metrics, estimate), L1 (regions, budgeted compile as a hint, load/run), L2 (moves with explicit source, destination, dependencies, deadlines; collectives; migrate).
- **Semantics:** an explicit event model, lifetimes, typed errors, cancellation and thread safety.
- **Status:** a Python reference spec now. The PJRT-style C ABI is frozen after the first pilot, with an out-of-process option.

---

## 5. Key flows

**A. Plan and size (`lamport plan`):**
1. Load the specs and validate them.
2. Enumerate the declared split space.
3. Solve placement and the uneven-PP DPs.
4. Compute bounds and mark ties.
5. Size pools.
6. Build admission and switch tables.
7. Write the plan IR, tables and a report (baselines, bottlenecks, the streaming bound, sensitivity).

**B. Single engine (S1):**
1. `vllm serve … --lamport-config plan.json` (or the SGLang equivalent) applies the launch settings.
2. The Lamport cache policy loads.
3. Time-sliced A/B enforces A2.

**C. Pools (S2/S3):**
1. The controller starts or scales instances per pool.
2. The router or llm-d scorer admits and routes.
3. Engines push metrics deltas.
4. The controller re-sizes pools under the stability rules, publishes signed tables, and runs the canary.

**D. Vendor pilot:**
1. HAL L0: `describe` gives the machine file, `estimate` calibrates.
2. Sizing studies and plan exports for the vendor's compiler.
3. L1 if the vendor wants budgets applied; L2 if they want Lamport to manage KV.

**E. Validation (`lamport validate`):**
1. Microbenchmarks fit the calibration.
2. The GPU validation backend runs plans.
3. Compare predicted vs measured, dense and MoE (N4).

---

## 6. Repository layout

```
crates/                      Rust workspace
  lamport-core/              cost model, placement, split, pools, tables, bounds, simulator
  lamport-route/             admission, pool choice, affinity + power-of-d (shared decision logic)
  lamport-router/            S2 router binary
  lamport-controller/        controller binary (HA, tables, process control)
  lamport-py/                PyO3 bindings → lamport._core
python/lamport/              Python package (pip install lamport)
  spec/  ir/  cli.py  api    specs from HF configs, plan IR, lower_to, CLI, Python API
  reference/                 NumPy reference cost model and simulator (test oracle)
  policies/vllm/  sglang/    engine KV cache policies (pure Python, upstream-able)
  hal/                       HAL reference spec (Protocol, objects, errors) + conformance tests
  backends/gpu/  sim/        GPU validation backend; simulator backend
go/llmd-scorer/              llm-d scheduler scorer/filter plugin
kernels/triton/              attention merge kernel (AMD)
experiments/headroom/        headroom test (experiment; never imported by product code)
schemas/                     plan-v1, machine-v1, policy-v1 (JSON Schema)
machines/  golden/  docs/  tests/
```

---

## 7. Releases
See `decisions/0004-release-scope.md`:
- **v0.1:** planner and sizing.
- **v0.2:** orchestration on GPUs.
- **v0.3+:** vendor pilot, streaming decode on C2C, C ABI.

## 8. Risks

| Risk | Handling |
|---|---|
| Engine extension points change or lack metadata | Compatibility matrix (A10); upstream PRs; pass-through on untested versions |
| Engines already ship tiering (vLLM RFC #38260 landed) | Contribute the policy upstream; differentiate on planning, sizing, pools and admission |
| Cost model error hides real differences | Calibration, ties within the error band, sensitivity analysis, GPU validation for dense and MoE |
| PCIe physics limits streaming | Claims by interconnect class (0003); streaming bound in every plan |
| llm-d or Gateway API plugin model changes | Go scorer is thin; decision logic stays in `lamport-route` with golden vectors |
| Vendors don't want L1/L2 | L0 + sizing is valuable on its own |
| Controller failure | HA; tables never expire into a different policy |
| Security incidents | `design/security.md`; fuzzing; isolation tests |
| Scope | Fewer things per release, each production-grade (0004) |

## 9. Interface stability

| Interface | Spec | Rule |
|---|---|---|
| Plan IR | `schemas/plan-v1.json` | Minor versions add optional fields; readers ignore unknown fields; a major version is supported alongside the previous for ≥ 2 releases |
| Machine file | `schemas/machine-v1.json` | Same |
| Policy tables | `schemas/policy-v1.json` | Same; signed; components support N−1 |
| HAL | `hal.md` + conformance | Python spec until the pilot; then a C ABI with a version handshake |
| CLI and Python API | semver | Deprecation warnings for one minor release before removal |

## 10. Languages
Chosen by evidence; see decisions 0001 and 0002.

| Part | Language |
|---|---|
| Core (cost model, planner, simulator, decision logic) | Rust |
| Router, controller | Rust |
| Engine KV policies | Python (upstream-able, measured budget) |
| llm-d scorer | Go |
| HAL | Python reference spec; C ABI after the pilot |
| Python API, CLI, specs, reference model, conformance tests | Python |
| GPU validation backend | Python + PyTorch, FlashInfer/Triton; per-step state in Rust |
| Kernels | Triton merge kernel; CUDA C++/CuTe zero-copy experiment in v0.3 |

## 11. Design documents

| Document | Covers |
|---|---|
| `design/cost-model.md` | State-dependent bytes, paths, PP, speculative decode, contention, streaming bound, tails, bounds, calibration |
| `design/kv-policy.md` | Engine KV policy, admission, pools, sessions, workload estimation, stability |
| `design/runtime-deployment.md` | Components, deployment shapes, communication, router, controller HA, safety, upgrades |
| `design/security.md` | Threat model and controls |
| `design/machine-file.md` | Machine file schema, calibration storage |
| `design/gpu-backend.md` | GPU validation backend |
| `hal.md` | HAL specification |
| `headroom-test.md` | Headroom experiment |
| `engineering-principles.md` | Rules for every choice |
| `decisions/` | Decision records |

## 12. Open items (to verify before the code depends on them)
- The metadata available to vLLM `CachePolicy` and SGLang HiCache policies.
- The llm-d scheduler plugin API (current version) and how scorer weights combine.
- Whether the engines' stat-logger plugins can push the deltas, or a sidecar is needed.
- How fast the context-length mix drifts in public traces (pool sizing stability).
- Which parallelism combinations work in each engine (the A10 matrix).
- Whether a vendor compiler honours a memory budget hint (pilot).
