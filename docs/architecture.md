# Lamport architecture

Version 4, 2026-12-05. Revised after two internal design reviews. Open items are in §12.

- **Requirements:** `requirements.md`.
- **Rules for every choice:** `engineering-principles.md`.
- **Decisions:** `decisions/`.

Lamport is a memory-aware **deployment planner and sizer** for LLM inference on memory-centric accelerators and on GPUs under vLLM and SGLang. Given a model, a machine and a workload, it chooses the split across devices, the card count and the expert placement, places weights and KV across memory tiers, sizes hardware before silicon, and exports the plan as engine or vendor settings.

> **Scope narrowed by decision 0009 (2026-12-05).** The headroom test (`headroom-report.md`) found the runtime layer (KV policy, admission, routing, pools, runtime moves) failed its bars, while split, card-count and expert-placement selection passed. Runtime sections below are kept as the design record and marked dropped.

It never compiles and never changes model math. Kernel work is limited to an attention-merge kernel, plus one v0.3 experiment.

**Primary target: memory-centric accelerators**, chips whose speed is set by where bytes live across on-package tiers (SRAM, stacked DRAM, LPDDR). Examples: d-Matrix, Fractile, SambaNova. Their memory tiers are where multi-tier placement and sizing pay off most (`cost-model.md` §8). v0.1 ships what these vendors need:
- cost kinds for in-memory compute and dataflow chips;
- shape buckets;
- corrected machine files;
- a calibration kit;
- a vendor-neutral plan export (decision 0005).

**GPUs under vLLM/SGLang** are where Lamport is validated and adopted first. There, its value is choosing the split for MoE models (EP/DP vs TP, ~2× on 8× H100, uncalibrated) and sizing; runtime tiering, admission and pools were dropped (decision 0009).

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

### Optimal, stated precisely

| Decision | Method | What is guaranteed |
|---|---|---|
| Tier placement for a fixed split and state | Closed form for the continuous relaxation (min-max over parallel paths, with capacity filled by access density); a MILP (HiGHS) only for the top candidates after pruning | Exact for the relaxation; the MILP gap is reported |
| Split per topology level | Enumeration of the **declared space** (TP/PP/EP/DP per level, DP-attention + EP, uneven PP, P/D pools), **pruned by lower bounds**, with memoised stage costs | Exact within the declared space up to pruning tolerance (checked against unpruned enumeration on small cases, N6). The space is published with every result |
| Uneven PP boundaries | Default: even stages rebalanced by a min–max heuristic after placement. `--exact-stages`: every contiguous partition, jointly with placement. Stages share no capacity, so each stage's optimum is its own one-stage placement MILP, memoised per layer composition; a lazy branch-and-bound over partitions (bounds first, exact placement only for stages in the current best) under the step's own cycle formula (Σ stages + hops with one group; `max(G·slowest, sum + hops + host)` with G) | `--exact-stages`: exact under the cost model, equal to brute force over every partition (`tests/stages.rs`); seconds on dense models, minutes on large MoE models. Default: exact over even stages only |
| Collective algorithm per level | Enumeration by α-β cost | Exact over the algorithm set |
| MoE experts | Access-weighted tier placement; EP degree from the split search; runtime balance by the engine's EPLB | Placement exact for the relaxation, given popularity |
| Pool sizing (instances per plan, prefill:decode ratio) | Multi-class queueing model, checked by simulation | Regret against a per-cell oracle reported; always compared against one pool with context-aware admission |
| Admission | Simulator tables with prefill interference; priority classes; aging to prevent starvation | No optimality claim; evaluated on traces |
| KV cache policy | GDSF-style value per byte-second on prefix-tree nodes | No optimality claim; gap to an offline size-aware Belady oracle reported |

**Ties:** plans within the **paired** model error are ties, broken by robustness under parameter uncertainty, then by operational simplicity (P17).

**Lower bounds:** per objective, at a stated state, valid for the whole declared space (`cost-model.md` §10). Every plan reports its gap.

**Search complexity (N2):**
- With K split candidates, closed-form placement costs O(K · G² · S) memoised evaluations.
- The MILP runs only on the top few candidates.
- A scale benchmark (1T MoE, 1,000+ devices) runs in CI.

### Scalable

| Dimension | Target | How |
|---|---|---|
| Planner | < 10 s for dense ≤ 405B on ≤ 64 devices; < 60 s for 1T MoE on 1,000+ devices | Rust core; closed-form placement; pruning by bounds; memoisation; layer groups; replica groups replicated |
| Controller | 1,000 instances per controller, failover < 10 s | Push deltas, table decisions, leader election (`runtime-deployment.md` §3) |
| llm-d plugins | inside the scheduler's per-request budget | Table lookups only |
| Router (v0.3) | < 1 ms p99 added excluding body; ≥ 1 GB/s of bodies per 8-core replica | Rust; no tokenisation; rendezvous affinity + power-of-d; admission leases |
| Engine policy | < 100 µs per step at p99, at 1M blocks and 128k requests | Radix-compressed nodes, lazy heap, savings table; native fallback named |
| Fleet | many deployment groups | One controller per group |

### Adoptable

| Mechanism | Detail |
|---|---|
| One command | S1: `lamport serve --plan plan.json -- <engine args>` generates the engine's official config and execs it (`runtime-deployment.md` §2) |
| Documented extension points only | vLLM config files, `kv_transfer_config`, `CachePolicy`; SGLang HiCache; llm-d filters/scorers and GIE flow control. No `scheduler_cls`, monkey-patching or dev-mode endpoints (A4) |
| Upstream-first | Engine policies in Python, as PRs to vLLM/SGLang; a request-metadata PR if needed; a Dynamo scoring-hook proposal |
| Fits existing clusters | Go plugins compiled into a Lamport build of the llm-d Router (`lamport-epp` image + Go module), with a table-driven predictor proposed upstream so operators eventually need no custom image; the standalone router (v0.3) only where there's no gateway |
| Vendors | v0.1: sizing, calibration kit, vendor-neutral export. HAL L0 ≤ 1 engineer-week; L1/L2 only when wanted (`hal.md`) |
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
  │ llm-d plugins (S3, Go) or    │  │ vLLM / SGLang instances   │  │ metrics       │
  │ Lamport router (S2, v0.3)    │─▶│ + Lamport CPU-tier policy │─▶│ sidecar/plugin│
  │ filters·scorer·flow control  │  │ launched by lamport serve │  └───────────────┘
  └──────────────────────────────┘  └───────────────────────────┘
  HAL MODE: lamport-worker ─▶ HAL ─▶ GPU validation backend · simulator · vendor runtime
```

*Decision 0009:* the RUNTIME half of this diagram (controller, llm-d plugins / router, CPU-tier policy) is dropped. What remains is the offline planner, `lamport serve` as a launcher, and HAL mode for validation and vendor pilots.

---

## 4. Components

### 4.1 Specs
- **Machine file:** `design/machine-file.md`. Covers:
  - cost kind;
  - per-device paths and shared nodes;
  - tiers and KV formats;
  - compute and topology;
  - vendor totals with a consistency check;
  - shape buckets and move windows;
  - provenance;
  - the vendor calibration kit.
- **Model:** built from a Hugging Face config as layer groups. Each group has:
  - tensor classes (bytes, format, shardable axes);
  - **state-dependent read functions**: dense, MoE expert activation, sliding window, sparse attention, MLA;
  - active-parameter FLOPs;
  - sync ops per split type;
  - speculative/MTP settings.
  - Adapters: `dense_gqa`, `moe`, `mla`, `mtp` [v0.1]; `sliding` [v0.2]; `hybrid_ssm`, `lora`, `multimodal` [v0.3].
- **Workload:** length distributions, arrivals, sessions and prefix reuse, expert popularity, priority classes, route classes, targets, goal.

### 4.2 Cost model
Specified in `design/cost-model.md` (v3):
- cost kinds: layerwise, dataflow, in-memory compute;
- state-dependent bytes (touched experts across DP ranks, slowest EP device, cold-expert misses);
- path model;
- PP with in-flight groups G;
- speculative decode with per-position acceptance and sequential drafts;
- deadline-based contention;
- overlap and serial streaming bounds;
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
| `export` | Vendor-neutral plan export (`hal.md` §7); Shardy, DTensor; engine configs for `lamport serve` |
| `calibrate` | Fits calibration from engine traces or the vendor calibration kit |

### 4.4 Plan IR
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
*Dropped by decision 0009* except `lamport serve` as a launcher. The documents below are the design record.
- **KV policy, admission, pools, sessions, workload estimation:** `design/kv-policy.md`.
- **Processes, router, controller, HA, safety, upgrades:** `design/runtime-deployment.md`.
- **Security:** `design/security.md`.

### 4.6 Execution modes
**Engine mode (GPUs, v0.2).** What Lamport controls, and how. *Decision 0009 keeps the split, weight-tier and static batch-cap rows; the inactive-KV policy and the pools/admission/affinity rows are dropped.*

| Lamport decision | How it is applied |
|---|---|
| Split | `lamport serve` writes the engine config. One TP size per instance; uneven PP via `VLLM_PP_LAYER_PARTITION` / `SGLANG_PP_LAYER_PARTITION` (verified in source, `export-translation-notes.md`); only combinations in the tested matrix (A10) |
| Weight tiers | The engine's prefetch offloader settings (group size, number in group, prefetch step, named params). The plan is rounded to what these can express |
| Inactive KV | Offloading connector settings from the plan, plus Lamport's **CPU-tier eviction order** (vLLM `CachePolicy`, which has no request metadata until the upstream PR lands; SGLang HiCache). The cost model charges restore before compute |
| Batch caps, token budget | Static launch settings from the plan (S1); runtime admission is done before the engine (S2/S3) |
| Pools, admission, affinity, tenant quotas | llm-d Router plugins: pool filter, SLO `Admitter`, TPOT scorer, tenant accounting, optional `SaturationDetector` (S3, v0.2); Lamport router (S2, v0.3); pool sizes through Kubernetes replica counts with drain |

**Plans in space:**
- Pools of instances with different plans, routed by context length, with session affinity and hysteresis.
- They are used only where they beat a single pool with context-aware admission.

**Switching hierarchy:**
1. Table updates: < 1 s to the llm-d plugins and router; 10–90 s to engine policies through ConfigMaps (their tables change on minute timescales).
2. Pool resizing: scale up in 30–60 s, scale down after ≥ 10 minutes, with drain.
3. New plans for new or standby instances only.

**Gain claims by interconnect class** (decision 0003):
- On PCIe GPUs, Lamport's value is the split choice (MoE) and sizing. Admission, pools and capacity tiering were measured and dropped (decision 0009).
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
- **Levels:**
  - L0: describe, metrics; estimate optional;
  - L1: regions, budgeted compile as a hint, load/run with deferred output;
  - L2: moves with explicit source, destination, dependencies and deadlines; collectives; migrate (defined in the pilot).
- **Vendor-neutral plan export:** `hal.md` §7.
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
1. `lamport bench` checks the generated config against the engine default (A2).
2. `lamport serve --plan plan.json -- <engine args>` writes the engine config and execs the engine, with the Lamport CPU-tier policy.
3. A switchback with washout guards the live policy.

**C. Pools (S3 in v0.2; S2 in v0.3):**
1. The controller scales the Deployment for each pool, with drain.
2. The llm-d filters, scorer and flow control (or the v0.3 router) admit and route.
3. Engines push metrics deltas.
4. The controller re-sizes pools under the stability rules, publishes signed tables, and runs the canary.

**D. Vendor pilot:**
1. The vendor runs the calibration kit privately; Lamport fits the calibration.
2. Sizing studies, and the vendor-neutral plan export with its translation note.
3. HAL L0 (`describe`, `metrics`; `estimate` if available).
4. L1 if the vendor wants budgets applied; L2 if they want Lamport to manage KV.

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
  lamport-router/            S2 router binary (v0.3)
  lamport-controller/        controller binary (HA, tables, process control)
  lamport-py/                PyO3 bindings → lamport._core
python/lamport/              Python package (pip install lamport)
  spec/  ir/  cli.py  api    specs from HF configs, plan IR, lower_to, CLI, Python API
  reference/                 NumPy reference cost model and simulator (test oracle)
  policies/vllm/  sglang/    engine KV cache policies (pure Python, upstream-able)
  hal/                       HAL reference spec (Protocol, objects, errors) + conformance tests
  backends/gpu/  sim/        GPU validation backend; simulator backend
go/llmd-plugins/             llm-d Router plugins (filter, admitter, scorer, accounting, saturation); lamport-epp image
kernels/triton/              attention merge kernel (AMD)
experiments/headroom/        headroom test (experiment; never imported by product code)
schemas/                     plan-v1, machine-v1, policy-v1 (JSON Schema)
machines/  golden/  docs/  tests/
```

---

## 7. Releases
See `decisions/0005-rebalance-to-memory-centric.md`:
- **v0.1:** planner, sizing and vendor deliverables.
- **v0.2:** GPU integration, rescoped by decision 0009: `lamport serve` applying plans, and GPU validation of the cost model and the MoE split gain. No llm-d plugins or runtime policy.
- **v0.3+:** vendor pilot, streaming decode on C2C, C ABI. (The standalone router was dropped by 0009.)

## 8. Risks

| Risk | Handling |
|---|---|
| Engine extension points change or lack metadata | Compatibility matrix (A10); upstream PRs; pass-through on untested versions |
| Engines already ship tiering (vLLM RFC #38260 landed) | Contribute the policy upstream; differentiate on planning, sizing, pools and admission |
| Cost model error hides real differences | Calibration, ties within the error band, sensitivity analysis, GPU validation for dense and MoE |
| PCIe physics limits streaming | Claims by interconnect class (0003); streaming bound in every plan |
| llm-d Router changes often (repo moved from the Gateway API Inference Extension; many Alpha interfaces) | Thin Go plugins; decision logic in `lamport-route` with golden vectors; one image release per llm-d-router minor; upstream the predictor |
| Vendors don't want L1/L2 | L0 + sizing is valuable on its own |
| Controller failure | HA; tables never expire into a different policy |
| Security incidents | `design/security.md`; fuzzing; isolation tests |
| Scope | Fewer things per release, each production-grade (0005) |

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
| llm-d plugins | Go |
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
- **Answered 2026-12-05:** vLLM `CachePolicy` is CPU-tier eviction only, with no request metadata. Hence the upstream metadata PR.
- **Answered 2026-12-05:** llm-d plugins are compiled in (custom image). `SaturationDetector` and `Admitter` are pluggable, and flow control is experimental. Packaging is in decision 0006.
- Where the `saturationDetector` setting goes in `EndpointPickerConfig`, and whether custom metrics reach it without an in-tree data extractor.
- Whether SGLang has a PP layer-partition variable, and the scope of HiCache's eviction policy.
- Whether the engines' stat-logger plugins can push the deltas, or a sidecar is needed.
- Drift timescale of the context mix in public traces.
- The parallelism combinations that work per engine (the A10 matrix).
- Per-direction DMA bandwidth on PCIe H100 (our benchmark).
- Whether a vendor compiler honours a memory-budget hint (pilot).
