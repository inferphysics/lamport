# Lamport architecture

Status: draft v0.2 design, 2026-12-05. It includes the answers to the open design questions (section 8).
Requirements: `docs/requirements.md`, which uses the IDs A*, P*, O*, H*, C*, N*.

Lamport is a memory-aware **planning and orchestration layer** for LLM inference. It sits under vLLM and SGLang:

- **Offline**, it decides what lives where: weights and KV across memory tiers, the model split across devices, and the sync patterns.
- **At runtime**, it keeps those decisions right as traffic changes.

It never compiles, never writes kernels and never changes numerics.

---

## 1. Design principles

1. **Lamport owns memory decisions; others own execution.**
   - Lamport decides tier budgets, KV placement, moves and the split.
   - The engine (vLLM/SGLang) and the backend (GPU or vendor runtime) execute kernels, and they keep physical layouts and addresses.
   - In engine mode Lamport *steers* the engine's KV manager. In HAL mode it *owns* the regions and the logical KV block table (section 3.7).
2. **One cost model for everything.** Planner, orchestrator, admission control and the simulator all call the same cost model. A calibration improvement helps every part.
3. **Heavy work offline, lookups online.** Solvers run only in the planner. At runtime the orchestrator only reads precomputed tables (plan library, switch thresholds, latency tables), in under 100 µs per decision (N3).
4. **The plan IR is the contract.** One versioned JSON format connects the planner, the orchestrator, engine adapters and vendor backends.
5. **Machines are data, not code.** A new chip is a YAML file (C3). A new model family is one adapter module.
6. **Never worse than default.** Every plan is compared with the engine default. If Lamport can't beat it, it steps aside (A2).
7. **Production-grade from day one, not a proof of concept.** Every choice (language, library, algorithm, data structure, protocol, format, dependency) is made for optimality and scalability, backed by evidence and confirmed by a benchmark before other code depends on it. See `engineering-principles.md`.

## 1a. Design qualities and how they are met

Lamport must be **optimal, scalable and adoptable**. Each quality has concrete mechanisms and a measurable target.

### Optimal
| Decision | Method | Guarantee |
|---|---|---|
| Tier placement, for a given split | Water-filling / linear program (convex) | **Exact** under the cost model |
| Parallel degrees per topology level | Exhaustive enumeration of feasible degree combinations (a small finite set, tens to hundreds) | **Exact** over the set |
| Uneven pipeline boundaries | Dynamic program over layer groups | **Exact** |
| Collective algorithm per level | Enumeration by α-β cost | **Exact** over the algorithm set |
| Expert placement (MoE) | ILP for ≤ 64 experts per layer; greedy + local search above, with an LP lower bound | Reported gap |
| Plan library (k plans over the workload grid) | Facility location; exact for small grids, greedy (≥ 63% of optimum, the classic bound) above | Reported gap |
| Runtime admission | Admit up to the largest batch whose predicted step time meets the target; step time grows with batch, so this maximises throughput at the target for one pool | Optimal for one pool in steady state |
| Inactive KV keep/offload/drop | Greedy by value per byte (fractional knapsack) | Optimal for the fractional case |

Every plan reports a **lower bound** and its gap to it:
- step time ≥ max(bytes per device / best-case aggregate tier bandwidth, FLOPs / peak) + minimum sync latency;
- the bound holds for any plan, so it is independent of the search.

The remaining limit on optimality is **cost-model error**, measured by N4 and reduced by calibration.

### Scalable
| Dimension | Target | How |
|---|---|---|
| Planner: model size | 1T-parameter MoE, 61+ layers, 256+ experts in < 10 s on a laptop CPU | Identical layers collapse into layer groups; placement is closed-form; expert ILP is per layer and parallel |
| Planner: machine size | 1,000+ devices | Plan one replica group, then replicate (DP); enumeration is per topology level, not per device |
| Controller | 1,000 engine instances per controller; 1 s control loop | Metrics scrape is O(instances); decisions are table lookups; heavy work goes to a background worker |
| Router | ≥ 10k requests/s per replica; < 1 ms p99 added; any number of replicas | Stateless; power-of-two-choices sampling (`runtime-deployment.md` §4) |
| Hot path | < 100 µs per scheduling step (N3) | Precomputed tables; incremental scores |
| New chip / model family | One file / one adapter module (C3) | Machine file schema; layer-group adapters |

### Adoptable
| Mechanism | Detail |
|---|---|
| One flag, no new services | Deployment shape S1: plugin only (`runtime-deployment.md` §2) |
| Works with what people run | Rust endpoint picker for the Kubernetes Gateway API Inference Extension (the standard llm-d uses), and a scorer for the Dynamo router; no Lamport router required in clusters |
| Upstream-first | KV policy offered as the policy for vLLM's tiering work (RFC #38260) and SGLang HiCache; streaming decode as an RFC |
| Never worse, always off-able | Pass-through mode, prediction guard, canary (`runtime-deployment.md` §5) |
| Stable interfaces | Versioned specs with compatibility rules (§8) |
| Small footprint | Engine plugin is a thin Python shim over the native `lamport-core` wheel; no solver or planner imports in the engine |
| Easy for vendors | HAL L0 in a day, L1 in about 2 weeks; conformance tests; the SGLang path for free |
| Trust | Every decision explained; open benchmarks; no telemetry |

---

## 2. System overview

```
                 ┌──────────────────────────────────────────────────────────┐
  OFFLINE        │                      LAMPORT PLANNER                     │
                 │                                                          │
  machine.yaml ─▶│  Specs          Cost model         Search                │
  HF config    ─▶│  ─────          ──────────         ──────                │
  workload     ─▶│  MachineSpec ─▶ step_time(plan) ◀─ split search (DP)     │
                 │  ModelSpec       + breakdown    ◀─ tier placement (WF/LP)│
                 │  WorkloadSpec    (µs per call)  ◀─ collective select     │
                 │                                  ─▶ plan library builder │
                 │                                                          │
                 │  Outputs: Plan / PlanLibrary (plan IR, JSON) + reports   │
                 └───────────────────────────┬──────────────────────────────┘
                                             │ plan library + switch table
                                             ▼
                 ┌──────────────────────────────────────────────────────────┐
  RUNTIME        │                   LAMPORT ORCHESTRATOR                   │
                 │                                                          │
  vLLM/SGLang ◀─▶│  Engine adapter ─▶ Controller ─▶ Admission / routing     │
  (plugin)       │                     │   ▲                                │
                 │                     ▼   │ metrics                        │
                 │              Plan switcher   KV tier manager   Feedback  │
                 │                     │              │           calibrator│
                 └─────────────────────┼──────────────┼─────────────────────┘
                                       ▼              ▼
                 ┌──────────────────────────────────────────────────────────┐
  BACKENDS       │  HAL (10 calls): describe · reserve · release · compile ·│
                 │  load · run · move_async · collective · migrate · metrics│
                 │  ┌──────────────┐  ┌──────────────┐  ┌────────────────┐  │
                 │  │ GPU backend  │  │ Sim backend  │  │ Vendor backend │  │
                 │  │ torch/CUDA/  │  │ event sim +  │  │ (pilot: d-Matrix│ │
                 │  │ ROCm, NCCL   │  │ machine.yaml │  │  Fractile, …)  │  │
                 │  └──────────────┘  └──────────────┘  └────────────────┘  │
                 └──────────────────────────────────────────────────────────┘
```

---

## 3. Components

### 3.1 Specs (`lamport/spec/`)

**MachineSpec** (`machine.py`), loaded from YAML or auto-detected (P1, P2):

```yaml
name: corsair-x8
tiers:                       # per device, fastest first
  - {name: sram,  capacity_gb: 2,   bw_gbps: 150000, latency_ns: 10,  granularity_b: 64}
  - {name: lpddr, capacity_gb: 256, bw_gbps: 400,    latency_ns: 120, granularity_b: 4096}
compute:
  peak_tops: {mxint8: 2400, mxint4: 9600}
  efficiency: 0.7            # calibrated (P24/F24)
topology:                    # innermost level first
  - {level: chiplet, devices: 8, bw_gbps: 128, hop_ns: 115,  shared_link: false}
  - {level: card,    devices: 8, bw_gbps: 64,  hop_ns: 650,  shared_link: true}
  - {level: server,  devices: 4, bw_gbps: 50,  hop_ns: 2000, shared_link: true}
rules:
  weights_allowed: [sram, lpddr]
  kv_allowed: [sram, lpddr]
quirks: {array_block_bytes: null, compression: 1.0, cache_only_tiers: []}
source: "Hot Chips 2025 public slides; SRAM total inconsistent (1.28 vs 2 GB)"
```

**Auto-detection for GPU hosts:**
- GPU memory and bandwidth come from the device query.
- Pinned CPU memory bandwidth and NVMe bandwidth come from short microbenchmarks.
- PCIe/NVLink topology comes from `nvidia-smi topo` or `rocm-smi`.
- Link α/β come from a ping-pong benchmark.

**ModelSpec** (`model.py`, plus `adapters/`) is built from a Hugging Face config (P3, C1). The model is a list of **layer groups**, and each group has:
- **tensor classes** (qkv, o, gate_up, down, experts[i], shared_expert, embed, head), each with bytes, number format and **shardable axes** (heads, columns, rows, experts, none);
- a **state function** `kv_bytes(ctx)`:
  - linear for full attention;
  - capped for sliding windows;
  - constant for SSM/linear attention;
  - a latent dimension for MLA;
- **compute per token** (FLOPs) and **sync ops per split type**, e.g. TP → 2 all-reduces, EP → 2 all-to-alls.

Adapters:
- `dense_gqa` [v0.1];
- `mla`, `moe`, `sliding` [v0.2];
- `hybrid_ssm`, `spec_decode`, `lora` [v0.3].

**WorkloadSpec** (`workload.py`): context-length distribution, concurrency or arrival rate, input/output lengths, latency targets, goal (P4). It loads from a YAML file, a trace, or the live estimator (O5).

### 3.2 Cost model (`lamport/cost/`)

`step_time(plan, machine, model, state) → StepCost{total, breakdown}`. Here `state` = (batch, context per request).

For each device and each layer group:

```
t_read   = Σ_tier  bytes_on(tier) / (bw_tier × share_tier)      # share < 1 under contention (P14)
t_comp   = flops / (peak[fmt] × efficiency)
t_layer  = max(t_read, t_comp) + overhead_layer
t_sync   = Σ_ops  α_level × hops(alg) + msg_bytes / β_level × factor(alg)
t_step   = Σ_layers (t_layer + t_sync)  + pipeline_bubble(pp, microbatches)
```

- **Contention.** A link shared by prefetch and demand traffic gets a share via a simple queueing model (prefetch never gets priority over demand). This is calibrated per machine.
- **Vectorized.** NumPy over (plan candidates × states), so a sweep of 10⁵ points runs in seconds (N1, N2).
- **Calibration** (`calibrate.py`): fits `efficiency`, `overhead_layer`, α/β and contention shares from measurements (GPU validation runs or vendor numbers). Results are stored next to the machine file with provenance (N13).
- Ported from `infer_physics` (`step_model.py`, `calibrate.py`), generalized from "one GPU type" to "N tiers × topology levels".

### 3.3 Planner (`lamport/planner/`)

| Module | Job | Algorithm | Status |
|---|---|---|---|
| `placement.py` | Fraction of each tensor class and KV range in each tier, per device | **Bandwidth water-filling**: in decode every byte is read every token, so fill tiers so they finish together, in closed form. An LP/MILP fallback (HiGHS) handles granularity, capacity and rule constraints | research piece #5 |
| `split.py` | Split type and size per topology level; uneven layer boundaries | Enumerate {tp, pp, ep, dp} degrees per level (few dozen). For each, solve placement, then score. A DP over layer groups sets uneven pipeline boundaries under per-stage capacity. Pruning: drop candidates whose lower bound exceeds the incumbent | known + research piece #6 (joint split × placement) |
| `collectives.py` | Sync algorithm per level | α-β choice among ring, tree, one-shot and hierarchical by message size and hop latency | known; tiny-message case is research |
| `experts.py` [v0.2] | Expert → device placement and replication | Bin packing with load skew (EPLB-style) + small ILP | known, adapt |
| `library.py` [v0.2] | Plan library + switch points | Grid over (context, batch) → best plan per cell → merge into ≤ k plans (facility location) → thresholds with hysteresis using migration cost | research piece #7 |
| `baselines.py` | Engine default, vendor fixed rules, even split | Rule implementations per engine/vendor | — |
| `optimality.py` | Gap to optimal | Brute force on small instances (P16, N6) | — |

**Search flow:**
1. Generate split candidates per level.
2. For each candidate, solve placement.
3. Score with the cost model over the workload distribution.
4. Apply constraints.
5. Keep the Pareto set (latency per user vs cost).
6. Pick by goal.
7. Emit the plan, the baselines and the explanation.

### 3.4 Plan IR (`lamport/ir/`)

Versioned JSON with a JSON Schema in `ir/schema/plan-v1.json` (P12):

```json
{
  "ir_version": "1.0",
  "machine": {"name": "corsair-x8", "hash": "…"}, "model": {"name": "llama-3.1-70b", "hash": "…"},
  "parallel": [{"level": "chiplet", "tp": 8}, {"level": "card", "pp": 8, "boundaries": [0,11,21,31,41,51,61,71,80]}],
  "pieces": [{"id": "stage0", "devices": "card0/*", "layers": [0, 11]}],
  "placement": [
    {"group": "layers 0-79", "tensor": "mlp.down", "tiers": {"sram": 0.85, "lpddr": 0.15}, "prefetch_layers": 1},
    {"group": "layers 0-79", "kv": {"ctx": [0, 16384]}, "tiers": {"sram": 1.0}},
    {"group": "layers 0-79", "kv": {"ctx": [16384, null]}, "tiers": {"lpddr": 1.0}, "prefetch_layers": 1}
  ],
  "collectives": [{"level": "chiplet", "op": "allreduce", "alg": "one_shot"}],
  "predicted": {"tpot_ms": 17.8, "ttft_ms": 210, "tok_s_user": 56, "breakdown": {"lpddr_read": 0.41, "sync_card": 0.12}},
  "explain": ["TP8 at chiplet level keeps all attention weights in SRAM", "…"]
}
```

A **PlanLibrary** = a list of plans plus a switch table `{(ctx_range, batch_range) → plan_id}`, with per-pair migration costs. Context ranges are aligned to the backend's compiled shape buckets where it has them (e.g. Neuron compiles one graph per sequence × batch bucket).

**Binding vs advisory fields:**

| Field | HAL level L0 / external compiler | Engine mode, or HAL L1–L2 |
|---|---|---|
| `parallel`, stage boundaries | binding | binding |
| tier fractions / budgets | advisory | **binding** |
| KV ranges, prefetch, moves | advisory | **binding** at L2 (HAL); steered in engine mode |

**Lowering (`lower_to`).** Optional exports of the same plan:
- `shardy`: StableHLO `sdy.mesh` / `sdy.sharding`, for XLA/PJRT stacks such as Tenstorrent tt-xla;
- `dtensor`: PyTorch `DeviceMesh` + `Shard`/`Replicate`;
- `engine_flags`: vLLM/SGLang launch config and environment.

These exports let a compiler read the plan in a format it already knows. They do not replace Lamport's own execution of the plan.

### 3.5 Orchestrator (`lamport/runtime/`)

| Module | Job | Hot-path cost |
|---|---|---|
| `controller.py` | Main loop. Reads engine and backend metrics, updates the workload estimate, asks the switcher, applies decisions | per scheduling step, < 100 µs |
| `switcher.py` | Looks up the best plan for the current (context, batch) mix. Switches only if gain × expected duration > migration cost (hysteresis) | table lookup |
| `admission.py` | For a new request: predicted step time with its KV added, from a precomputed latency table indexed by (batch, Σcontext). Admit, queue or route | table lookup |
| `kv_tiers.py` | Block tables per tier; allocates new KV blocks by plan fractions; schedules moves and per-layer prefetch; tracks link budget | O(blocks moved) |
| `residency.py` [v0.3] | Which models/adapters live on which devices; routing to resident weights | lookup |
| `handoff.py` [v0.3] | Prefill-pool → decode-pool KV transfer + layout/format conversion | per request |
| `feedback.py` | Predicted vs measured per step. Online correction of efficiency factors; flags re-plan on sustained drift (O5) | async, off hot path |

### 3.6 Execution modes

Engines already execute well on GPUs, so Lamport has two ways to execute:

**Engine mode (GPUs, v0.2).** vLLM/SGLang run the model. Lamport steers through official extension points (A4):

| Lamport decision | How it is applied in the engine |
|---|---|
| Split (TP/PP/DP sizes) | Generated launch config. **One TP size per engine instance**; uneven PP via `VLLM_PP_LAYER_PARTITION` / `SGLANG_PP_LAYER_PARTITION`. The planner only emits combinations tested against each engine version |
| Weight tier placement | The engines' prefetching weight offloader (vLLM `offload_backend=prefetch` with group size, number in group, prefetch step and params; SGLang `--offload-*`). The planner is restricted to what those settings can express: periodic layer patterns and named parameters |
| KV tier placement | **Capacity tiering**: offload and restore idle, preempted or prefix KV. vLLM `OffloadingConnector` with Lamport's `CachePolicy` / `OffloadingSpec`; SGLang HiCache with a `dynamic` storage backend. The engine owns the block table; Lamport steers it. The cost model charges "restore before compute", because neither engine can decode dense attention from host memory |
| Admission control and routing | **Lamport router**: a thin, engine-agnostic gateway in front of engine instances. It does admission by latency target and routing by context length. It does not use vLLM `scheduler_cls` (not public) or in-tree router changes |
| Plan switching | See the switching hierarchy below |

**Plans in space, not only in time.** Run pools of engine instances with different plans, e.g. a short-context pool and a long-context pool. The router sends each request to the pool whose plan fits its context. This replaces most plan switching, because a cold restart takes 146–292 s and a sleep/wake takes about 1–6 s and drops the KV cache.

**Switching hierarchy:**
1. Live settings (routing weights, admission caps, offload policy): milliseconds.
2. Pool rebalancing: wake sleeping standby instances; seconds. Acts only on shifts lasting ≥ 10 min (hysteresis).
3. Restart with a new split: rare and planned.

Live re-sharding inside an engine is not assumed; research prototypes (15–434 ms) are tracked.

**Upstream track:**
- Decode that reads KV from slower tiers for dense attention: generalize SGLang/vLLM HiSparse. This is an RFC, a v0.2 stretch / v0.3 goal.
- vLLM RFC #38260 (`TieringManager`): Lamport supplies the placement policy and planner on top, and proposes on-device tiers. It does not build a rival tiering manager.

**HAL mode (our GPU backend in v0.2; vendor chips in v0.3).** The backend runs the pieces through the HAL (section 3.7). Lamport drives them:
- it reserves tier regions;
- it compiles each piece under a memory budget, then loads it;
- it runs steps with Lamport's KV block table;
- it moves blocks with `move_async`, and switches with `migrate`.

On our GPU backend this includes streaming decode from host memory. That is the memory-centric behaviour the engines can't do yet.

**Vendor chips keep their existing vLLM plugin.** The HAL is implemented inside or next to it, so vendors don't replace what they already ship. Lamport provides the SGLang integration for any HAL backend; SGLang's own hardware plugin path is still immature, which makes this the main reason for vendors to adopt.

The sim backend implements the same hook API, so the orchestrator code is identical in sim and in vendor mode (v0.2 acceptance #4).

> **To verify before coding:** the current vLLM and SGLang extension APIs (KV connector, platform plugin, scheduler hooks, uneven PP, offload options). They change often. A thin adapter layer (`integrations/`) isolates them.

### 3.7 Backends and HAL (`lamport/backends/`)

The HAL is **region-level, not address-level**:
- **Lamport owns:**
  - tier budgets (how much of each tier goes to weights, KV and compiler scratch);
  - the **logical KV block table** across tiers;
  - the move schedule.
- **The backend owns:** the physical layout, addresses, kernels and allocation inside each budget.

vLLM's paged attention works the same way: the scheduler owns the block table, and the kernel only reads it.

```python
class Backend(Protocol):
    def describe(self) -> MachineInfo: ...
        # machine file + capabilities: hal_level (0/1/2), page_tokens per tier,
        # min_move_bytes, decode_from_host, shape_buckets, weights_bound_to_compute
    def reserve(self, tier: str, nbytes: int, use: str) -> Region: ...   # use: weights | kv | scratch
    def release(self, r: Region) -> None: ...
    def compile(self, piece: Piece, plan: Plan, budget: Budget) -> CompileResult: ...
        # fits | infeasible(reason) ; bytes actually used per tier ; cost estimate
    def load(self, c: Compiled, regions: list[Region]) -> Handle: ...
    def run(self, h: Handle, step: StepInput, blocks: BlockTable) -> StepOutput: ...
    def move_async(self, blocks: list[BlockRef], dst: Region, priority: int,
                   window: Window | None = None) -> Event: ...           # event reports actual time
    def collective(self, op: str, group: Group, buf: BufRef) -> Event: ...
    def migrate(self, a: Plan, b: Plan) -> MigrationCost: ...
    def metrics(self) -> Metrics: ...
```

These are 10 calls (A5). `unload` is `release` of a piece's regions.

**Adoption levels**, declared in `describe()`:

| Level | Vendor implements | What becomes binding |
|---|---|---|
| L0 | `describe`, `metrics` | nothing (plans are advisory; `lower_to` exports) |
| L1 | + `reserve`/`release`, budgeted `compile`, `load`, `run` | tier sizes per piece |
| L2 | + block table in `run`, `move_async`, `collective`, `migrate` | KV placement and movement, fully managed by Lamport |

**Chip-specific rules from the research (2026-12-05):**
- **Static-schedule chips:** the block table must allow coarse pages (e.g. 128–512 tokens) and static shapes with runtime page masks, as Groq does. Page size comes from the machine file.
- **Moves may disturb a static schedule** (Groq reports lost determinism on host↔SRAM moves). So moves carry a priority and an optional time window, and the backend may defer them to its next free slot.
- **In-memory-compute chips** (`weights_bound_to_compute`, e.g. d-Matrix): Lamport sets weight budgets per layer group only, and the compiler maps weights to arrays.
- **No compiler accepts a memory budget today** (Graphcore Poplar comes closest). Budgeted `compile` is a new contract, so it must report infeasibility and actual use. Pilot 1 tests it.

- `gpu/`: PyTorch on CUDA/ROCm. Tiers: device memory, pinned host memory, NVMe (via GPUDirect Storage where available, otherwise via host memory). Collectives via NCCL/RCCL. Used in backend mode for validation runs; engine mode uses the engines instead.
- `sim/`: an event simulator (ported from `infer_physics/des.py`) driven by the machine file and the cost model, for chips we don't have.
- `vendor/`: per-pilot adapters, kept in separate repos if the vendor requires it.
- `conformance/`: tests that any backend must pass (A5).

### 3.8 Interfaces

- **CLI** (`lamport`):
  - `predict`, `plan`, `sweep`, `compare`;
  - `validate` (GPU harness);
  - `calibrate`;
  - `bench` (one-command "your gain vs default", A12);
  - `serve` helpers that generate engine configs and launch with the plugin.
- **Python API:** the same verbs, `lamport.plan(machine, model, workload) → PlanLibrary`.
- **Engine flags:** vLLM `--lamport` / plugin entry point; SGLang equivalent (A1).
- **Observability:** Prometheus metrics (tier traffic, predicted vs measured, switches, admissions) and decision logs with explanations (A8).

---

## 4. Key flows

**A. Offline plan (`lamport plan`):**
1. Load the specs.
2. Generate candidates.
3. Run the placement solver.
4. Score with the cost model.
5. Build the plan library.
6. Write `plan_library.json` and a report (HTML/Markdown) with baselines.

**B. Serve with an engine (`lamport serve --engine vllm`):**
1. Generate the engine config from the active plan.
2. Launch the engine with the Lamport plugin.
3. The controller loop runs alongside.
4. The offloading connector (vLLM) or HiCache backend (SGLang) applies the KV capacity-tiering policy.
5. The Lamport router does admission and routes by context length across pools.
6. On a context-mix shift, the switcher follows the switching hierarchy (section 3.6):
   - live settings first;
   - then standby pools;
   - a restart only if planned.

**C. Vendor pilot:**
1. The vendor implements the HAL at level L1, then L2.
2. `describe()` produces the machine file and capabilities.
3. The planner produces plans aligned to the vendor's shape buckets.
4. Budgeted `compile()` per piece returns fit/infeasible, the bytes actually used and the cost; the result feeds calibration.
5. The orchestrator runs in HAL mode.

**D. Validation (`lamport validate`):**
1. Microbenchmarks fit α/β, tier bandwidth and contention.
2. Run plans on GPUs in backend mode.
3. Compare predicted vs measured.
4. Write the report (N4).

---

## 5. Repository layout

```
crates/                      Rust workspace
  lamport-core/              cost model, placement, split search/DP, event simulator, KV policy scoring
  lamport-route/             pool lookup, latency-table scoring, power-of-two-choices, admission
  lamport-hal/               C ABI (include/lamport_hal.h), host side of the HAL, version handshake
  lamport-router/            OpenAI-compatible router binary
  lamport-picker/            Kubernetes endpoint picker (Endpoint Picker Protocol / ext_proc)
  lamport-controller/        controller binary (pools, switcher, workload estimator)
  lamport-py/                PyO3 bindings -> Python module lamport._core
  lamport-wasm/              WebAssembly build for the web demo
python/lamport/              Python package (pip install lamport)
  spec/                      HF config parsing, machine/workload loading -> core structs
  planner.py, ir/, cli.py    Python API and CLI over lamport._core; lower_to exporters
  reference/                 NumPy reference cost model (test oracle)
  integrations/vllm, sglang/ thin engine plugin shims
  backends/gpu/              PyTorch model forward, FlashInfer/Triton attention, merge kernel
  backends/sim/              Python face of the core event simulator
  conformance/               HAL conformance tests
kernels/                     Triton merge kernel; CUDA C++/CuTe zero-copy experiment
machines/                    public machine files
schemas/                     plan-v1, machine-v1, policy-v1 (JSON Schema)
docs/  tests/  golden/       golden test vectors shared by Rust, Python and WebAssembly builds
```

## 6. Build order mapped to releases

| Release | Modules |
|---|---|
| v0.1 Planner | spec (dense_gqa), cost, planner (placement, split, collectives, baselines, optimality), ir, cli (predict/plan/sweep/compare), validate (single GPU + PCIe box), machines/*, regression tests (SN40L, Corsair) |
| v0.2 Orchestrator on GPUs | runtime (controller, switcher, admission, kv_tiers, feedback), planner/library, planner/experts, adapters (mla, moe, sliding), integrations/vllm + sglang, backends/gpu + sim + conformance, `bench` |
| v0.3+ Vendor pilot | backends/vendor, residency, handoff, hybrid_ssm/spec_decode/lora adapters, failure fallback |

---

## 7. Technical risks and how the design handles them

| Risk | Handling |
|---|---|
| Engine extension APIs change or lack hooks (e.g. live re-sharding) | Thin `integrations/` layer; blue/green for cross-split switches; upstream small hooks where needed |
| Analytic model weak at small-batch decode | Per-machine calibration of overheads; validation gate N4; claim correct ranking first |
| Prefetch loses under link contention | Contention model from day 1; prefetch only when the predicted net gain is positive |
| Search too slow for large MoE | Layer-group symmetry, bounds pruning, closed-form placement; ILP only for leftovers |
| Model diversity | Layer-group abstraction with a state function and shardable axes; adapters per family |
| Plans a vendor compiler can't realize | `compile()` returns a feasibility result + cost; infeasible plans are pruned and re-searched |
| GPU-only evidence for non-GPU claims | Sim backend for vendors from public specs, labelled as consistency checks; real numbers only from pilots |
| vLLM core builds multi-tier KV itself (RFC #38260) | Build on it rather than compete: Lamport supplies the policy and planner, and contributes on-device tiers upstream |
| Engine connector/plugin APIs have no stability promise | `integrations/` layer; CI against current and previous minor releases (A10) |
| Vendors won't honour an external memory budget | L0 still delivers advisory plans and sizing; L1 is tested in the first pilot |
| Vendor demand for a common layer is unproven | Ask in the first calls; the SGLang path is the offer |

## 8. Interface stability

Public interfaces are what users and vendors build on, so each is versioned separately from the code:

| Interface | Spec | Version rule |
|---|---|---|
| Plan IR | `ir/schema/plan-v1.json` | Minor versions only add optional fields; readers ignore unknown fields; a major version is supported alongside the previous one for ≥ 2 releases |
| Machine file | `spec/schema/machine-v1.json` | Same rule |
| HAL | `docs/hal.md` + conformance tests | Calls are never removed within a major version; new capabilities are opt-in through `describe()` |
| Policy table (controller → plugin/router) | `runtime/schema/policy-v1.json` | Same rule; plugins reject unknown major versions and fall back to pass-through |
| CLI and Python API | semver | Deprecation warnings for one minor release before removal |

## 8a. Programming languages per module

Chosen for performance and scale, from research on existing systems and benchmarks (2026-12-05). The evidence summary is in the project's research notes. Rule: **native code on every hot path and in every reusable core; Python only at the user surface and where an engine requires it.**

| Module | Language | Why (evidence) |
|---|---|---|
| **`lamport-core`**: cost model, placement, split search/DP, event simulator, routing logic, KV policy scoring | **Rust**, exposing a **C ABI** and **Python bindings (PyO3)** | Existing planners and simulators are Python and take minutes to hours (Vidur search ~1 h on 96 cores; LLMCompass and APEX up to 15 min). Our target is 10⁵–10⁷ evaluations in < 10 s. Rust matches C++ speed, is safe for multithreaded search, and builds to a C ABI (vendors) and WebAssembly (demo). Python↔Rust calls cost ~7–25 ns, so the rule is one batched call per search or per step |
| LP/ILP | **HiGHS** through its C API | Strongest open embeddable solver (MIT, no dependencies). Closed forms and DP come first, so MILPs stay small |
| Python reference cost model | Python + NumPy | Test oracle only (golden vectors); never used in production paths |
| **Router** `lamport-router` | **Rust** (tokio + hyper) | SGLang, vLLM, Dynamo and TGI routers are Rust. Measured p99 added latency (vendor benchmark): Rust ~0.7 ms, Go ~4.5 ms, Python ~258 ms |
| **Kubernetes endpoint picker** | **Rust**: our own picker speaking the Endpoint Picker Protocol (Envoy ext_proc, gRPC) | The protocol is open; Dynamo ships a Rust picker. No Go port to maintain |
| **Controller** | **Rust** (tokio; kube-rs) | One binary sharing crates with router and core; no GIL in the control loop |
| Engine plugins (vLLM, SGLang) | **Thin Python shim** (required by the engines) calling `lamport-core` | One native call per scheduling step; CPU time per step is a first-order cost on fast GPUs (TaxBreak 2026) |
| Cross-node KV movement | **NIXL** (C++ core, Rust bindings; UCX/GDS/Mooncake backends) | Reuse; don't rebuild RDMA |
| In-node KV copies (GPU backend) | **`cudaMemcpyAsync` (DMA)** on large contiguous blocks | DMA 83.4 GB/s vs copy kernel 68.5 GB/s on H100 for large blocks (vLLM), and it doesn't steal SMs |
| **HAL** | **C ABI modelled on PJRT** (`lamport_hal.h`): opaque handles, `struct_size` in every argument struct, major/minor version handshake, extension chain; Rust host side; Python wrapper | PJRT, ONNX Runtime plugin EPs, AWS Neuron `nrt.h` and IREE all use versioned C ABIs; vendors implement in C/C++/Rust |
| GPU backend model forward | Python + PyTorch + CUDA graphs; batcher and block table in `lamport-core` | Reuse PyTorch; keep per-step CPU work native |
| Attention | **FlashInfer** (NVIDIA), **Triton/AITER** (AMD); only new kernel = log-sum-exp **merge** (Triton or FlashInfer `merge_state`) | vLLM's Triton decode reaches ~100% of FlashAttention-3 (vendor) and runs on NVIDIA/AMD/Intel; never slower than FlashInfer on the GPU part |
| Zero-copy host-KV attention (experiment) | **CUDA C++ with CUTLASS/CuTe**, NVIDIA only | DAK (2026): up to 3× on GH200, 1.8× on PCIe; naive zero-copy is > 20× slower on PCIe |
| Python API, CLI, HF config parsing, reports, conformance tests | Python | User surface, off the hot path |
| Schemas, policy tables | JSON Schema; JSON over HTTP (msgpack if large) | Any language can read them |
| Metrics | Prometheus + OpenTelemetry | Standard |
| Web demo | TypeScript + **WebAssembly** build of `lamport-core` | Runs the real core in the browser; no server |
| Packaging | Python wheels with the Rust core (maturin); static binaries for router/controller; container images; Helm chart | `pip install lamport` stays one command |

**Not used:** Go; Python on any hot path.

**Cost of this choice:** fewer casual contributors and roughly +2–3 weeks for v0.1. Mitigations:
- the Python reference cost model and full Python API;
- policies can be prototyped in Python before porting.

**Benchmarks that confirm each choice** (run before the code depends on it):
1. Cost kernel: NumPy vs Rust on 10⁶ candidates × states.
2. Router: 10k requests/s with 5k open SSE streams, p99 added latency < 1 ms.
3. Plugin: added time per scheduling step < 100 µs.
4. Tokenization: HF tokenizers at 32k–128k tokens vs byte-length estimation + prefix hashing.
5. Copy path: DMA vs copy kernel at our block sizes on PCIe and NVLink.

## 9. Design documents

| Document | Covers |
|---|---|
| `design/runtime-deployment.md` | Processes, deployment shapes, communication, router, safety and fallback |
| `design/kv-policy.md` | Runtime KV policy, admission, workload estimation, acting on drift |
| `design/cost-model.md` | Decode, prefill, mixed batches, TTFT, KV moves, calibration parameters |
| `design/machine-file.md` | Machine file schema, validation, calibration storage |
| `design/gpu-backend.md` | GPU reference backend (HAL mode) and streaming decode |
| `headroom-test.md` | The test that measures how much better plans can be |
| `engineering-principles.md` | The rule for every technical choice: optimal, scalable, evidence, benchmarks, decision records |

## 10. Design questions: answers (2026-12-05)

Evidence is in `research_notes/` (not in this repo). The design changes are applied in sections 3.4, 3.6 and 3.7 above.

| Question | Answer |
|---|---|
| 1. Is the plan IR enough for vendor compilers? | Yes. Compilers take parallelism sizes and stage splits, and own addresses. None has a standard tier input, so Lamport supplies tier control through the HAL (L1/L2) and exports `lower_to` formats |
| 2. Uneven PP in the engines? | Yes in both, through layer-partition environment variables; but one TP size per instance |
| 3. Can a KV connector express "positions > N on host, prefetched"? | Not for dense attention in either engine; only experimental HiSparse (sparse attention). So engine mode does capacity tiering, and streaming decode lives in HAL mode plus an upstream RFC |
| 4. Blue/green cost on GPUs? | Restart 146–292 s; sleep/wake 1–6 s and the KV cache is lost. Use pools in space plus the switching hierarchy (section 3.6) |
| 5. Should Lamport own memory for vendor chips? | Yes, at region level (section 3.7), with adoption levels L0–L2 |

**Still open:**
- the timescale of length-mix drift on public traces;
- which parallelism combinations work in each engine;
- whether a vendor compiler will honour a budget;
- Fractile's compiler inputs;
- not yet checked: OpenXLA PJRT, ONNX Runtime execution providers and vendor runtime copy APIs.
