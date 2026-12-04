# Lamport architecture

Status: draft v0.1 design, 2026-12-04.
Requirements: `docs/requirements.md`, which uses the IDs A*, P*, O*, H*, C*, N*.

Lamport is a memory-aware **planning and orchestration layer** for LLM inference. It sits under vLLM and SGLang:

- **Offline**, it decides what lives where: weights and KV across memory tiers, the model split across devices, and the sync patterns.
- **At runtime**, it keeps those decisions right as traffic changes.

It never compiles, never writes kernels and never changes numerics.

---

## 1. Design principles

1. **Decide in Lamport, execute elsewhere.** The engine (vLLM/SGLang) and the backend (GPU runtime or vendor runtime) execute. Lamport decides and steers. This keeps the core vendor-neutral and small.
2. **One cost model for everything.** Planner, orchestrator, admission control and the simulator all call the same cost model. A calibration improvement helps every part.
3. **Heavy work offline, lookups online.** Solvers run only in the planner. At runtime the orchestrator only reads precomputed tables (plan library, switch thresholds, latency tables), in under 100 µs per decision (N3).
4. **The plan IR is the contract.** One versioned JSON format connects the planner, the orchestrator, engine adapters and vendor backends.
5. **Machines are data, not code.** A new chip is a YAML file (C3). A new model family is one adapter module.
6. **Never worse than default.** Every plan is compared with the engine default. If Lamport can't beat it, it steps aside (A2).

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
  BACKENDS       │  Hook API (H1–H8): describe · compile · load · run ·     │
                 │  move_async · collective · migrate · metrics             │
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

A **PlanLibrary** = a list of plans plus a switch table `{(ctx_range, batch_range) → plan_id}`, with per-pair migration costs.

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
| Split (TP/PP/DP sizes) | Generated engine launch config. Uneven PP via the engine's layer-partition option where available |
| Weight tier placement | Engine offload settings (CPU offload per layer/tensor) or a Lamport weight-loader plugin |
| KV tier placement and prefetch | **KV connector** plugin (vLLM) / hierarchical cache hooks (SGLang). Lamport owns the tier block tables and the movement schedule |
| Admission control and routing | Scheduler/router hook, or Lamport as a thin router in front of replicas |
| Plan switching | (a) within a plan family: change KV fractions and prefetch live; (b) across splits: **blue/green** between pre-launched engine instances, with traffic drained by the router. Live re-sharding inside one engine is not assumed |

**Backend mode (vendor chips, v0.3).** The vendor runtime executes the pieces through the hook API. Lamport drives them: it compiles each piece through `compile()`, loads it, runs steps, moves KV with `move_async`, and switches with `migrate`.

The sim backend implements the same hook API, so the orchestrator code is identical in sim and in vendor mode (v0.2 acceptance #4).

> **To verify before coding:** the current vLLM and SGLang extension APIs (KV connector, platform plugin, scheduler hooks, uneven PP, offload options). They change often. A thin adapter layer (`integrations/`) isolates them.

### 3.7 Backends and hook API (`lamport/backends/`)

```python
class Backend(Protocol):
    def describe(self) -> MachineSpec: ...                          # H1
    def compile(self, piece: Piece, plan: Plan) -> Compiled: ...    # H2 (cost estimate inside)
    def load(self, c: Compiled) -> Handle: ...                      # H3
    def unload(self, h: Handle) -> None: ...
    def run(self, h: Handle, step: StepInput) -> StepOutput: ...    # H4
    def move_async(self, block: BlockRef, src: str, dst: str) -> Event: ...  # H5
    def collective(self, op: str, group: Group, buf: BufRef) -> Event: ...   # H6
    def migrate(self, a: Plan, b: Plan) -> MigrationCost: ...       # H7
    def metrics(self) -> Metrics: ...                               # H8
```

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
4. The KV connector applies tier placement.
5. Admission runs at the router or scheduler hook.
6. On a context-mix shift, the switcher acts:
   - an in-family change applies live;
   - a cross-split change goes blue/green.

**C. Vendor pilot:**
1. The vendor implements H1–H8.
2. `describe()` produces the machine file.
3. The planner produces plans.
4. `compile()` per piece returns the vendor cost; the result feeds calibration.
5. The orchestrator runs in backend mode.

**D. Validation (`lamport validate`):**
1. Microbenchmarks fit α/β, tier bandwidth and contention.
2. Run plans on GPUs in backend mode.
3. Compare predicted vs measured.
4. Write the report (N4).

---

## 5. Repository layout

```
lamport/
  spec/        machine.py  model.py  workload.py  adapters/{dense_gqa,mla,moe,sliding,...}.py
  cost/        model.py  collectives.py  contention.py  calibrate.py
  planner/     placement.py  split.py  collectives.py  experts.py  library.py  baselines.py  optimality.py
  ir/          plan.py  schema/plan-v1.json
  runtime/     controller.py  switcher.py  admission.py  kv_tiers.py  feedback.py  residency.py  handoff.py
  backends/    base.py  gpu/  sim/  conformance/
  integrations/ vllm/  sglang/
  validate/    microbench.py  runner.py  report.py
  cli.py
machines/      h100-host.yaml  4x4090-pcie.yaml  mi300x.yaml  corsair.yaml  sn40l.yaml  fractile-like.yaml
docs/          architecture.md  requirements.md  plan-ir.md  hook-api.md
tests/         unit/  regression/  integration/
```

---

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

## 8. Open design questions
1. Is the plan IR schema enough for vendor compilers, or do they need per-tensor addresses? (Expect: no addresses; the compiler owns them.)
2. Uneven pipeline layer split in vLLM/SGLang today: supported natively, or does it need a patch?
3. KV connector granularity: can it express "KV for positions > N lives in host memory, prefetched one layer ahead"?
4. Blue/green switching cost on GPUs (cold start of engine instances) vs the switching benefit. Measure in v0.2.
