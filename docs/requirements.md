# Product requirements: the memory-aware planning and orchestration layer

Date: 2026-12-04. Version 2, which replaces the first draft.

Goal: **become the default layer that every serving deployment uses directly under vLLM/SGLang**, on GPUs and on memory-centric accelerators.

The words **MUST / SHOULD / MAY** mark how strict each requirement is. The release a requirement belongs to is in brackets: [v0.1] planner, [v0.2] orchestrator on GPUs, [v0.3+] vendor backends.

---

## 0. Where the layer sits

```
 API / router (OpenAI API, llm-d, Dynamo, KServe)
 Serving engine: vLLM / SGLang          ← unchanged; we plug in, never fork
 ───────────────────────────────────────────────────────────────
 OUR LAYER: Planner (offline) + Orchestrator (runtime)
   decides what lives where (weights, KV, plans) and when;
   splits the model across devices; moves KV across memory tiers;
   switches plans; admits/routes by latency target
 ───────────────────────────────────────────────────────────────
 Backends via hook API: GPU (PyTorch/CUDA/ROCm) · simulator · vendor runtimes
 Vendor compiler → runtime → chips
```

**Definition of "default layer":** installing it never makes things worse, turning it on takes one flag, and it is the place every hardware vendor plugs into for memory and multi-device decisions.

---

## 1. Adoption requirements (what makes it the default)

| ID | Requirement |
|---|---|
| A1 | MUST install with `pip install <name>` and activate in vLLM/SGLang with **one flag or config line**. No changes to model code. [v0.2] |
| A2 | MUST **never be slower than the engine's default**. If no plan beats the default, it falls back to default behaviour automatically and says why. [v0.2] |
| A3 | MUST work on **NVIDIA and AMD GPUs on day one**, where most users are, and on memory-centric accelerators through the hook API. [v0.2 GPU, v0.3+ accelerators] |
| A4 | MUST use only the engines' **official extension points** (vLLM platform plugin, KV connector, scheduler hooks; SGLang equivalents). No fork. SHOULD aim for upstream inclusion as the engines' default for multi-tier memory. [v0.2] |
| A5 | MUST keep the hook API **small**: ≤ 10 functions, implementable by a vendor in ≤ 2 engineer-weeks, with a published spec and conformance tests. [v0.2 spec, v0.3 tests] |
| A6 | MUST be **Apache 2.0**, with an open spec. SHOULD move to neutral governance (e.g. PyTorch Foundation / LF AI) once two or more vendors adopt it. |
| A7 | MUST **coexist** with cluster layers (llm-d, NVIDIA Dynamo, KServe, Ray). It works inside one engine instance or deployment group and exposes its state to them. [v0.2] |
| A8 | MUST be **transparent**: every decision is explainable ("switched to plan B: context > 32k; LPDDR reads were 41% of step time"). Metrics go to Prometheus/OpenTelemetry. [v0.2] |
| A9 | MUST be **safe**: never changes outputs, never drops requests, can be turned off at runtime without a restart. [v0.2] |
| A10 | MUST keep a **compatibility matrix** and CI against the current and previous minor releases of vLLM and SGLang. [v0.2] |
| A11 | MUST run **fully offline and private**: no telemetry by default; private chip files never leave the machine. [v0.1] |
| A12 | SHOULD provide a **one-command benchmark** that shows the user their own gain vs the default on their own hardware. [v0.2] |

---

## 2. Planner requirements (offline)

### Inputs
| ID | Requirement |
|---|---|
| P1 | MUST accept a **chip/machine file**: memory tiers (capacity, bandwidth, latency, access granularity), compute (peak per number format, efficiency factor), topology levels (devices per level, link bandwidth, hop latency), placement rules. [v0.1] |
| P2 | MUST auto-generate the machine file for GPU hosts it is running on (GPU memory, CPU memory, NVMe, PCIe/NVLink topology). [v0.2] |
| P3 | MUST derive the model description from a Hugging Face config: per-layer-group bytes, KV/state growth per token, and the axes each part can be split along. [v0.1] |
| P4 | MUST accept a workload: context-length distribution, concurrency or arrival rate, prompt/output lengths, latency targets (TTFT, time per output token), goal (fastest per user or cheapest at target). SHOULD learn it from live traffic [v0.2]. [v0.1] |
| P5 | MUST take number formats as given inputs; it never chooses them. [v0.1] |

### Outputs
| ID | Requirement |
|---|---|
| P6 | MUST predict time per output token (p50, estimated p99), TTFT, tokens/s per user, throughput, devices needed, $/token (from a user-given $/device-hour). [v0.1] |
| P7 | MUST give a bottleneck breakdown: reads per tier, compute, syncs per topology level, idle time. [v0.1] |
| P8 | MUST output a plan: split per topology level (tensor/layer/replica; sizes; uneven layer boundaries); per tensor class and KV range, the fraction in each tier; prefetch distance; sync pattern per level. [v0.1 basic, v0.2 full] |
| P9 | MUST output a **plan library** with switch points (context/batch ranges where each plan is best). [v0.2] |
| P10 | MUST include baselines in every result: the engine default, vendor fixed rules, an even split. [v0.1] |
| P11 | MUST support what-if sweeps and multi-chip comparison. [v0.1] |
| P12 | MUST export plans as versioned JSON (the plan IR) that the orchestrator and vendor adapters consume. [v0.1] |

### Behaviour
| ID | Requirement |
|---|---|
| P13 | MUST search tensor, layer and replica splits per topology level, with tier placement solved inside each candidate. [v0.1] |
| P14 | MUST model contention between prefetch and demand traffic on shared links. [v0.1] |
| P15 | MUST respect capacity, placement rules and latency targets, and explain infeasibility. [v0.1] |
| P16 | MUST report the gap to optimal where brute force is feasible. [v0.1] |
| P17 | SHOULD support expert split/placement (MoE) [v0.2], and sequence split plus prefill/decode pools [v0.3]. |

---

## 3. Orchestrator requirements (runtime)

| ID | Requirement |
|---|---|
| O1 | MUST execute a plan across devices: load per-device model pieces, run tensor-parallel groups and pipeline micro-batches as specified. [v0.2] |
| O2 | MUST manage **KV across tiers**: allocate per plan, move as context grows, prefetch on separate streams/queues, aware of contention. [v0.2] |
| O3 | MUST **switch plans** from the library when the predicted gain exceeds the migration cost, without dropping requests. [v0.2] |
| O4 | MUST do **admission control** by latency target: admit, queue, route to another replica, or trigger a switch. [v0.2] |
| O5 | MUST run a **feedback loop**: measure actual vs predicted each step, recalibrate, and re-plan on drift. [v0.2] |
| O6 | SHOULD manage **fleet weight residency**: which models/adapters live where; route to resident weights. [v0.3] |
| O7 | SHOULD support **prefill → decode handoff** across pools or vendors, with KV layout/format conversion. [v0.3] |
| O8 | SHOULD fall back to a degraded plan on device or link failure. [v0.3] |
| O9 | MUST make no solver calls on the serving hot path; all runtime decisions are table lookups from the plan library. [v0.2] |

---

## 4. Hook API / HAL (what a backend implements)

The HAL is region-level. Lamport owns tier budgets, the logical KV block table and the move schedule. The backend owns physical layout, addresses and kernels. See `architecture.md` section 3.7.

| ID | Function | Purpose | Level |
|---|---|---|---|
| H1 | `describe()` | machine file (tiers, compute, topology) plus capabilities (HAL level, page size per tier, minimum move size, decode-from-host, shape buckets, weights bound to compute) | L0 |
| H2 | `reserve(tier, bytes, use)` / `release(region)` | reserves a tier region for weights, KV or compiler scratch | L1 |
| H3 | `compile(piece, plan, budget)` | builds one model piece within a memory budget; returns fits/infeasible, bytes actually used and a cost estimate | L1 |
| H4 | `load(binary, regions)` / `run(step, block_table)` | makes a piece resident; executes one step using Lamport's KV block table (L2) | L1 |
| H5 | `move_async(blocks, dst_region, priority, window)` → event | moves KV/weights between tiers; the backend may defer to a free slot and reports the actual time | L2 |
| H6 | `collective(op, group)` | sync across devices (or delegate to the vendor's collective library) | L2 |
| H7 | `migrate(plan_a, plan_b)` | switches plans; returns its cost | L2 |
| H8 | `metrics()` | measured step times, tier traffic, memory use | L0 |

The API has 10 calls (A5). Adoption levels: **L0** plans are advisory; **L1** tier sizes are binding; **L2** Lamport fully manages KV.

Reference implementations: **GPU backend** (PyTorch, CUDA/ROCm, NCCL/RCCL) [v0.2] and **simulated backend** (event simulator driven by the machine file) [v0.2].

---

## 5. Coverage requirements

| ID | Requirement |
|---|---|
| C1 | Models: dense GQA [v0.1]; MLA and fine-grained MoE with shared experts [v0.2]; sliding-window / local-global [v0.2]; hybrid SSM / linear attention, speculative decoding, LoRA [v0.3]. |
| C2 | Hardware files shipped: H100/H200/B200 hosts, MI300X, 4× consumer GPUs over PCIe [v0.1–v0.2]; d-Matrix Corsair, SambaNova SN40L, a Fractile-style stacked-DRAM chip from public specs [v0.1]. |
| C3 | Adding a chip that fits the schema MUST need only a new file. Adding a model family MUST need only one new layer-group adapter module. |

---

## 6. Non-functional requirements

| ID | Requirement | Target |
|---|---|---|
| N1 | Single prediction | < 1 ms |
| N2 | Full plan search (one model, machine, workload) on a laptop CPU | < 10 s (v0.1: < 60 s) |
| N3 | Runtime decision overhead per scheduling step | < 100 µs |
| N4 | Prediction accuracy on GPUs (time per output token) | ≤ 15% error; plan ranking correct in ≥ 80% of pairs |
| N5 | Consistency with vendor-published numbers (public specs) | ≤ 20% |
| N6 | Fast algorithm vs brute-force optimum | within 2% |
| N7 | Plan-switch impact | p99 spike ≤ 2× steady state; 0 dropped requests |
| N8 | KV-move overlap on the GPU backend | ≥ 80% of move time hidden |
| N9 | **Gain on GPUs vs vLLM default / CPU offload / LMCache at ≥ 32k context** | ≥ 1.3× tokens/s per user at the same latency target, or ≥ 30% less GPU memory |
| N10 | Never worse than the default (A2) | ≤ 2% overhead when falling back |
| N11 | Platform | Python 3.10+, Linux (serving); Windows/macOS for the planner; CPU-only planner |
| N12 | Dependencies | open source only (HiGHS, NumPy, PyYAML, PyTorch for the GPU backend) |
| N13 | Reproducibility | every result records the input files, versions and calibration |
| N14 | Tests | unit + regression (SN40L 1,100 tok/s ±15%; Corsair ~2 ms/token ±20%) + engine-integration CI |

---

## 7. Out of scope
- Compilers, kernels, quantization choices.
- Replacing vLLM/SGLang: API, tokenization and batching logic stay there.
- Operating a cloud.
- Accuracy/noise modelling for analog chips.

## 8. Release acceptance

| Release | Accepted when |
|---|---|
| **v0.1 Planner** (target 2027-03-15) | P1, P3–P8 and P10–P16 met. Corsair and SN40L reference points reproduced. GPU validation ≤ 15% error. Headroom test published (best plan vs default vs vendor rules vs even split; dense, MLA, MoE; 4k/32k/128k). Search < 60 s |
| **v0.2 Orchestrator on GPUs** | A1–A5, A7–A10, A12; O1–O5, O9; N3, N7–N10. vLLM and SGLang plugins running Llama-3.1-8B/70B on 1 GPU + CPU memory + NVMe and on a 4× PCIe box. A mixed-context trace beats the best static plan on p99 latency-target attainment. The same orchestrator code runs on the simulated backend for Corsair/SN40L |
| **v0.3+ Vendor backend** | One vendor implements the HAL at L1 or higher in a pilot; conformance tests pass; measured gain on their hardware |

