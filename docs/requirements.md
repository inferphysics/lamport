# Product requirements: Lamport

Version 3, 2026-12-05. Revised after the independent design review; finding IDs (F1–F30) refer to that review.

Goal: **become the default layer that every serving deployment uses directly under vLLM/SGLang**, on GPUs and on memory-centric accelerators.

- **MUST / SHOULD / MAY** mark how strict each requirement is.
- Brackets give the release:
  - [v0.1] planner and sizing;
  - [v0.2] orchestration on GPUs;
  - [v0.3+] vendor pilots and streaming decode.
- All requirements are subject to `engineering-principles.md`.

---

## 0. Where the layer sits

```
 Gateway / cluster router (Envoy, llm-d / Gateway API Inference Extension, Dynamo, KServe)
   └─ Lamport scorer plugin (llm-d) or Lamport router (standalone)
 Serving engine: vLLM / SGLang          ← unchanged; Lamport plugs in, never forks
   └─ Lamport KV cache policy + generated launch config
 ───────────────────────────────────────────────────────────────
 LAMPORT: planner + sizing (offline) · controller (runtime, out of the request path)
 ───────────────────────────────────────────────────────────────
 Backends: GPU (through the engines) · simulator · vendor runtimes (through the HAL)
```

**"Default layer"** means three things:
- installing it never makes things worse;
- turning it on takes one flag;
- it is where hardware vendors plug in for memory and multi-device decisions.

---

## 1. Adoption

| ID | Requirement |
|---|---|
| A1 | MUST install with `pip install lamport` and activate in vLLM/SGLang with **one flag or config line**. No changes to model code. [v0.2] |
| A2 | MUST be **measured not worse than the engine default**, defined as SLO-attained tokens/s not lower than the default arm by more than the statistical margin. How it is enforced: in S2+, a randomised canary (requests hash-assigned to arms) with a sequential test; in S1, time-sliced A/B for live-switchable policies. Lamport falls back automatically and says why. [v0.2] |
| A3 | MUST work on **NVIDIA and AMD GPUs** on day one, and on memory-centric accelerators through the HAL. [v0.2 GPU, v0.3+ accelerators] |
| A4 | MUST use only **documented extension points**: vLLM `CachePolicy` / `OffloadingSpec` / platform and general plugins; SGLang HiCache storage backends and plugins; llm-d scorer plugins. MUST NOT use vLLM `scheduler_cls`, monkey-patching or dev-mode endpoints. Engine-side policies SHOULD be contributed upstream. [v0.2] |
| A5 | The HAL MUST have **≤ 10 logical operations**, a published spec and conformance tests. Level L0 MUST be implementable by a vendor in ≤ 1 engineer-week. [v0.2 spec, v0.3 tests] |
| A6 | MUST be **Apache 2.0** with open specs; SHOULD move to neutral governance once two or more vendors adopt it. |
| A7 | MUST **coexist** with cluster layers. In v0.2: a **scorer plugin for the llm-d inference scheduler**, and the standalone router for non-Kubernetes setups. In v0.3: KServe, and Dynamo once it has a scoring hook (proposed upstream). [v0.2] |
| A8 | MUST be **transparent**: every non-default decision is explainable; decision counters for all decisions; sampled decision logs. Metrics go to Prometheus/OpenTelemetry. [v0.2] |
| A9 | MUST be **safe**: never changes model math (outputs may differ only as any engine config change does, e.g. reduction order under a different TP); never loses an **admitted** request; can be turned off at runtime without a restart. Rejecting at admission (HTTP 429 with `retry-after`) is allowed and counted. [v0.2] |
| A10 | MUST keep a **compatibility matrix** and CI against the current and previous minor releases of vLLM and SGLang, across key configurations (TP × PP × offload × prefix caching × spec decode). [v0.2] |
| A11 | MUST run **fully offline and private**: no telemetry; private machine files never leave the machine. [v0.1] |
| A12 | SHOULD provide a **one-command benchmark** of the user's gain vs the default on their hardware. [v0.2] |
| A13 | MUST be **secure by default**. See `design/security.md`. [v0.2] |

---

## 2. Planner and sizing (offline)

### Inputs
| ID | Requirement |
|---|---|
| P1 | MUST accept a **machine file** (`design/machine-file.md`): tiers, access paths and links, compute, topology, rules, capabilities, with provenance per value. [v0.1] |
| P2 | MUST auto-generate the machine file for GPU hosts. [v0.2] |
| P3 | MUST derive the model from a Hugging Face config, including state-dependent read volume: **MoE expert activation**, sliding windows, sparse attention, MLA, and speculative/MTP decode (F1, F8). [v0.1] |
| P4 | MUST accept a workload: context and output length distributions, arrival process, session/prefix reuse, **expert popularity** (or a uniform default), priority classes, latency targets, and the goal (latency per user, or cost at target). [v0.1] |
| P5 | MUST take number formats as given, including the KV format per tier. [v0.1] |

### Outputs
| ID | Requirement |
|---|---|
| P6 | MUST predict TPOT, TTFT (p50 and p99 from simulation), tokens/s per user, goodput at target, devices needed, $/token. [v0.1] |
| P7 | MUST give a bottleneck breakdown (reads per tier and path, compute, sync per level, CPU overhead, idle) and **feasibility bounds**, e.g. the maximum bytes a link can stream within the latency slack (F2). [v0.1] |
| P8 | MUST output a plan in the plan IR, with a **realisability flag per field per target** (engine, vendor compiler, HAL level). [v0.1] |
| P9 | MUST size **pools**: the number of instances per plan and the prefill:decode ratio, using a queueing model checked by simulation; regret reported against a per-cell oracle. [v0.2] |
| P10 | MUST include baselines in every result: common practice for the engine, vendor fixed rules, an even split, and the best static budget found by sweep. [v0.1] |
| P11 | MUST support what-if sweeps and multi-chip comparison (pre-silicon sizing). [v0.1] |
| P12 | MUST export plans as versioned JSON with a provenance block, plus `lower_to` exports (Shardy, DTensor, engine flags). [v0.1] |

### Behaviour
| ID | Requirement |
|---|---|
| P13 | MUST search the **declared split space** exhaustively: per-level TP/PP/EP/DP degrees, DP-attention + EP-MoE, uneven PP, and **prefill/decode pools**. Placement is solved inside each candidate. [v0.1; P/D in v0.2] |
| P14 | MUST model contention on shared paths with deadline-based priorities (demand and prefetch-for-deadline). [v0.1] |
| P15 | MUST respect capacity, rules and latency targets, and explain infeasibility. [v0.1] |
| P16 | MUST report the gap to a **per-objective lower bound**, and to brute force where feasible. [v0.1] |
| P17 | MUST treat plans whose predicted difference is within the calibrated model error as **ties**. Ties are broken by robustness under parameter uncertainty, then by operational simplicity (F6). [v0.1] |
| P18 | MUST place MoE experts by access-weighted bytes, using runtime rebalancing (EPLB) where the engine has it, and use Lamport to decide EP degree and the tiers for cold experts. [v0.2] |

---

## 3. Orchestration (runtime)

| ID | Requirement |
|---|---|
| O1 | MUST apply plans through generated engine launch configs (engine mode) or the HAL (backend mode). [v0.2] |
| O2 | MUST provide a **KV cache policy** for the engines' tiered offloading (size-aware, rate-based, online), evaluated against LRU, ARC and an offline oracle on traces. [v0.2] |
| O3 | MUST manage **pools**: instance counts per plan through process control (S2 launcher, Kubernetes replica counts in S3), with hysteresis. No dev-mode engine endpoints. [v0.2] |
| O4 | MUST do **admission and routing** by latency target and priority class (critical / standard / sheddable) at the router or the llm-d scorer, using prefill-aware tables from simulation. Fairness: long requests can't be starved (aging/reservation). [v0.2] |
| O5 | MUST run a **feedback loop**: per-instance measured vs predicted step times (pushed every second), damped recalibration with bounded change rates, freeze rules, and re-plan on sustained drift. [v0.2] |
| O6 | MUST keep **session affinity** with hysteresis across context pools, and move session KV through a shared store when a session migrates. [v0.2] |
| O7 | SHOULD manage fleet weight residency (models, LoRA adapters). [v0.3] |
| O8 | SHOULD support prefill → decode handoff across vendors with KV layout conversion. [v0.3] |
| O9 | MUST make no solver calls on the request path; runtime decisions are table lookups. [v0.2] |
| O10 | MUST be **highly available**: controller with leader election; last-good tables never expire into a different policy; staleness raises alarms only. [v0.2] |

---

## 4. HAL (what a backend implements)

The full spec is in `hal.md`. Summary of the logical operations and levels:

| Op | Purpose | Level |
|---|---|---|
| `describe` | Machine file, capabilities, devices and topology | L0 |
| `metrics` | Measured step times, tier traffic, memory use | L0 |
| `estimate` | Cost of a piece under a plan, or of a migration (no side effects) | L0 |
| `reserve` / `release` | Regions per device and tier, for weights, KV or scratch | L1 |
| `compile` | Builds a piece with a **memory budget hint**; reports fits / infeasible and bytes used | L1 |
| `load` / `run` | Make a piece resident; execute one step (block table from Lamport at L2) | L1 |
| `move` | Async block moves with explicit source/destination per device, dependencies and priority | L2 |
| `collective` | Sync across devices, or delegate to the vendor library | L2 |
| `migrate` | Perform a plan switch | L2 |

Plus the infrastructure every C ABI needs (version handshake, events, errors, handle lifetimes), which is specified in `hal.md` and doesn't count as operations.

Vendor engagement starts at **L0 + pre-silicon sizing + plan export**. L1 and L2 are added only when a pilot shows the vendor wants them.

---

## 5. Coverage

| ID | Requirement |
|---|---|
| C1 | Models: dense GQA, **MoE (incl. fine-grained with shared experts), MLA, MTP/spec decode** [v0.1 cost model; v0.2 runtime]; sliding-window [v0.2]; hybrid SSM, LoRA, multimodal encoders [v0.3]. |
| C2 | Machine files: H100/H200/B200 hosts, GH200/GB200, MI300X, 4× consumer GPUs over PCIe [v0.1–v0.2]; d-Matrix Corsair, SambaNova SN40L, a Fractile-like stacked-DRAM chip from public specs [v0.1]. |
| C3 | A chip that fits the schema needs only a new file; a model family needs only one adapter module. |

---

## 6. Non-functional

| ID | Requirement | Target |
|---|---|---|
| N1 | Single prediction | < 1 ms |
| N2 | Full plan search (one model, machine, workload) on a laptop CPU | < 10 s, including 1T-parameter MoE on 1,000+ devices |
| N3 | Engine-side policy cost | < 100 µs added per scheduling step (measured) |
| N4 | Prediction accuracy on GPUs | TPOT ≤ 15% error for dense **and** MoE; ranking correct in ≥ 95% of plan pairs whose predicted gap > 20% |
| N5 | Consistency with vendor-published numbers | ≤ 20% |
| N6 | Search vs brute force | within 2% (inside the declared space) |
| N7 | Pool change impact | p99 spike ≤ 2× steady state; 0 admitted requests lost |
| N8 | KV-move overlap (GPU backend) | ≥ 80% of move time hidden where the model predicts it |
| N9 | **Gain, by interconnect class** (F2): **PCIe GPUs:** ≥ 1.3× goodput (SLO-attained tokens/s) at ≥ 32k context with KV pressure vs the best of engine default, LRU/ARC offload and LMCache, or the same goodput with ≥ 25% fewer GPUs. **NVLink-C2C (GH200/GB200) or sparse attention:** streaming decode with ≥ 1.3× concurrency at the same TPOT target vs capacity tiering. **Memory-centric chips:** shown in simulation, then in a pilot | — |
| N10 | Overhead when falling back | ≤ 2% |
| N11 | Platform | Linux for serving; the planner wheel on Linux, macOS, Windows; Python 3.10+ API |
| N12 | Dependencies | open source only. Rust core (tokio, hyper, PyO3, HiGHS C API), Python (NumPy for the reference model), Go (llm-d scorer), PyTorch (GPU backend), NIXL (cross-node KV) |
| N13 | Reproducibility | every result records inputs, versions, calibration hashes |
| N14 | Tests | unit, property, regression (SN40L, Corsair), fault-injection, engine-config matrix, HAL conformance incl. concurrency |
| N15 | Router | added p99 < 1 ms excluding body transfer; ≥ 1 GB/s of request bodies per 8-core replica; no tokenisation in the router |
| N16 | Controller | 1,000 instances per controller; failover < 10 s |

---

## 7. Out of scope
- Compilers, kernels (except the Triton merge kernel), quantization choices.
- Replacing vLLM/SGLang: API serving, tokenisation and batching stay in the engines. The GPU backend is a validation executor only.
- Operating a cloud.
- Accuracy/noise modelling for analog chips.

## 8. Release acceptance

| Release | Accepted when |
|---|---|
| **v0.1 Planner and sizing** | P1, P3–P8, P10–P17 met. SN40L and Corsair reference points reproduced. GPU validation ≤ 15% (dense + MoE). Headroom test published. Search < 10 s |
| **v0.2 Orchestration on GPUs** | A1–A5, A7–A13; O1–O6, O9, O10; N3, N7, N9 (PCIe class), N10, N15, N16. vLLM and SGLang running Llama-3.1-70B and one MoE model on a 4× PCIe box and an 8× H100 node. KV policy beats LRU and ARC on public traces. llm-d scorer working in a llm-d deployment |
| **v0.3+ Vendor pilot, streaming decode** | One vendor at L0 with sizing, then L1 if wanted. Streaming decode on GH200/GB200 or sparse attention meets N9. C ABI frozen after the pilot |
