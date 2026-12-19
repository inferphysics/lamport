# Product requirements: Lamport

Version 5, 2026-12-05. Version 4 after two internal design reviews; version 5 rescopes §0–§1 to the planner (decision 0009).

**Goal:** be the deployment planner and sizer for **memory-centric accelerators** and for GPUs under vLLM and SGLang: choose the split, the card count and the expert placement, size hardware before silicon, and export the plan as engine or vendor settings. The runtime orchestration requirements (§3 except O1) were **dropped by decision 0009** after the headroom test.

- **MUST / SHOULD / MAY** mark how strict each requirement is.
- Brackets give the release:
  - [v0.1] planner, sizing and vendor deliverables;
  - [v0.2] GPU adoption: `lamport serve`, `detect`, `bench`;
  - [v0.3+] vendor pilots, AMD detection, streaming decode.
- Dropped requirements keep their IDs, marked *Dropped (0009)*, so references stay valid.
- All requirements are subject to `engineering-principles.md`.

---

## 0. Where the layer sits

```
 Gateway / cluster scheduler (unchanged: Envoy, llm-d, Dynamo, KServe, or none)
 Serving engine: vLLM / SGLang   ← started with the plan's launch flags (`lamport serve`)
 ───────────────────────────────────────────────────────────────
 LAMPORT (offline): detect → plan → serve settings / vendor export → bench
                    sizing and calibration for hardware that doesn't exist yet
 ───────────────────────────────────────────────────────────────
 Hardware: GPUs (through the engines) · accelerators (machine files, vendor export)
```

Lamport is not on the request path and runs nothing while the engine serves.

---

## 1. Adoption

| ID | Requirement |
|---|---|
| A1 | MUST run an engine with **one command**: `lamport serve plan.<engine>.json --model M -- <engine args>`, from the plan's `engine-launch-v1` settings (allow-listed CLI flags and environment, not a config file), and exec the engine. No changes to model code. *Implemented 2026-12-05 (`python/lamport/serve.py`); install is from source (no PyPI by decision).* [v0.2] |
| A2 | MUST be **measured not worse than the engine default** before launch settings are applied: `lamport bench ab` (A12) on the user's hardware, with a verdict only when the confidence interval excludes no change. *Live policies, canaries and switchbacks: dropped (0009).* [v0.2] |
| A3 | MUST plan for NVIDIA and AMD GPUs (machine files; vLLM and SGLang run on both) and for memory-centric accelerators (machine files, vendor export). Machine files are generated on NVIDIA and AMD Instinct hosts (P2). [v0.1 planning, v0.2 detect] |
| A4 | MUST drive engines only through their **documented launch flags and environment variables** (`engine-launch-v1`), each verified against a named engine release; no engine changes, monkey-patching or private APIs. *The runtime extension points (`kv_transfer_config`, `CachePolicy`, HiCache backends, llm-d plugins): dropped (0009).* [v0.2, built] |
| A5 | The HAL MUST state, per level, the operations a vendor implements: L0 = 2 (+1 optional), L1 = +5. A published spec and conformance tests. L0 ≤ 1 engineer-week. *L2 (runtime moves): dropped (0009).* [v0.2 spec, v0.3 tests] **Built 2026-12-06:** executable spec (`lamport.hal.api`), reference L0/L1 backend (`lamport.hal.sim`), 12-check suite (`lamport hal-conformance`), each check shown to catch a broken backend. **Out-of-process mode 2026-12-08 (#15, decision 0010):** `lamport hal-serve`, `RemoteBackend`; the suite passes through the socket. |
| A6 | MUST be Apache 2.0 with open specs; SHOULD move to neutral governance once two or more vendors adopt it. |
| A7 | MUST **coexist** with cluster layers: the output is engine launch settings, so any gateway, scheduler or operator that starts vLLM or SGLang can use a plan unchanged. *llm-d plugins, `lamport-epp`, the standalone router: dropped (0009).* [v0.2] |
| A8 | MUST be transparent: every plan carries its analysis (bottleneck by cause, gap to a lower bound, streaming bounds, ties within the error band), and every launch file lists what the engine rounds or can't express. *Runtime counters, logs and metrics: dropped with the runtime (0009).* [v0.1, built] |
| A9 | MUST be **safe**: never changes model math beyond the formats the user chose; changes only launch settings, which revert at the next restart; plans an engine can't realise are refused unless forced. *Admission and live-policy guarantees: dropped (0009).* [v0.2, built] |
| A10 | MUST keep the engine flag mapping verified against named releases (now vLLM v0.34.0, SGLang v1.0.0; recorded in every launch file) and re-verify it on each new minor release. Tests pin the mapping; CI on GPUs is not run (no GPU validation by decision, 2026-12-05). [v0.2] |
| A11 | MUST run fully offline and private: no telemetry; private machine and calibration files never leave the machine. [v0.1] |
| A12 | MUST provide `lamport bench`: the user's gain vs the default on their hardware. It is also A2's launch-settings guard. [v0.2] **Built:** `lamport bench ab` (baseline = TP over all devices with the plan's formats, or a given launch file), `run` and `compare`; seeded workload requests, forced output lengths, 95% bootstrap CIs; tested against a mock engine, not yet on GPUs. |
| A13 | MUST be secure by default (`design/security.md`): `lamport serve` runs only allow-listed, range-checked flags and environment, as an argv array without a shell. [v0.2, built] |

---

## 2. Planner, sizing and vendor deliverables (offline)

### Inputs
| ID | Requirement |
|---|---|
| P1 | MUST accept a **machine file** (`design/machine-file.md`), including `cost_kind` (layerwise / dataflow / in-memory compute), shared nodes, shape buckets, and `vendor_totals` (*move windows dropped by decision 0009: they only constrain runtime moves, which static plans don't make*) with a consistency check. [v0.1] |
| P2 | MUST auto-generate the machine file for GPU hosts. *Implemented 2026-12-05/06: `lamport detect` (`python/lamport/detect.py`, datasheet table `gpu_specs.py`) for NVIDIA (`nvidia-smi`) and AMD Instinct (`amd-smi`, xGMI as a mesh level).* [v0.2] |
| P3 | MUST derive the model from a Hugging Face config with state-dependent reads: MoE (touched experts across DP ranks; slowest EP device), sliding windows, chunked attention, sparse attention, linear attention (per-request recurrent state) (with index reads), MLA, speculative/MTP decode. [v0.1] *Met (v0.1); sliding windows, sparse attention (DeepSeek-V3.2, #4) chunked attention (Llama 4, #6) and Gated DeltaNet linear attention (Qwen3-Next, #7) added 2026-12-06; Gemma 2 and 3 (sandwich norms, their window rules, #5) 2026-12-08.* |
| P4 | MUST accept a workload (`workload-v1`, `schemas/workload-v1.json`): concurrency, prompt and output length distributions (fixed, lognormal, trace samples, or paired requests), expert skew, TPOT target. The planner uses the steady-state batch: requests weighted by output length, each at a uniform point of its decode. *Arrivals, sessions, prefix reuse, priority bands and route classes were runtime inputs, dropped by decision 0009; routing correlation stays a calibration parameter.* [v0.1] |
| P5 | MUST take number formats as given, including the KV format per tier. [v0.1] *Met (v0.1); a separate routed-expert format added 2026-12-06 (gpt-oss).* |

### Outputs
| ID | Requirement |
|---|---|
| P6 | MUST predict mean TPOT, p99 inter-token latency, TTFT (p50, p99 from simulation), throughput and goodput at target, devices, $/token. [v0.1] *Met (v0.1); TTFT under load by trace simulation added 2026-12-06 (#10).* |
| P7 | MUST give a bottleneck breakdown and **both streaming bounds** (`X_max^overlap`, `X_max^serial`). [v0.1] *Met (v0.1).* |
| P8 | MUST output plans in the plan IR, with realisability per field per target (cold-expert tiering is HAL-only). [v0.1] *Met (v0.1).* |
| P9 | MUST size pools (instances per plan, prefill:decode ratio) with the simulator and a processor-sharing approximation; regret against a per-cell oracle. [v0.2] *Built 2026-12-06 as `lamport pd` (analytic M/G/1, both layouts queued alike) and checked by trace simulation with `--simulate` (#11): analytic rates within -8% to +16% of simulated on the cases in `cost-model.md` §14. Regret against an oracle not measured. Prefill on one machine and decode on another (`--decode-machine`) added 2026-12-19 (#221).* |
| P10 | MUST include baselines: common engine practice, vendor rules, even split, best static budget. [v0.1] *Met (v0.1).* |
| P11 | MUST support what-if sweeps and multi-chip comparison (pre-silicon sizing). [v0.1] *Met (v0.1). Inverse sizing (the cheapest machine on a grid meeting a TPOT target, under a `prices-v1` file, with binding resources) added 2026-12-10, with an optional unloaded-TTFT target.* |
| P12 | MUST export plans as versioned JSON with provenance; a **vendor-neutral plan export** with per-layer-group budgets and translation notes for public chips (`hal.md` §7); plus Shardy/DTensor/engine-flag exports. [v0.1] *Met (v0.1); Shardy/DTensor exports added 2026-12-08 (#14: `lamport plan --export-shardy/--export-dtensor`, `schemas/sharding-v1.json`, `lamport.frameworks`; loaded in JAX and PyTorch by the `frameworks` CI job).* |

### Behaviour
| ID | Requirement |
|---|---|
| P13 | MUST search the declared split space (per-level TP/PP/EP/DP, DP-attention + EP, uneven PP — *a post-placement refinement, `cost-model.md` §14* —, P/D pools) with **pruning by lower bounds**: closed-form continuous placement for all candidates, MILP only for the top candidates, and memoised stage costs. The complexity is stated. [v0.1; P/D in v0.2] *Met (v0.1); P/D pools sized by `lamport pd` (P9).* |
| P14 | MUST model contention on per-device paths and shared nodes with deadline priorities. [v0.1] *Met (v0.1).* |
| P15 | MUST respect capacity, rules, shape buckets and targets, and explain infeasibility. [v0.1] *Met (v0.1).* |
| P16 | MUST report the gap to lower bounds defined at a stated state (`cost-model.md` §10). [v0.1] *Met (v0.1).* |
| P17 | MUST treat plans within the **paired** model error as ties (10% until measured), broken by robustness, then simplicity. [v0.1] *Met (v0.1).* |
| P18 | MUST place MoE experts by access-weighted bytes. On GPUs: EP degree and hot-expert replication only (*implemented 2026-12-05: `redundant_experts`, EPLB-style balanced placement, mapped to vLLM/SGLang EPLB*). Cold-expert tiering only in HAL mode, with miss latency on the critical path. [v0.1 model, v0.2 runtime] |
| P19 | MUST provide the **memory-centric cost kinds**: in-memory compute (weights in compute memory have no read cost), dataflow pipelines (stage-concurrent, with reconfiguration cost), shape-bucket padding. *Static move windows dropped by decision 0009 (no runtime moves to constrain).* [v0.1] |
| P20 | MUST provide a **vendor calibration kit**: a measurement list and fitting tool a vendor runs privately (`machine-file.md` §5). [v0.1] *Met (v0.1).* |

---

## 3. Orchestration (runtime)

> **Dropped by decision 0009 (2026-12-05).** Only **O1** (apply plans through `lamport serve` or the HAL, as static launch settings) is kept. O2–O8, O10 and O11 are not built: Q3-GPU and Q3-HAL failed their bars (`headroom-report.md`). O9 is moot without a request path.

| ID | Requirement |
|---|---|
| O1 | MUST apply plans through `lamport serve` (engine mode) or the HAL (backend mode). [v0.2] |
| O2 | MUST provide a CPU-tier eviction policy for vLLM (`CachePolicy`) and SGLang (HiCache): GDSF-style, with savings from a controller-published table. Evaluated against LRU, ARC and an offline oracle; gains are reported as measured. MUST submit the request-metadata PR upstream. [v0.2] |
| O3 | MUST manage pools through Kubernetes replica counts (S3) or process control (S2, v0.3), with **asymmetric hysteresis** (scale up in 30–60 s, down after ≥ 10 min) and a **drain protocol**. [v0.2] |
| O4 | MUST do SLO-aware admission inside the llm-d Router through an `Admitter` (HTTP 429; works without flow control), with filters and a scorer for placement. Where operators enable flow control, an optional `SaturationDetector` feeds its queueing by integer priority. No separate Lamport queue in S3. Per-tenant KV quotas at admission. [v0.2] |
| O5 | MUST run a feedback loop: damped recalibration, freeze on high error, and recovery through a shadow fit. [v0.2] |
| O6 | MUST keep session affinity with hysteresis; cross-pool KV moves only between compatible layouts. Affinity must be consistent across replicas (rendezvous hashing with bounded load). [v0.2] |
| O7 | SHOULD manage multi-model residency (SN40L-style switching costs in sizing [v0.2]; runtime [v0.3]). |
| O8 | SHOULD support prefill → decode handoff across vendors. [v0.3] |
| O9 | MUST make no solver calls on the request path. [v0.2] |
| O10 | MUST be highly available: controller with leader election; last-good tables never expire into a different policy; local off switches. [v0.2] |
| O11 | Standalone router with admission **leases** across replicas. [v0.3] |

---

## 4. HAL
See `hal.md`.

| Level | Operations |
|---|---|
| L0 | `describe`, `metrics`; `estimate` optional |
| L1 | + `reserve`, `release`, `compile` (budget as a hint, reports bytes used), `load`, `run` (output readable after its event) |
| L2 | + `move` (explicit source/destination, dependencies, deadlines), `collective`, `migrate` (semantics defined in the first pilot) |

Vendor engagement starts at L0 + sizing + the vendor-neutral export + the calibration kit.

---

## 5. Coverage

| ID | Requirement |
|---|---|
| C1 | Models: dense GQA, MoE, MLA, MTP/spec decode [v0.1]; sliding window [v0.2, built 2026-12-06]; hybrid SSM, LoRA, multimodal [v0.3]. *Hybrid linear attention (Gated DeltaNet, Qwen3-Next, #7) built 2026-12-06; Mamba-2 (Jamba, Nemotron-H) not yet. Multimodal (#8) built 2026-12-08: Gemma 3's SigLIP encoder and projector (exact parameters, memory on the first stage, per-image encoder time with a workload's `images_per_request`); Llama 4's vision encoder not yet. LoRA (#9) built 2026-12-09: `--max-loras`/`--max-lora-rank` reserve preallocated adapter slots, which are read and computed per step; the plan reports the room left for KV; vLLM and SGLang flags are emitted.* |
| C2 | Machines: Corsair (per-chiplet with totals check; 1 card, bridged pair, 4 cards), SN40L (dataflow), Fractile-like (assumed), H100/H200/B200, GH200/GB200, MI300X, 4× consumer PCIe [v0.1]. |
| C3 | A new chip needs only a file (and a cost kind if new); a model family needs one adapter. |

---

## 6. Non-functional

| ID | Requirement | Target |
|---|---|---|
| N1 | Single prediction | < 1 ms |
| N2 | Plan search on a laptop CPU | < 10 s for dense ≤ 405B on ≤ 64 devices; < 60 s for 1T MoE on 1,000+ devices (pruned search, stated complexity, scale benchmark) |
| N3 | Engine policy cost | < 100 µs added per step at p99, measured at 1M blocks and 128k requests |
| N4 | Prediction accuracy on GPUs | TPOT ≤ 15% (dense and MoE); paired error measured; ranking ≥ 95% for pairs with gap > 20% |
| N5 | Consistency with vendor numbers | ≤ 20% |
| N6 | Pruned search vs unpruned enumeration | within 2% on small cases |
| N7 | Pool change impact | p99 spike ≤ 2×; 0 admitted requests lost |
| N8 | KV-move overlap (GPU validation backend) | ≥ 80% where predicted |
| N9 | **Gain by interconnect class.** PCIe GPUs: ≥ 1.3× goodput at ≥ 32k context with KV pressure vs B3-GPU (tuned config, ARC eviction, same instance count), mainly from admission, pools and sizing; the CPU-tier policy's own gain is reported as measured. C2C / sparse attention: streaming decode, ≥ 1.3× concurrency at the same TPOT. Memory-centric: simulation, then the pilot | — |
| N10 | Fallback overhead | ≤ 2% |
| N11 | Platform | Linux for serving; planner wheels for Linux/macOS/Windows; Python 3.10+ API |
| N12 | Dependencies | open source only: Rust core (HiGHS, PyO3, serde); the Python package needs nothing beyond the standard library; NumPy, SciPy and PyYAML for the reference model and experiments only |
| N13 | Reproducibility | inputs, versions, calibration hashes, bound definitions recorded |
| N14 | Tests | unit, property (fixed placement), Monte-Carlo checks, regression, fault injection, config matrix, HAL conformance, isolation per deployment shape |
| N15 | Router (v0.3) — *dropped (0009)* | < 1 ms p99 added excluding body; ≥ 1 GB/s bodies per 8-core replica; no tokenisation; lease-bounded admission error |
| N16 | Controller — *dropped (0009)* | 1,000 instances per controller; failover < 10 s |

---

## 7. Out of scope
- Compilers and quantization choices.
- Kernels (the Triton merge kernel and the CUDA C2C zero-copy experiment went with the runtime, 0009).
- Replacing vLLM/SGLang: serving, tokenisation and batching stay in the engines. The GPU backend is a validation executor.
- Operating a cloud.
- Analog-noise modelling.

## 8. Release acceptance

| Release | Accepted when |
|---|---|
| **v0.1 Planner, sizing, vendor deliverables** | P1, P3–P8, P10–P20 met. Corsair and SN40L consistency checks pass. GPU validation ≤ 15% (dense + MoE) — *waived 2026-12-05 (no GPU validation run for now); GPU predictions ship labelled uncalibrated, and the MoE split gain on GPUs is reported as a prediction, not a claim.* Headroom Phase 1 and 2 published. Calibration kit and vendor-neutral export with translation notes for Corsair, SN40L, Fractile-like. N2 met |
| **v0.2 GPU adoption** | *Rescoped by decision 0009:* `lamport serve` (A1/O1), `lamport detect` (P2) and `lamport bench` (A12) built and tested without GPUs. Measured gains on a 4× PCIe box and an 8× H100 node come from users running `lamport bench ab` (GPU validation by the project waived, 2026-12-05). No runtime policy, plugins or router |
| **v0.3+** | Vendor pilot at L0/L1. (Standalone router dropped by 0009.) Streaming decode on GH200/GB200 or sparse attention meets N9. C ABI frozen after the pilot |
