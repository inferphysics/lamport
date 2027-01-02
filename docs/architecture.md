# Lamport architecture

Version 5, 2026-12-23. Replaces version 4 (2026-12-05), which still described the runtime layer that [decision 0009](decisions/0009-narrow-to-planner.md) dropped and predated mixed-machine deployments. Open items are in §12.

- **Requirements:** `requirements.md`.
- **Rules for every choice:** `engineering-principles.md`.
- **Decisions:** `decisions/`.

Lamport is an open-source **deployment planner and sizer** for LLM inference on GPU and accelerator fleets. It is given:
- a model (a Hugging Face config);
- one or more machine files;
- a workload;
- optionally, a calibration and prices.

From these, it answers:
- **On one machine:** the split across devices (TP/PP/EP/DP), where weights, experts and KV live across memory tiers, and the engine launch settings.
- **Across machines:** which machines run prefill, decode or whole requests, how many instances of each, where each prefill hands its KV, and what each link carries. This covers machines of different types and vendors ([decisions 0015](decisions/0015-heterogeneous-deployments.md) and [0018](decisions/0018-heterogeneous-graph.md)).
- **Before silicon:** how the best plan changes as a machine parameter varies, and the cheapest machine that meets a latency target.

Every answer is a prediction you can check: `lamport bench ab` measures it against the engine's default, and the measurements feed the next calibration.

**What Lamport doesn't do.** It doesn't compile kernels and doesn't change model math. It doesn't run traffic: engines (vLLM, SGLang, vendor runtimes) serve, and orchestrators (NVIDIA Dynamo, llm-d) run the pools. Lamport writes the files they read.

> **What decision 0009 dropped.** The headroom test (`headroom-report.md`) found that the runtime layer (KV policy, admission, routing, pool control, runtime moves) failed its bars, while split, card-count and expert-placement selection passed. The runtime design is kept as a record in `design/kv-policy.md` and `design/runtime-deployment.md`. Nothing below depends on it.

**Targets.**
- **Memory-centric accelerators** (d-Matrix, Fractile, SambaNova, Tenstorrent, FuriosaAI, Rebellions): their speed depends on where bytes live across SRAM, stacked DRAM and LPDDR, so placement and sizing pay off most there (`design/cost-model.md` §8). Vendors connect through the HAL (§4.7).
- **GPUs under vLLM and SGLang:** where Lamport is validated against measurements. The value there is the split choice (MoE especially), sizing, prefill/decode pools, and mixed fleets.

---

## 1. Design principles

1. **Lamport decides; others execute.** Engines, vendor runtimes and orchestrators run kernels, own physical layouts and route requests. Lamport hands them settings through their documented interfaces: launch flags, deployment manifests, the vendor-neutral export and the HAL.
2. **One cost model.** The split search, placement, pool sizing, the outer graph solve, the simulator and pre-silicon sizing all price steps with `CostModel::step`, so a calibration improves every one of them. Model-side analysis will be derived from it too ([decision 0014](decisions/0014-model-side-analysis.md), proposed).
3. **Machines are data.** A new chip is a machine file; a new model family is one adapter. A mixed fleet is a graph file that names machine files (decision 0018).
4. **Specs are the contract:** plan IR, machine file, deployment record, graph file, engine launch file and HAL, each versioned (§9).
5. **Exact where it can be, and said so.** "Exact" needs a proof or a stated relaxation. Heuristics are measured against oracles. Results within the model's error band are ties.
6. **Deterministic.** The same inputs give byte-identical outputs on every solver path ([decision 0017](decisions/0017-canonical-placement.md)), and every simulation is seeded.
7. **Refuse what isn't modelled.** A flag that a deployment shape doesn't support yet is refused with the reason, never run as if it applied (decision 0015 §5).
8. **Honest numbers.** Each figure is labelled predicted or measured, with its source and error. Machine files built from datasheets say so (`vendor_doc`).
9. **Production-grade from the start.** Choices are optimal and scalable, with evidence, and recorded as decisions (`engineering-principles.md`).

---

## 2. Design qualities

### Optimal, stated precisely

| Decision | Method | What is guaranteed |
|---|---|---|
| Split per topology level | Enumeration of the **declared space** (TP/PP/EP/DP per level, DP replicas for dense models too ([0012](decisions/0012-dense-replicas-in-search.md)), DP-attention + EP, uneven PP), **pruned by lower bounds**, with memoised stage costs | Exact within the declared space, up to pruning tolerance. Checked against unpruned enumeration on small cases (N6). The space is published with every result |
| Tier placement for a split and state | A MILP (HiGHS, [0008](decisions/0008-milp-solver.md)) per stage: time first, then a canonical weight among the time-optimal placements, then recomputed from its tight rows ([0017](decisions/0017-canonical-placement.md)) | Exactly time-optimal, with no MIP gap. Canonical, so byte-identical across solver paths and identical to the NumPy reference |
| Uneven PP boundaries | Default: even stages, rebalanced. `--exact-stages`: every contiguous partition, jointly with placement, by lazy branch-and-bound under the step's own cycle formula. Each stage pays the engine's step overhead ([0013](decisions/0013-pp-stage-engine-overhead.md)) | `--exact-stages`: equal to brute force over every partition (`tests/stages.rs`). Default: exact over even stages |
| Collective algorithm per level | Enumeration by α-β cost | Exact over the algorithm set |
| MoE experts | Access-weighted tier placement; EP degree from the split search; runtime balance left to the engine's EPLB | Placement exact, given expert popularity |
| KV capacity | The steady-state batch, or a batch that fits with a stated probability (`--kv-probability`) | Exact for the stated length distribution |
| Prefill/decode pools on one machine (`pd`) | Every colocated and disaggregated layout. Colocated: steps priced at the occupied batch (Little's law fixed point), M/G/1 prefill queue and M/G/c slot wait, bisected on arrival rate (decision 0021). Disaggregated: prefill and decode pools sized apart, KV hand-off charged to TTFT | Exact over the layouts enumerated, under the analytic queue. Means only; P99 needs `--tail` |
| Across machine types (`pd --deployment-graph`, `--decode-machine`) | An outer HiGHS MILP in Rust (`graph.rs`) over each unit's configurations from the exact per-unit search: machines per pool, configuration per machine, traffic per link. Lexicographic: highest rate (or, at a target rate, lowest cost), then fewest devices, then cost, then a fixed order | Exact over the configurations it is given. Deterministic as placement is. `HeteroSizer` is kept as the regression oracle for two machine types |
| P99 targets (`--tail`) | Analytic screen, then replicated trace simulation at each rate; accept when the one-sided Student t upper bound of P99 TTFT and TPOT meets each target (Bonferroni) | A rate is certified at the stated confidence under the simulator. The screen never accepts |
| Pre-silicon sizing (`size`) | The full planner on what-if machine files; inverse search for the cheapest machine; `--frontier`, `--floors`, `--confidence` | Frontier equal to brute force on the grid. Floors found off the grid. Certificates at a confidence level |

**Ties:** results within the **paired** model error are ties, broken by robustness under parameter uncertainty, then by operational simplicity (P17). Prefill/decode verdicts use a 10% tie band.

**Lower bounds:** per objective, at a stated state, valid for the whole declared space (`design/cost-model.md` §10). Every plan reports its gap.

**Search complexity (N2):**
- With K split candidates, closed-form placement costs O(K · G² · S) memoised evaluations. The MILP runs only on the candidates that survive the bounds.
- The outer graph solve sees one configuration per pool and instance size. On each pool it keeps only those not dominated by a better rate per machine, before the solve.

### Scalable

| Dimension | Target | How |
|---|---|---|
| Planner | < 10 s for dense ≤ 405B on ≤ 64 devices; < 60 s for 1T MoE on 1,000+ devices (N2). Kimi-K2 (1T) on 1,024 GPUs plans in about 3 s on a laptop | Rust core; bound pruning; memoisation; layer groups; identical replicas solved once |
| Outer graph solve | Pools, units and links in one MILP | Count-based model (machines per configuration, not one variable per machine); dominated configurations dropped first |
| Simulator | Thousands of requests per replication, replications in parallel | Event simulation over instances, each on its own pool's cost model; step times memoised per state |

### Adoptable

| Mechanism | Detail |
|---|---|
| Launch | `lamport plan --engine vllm\|sglang` writes `engine-launch-v1`. `lamport serve` runs it with allow-listed flags, verified against each engine's source (`design/export-translation-notes.md`) |
| Legality | `lamport legal`: which splits each engine version accepts on N devices, and why not (`design/engine-profiles.md`) |
| Orchestrators | `lamport pd --deployment FILE` writes `deployment-v2`. `lamport export --to dynamo\|llm-d` turns it into a `DynamoGraphDeployment` or an llm-d `DisaggregatedSet`, exporting only the roles each supports |
| Frameworks | Shardy (JAX) and DTensor (PyTorch) shardings from a plan |
| Vendors | Sizing, calibration and the vendor-neutral export through HAL L0 (about one engineer-week), L1 when a compiler takes budgets (`hal.md`, `vendor-guide.md`). Vendor data stays in a private workspace (`lamport vendor init`) |
| Verify | `lamport bench ab` against the engine's default on the same devices, with 95% confidence intervals; `lamport calibrate fit` from the results |
| Trust | No telemetry. Security by default (`design/security.md`). Every figure carries its source |

---

## 3. System overview

```
  INPUTS                     LAMPORT CORE (Rust, lamport-core; Python API and CLI)        OUTPUTS
  ─────────────              ─────────────────────────────────────────────────────        ─────────────────────
  HF config      ──▶  specs ─▶ cost model ─▶ split search × placement MILP ─▶ plan  ──▶  plan-v1 IR, report
  machine files  ──▶           (one step     (bounds, ties, exact stages)             ──▶  engine-launch-v1 ─▶ lamport serve
  workload       ──▶            price for                                             ──▶  plan-export-v1 (vendors, HAL)
  calibration    ──▶            everything)  ─▶ pool sizing (pd, afd, --mix)
  prices         ──▶                         ─▶ outer graph MILP (mixed fleets)       ──▶  deployment-v2 ─▶ lamport export
  graph file     ──▶                         ─▶ trace simulator ─▶ P99 certification         ─▶ Dynamo / llm-d manifests
                                             ─▶ pre-silicon sizing (size, silicon)    ──▶  sizing report, certificates
                                                                                       
  VERIFY:  lamport bench ab (plan vs engine default) ─▶ measurements ─▶ lamport calibrate fit ─▶ calibration (back to inputs)
  VENDORS: HAL L0/L1 backend (in process, or behind lamport hal-serve) ◀─▶ plan, sizing, calibration
```

There is no runtime half. Engines serve, orchestrators run pools, and Lamport's files are the interface between them.

---

## 4. Components

### 4.1 Specs
- **Machine file** (`machine-v1`, `design/machine-file.md`): devices of one type and their topology. It covers:
  - the cost kind (layerwise, dataflow, in-memory compute);
  - per-device paths and shared nodes;
  - memory tiers and KV formats;
  - compute peaks per format;
  - vendor totals with a consistency check;
  - shape buckets;
  - multi-model residency (`device.multi_model`);
  - optional power figures;
  - provenance for every figure.

  `lamport detect` writes one for an NVIDIA or AMD host.
- **Model:** built from a Hugging Face config as layer groups of tensor classes, with exact parameter counts (checkpoints match to the byte). Each group has:
  - tensor classes (bytes, format, shardable axes);
  - state-dependent read functions: dense, MoE expert activation, sliding window, linear attention, MLA;
  - active-parameter FLOPs;
  - sync ops per split type.

  Speculative decoding (a drafter, `k`, per-position acceptance) is an input to `plan`, `pd` and `size`.
- **Workload** (`workload-v1`): length distributions, arrivals, expert popularity, targets and goal. Timestamped public traces (Azure, BurstGPT, Mooncake) can be replayed by the simulator.
- **Graph file** (`deployment-graph-v1`, `design/heterogeneous-graph.md`): machine pools, each a machine file and a count, with optional prices, calibration and formats, and what each pool may run. Also the links between pools, each with its bandwidth and source.
- **Prices** (`prices-v1`, or `silicon-v1` for a build-cost model; `design/sizing.md`, `design/silicon-cost.md`).
- **Serving profile** (`serving-v1`, `design/serving-profile.md`): the stack that runs a plan on a machine (engine, plugin, device resource, KV connector), read by `lamport export`. Separate from the machine file, so one machine can have several stacks and no plan changes.
- **Calibration** (`calib-v1`): fitted from micro-benchmarks (the vendor kit) or from published end-to-end results (`design/public-calibration.md`).

### 4.2 Cost model
Specified in `design/cost-model.md` (v3). It covers:
- three cost kinds: layerwise, dataflow and in-memory compute;
- state-dependent bytes: experts touched across DP ranks, the slowest EP device, cold-expert misses;
- the path model;
- PP with in-flight groups G, and engine overhead per stage;
- mixed prefill/decode steps;
- speculative decode with per-position acceptance;
- deadline-based contention;
- overlap and serial streaming bounds;
- per-objective lower bounds;
- calibration with confidence intervals.

`CostModel::step` prices one step. The Python sizers and the simulator call it through the bindings. A NumPy reference (`python/lamport/reference/`) re-implements it and is checked to 1e-9 on every change.

### 4.3 Planner (`lamport-core`)

| Module | Job |
|---|---|
| `cost/step` | One step's time on a split and state; the bottleneck of each layer |
| `cost/placement` | Per-stage placement MILP, canonical and exact (decision 0017) |
| `cost/search` | Enumerate the declared split space, bound, prune, place; exact uneven stages |
| `cost/experts`, `cost/inventory`, `cost/stats` | Routed-expert placement over EP devices (contiguous, or EPLB-style with replicas); per-layer tensor inventory with sharding rules; expert-read probabilities |
| `analysis` | What a prediction is made of: the slowest stage's bottleneck breakdown, streaming bounds per slow path, unloaded TTFT |
| `graph` | The outer solve over pools, units and links (decision 0018) |
| `deployment` | The deployment record (`deployment-v2`; reads v1) and its validation |
| `engine`, `profile` | Engine launch settings from a plan; engine profiles and split legality |
| `plan` | The plan IR and the vendor-neutral export |
| `calibrate` | The vendor calibration kit and its fit |
| `machine`, `model`, `workload`, `prices`, `units`, `provenance` | Specs, unit rules and where each number came from |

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
  - for external compilers (`plan-export-v1`) it is advisory.

### 4.5 Pool sizing on one machine
Built in Python on the core's step prices.

| Command | What it sizes | Design |
|---|---|---|
| `lamport pd` | Colocated against disaggregated prefill/decode on N devices: instance sizes, pool sizes, rate at the targets, energy per token | `design/tail.md` (P99), `design/cost-model.md` |
| `lamport pd --mix MODEL=SHARE` | Several models resident on one machine as a whole, with the model-switch time charged to TTFT | `design/cost-model.md` §2 |
| `lamport afd` | Attention-FFN disaggregation (ping-pong micro-batches) against colocated decode, on one machine or two (`--ffn-machine`) | `design/afd.md` |

### 4.6 Mixed fleets (decisions 0015, 0018)
A deployment is a graph:
- **pools:** a machine file and a count;
- **units:** prefill, decode or colocated, each holding a model;
- **edges:** what crosses between units (today, KV);
- **links:** between pools, each with an identity and a capacity.

Search runs at two levels:
1. **Per unit and pool, exact and unchanged:** for each instance size, the split search and placement give a plan and a rate per instance.
2. **Across units:** the outer MILP (§2) picks machines per pool, the configuration on each, and the traffic on each link, at the highest rate or the lowest cost.

| Entry point | Shape |
|---|---|
| `pd --decode-machine` | Two machine types: prefill on one, decode on the other, solved as a two-pool graph. Also gives the cheapest mix at target rates (`--target-rps`, `--prices`, `--decode-prices`) |
| `pd --deployment-graph FILE` | Any number of pools and links |

How the edges are modelled:
- **Links** limit throughput as well as adding delay.
- **KV hand-offs** carry:
  - the connector's fixed cost;
  - re-blocking when the two engines' page size or head layout differ;
  - layer-wise overlap;
  - a format change when the two sides' KV formats differ.
- **In the simulator,** each hand-off is a flow that shares the sender's lanes, the receiver's lanes and any shared fabric, max-min fair.

Each pool keeps its own calibration and formats. A mixed layout is always compared with each machine running its own best layout on the same devices.

### 4.7 Simulator and P99 certification
`python/lamport/simulate.py` simulates serving instances under trace-driven load:
- arrivals are Poisson, gamma with a given coefficient of variation, or a replayed trace;
- each instance runs on its own pool's cost model;
- it models chunked prefill, decode batching and queued KV links;
- routing picks the instance that would drain its outstanding work soonest at its rated speed.

`lamport.tail` certifies layouts at P99 (`design/tail.md`):
- `pd --tail` for one machine;
- `pd --decode-machine --tail` for paired layouts;
- `pd --deployment-graph --tail` for the outer solve's answer.

`--simulate` reports one simulated run beside the analytic figures. The simulator is validated against 186 published vLLM runs under load (`experiments/public_calibration/serving.py`).

### 4.8 Pre-silicon sizing
`lamport size` runs the full planner on what-if copies of a machine file (`design/sizing.md`):
- a sweep over one parameter;
- the inverse: the cheapest machine meeting a TPOT target;
- `--frontier`: the exact cost/TPOT Pareto front;
- `--floors`: the least of each resource any machine in range needs;
- `--confidence P`: certificates under calibration uncertainty;
- `--which-to-measure`: which calibration value is most worth measuring next.

Prices come from `prices-v1`, or a sourced `silicon-v1` build-cost model. `lamport report` gathers a plan, sizing and calibration into one Markdown file.

### 4.9 Calibration
Three sources, one format:
- **Vendor kit:** `lamport calibrate kit MACHINE` writes the micro-benchmarks; `calibrate fit MEASUREMENTS` fits them, with confidence intervals.
- **Public:** `calibrate public CORPUS --machine M` fits achieved bandwidth, hop latency, host time per step and prefill efficiency to published end-to-end results, through the planner's own cost model. `--calibration public` picks the shipped calibration and prints its held-out accuracy.
- **Imported:** `calibrate import --from furiosa-perf|tt-inference-server` turns vendors' published benchmark results into a public corpus.

Accuracy is stated in `accuracy.md`, including the cases where the model is wrong.

### 4.10 Execution modes and HAL
**Engine mode (GPUs).**

| Lamport decision | How it is applied |
|---|---|
| Split | `engine-launch-v1` from `plan --engine`: one TP size per instance; uneven PP through `VLLM_PP_LAYER_PARTITION` / `SGLANG_PP_LAYER_PARTITION`; only combinations each engine profile accepts |
| Weight tiers | The engine's offloader settings, rounded to what they can express; the plan records the rounding |
| Batch caps, token budget | Static launch settings |
| Pools and roles | The deployment record, exported to Dynamo or llm-d; their routers and autoscalers run it |

**HAL mode** (`hal.md`; wire protocol in [decision 0010](decisions/0010-hal-wire-protocol.md)):
- **Levels:**
  - L0: `describe`, `metrics`, and optionally `estimate`;
  - L1: adds regions, a budgeted compile as a hint, and load/run;
  - L2 (moves, collectives) is defined only in a pilot.
- **Running a backend:** in process, or isolated behind `lamport hal-serve` (length-prefixed JSON over a local socket).
- **Checking a backend:** `lamport hal-conformance` gates each level.
- **References:** a reference backend over a machine file passes L0 and L1. A GPU validation backend is specified in `design/gpu-backend.md`.
- **Serving:** the vendor's own engine plugin keeps serving.
- **Export:** the vendor-neutral plan export (`plan-export-v1`) carries the plan to a vendor compiler, with a translation note per target (`design/export-translation-notes.md`).

---

## 5. Key flows

**A. Plan (`lamport plan`):**
1. Load and validate the specs.
2. Enumerate the declared split space and bound it.
3. Place each surviving split exactly; with `--exact-stages`, search the stage boundaries.
4. Mark ties and report the gap to the bound.
5. Write the plan IR, and with `--engine`, `--export` or a framework flag, the matching file.

**B. Size pools on one machine (`lamport pd`):**
1. Plan every instance size for prefill, decode and colocated.
2. Size colocated and disaggregated layouts at the targets.
3. With `--tail`, certify the best candidates at P99.
4. Give the verdict (disaggregate, or not, beyond the tie band).
5. With `--deployment`, write the record.

**C. Mixed fleet (`pd --decode-machine` or `--deployment-graph`):**
1. Run the exact per-unit search on each pool.
2. Run the outer MILP over the configurations.
3. Compare with each machine alone.
4. With `--tail`, certify the answer in simulation, links queued.
5. Write the record; `lamport export` turns it into orchestrator manifests.

**D. Pre-silicon (`lamport size`):**
1. Vary the machine file.
2. Plan each variant.
3. Find the cheapest variant meeting the target, the frontier or the floors, at a confidence level if calibrated.
4. Report.

**E. Vendor pilot (`pilot.md`, `vendor-guide.md`):**
1. Create a private workspace.
2. Run the calibration kit or import published results, and fit.
3. Do sizing studies and the vendor-neutral export.
4. Pass HAL L0 conformance, then L1 if the compiler takes budgets.

**F. Verify (`lamport bench ab`, `lamport calibrate fit`):**
1. Run the plan's launch against the engine default on the same devices, with confidence intervals.
2. Fit the measurements into a calibration.
3. Re-plan.

---

## 6. Repository layout

```
crates/
  lamport-core/              cost model, placement, split search, outer graph solve, deployment
                             record, engine launch and profiles, plan IR and export, calibration kit
  lamport-py/                PyO3 bindings → lamport._core
python/lamport/              Python package: CLI, API, and the sizers built on the core
  cli.py planner.py model.py machine.py         plan and specs
  disagg.py tail.py simulate.py                 pool sizing, simulator, P99 certification
  graph.py                                      graph files and the outer solve's binding
  afd.py residency.py polling.py energy.py      AFD, multi-model residency, energy per token
  sizing.py silicon.py measure.py tdist.py      pre-silicon sizing and confidence
  public.py importers.py                        public calibration and corpus importers
  serve.py bench.py detect.py legal.py          launch, measure, machine detection, split legality
  orchestrators.py frameworks.py report.py      Dynamo/llm-d, Shardy/DTensor, Markdown report
  speculative.py vendor.py gpu_specs.py
  hal/                                          HAL reference spec, conformance, socket server, simulator backend
  reference/                                    NumPy reference cost model, placement and search (test oracle)
schemas/                     JSON Schemas (§9)
machines/ models/ workloads/ graphs/ prices/ silicon/ calibrations/ engines/   shipped data
experiments/                 measurements and checks (never imported by product code)
golden/ tests/ tools/ docs/
```

---

## 7. Releases
- **0.1.0, 0.2.0 (2026-12-05):** the planner, sizing, vendor deliverables and engine launch settings.
- **0.3.0, 0.3.1 (2026-12-09, 12-11):** public calibration, pool sizing and the first vendor imports.
- **0.4.0 (2026-12-15):** first measurements on hardware, calibrated capacity planning, P99 tails, AFD, exact uneven stages, sizing certificates and floors.
- **0.5.0 (2026-12-28):** mixed fleets end to end. That covers `pd --decode-machine`, deployment records and export to Dynamo and llm-d, multi-model residency, energy per token, deployment graphs with the outer solve and P99 certification, and queued links in the simulator. Also prefix caching in sizing, colocated occupancy, resident-or-offload admission, pooled calibration and the robust pick.

`CHANGELOG.md` has the details.

## 8. Risks

| Risk | Handling |
|---|---|
| Cost-model error hides real differences | Calibration with intervals; ties within the error band; sensitivity; `bench ab` against measurements; `accuracy.md` states where the model is wrong |
| Analytic sizing disagrees with simulation (queues, links, routing) | Simulation certifies; the analytic screen only ranks; regressions pin analytic against simulated figures |
| Engine flags change between releases | Flags read from engine source at pinned commits; engine profiles per version; re-verified on new releases (#13) |
| Orchestrator manifests change | Exporters pinned to a version (Dynamo v1.8.0, llm-d v1.1.0); unsupported roles refused with a reason |
| Link and fabric figures are guessed | Links are inputs with a stated source, never inferred from machine files (0015, 0018) |
| Vendor figures are wrong or missing | Provenance per figure; `vendor_doc` versus `measured`; vendors' own measurements through the kit or importers |
| Vendors don't want L1/L2 | L0 plus sizing is useful on its own |
| Scope | Fewer things per release, each production-grade ([0005](decisions/0005-rebalance-to-memory-centric.md), [0009](decisions/0009-narrow-to-planner.md)) |

## 9. Interface stability

| Interface | Spec | Rule |
|---|---|---|
| Plan IR | `schemas/plan-v1.json` | Minor versions add optional fields; readers ignore unknown fields; a major version is supported alongside the previous one for ≥ 2 releases |
| Vendor-neutral export | `schemas/plan-export-v1.json` | Same |
| Machine file | `schemas/machine-v1.json` | Same |
| Deployment record | `schemas/deployment-v2.json` (`deployment-v1.json` frozen) | v1 is read and converted for at least two minor releases; v2 changes are additive until a v3 with a written migration (0018) |
| Engine launch | `schemas/engine-launch-v1.json` | Same as the plan IR |
| Serving profile | `schemas/serving-v1.json` | Same as the plan IR |
| Calibration | `schemas/calib-v1.json`, `calib-measurements-v1.json` | Same |
| Graph file, workload, prices, silicon, engine profile | `deployment-graph-v1`, `workload-v1`, `prices-v1`, `silicon-v1`, `engine-profile-v1` (documented in the design docs; validated in Rust with unknown fields refused) | Same |
| HAL | `hal.md` + conformance; wire protocol (0010) | Python spec until a pilot, then a C ABI with a version handshake |
| CLI and Python API | semver | A deprecation warning for one minor release before removal |

## 10. Languages
Chosen by evidence; see decisions 0001 and 0002.

| Part | Language |
|---|---|
| Core: cost model, placement, split search, outer graph solve, records, launch settings | Rust |
| Pool sizing, simulator, tails, sizing, calibration fits, CLI and API | Python (on the Rust core) |
| Reference cost model and conformance tests | Python + NumPy |
| HAL | Python reference spec; a C ABI after a pilot |

## 11. Design documents

| Document | Covers |
|---|---|
| `design/cost-model.md` | State-dependent bytes, paths, PP, mixed steps, speculative decode, contention, streaming bound, bounds, calibration |
| `design/machine-file.md` | Machine file schema, calibration storage |
| `design/engine-profiles.md` | Engine profiles and split legality |
| `design/export-translation-notes.md` | How the vendor-neutral export and launch settings map to each target's controls |
| `design/sizing.md` | Pre-silicon sizing, price files, certificates, floors |
| `design/silicon-cost.md` | Silicon build-cost model |
| `design/public-calibration.md` | Fitting calibrations to published results |
| `design/tail.md` | Planning to P99 targets |
| `design/afd.md` | Attention-FFN disaggregation |
| `design/heterogeneous-graph.md` | Deployments as graphs of units on pools; the outer solve; links in the simulator |
| `design/deployment-record.md` | `deployment-v2`, its roles, pools and links, launch settings per machine |
| `design/gpu-backend.md` | GPU validation backend (HAL mode) |
| `design/security.md` | Threat model and controls |
| `design/kv-policy.md`, `design/runtime-deployment.md` | The dropped runtime layer (record only, decision 0009) |
| `hal.md`, `vendor-guide.md`, `pilot.md` | HAL specification; vendor onboarding; pilot engagements |
| `accuracy.md` | What the predictions have been checked against, and their error |
| `headroom-test.md`, `headroom-report.md` | The experiment behind decision 0009 |
| `engineering-principles.md`, `requirements.md` | Rules for every choice; product requirements |
| `decisions/` | Decision records |

## 12. Open items

**Mixed fleets** (decision 0018 follow-ups):
- **#317:** bound the paired analytic rate by the KV link's lanes and queue (the simulator already queues them).
- **#319:** queue the KV link in the outer solve, on the same grid as the paired sizer.
- **#321:** `--engine` with `--deployment-graph` (`--simulate` shipped in #329).
- **#322:** certify more than the solve's answer at P99.
- **#320:** export graph records to Dynamo and llm-d.
- **#323:** `--mix` with `--deployment-graph`.

**Cost model:**
- **#327:** speculation divides colocated prefill time by tokens per step.
- **#105:** communication overlapped with compute, fitted per machine.
- **#93:** prefix caching.
- **#96:** the simulator is optimistic on small models.

**Planning objectives:**
- **#91:** goodput as the ranking objective.
- **#245:** rank splits by simulated TTFT when a TTFT target is set.
- **#92:** choose the chunked-prefill budget from the targets.
- **#94:** speculation as a load-dependent plan option.
- **#254:** choose the engine.

**Vendors:**
- **#234:** SN40L calibrated from measured results.
- **#109:** RNGD PEs as devices.
- **#110:** Furiosa-LLM launch settings.
- **#126:** Tenstorrent launch settings.
- **#137:** Tenstorrent Blackhole Galaxy.

**Model-side analysis** (decision 0014, #152): regime maps and strategy crossovers from the cost model, and the query-head legality rule.

**Decisions:** 0014 is proposed; it is settled when #152 is built.
