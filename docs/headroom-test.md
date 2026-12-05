# Headroom test spec

Version 3, 2026-12-05. Revised after both design reviews (F1, F2, F5, F9, F22, F24, F27; R2-10, R2-21, R2-24).
Related: `design/cost-model.md` (v3), `requirements.md`, `engineering-principles.md` §6 (experiments).

## 1. Purpose
Measure how much better Lamport's plans can be than what vendors and users already have, **before** building the runtime. The test leads with the primary target, memory-centric accelerators.

| # | Question | Comparison | Phase |
|---|---|---|---|
| Q1 | How much better is the best static plan than today's practice? | **L-static** vs the best of B0, B1, B2 | 1 |
| Q2 | How much could a vendor get alone by sweeping memory budgets? | **B3** vs B1 | 1 |
| Q3-HAL | Does runtime KV management on memory-centric chips add value beyond a static budget? | **L-dynamic-HAL** vs B3, simulated on M1–M3 | 1 |
| Q3-GPU | Do pools, admission and the KV policy add value on GPUs beyond a tuned baseline? | **L-dynamic-GPU** vs B3-GPU (same instance count) | 2 |

- **Q3-HAL** decides whether HAL L2 is worth building.
- **Q3-GPU** decides the v0.2 GPU claims.
- Neither is decided by the other's experiment.

## 2. Method
- **No hardware.** Everything uses the **Python reference cost model** (v3) and a Python event simulator.
- **It's an experiment** (`engineering-principles.md` §6): it lives in `experiments/headroom/`, and product code never imports it.
- GPU cases are predictions until GPU validation (2027-01-31).

**Fairness rules:**
- Same cost model, machine files and workloads for all contenders.
- Each baseline gets its best settings within its own rules. When unsure, be generous to the baseline.
- Cases, baselines, metrics, thresholds and the **cut order** (§10) are fixed here before any results. Later changes are listed in the report with reasons.

## 3. Trust checks

| Check | Reference | Target | If it fails |
|---|---|---|---|
| A. SN40L, Llama-3-8B decode, 16 chips | ~1,100 tok/s. **This is a modelled figure (DFModel), not a measurement**, so the check is a consistency check, not calibration. Add publicly measured SambaNova Cloud per-user speeds as a second, coarse check (chip count unknown) | within ±15% of DFModel | SN40L results marked "consistency only" |
| B. Corsair, Llama-3-70B | ~2 ms/token (vendor claim; card count to be stated from the source) | ±20% | Corsair results marked "uncalibrated" |
| C. GPU, 1× H100, Llama-3.1-8B: default config **and** CPU KV offload | public vLLM benchmark and offloading-connector numbers | ±20% | GPU dense results marked "uncalibrated" |
| C-MoE. GPU MoE (Qwen3-30B-A3B) on 1–2× H100 | public vLLM/SGLang MoE benchmark numbers | ±20% | GPU MoE results marked "uncalibrated" |
| D. Search | pruned search vs unpruned enumeration on small cases | within 2% | Report the gap; fix before using L-static |
| E. Machine files | devices × figures reproduce `vendor_totals` | within 1% | No results for that machine |

## 4. Cases

### Machines
| ID | Machine | Source and caveat |
|---|---|---|
| M1 | d-Matrix Corsair: 1 card (8 chiplets), 2 bridged cards (16), 4 cards | Hot Chips 2025, per-card figures ÷ 8 per chiplet; SRAM 2 GB vs 1.28 GB per card, run both |
| M2 | SambaNova SN40L, 8 and 16 chips (`cost_kind: dataflow`) | SN40L and DFModel papers |
| M3 | Fractile-like stacked-DRAM chip | **assumed** parameters from public statements; a what-if |
| M4 | 1× H100 + host + NVMe | public specs |
| M5 | 4× RTX 4090 over PCIe + host (shared host DRAM node) | public specs |
| M6 | 8× H100 NVLink | public specs |

### Models
| ID | Model | Why |
|---|---|---|
| D1 | Llama-3.1-8B | small dense |
| D2 | Llama-3.1-70B | main dense case |
| D3 | Qwen3-30B-A3B | fine-grained MoE |
| D4 | DeepSeek-V3 (MLA + MoE + MTP) | large MoE, latent KV, speculative decode; multi-card only |

- MoE cases run with **uniform and skewed** expert popularity (skew from published EPLB statistics).
- Cold-expert tiering is evaluated **only** on HAL-mode machines (M1–M3).
- A case is skipped if the model doesn't fit with all tiers in use; skipped cases are listed.

### Workloads
- **Fixed cells:**
  - context 4k / 32k / 128k;
  - concurrency 1 / 8 / 32 / 128;
  - output 512;
  - TPOT targets 20 ms and 50 ms.
  - Shape buckets apply where the machine declares them.
- **Traces:**
  - Azure LLM inference 2023/2024, BurstGPT, Mooncake, plus a synthetic multi-turn trace with prefix reuse;
  - two load levels, 50% and 90% of B3's capacity.
- **Objectives:** latency per user and throughput are separate. PP plans use G and B_g (`cost-model.md` §5).

## 5. Contenders

| ID | Name | Definition |
|---|---|---|
| B0 | Common engine practice | GPU only. vLLM TP = all GPUs (common practice; vLLM's default is TP = 1), KV in GPU memory. Offload variants: LRU, ARC, LMCache defaults |
| B1 | Vendor fixed rules | Corsair: TP inside a card, PP across cards, weights in SRAM first then LPDDR. SN40L: KV always in HBM. GPU: as B0. Rules cite sources in `machines/*.yaml` |
| B2 | Even split | Uniform TP/PP; tiers filled fastest-first |
| B3 | Best static budget | B1's split + a grid sweep of tier budgets (weights / KV / scratch, 10% steps): what a vendor can find alone |
| B3-GPU (traces) | Tuned GPU baseline | B3's config on the **same number of instances** as L-dynamic-GPU, one pool, least-load routing, vLLM ARC offload eviction, engine-default admission |
| L-static | Lamport best static plan | Pruned joint split × placement search, one plan per cell |
| L-dynamic-HAL | Lamport runtime on memory-centric chips (simulated) | HAL L2 behaviour (`kv-policy.md` §6): fill order, streaming within `X_max^overlap`, promotion, prefetch; on M1–M3 traces |
| L-dynamic-GPU | Lamport runtime on GPUs | Pools sized on the same instance count + context routing with affinity + SLO filter/scorer + GDSF CPU-tier eviction (`kv-policy.md` §2–4) |
| O-KV | Offline KV oracle | Size-aware Belady per trace: the gap for the KV policy (not a contender) |

## 6. Metrics

| Metric | Used for |
|---|---|
| **Throughput at the TPOT target** (max concurrency × per-user rate where p99 TPOT meets the target) | headline for fixed cells |
| **Goodput** (SLO-attained tokens/s) and attainment % | headline for traces and PCIe GPU cases |
| Streamable bytes per step vs `X_max^overlap` and `X_max^serial` | every tiered case |
| Devices needed for a given load at target; $/Mtoken (assumed prices) | cost view |
| Padding waste (shape buckets) | memory-centric cases |

Every gain is reported as a distribution over cases (median, quartiles, max) plus the per-case table.

## 7. Sensitivity
- Parameters varied ±30%: tier bandwidth, link latency and bandwidth, compute efficiency, SRAM size, routing correlation `ρ`.
- A gain is **robust** if it stays above threshold in ≥ 80% of varied runs.

## 8. Reading the results
- **Ties:** differences inside the **paired** model error (10% until measured) count as no gain (R2-10).
- **Key cases:** long-context cells (32k, 128k) and traces.
  - **Memory-centric machines (M1–M3) decide the company-level verdict.**
  - GPU machines decide the GPU claims.

| Result (median, robust) | Action |
|---|---|
| Q1 on M1–M3 ≥ 30% | Go: build v0.1 as planned |
| Q1 on M1–M3 15–30% | Narrow: lead with pre-silicon sizing |
| Q1 on M1–M3 < 15% | Stop the planner direction |
| Q3-HAL ≥ 15% | Build HAL L2 / runtime KV management for vendors |
| Q3-HAL < 15%, or Q2 large and Q3-HAL small | HAL stays at L0/L1; lead with sizing; offer the sweep free |
| Q3-GPU ≥ 1.3× goodput (N9 PCIe class) | Keep v0.2 GPU claims |
| Q3-GPU below that | Restate GPU claims as measured; GPU stays an adoption and validation channel |

The report explains **where** each gain comes from. A gain with no clear cause is checked by hand as a possible model artefact.

## 9. Deliverables
- `results/headroom/cells.csv`, `results/headroom/traces.csv`, with inputs, versions and calibration (N13).
- `docs/headroom-report.md`: tables, distributions, sensitivity, causes, verdict.
- The reproduction command.

## 10. Schedule and pre-registered cuts

| Dates | Work |
|---|---|
| **Phase 1** (company verdict) | |
| 12-07 → 12-13 | Specs (D1–D3), machine files with totals checks, reference cost model v3 (layerwise, dataflow, in-memory compute, MoE, PP), checks A, B, E |
| 12-14 → 12-20 | Placement (LP relaxation + MILP on top candidates), pruned split search, baselines B1–B3, fixed cells on M1–M3, check D |
| 12-21 → 12-26 | L-dynamic-HAL simulation on M1–M3, sensitivity, **Phase 1 report: Q1, Q2, Q3-HAL** |
| **Phase 2** (GPU claims) | |
| 12-27 → 2027-01-17 | GPU cells (M4–M6), checks C and C-MoE, event simulator with engine scheduling rules, GDSF + O-KV, L-dynamic-GPU vs B3-GPU on traces, **Phase 2 report: Q3-GPU** |

**Cut order if late** (each cut is listed in the report):
1. M3;
2. D4;
3. speculative decode in the simulator;
4. 90% load traces;
5. M6;
6. the dataflow kind (M2 falls back to layerwise, labelled).

The core that must remain:
- **Phase 1:** M1 + M2 × D2 × 32k/128k, plus Q3-HAL on M1.
- **Phase 2:** M4 + M5 × D2 × one trace.

## 11. Known limits
- Non-GPU numbers are model predictions: they show ranking and headroom, not absolute speed.
- Vendor fixed rules come from public material and may be weaker than real practice. B3 is the fairer bar.
- Simplifications in adapters are listed in the report. Skewed MoE cases are **not** optional.

## 12. Q3-HAL method detail (pre-registered 2026-12-05, before any Q3 result)

**Question.** On M1–M3, does runtime KV and weight management through HAL L2 beat the best static budget (B3) on traces?

**Common to both arms:**
- the same split (B3's split, so only runtime management differs);
- the same formats, machine, calibration defaults and trace;
- the same admission: FIFO while the KV of admitted requests fits in all KV-capable device tiers, with a cap on the decode batch;
- the same chunked prefill: a per-step token budget, with prefill tokens costed in the step;
- the same request-level metrics.

**Arms:**

| Arm | Placement over time |
|---|---|
| B3 (static) | One placement for the whole trace: B3's best weight and KV budgets for the trace's mean state. KV beyond the fast-tier KV budget goes to the next tier |
| L-dynamic-HAL | Re-planned every `Δ` = 1 s from the state of the last second (smoothed). The placement MILP runs in HAL mode with the current batch. Moves between plans are **charged**: bytes moved ÷ the slower path's bandwidth, as best-effort traffic that slows the steps it overlaps (`cost-model.md` §7). A re-plan is applied only if its predicted gain over the next `Δ` exceeds its move cost |
| Oracle (bound only) | Re-planned every step at zero move cost. Reported as the ceiling, not a contender |

**Load.** Trace arrivals are time-scaled to 50% and 90% of B3's capacity, where capacity is the highest arrival rate at which B3 keeps p99 TPOT within target.

**Traces:**
- Mooncake conversation and tool-agent (long prompts, prefix reuse);
- Azure 2023 conversation and code (short prompts).

**Metrics:**
- goodput (tokens/s of requests whose own mean TPOT ≤ target);
- SLO attainment;
- p50/p99 TPOT and TTFT;
- bytes moved per second.

**Step evaluation.** The simulator uses a vectorised step evaluator derived from the reference cost model. A test requires it to match `CostModel.step` within 1e-6 relative on sampled states before any Q3 run.

**Decision rule (from §8):**
- Q3-HAL ≥ 15% median goodput gain, robust → build HAL L2 runtime management;
- otherwise HAL stays at L0/L1.

### 12.1 Amendments (with reasons)

**2026-12-05, after a smoke run (300 requests, one machine and trace), before any full Q3 run:**
- **Capacity:** the highest arrival rate at which static B3 keeps **≥ 90% of requests** within the target, measured on per-request mean TPOT.
  - *Why:* p99 TPOT within target is unattainable **at any load** on long-tail traces. On Mooncake, Llama-8B on 2 Corsair cards gives a static p99 of 61 ms at near-zero load against a 50 ms target, so capacity was undefined.
  - Pairs where B3 can't reach 90% at any load are reported as such, not dropped.
- **Model per machine:** the largest of Llama-3.1-70B and Llama-3.1-8B that B3 can serve at the target with one group in flight. The simulator models one in-flight group, so B3 is restricted to G = 1.
- **B3 includes B1's own placement** on the same split. A budget sweep only adds options; the earlier sweep omitted B1's layer-ordered placement. This also corrects Phase 1's Q2, which is recomputed from the saved rows.

**2026-12-05, after the first full Q3 run (second amendment):**
- **Capacity** also requires **p99 TTFT ≤ 5 s**, i.e. a stable queue.
- *Why:* with a TPOT-only criterion, admission capping the decode batch let excess load queue without hurting TPOT. Capacity bisection then ran to its upper bracket, so the 50% and 90% load levels were both saturated (TTFT p50 10–55 s). That run's results are reported as saturated throughput, not as goodput at load.

## 13. Q3-GPU method detail (pre-registered 2026-12-05, before any Q3-GPU result)

**Question.** On GPUs, do context pools, SLO admission and Lamport's KV eviction beat a tuned single-pool baseline on traces, at the same instance count?

**Common to both arms:**
- the same instances: `N` = 4 × (1× H100 + host DRAM), each running Llama-3.1-8B BF16, with the split L-static picks in engine mode;
- the same calibration defaults;
- the same per-instance engine model: continuous batching, chunked prefill with a 2,048-token budget, a decode batch cap, step time from the Rust cost model;
- **prefix caching in two tiers:** GPU blocks (512 tokens, the Mooncake hash granularity) and a CPU offload tier (host DRAM);
  - a request's cached prefix is found by its `hash_ids`;
  - a GPU hit skips that prefill;
  - a CPU hit restores over PCIe at `bytes / pcie_bw` before prefill continues (cost-model §7);
  - a miss is recomputed.

**Arms:**

| Arm | Routing | Admission | CPU-tier eviction | Pools |
|---|---|---|---|---|
| B3-GPU (baseline) | least outstanding requests | engine default (FIFO, KV capacity) | ARC (the best of vLLM's built-in policies) | one |
| L-dynamic-GPU | rendezvous affinity on (session, first prefix block) with bounded load, then power-of-2 choices on predicted TPOT | SLO filter: reject (counted as not good) when no instance has p99 TPOT headroom | GDSF on prefix paths, `H = L + λ·S/size`, `S` from the cost model (`kv-policy.md` §2) | two context pools (split at the trace's 75th-percentile context, instances divided by load share), only if it beats one pool in the same run; otherwise one pool |
| O-KV (bound only) | as L-dynamic | as L-dynamic | offline size-aware Belady | as L-dynamic |

**Traces:** Mooncake conversation and tool-agent (they carry `hash_ids`, hence prefix reuse) and Azure 2023 conversation (no prefix data: no reuse). The first 2,000 requests each.

**Load:** the §12.1 capacity rule (≥ 90% TPOT attainment **and** p99 TTFT ≤ 5 s) applied to B3-GPU; runs at 50% and 90% of that capacity.

**Metrics:**
- **goodput:** tokens/s of requests that complete with mean TPOT ≤ 50 ms **and** TTFT ≤ 5 s; rejected requests count as not good;
- also attainment, p50/p99 TTFT and TPOT, GPU/CPU hit rates, PCIe restore bytes.

**Step evaluation:** the Rust cost model through `CostModel.cycle`, already verified equal to the reference.

**Decision (§8):**
- Q3-GPU ≥ 1.3× goodput (N9 PCIe class) → keep the v0.2 GPU claims;
- otherwise, restate GPU claims as measured.

### 13.1 Amendment (2026-12-05, after a smoke test of the baseline alone, before any arm comparison)
- **TTFT SLO** is slowdown-based: a request is within its TTFT SLO if TTFT ≤ 3 × its unloaded TTFT + 0.5 s. Unloaded TTFT is the prefill of that prompt alone in 2,048-token chunks.
- **Capacity:** ≥ 90% TPOT attainment **and** ≥ 99% within the TTFT SLO.
- **Goodput** counts requests within both SLOs.
- *Why:* Mooncake prompts reach ~100k tokens, so prefilling one *alone* takes seconds. A fixed "p99 TTFT ≤ 5 s" was unattainable at any load. A slowdown SLO bounds queueing delay relative to the request's own work, as SLOs scaled to request size do in the serving literature.
- **Arrivals:** Poisson at the target rate, keeping each trace's request order and contents (as vLLM's `benchmark_serving` does).
  - *Why:* Mooncake timestamps are quantised to seconds and bursty (the first 2,000 conversation requests have 224 distinct timestamps, up to 19 at once). Time-scaling keeps every burst intact, so load can't be set by scaling.
  - *Consequence for Q3-HAL:* its Mooncake rows ("not servable") may be this burst artefact. Its Azure rows are unaffected (distinct timestamps).

### 13.2 Amendment (2026-12-05, after the quick runs, before the full results)
- **Primary metric: sustainable capacity ratio.** For each arm, the highest Poisson arrival rate at which it meets the §13.1 rule, and the ratio Lamport / baseline. The 1.3× threshold (N9) applies to this ratio.
- *Why:* at 50% and 90% of the *baseline's* capacity the baseline already serves ~99% of requests within SLO, and goodput can't exceed the offered load. So the pre-registered goodput comparison caps any gain at ~1.01× by construction and can't test N9.
- The 50%/90% goodput rows are still reported, as secondary.
