# Headroom test spec

Version 2, 2026-12-05. Target date for results: **2026-12-26**. Revised after the design review (F1, F2, F5, F9, F22, F24, F27).
Related: `architecture.md` (cost model, planner, HAL levels), `requirements.md` (v0.1 acceptance).

## 1. Purpose

Before building the orchestrator, measure how much better Lamport's plans can be than what users and vendors already have. If the gain is small, Lamport's direction changes.

The test answers three questions:

| # | Question | Comparison |
|---|---|---|
| Q1 | How much better is the best static plan than today's practice? | **L-static** vs the best of B0, B1, B2 |
| Q2 | How much could a vendor get alone, just by sweeping memory budgets? | **B3** vs B1 |
| Q3 | How much value does Lamport add beyond such a sweep? | **L-static** and **L-dynamic** vs B3 |

Q3 decides whether runtime KV management (HAL level L2) is worth building. A gain that a one-day sweep can find is not a product.

## 2. Method

**No hardware is needed.** Everything runs on CPU with the **Python reference cost model** (`cost-model.md`, v2: MoE expert activation, path model, PP latency vs throughput, speculative decode) and a Python event simulator. This is an **experiment** under `engineering-principles.md` §6: it lives in `experiments/headroom/`, and product code never imports it. GPU cases are predicted now and measured in the GPU validation (2027-01-31).

**Fairness rules:**
- Baselines use the **same cost model, machine file and workload** as Lamport.
- Each baseline gets its best settings within its own rules (e.g. the best TP size it allows, the best concurrency that meets the latency target). When unsure, be generous to the baseline.
- Cases, baselines, metrics and thresholds are fixed **in this document before any results**. Changes after results start must be listed in the report, with the reason.

## 3. Trust checks (must pass before results count)

| Check | Target | If it fails |
|---|---|---|
| A. SambaNova SN40L, Llama-3-8B decode on 16 chips | 1,100 tok/s measured (DFModel paper), within ±15% | Fix the SN40L file or cost model; no SN40L results until it passes |
| B. d-Matrix Corsair, Llama-3-70B | about 2 ms/token (vendor claim), within ±20% | Corsair results are marked "uncalibrated" |
| C. GPU, 1× H100, Llama-3.1-8B: vLLM default config **and** with CPU KV offload | public vLLM benchmark and offloading-connector numbers, within ±20% | GPU results marked "uncalibrated" until GPU validation |
| D. Optimality | Fast search within 2% of brute force on small cases (N6) | Report the gap; fix the search before using L-static numbers |

## 4. Cases

### Machines
| ID | Machine | Source and caveat |
|---|---|---|
| M1 | d-Matrix Corsair: 1 card (8 chiplets) and 4 cards | Hot Chips 2025 slides; SRAM total inconsistent (1.28 vs 2 GB), run both |
| M2 | SambaNova SN40L, 8 and 16 chips | SN40L and DFModel papers |
| M3 | Fractile-like stacked-DRAM chip | **assumed** parameters from public statements; labelled as a what-if |
| M4 | 1× H100 + CPU memory + NVMe | public specs; microbenchmarks later |
| M5 | 4× RTX 4090 over PCIe + CPU memory | public specs |
| M6 | 8× H100 with NVLink | public specs |

### Models
| ID | Model | Why |
|---|---|---|
| D1 | Llama-3.1-8B | small dense model, single-device cases |
| D2 | Llama-3.1-70B | the main dense case |
| D3 | Qwen3-30B-A3B | fine-grained MoE |
| D4 | DeepSeek-V3 (MLA + MoE + MTP) | latent KV, large MoE, speculative decode; multi-card machines only |

MoE cases run with **uniform** and **skewed** expert popularity (skew from published EPLB statistics), because placement depends on it (F1).

Not every model runs on every machine. A case is skipped when the model doesn't fit even with all tiers in use, and the report lists skipped cases.

### Workloads
- **Fixed cells** (static plans):
  - context 4k / 32k / 128k;
  - concurrency 1 / 8 / 32 / 128;
  - output 512 tokens;
  - latency target per output token (TPOT): 20 ms and 50 ms.
- **Traces** (dynamic plans): context-length mixes and arrival times from public traces (Azure LLM inference 2023/2024, BurstGPT, Mooncake), plus a synthetic multi-turn chat trace with prefix reuse. Each trace runs at two load levels (50% and 90% of B3's capacity).
- **Objectives:** latency per user (TPOT) and throughput are evaluated separately; PP plans use the per-stage formulas (`cost-model.md` §4).

## 5. Contenders

| ID | Name | Definition |
|---|---|---|
| B0 | Common engine practice | GPU only. vLLM with TP = all GPUs (common practice; vLLM's own default is TP = 1) and KV in GPU memory, plus three offload variants: the offloading connector with **LRU**, with **ARC**, and LMCache defaults |
| B1 | Vendor fixed rules | Corsair: TP inside a card, PP across cards, weights in SRAM first, overflow to LPDDR. SN40L: KV always in HBM. GPU: same as B0. Each rule cites its source in `machines/*.yaml` |
| B2 | Even split | Uniform TP/PP; tiers filled fastest-first (greedy) |
| B3 | Best static budget | B1's split, plus a grid sweep of the tier budget (weights / KV / scratch in 10% steps). This is what a vendor could find alone in a day |
| L-static | Lamport best static plan | Joint split × placement search (`split.py` + `placement.py`), one plan per fixed cell |
| L-dynamic | Lamport with runtime control | Pool sizing + context routing with session affinity + admission from simulator tables + the GDSF-style KV policy (`kv-policy.md`). Runs on traces only |
| O-KV | Offline KV oracle | Size-aware Belady on each trace: the best possible keep/offload/drop. Gives the gap for the KV policy, not a contender |

## 6. Metrics

| Metric | Used for |
|---|---|
| **Tokens/s per user at the TPOT target** (max concurrency where p99 TPOT meets the target) | headline for fixed cells |
| **Goodput** (SLO-attained tokens/s) | headline for PCIe GPU cases (N9 PCIe class) |
| Streamable bytes per step vs the bound `X_max` | reported for every tiered case (F2) |
| Throughput per device at the target | cost view |
| Devices needed for a given load at the target | cost view |
| **Latency-target attainment on traces** (% of tokens meeting the target) and goodput | headline for traces |
| $ per million tokens (from assumed $/device-hour) | business view, labelled as assumption |

Report every gain as a **distribution over cases** (median, quartiles, max), plus the per-case table. Don't report only the best case.

## 7. Sensitivity

Uncertain parameters are varied by ±30%:
- tier bandwidth;
- link latency and bandwidth;
- compute efficiency;
- SRAM size.

A gain counts as **robust** if it stays above the threshold in at least 80% of the varied runs.

## 8. Reading the results

The **key cases** are the long-context cells (32k and 128k) and the traces, on at least 2 of the 3 machine classes: memory-centric (M1–M3), single GPU with offload (M4), multi-GPU (M5–M6).

| Result in the key cases (median, robust) | Meaning | Action |
|---|---|---|
| Q1 ≥ 30% | Large headroom | Go: build v0.1 as planned |
| Q1 15–30% | Moderate headroom | Narrow: lead with pre-silicon sizing and GPU KV tiering |
| Q1 < 15% | Little headroom | Stop the planner direction |
| Q3 (L-dynamic vs B3) ≥ 15% | Runtime control adds real value | Keep HAL L2 and runtime KV management as the core product |
| Q3 < 15% | Most of the gain is reachable by a sweep | The HAL is plumbing: lead with sizing, and offer the sweep as a free tool |
| Q2 large and Q3 small | Vendors can get the gain alone | Same as the row above |

**Ties:** differences within the calibrated model error count as no gain (P17).

**GPU cases are judged by N9's interconnect class:** capacity tiering (goodput) on PCIe; streaming only on C2C or sparse attention.

The report also explains **where** the gain comes from, e.g. "SRAM given to KV instead of weights at 128k", "uneven PP" or "TP inside a card only". A gain with no clear cause is treated as a possible cost-model artefact and checked by hand.

## 9. Deliverables

- `results/headroom/cells.csv`: one row per (machine, model, workload, contender), with inputs, versions and calibration recorded (N13).
- `results/headroom/traces.csv`: the same for trace runs.
- `docs/headroom-report.md`: summary tables, gain distributions, sensitivity, where the gains come from, and the verdict per §8.
- The command that reproduces everything, e.g. `lamport headroom --config headroom.yaml`.

## 10. Schedule

| Dates | Work |
|---|---|
| 12-07 → 12-13 | Machine/model/workload specs (D1–D3), cost model, checks A–C |
| 12-14 → 12-20 | Placement (water-filling), split search, baselines B0–B3, fixed cells, check D |
| 12-21 → 12-24 | Trace simulator, L-dynamic policy, trace runs, sensitivity |
| 12-25 → 12-26 | Report and verdict |

**If late, cut in this order:**
1. M3 (Fractile-like);
2. D4 (DeepSeek-V3);
3. 90% load trace runs;
4. M6.

The core that must remain: M1, M2, M4, M5 × D2 × 32k/128k, plus one trace.

## 11. Known limits

- All non-GPU numbers are **model predictions**, not measurements. They show ranking and headroom, not absolute speed.
- Vendor fixed rules come from public material and may be weaker than what vendors actually do. The report says so, and B3 (the best static budget) is the fairer bar.
- MLA/MoE adapters may be simplified for this test (e.g. no expert load skew); simplifications are listed in the report.
