# Headroom report

Status: **in progress** (Phase 1 due 2026-12-26). Spec: `headroom-test.md`. Reproduce with `uv run python experiments/headroom/checks.py`.

## Summary (2026-12-05)

| Question | Result | §8 threshold | Verdict |
|---|---|---|---|
| Q1: L-static vs best of B1 and generous B2 | 1.09× median (MoE 1.18–2.40×, dense 1.01×) | 1.15× | fails for dense; passes for MoE |
| L-static vs B1 (vendor rules) | 1.58× median; ≥ 1.3× in 100% of sensitivity samples | — | automatic split selection pays |
| Q2: B3 vs B0 | 1.01× | — | — |
| Phase 2 static (GPU) | 1.00×, except Qwen3-30B-A3B on 8× H100 1.76–2.06× (EP/DP vs TP=8) | — | split choice for MoE only |
| Q3-HAL (runtime re-planning, memory-centric chips) | 1.00–1.06× at valid loads | 1.15× | fails |
| Q3-GPU (routing + CPU-tier KV, PCIe host) | capacity 0.06× / 0.34× / 1.00× | 1.3× (N9) | fails |

What holds up: automatic split and card-count selection against vendor rules, MoE expert placement, and pre-silicon sizing. What doesn't: runtime tiering, both on-chip and over PCIe. GPU numbers are uncalibrated (checks C-70B and C-MoE fail).

All numbers are predictions of the uncalibrated NumPy reference model (`cost-model.md` §14 lists its defaults). Nothing here was tuned to make a check pass.

## Trust checks (§3)

### A. SN40L, 16 chips, Llama-3.1-8B decode
Reference: ~1,100 tok/s per user. This is SambaNova's Hot Chips 2024 measurement; DFModel models 1,188. Batch 1 is assumed (not stated). The band is ±15%.

| Calibration | Best split | tok/s | Error | Pass |
|---|---|---|---|---|
| Default (host 0.5 ms per step) | TP 16 | 884 | −20% | no |
| No host overhead | TP 16 | 1,597 | +45% | no |

- The result is bracketed by the host overhead per step, which is unknown for SN40L. About 0.25 ms per step would match.
- Fitting it from this same figure would make the check circular, so A stays **"consistency only"** until the vendor calibration kit (`machine-file.md` §5) supplies a measured host overhead.
- The chip-to-chip link (25 GB/s, 150 ns) is a DFModel modelling input and adds 0.32 ms of TP all-reduce per token. It is the second-largest unknown.

### B. Corsair, Llama-3-70B, ~2 ms/token
The claim doesn't state the card count, so it **can't be checked as specified**. The model's best split per card count (MXINT4 weights, FP8 KV, weights filled fastest-first):

| Cards | Split | TPOT | Bottleneck |
|---|---|---|---|
| 1 | TP 8 | 89 ms | LPDDR |
| 2 | TP 16 | 47 ms | LPDDR |
| 4 | TP 32 | 28 ms | LPDDR + 7 ms of all-reduce |
| 16 | TP 32 × PP 4 | 15 ms | LPDDR (25% of weights outside SRAM) |
| 32 | TP 8 × PP 32 | 2.6 ms | LPDDR (1%) |
| 64 (one rack) | TP 8 × PP 64 | 1.3 ms | compute |

- The 2 ms figure needs all weights in SRAM: about 32–64 cards.
- At 64 cards the model is 37% faster than the claim. This is consistent with a vendor figure measured at batch > 1, or with per-layer overheads above the 5 µs default. It is marked **"uncalibrated"**.
- Cards beyond 4 use experiment-only scale-out levels: 8 cards per PCIe switch (650 ns); racks through 400 Gb/s NICs (2 µs), with the NIC bandwidth assumed.
- Placement here is the uniform fill-fastest-first baseline (every layer gets the same tier fractions). Whole-layer placement from the planner will change the 8–32-card rows.

### C, C-MoE. GPU
Phase 2.

### D. Search
Week 2 (with the placement solver and split search).

### E. Machine files
**Pass.** All 9 files reproduce their vendor totals and pass validation. Every file has at least one `assumed` figure, and reports show this as the weakest source.

## Phase 1: Q1 and Q2 (fixed cells, M1–M3)

**Run:** rerun on the fixed solver (`f1ce8d8`; see "Solver fix" below), after the B3 fix (§12.1). The numbers are identical to the first run for these models. The data is in `results/headroom/cells.csv` and `phase1_summary.json`.
- **Cells:** contexts 4k/32k/128k × concurrency 1/8/32/128, output 512, TPOT targets 20/50 ms.
- **Models:** Llama-3.1-8B/70B and Qwen3-30B-A3B, with uniform and skewed (Zipf 0.8, assumed) expert popularity.
- **Formats:** MXINT8 weights with FP8 KV on Corsair; BF16 on SN40L; FP8 on Fractile-like.
- **Metric:** throughput at each TPOT target (best concurrency that meets it). Comparisons count only where both sides meet the target.

### Headline

| Comparison | n | Median | IQR | Max |
|---|---|---|---|---|
| **Q1:** L-static vs best of B1 and B2 | 116 | **1.09×** | 1.01–1.12× | 6.8× |
| Q1, long context only (32k, 128k) | 74 | 1.10× | 1.01–1.14× | 6.8× |
| L-static vs **B1 (vendor rules) only** | 92 | **1.58×** | 1.18–2.36× | 6.8× |
| **Q2:** B3 (vendor's own budget sweep) vs B1 | 92 | 1.01× | 1.00–1.06× | 4.9× |

### By machine and model (medians)

| Machine | Model | Q1 | vs B1 | Q2 |
|---|---|---|---|---|
| Corsair 1 card | Llama-8B | 1.01 | 1.05 | 1.02 |
| Corsair 1 card | Qwen3-30B-A3B | 1.18 | 1.18 | 1.04 |
| Corsair 2 cards | Llama-8B | 1.01 | 1.30 | 1.07 |
| Corsair 2 cards | Qwen3-30B-A3B | **1.31** | 1.61 | 1.09 |
| Corsair 4 cards | Llama-8B | 1.00 | 1.82 | 1.76 |
| Corsair 4 cards | Qwen3-30B-A3B | **1.68** | 2.68 | 1.04 |
| SN40L 8 | Llama-8B / 70B / Qwen3 | 1.10 / 1.08 / 1.09 | 1.11 / 1.16 / 1.76 | ≈1.0 |
| SN40L 16 | Llama-8B / 70B / Qwen3 | 1.11 / 1.09 / 1.10 | 2.38 / 1.31 / 3.83 | ≈1.0 |
| Fractile-like | all | 1.00 | (no vendor rules) | — |

Llama-70B doesn't meet 20 or 50 ms on Corsair up to 4 cards with any contender, so it has no Corsair rows.

### Where the gain comes from
1. **Choosing the split.** The vendor rules (TP inside a card, PP across cards on Corsair; TP over all chips on SN40L) leave bandwidth unused. A better split is most of the 1.58× over B1.
   - B2 as implemented is generous: the best split in the whole space, with naive fastest-first placement. So it already contains this gain, and **Q1 against B2 is small (1.09×)**.
2. **Placement, mainly for MoE.** Against B2 the gain is concentrated in Qwen3-30B-A3B on Corsair (1.18–1.68×). There, choosing which tier holds experts versus KV (and in-memory-compute residency) matters. On dense models placement adds ≤ 1–3%.
3. **A vendor sweeping memory budgets alone (Q2) gains almost nothing** (median 1.01×). The exceptions, up to 4.9×, are cases where the vendor's split is badly memory-bound.

### DeepSeek-V3 (D4) on SN40L
D4 was first cut (cut order 2) and was added back because it is the flagship large MoE. Only SN40L has the capacity for it. Data: `cells_d4.csv` and `phase1_summary_d4.json`.

| Comparison | n | Median | Range |
|---|---|---|---|
| Q1: L-static vs best of B1 and B2 | 16 | **2.40×** | 1.54–3.58× |
| Q1, long context | 10 | **2.58×** | 1.98–3.58× |
| vs B1 only | 12 | 2.96× | 1.66–3.89× |
| Q2 | 12 | 1.00× | — |

- On SN40L-8, L-static is often the **only** contender that meets the target. B1 (TP over 8 chips, KV in HBM) doesn't fit, and B2's uniform placement misses the targets.
- The gain is placement, not just the split: which experts, layers and KV sit in HBM versus DDR on a 671B model whose weights are 10× HBM.

### Solver fix
A first run showed one D4 cell where L-static was worse than B2 (0.77×), which can't happen because L-static searches a superset of B2.
- **Cause:** capacity rows in bytes (~1e12) sat next to time rows in microseconds. HiGHS failed with a solve error on some splits, and the code treated that as "infeasible", silently dropping those splits.
- **Fix** (`f1ce8d8`): capacity rows are normalised to tier limits, and solver errors now raise.
- **Regression test:** the MILP must solve, and be no worse, whenever the uniform placement fits.
- After the fix there are no cells where L-static is below the best baseline.

### Reading against the pre-registered rule (§8)
The rule compares Q1 on M1–M3 with 15% / 30%. The outcome depends on what B2 is:

| B2 read as | Q1 median | Verdict by §8 |
|---|---|---|
| The best split anywhere, naive placement (as implemented, "generous to the baseline") | 1.09× | **< 15% → stop the planner direction** |
| A fixed even split (one uniform TP/PP, no search), i.e. vendor rules are the real practice | ≈ 1.58× (vs B1) | **≥ 30% → go** |

The data supports this narrower claim: **automatic split selection is worth ~1.6× over today's vendor rules. On MoE, joint placement adds 1.2–1.7× (Qwen3-30B-A3B on Corsair) and 2.4× (DeepSeek-V3 on SN40L) even against the generous B2.** But a competent team sweeping splits by hand would recover most of the dense-model gain. **The founder must decide which reading sets the verdict.** Sensitivity (§7) is in the next section.

### Known limits of this run
- The model is uncalibrated; trust checks A and B are "consistency only" / "uncalibrated".
- Skewed popularity uses an assumed Zipf 0.8, not EPLB data.
- DeepSeek-V3 (D4) wasn't run (cut order 2).
- The 90% load traces and the Q3-HAL dynamic runs are reported separately.

## Sensitivity (§7)

**Setup.**
- Core cases: Corsair 2 cards and SN40L-16 × Llama-3.1-70B and Qwen3-30B-A3B × 32k/128k context × concurrency 1/8/32.
- 20 joint samples. Each draws slow-tier bandwidth, link latency, link bandwidth, compute efficiency and SRAM size in [0.7, 1.3], and ρ in [0.7, 1.0].
- Started at commit `f1ce8d8`, after the solver fix. The file records `d04392d`, the HEAD when the run ended; that provenance bug is fixed in `0e99489`, and the reference and experiment code are identical between the two commits. Data in `results/headroom/sensitivity.json`.

| Gain | Median of sample medians | Range over samples | Samples ≥ 15% | Samples ≥ 30% |
|---|---|---|---|---|
| Q1 (vs best of B1 and generous B2) | 1.10× | 1.09–1.12× | 0% | 0% |
| L-static vs B1 (vendor rules) | 1.96× | 1.54–2.72× | 100% | 100% |

**Reading.** Both results are **robust** by the §7 definition (stable in ≥ 80% of samples), in opposite directions:
- the gain over vendor rules stays above 30% in every sample;
- the gain over a generous best-split baseline stays near 10% in every sample.

The conclusion of the Q1/Q2 section doesn't depend on uncertain machine parameters. These core cases don't include DeepSeek-V3.

## Why the dense gain is small: diagnosis

Requested after Phase 1. Run at commit `ff484a9`; data in `results/headroom/dense_diagnosis.json`.
- Dense models: Llama-3.1-8B and 70B on M1–M3.
- Concurrency 1, 2, 4, …, 256 (finer than Phase 1's four points).
- Adds **B2 read literally**: one fixed even split (the largest TP the KV heads allow, PP over the rest, one group), tiers filled fastest-first.

| Comparison | n | Median | IQR | Max |
|---|---|---|---|---|
| L-static vs generous B2 (best split anywhere) | 50 | **1.01×** | 1.00–1.10× | 1.18× |
| L-static vs **literal B2** (one fixed even split) | 50 | **1.64×** | 1.11–2.25× | 4.47× |
| L-static vs B1 (vendor rules) | 38 | 1.37× | 1.11–2.05× | 2.82× |
| Generous B2 vs literal B2 (the value of choosing the split alone) | 50 | 1.58× | 1.03–2.07× | 4.47× |

**Findings:**
1. **It's not the algorithm.** L-static is exact within the cost model: the MILP matches brute force, the Rust and Python solvers agree, and pruned search equals unpruned. Nothing can beat it within the model.
2. **It's not the coarse grid.** With 9 concurrency points instead of 4, the gain over generous B2 is unchanged (1.01×).
3. **It's physics.** 96–100% of layers in L-static's dense plans are bound by memory reads, not compute. When every byte of every identical layer is read every step, time ≈ bytes ÷ bandwidth, and "fill the fastest tier first, spread the rest evenly" is already optimal. MoE differs because experts are read with probability < 1, so placement by access probability pays (1.2–2.4×).
4. **The whole dense gain is choosing the split.**
   - **Against one fixed even split**, the spec's literal B2, it is **1.64× (median), robust above 30%**.
   - **Against a baseline that already searches every split**, it is ~1%.

**What the model can't rule out:** on in-memory-compute chips, splitting one layer's weights between SRAM and LPDDR may cost more on real hardware than the model's free split. That could favour whole-layer placement, and only vendor calibration (`machine-file.md` §5) can show it.

**Bearing on the verdict:**
- **Dense models:** the product value is *automatic split selection*. It is clearly above 30% against a fixed even split or vendor rules, and ~0% against someone who already sweeps every split with naive placement.
- **MoE models:** placement adds value beyond that.

## Q3-HAL: runtime management on memory-centric chips (§12)

**Rerun with the amended capacity rule** (§12.1, second amendment: ≥ 90% TPOT attainment **and** p99 TTFT ≤ 5 s). Run at `fd0e146`, 2,000 requests per trace, trace timestamps time-scaled. Data in `results/headroom/q3_hal.json`. Goodput gain = dynamic re-planning over the static plan.

| Machine | Model | Trace | Capacity | Gain at 50% / 90% |
|---|---|---|---|---|
| Corsair 2 cards | Llama-8B | Azure conversation | 7.0 req/s | 1.01× / 1.03× |
| Corsair 2 cards | Llama-8B | Azure code | 3.5 req/s | 1.00× / 1.00× |
| SN40L-16 | Llama-70B | Azure conversation | 2.4 req/s | 1.00× / 1.02× |
| Fractile-like | Llama-8B | Azure conversation | 135 req/s | 1.00× / 1.00× |
| Fractile-like | Llama-8B | Azure code | 16 req/s | 1.00× / 1.00× |
| Fractile-like | Llama-8B | Mooncake tool-agent | 6.6 req/s | 1.00× / 1.00× |
| Corsair, SN40L-16; Fractile-like (conversation) | | Mooncake | — | B3 can't meet the rule at any load |
| SN40L-16 | Llama-70B | Azure code | — | B3 can't meet the rule at any load |

**Every valid row is 1.00–1.06× (Mooncake rows below). By the §8 rule (Q3-HAL ≥ 15% to build L2), Q3-HAL fails.**
- The 16–21% Corsair gain in the first run was an artefact: it measured saturated throughput, with static TTFT medians of 10–55 s. At loads where the queue is stable, dynamic re-planning adds 0–3%.
- At a stable load the batch rarely grows enough for a different weight/KV split to pay, and moves cost bandwidth the decode needs.
- Fractile-like: 32 GB stacked DRAM holds weights and KV, so there is nothing to manage.

**Mooncake rows with Poisson arrivals** (`q3_hal.py --poisson --mooncake-only`, run at `5d7a172`; `results/headroom/q3_hal_poisson.json`). Mooncake timestamps are burst-quantised, so time-scaling couldn't set the load (§13.1).

| Machine | Trace | Capacity | Gain at 50% / 90% |
|---|---|---|---|
| Corsair 2 cards | Mooncake conversation | 0.42 req/s | 1.00× / 1.02× |
| Corsair 2 cards | Mooncake tool-agent | 0.63 req/s | 1.01× / **1.06×** |
| Fractile-like | Mooncake conversation | 5.1 req/s | 1.00× / 1.00× |
| Fractile-like | Mooncake tool-agent | 8.0 req/s | 1.00× / 1.00× |
| SN40L-16 | both | — | B3 can't meet the rule at any load |

The largest gain in Q3-HAL is 1.06×: Corsair, long-prompt agent traffic, at 90% load. That's the direction where runtime moves could matter (SRAM-scarce chip, long contexts, high load), but it's still far below 15%.

**Reading.** L2 (runtime re-planning on the chip) isn't worth building on this evidence. Static planning, i.e. choosing the split, the card count and the MoE placement, carries the value. Runtime moves are a pilot question only if a vendor has a workload with large, slow batch swings.

## Q3-GPU: KV tiering and routing on a PCIe-class GPU host (§13)

Setup: Llama-3.1-8B BF16, 4 instances on `h100-host`, 833 GPU KV blocks and 7,629 CPU KV blocks per instance, PCIe 50 GB/s, 2,000 requests per trace, Poisson arrivals, slowdown TTFT SLO (§13.1). Primary metric is the capacity ratio (§13.2). Run at `e4f0232` (the simulator is unchanged at `2c4d3e2`). Data in `results/headroom/q3_gpu.json`; the exploratory arm is in `q3_gpu_prefix.json`.

- **Baseline:** least-loaded routing, GPU LRU, CPU ARC.
- **Lamport (pre-registered):** rendezvous hash of the first block with bounded load (2 candidates), a TPOT admission filter, GPU LRU, and CPU GDSF.
- **Lamport-prefix (exploratory, added after the quick runs):** longest cached prefix among the instances within the load bound, then the same filter and GDSF.

| Trace | Baseline capacity | Lamport ratio | Lamport-prefix ratio (exploratory) | Goodput at 0.9× baseline capacity |
|---|---|---|---|---|
| Mooncake conversation | 1.03 req/s | **0.06×** | 0.50× | 0.96× / 0.98× |
| Mooncake tool-agent | 1.96 req/s | **0.34×** | 1.24× | 0.97× / 0.99× |
| Azure conversation | 47.4 req/s | **1.00×** | 1.00× | 1.00× / 1.00× |

**By the §8 rule (Q3-GPU ≥ 1.3× capacity, N9), Q3-GPU fails.** The pre-registered arm loses capacity on both Mooncake traces and ties on Azure. The exploratory arm doesn't reach 1.3× either; its 1.24× on tool-agent is post hoc and would need a pre-registered rerun before it could be claimed.

**Why the capacity ratios collapse while goodput barely moves.** Capacity requires 99% of requests within the TTFT SLO. On Mooncake conversation, the Lamport arm sits exactly at that line (0.990) at 0.06 req/s and falls to 0.95–0.98 above it, so the bisection ends near its lower bracket. It rejects nothing: the admission filter never fired. The cliff makes the ratio sensitive, but the direction is consistent at every rate.

### Diagnosis: routing vs CPU-tier policy (exploratory)
The pre-registered arm changes two things at once, so a 3 × 2 factorial separates them (`experiments/headroom/q3_gpu_diag.py`, run at `2c4d3e2`+ the `cpu=` override; `results/headroom/q3_gpu_diag.json`). Shown: Mooncake conversation at 0.9 req/s (the other three trace and rate cells agree in direction).

| Routing | CPU policy | Within TTFT SLO | p99 TTFT | CPU-tier hit rate |
|---|---|---|---|---|
| least-loaded | ARC (baseline) | 0.994 | 5.97 s | 0.077 |
| least-loaded | GDSF | 0.992 | 5.92 s | 0.059 |
| first-block hash | ARC | 0.955 | 7.26 s | 0.092 |
| first-block hash | GDSF (pre-registered arm) | 0.951 | 7.50 s | 0.049 |
| prefix-aware | ARC | 0.979 | 5.95 s | **0.210** |
| prefix-aware | GDSF | 0.978 | 6.00 s | 0.147 |

- **Routing is what costs TTFT.** First-block hashing loses 1–4 points of SLO attainment against least-loaded under either cache policy. One likely cause is that the load bound counts requests, not prefill tokens, so with Mooncake's long prompts an affinity instance can build a queue of long prefills while staying within `1.25 × average + 1` requests. This is a hypothesis and hasn't been tested. The simulator also prefers the affinity candidate strictly, which is stricter than the design's "predicted TPOT with a prefix-hit bonus" (`kv-policy.md` §4).
- **GDSF never beats ARC on the CPU tier here.** It has fewer CPU hits in all 12 trace × rate × routing cells, 11–54% fewer, at roughly equal TTFT. Its position-weighted saving favours early prefix blocks, but on these traces most reuse is in conversation history. The design already said the gain from this policy would be "reported as measured, not promised" (§3), and the measurement is negative.
- **Prefix-aware routing with ARC** gives the most CPU hits (2–3× the baseline's) and the lowest p99 TTFT, but its SLO attainment on the conversation trace is still below the baseline at 0.9 req/s. Affinity still concentrates load.

**Design consequences (`kv-policy.md`):**
- §4: bound affinity load by predicted prefill work (tokens), not by request count, and score candidates by predicted TTFT and TPOT with a prefix-hit bonus. Don't prefer affinity strictly.
- §2: ARC is the CPU-tier default. GDSF stays behind a flag until a cost table, or a trace where reuse sits at prefix heads, shows a measured gain.
- Neither change is claimed as a gain until a pre-registered rerun shows one.

## Trust checks C and C-MoE (GPU)
Run at `experiments/headroom/checks_gpu.py`. Sources: NVIDIA NIM benchmarking docs (https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.html) for C-8B and C-70B, and Jarvis Labs' engine comparison (https://jarvislabs.ai/blog/vllm-sglang-trtllm-comparison, third party) for C-MoE. The vLLM performance dashboard was not readable (HTTP 403), so the batch-1 references come from NVIDIA NIM docs, whose engine isn't stated.

| Check | Configuration | Predicted | Published | Error | ±20% |
|---|---|---|---|---|---|
| C-8B | Llama-3.1-8B BF16, 1× H100, batch 1, 1000/1000 tokens | 5.22 ms | 6.52 ms (NIM 1.8.0, primary) | −20% | pass (borderline) |
| C-70B | Llama-70B BF16, 8× H100, TP8, batch 1, 1000/1000 tokens | 6.52 ms | 10.25 ms (NIM, Llama-3.3-70B, primary) | −36% | **fail** |
| C-MoE | Qwen3-30B-A3B BF16, 2× H100, TP2, concurrency 60 | 10.53 ms | 15.35 ms (Jarvis Labs blog, vLLM, third party) | −31% | **fail** |

**Reading.**
- **The uncalibrated model is systematically optimistic on GPUs.** Two likely causes:
  1. Peak HBM bandwidth is assumed, where real decode kernels reach roughly 80–90%.
  2. Collective latency is far too low. The 70B gap (~3.7 ms per token over 160 all-reduces) implies roughly 20 µs per small all-reduce, against the 2 µs hop assumed.
- C-MoE also includes prefill interference under continuous batching, which the static step excludes. Its assumed 300-token ShareGPT prompt adds uncertainty.
- **By §3, GPU dense-TP and MoE results are marked "uncalibrated".** Nothing was tuned to pass. These are exactly the parameters the calibration kit fits (`calibrate fit`: path bandwidth, α/β per level, overheads), and the GPU validation run (2027-01-31) is now required before any GPU claim.
- **This bears on Phase 1.** If link latency is underestimated by this much, the model overvalues wide TP. Lamport's split gains over vendor rules on Corsair and SN40L often use wide TP. See the next section.

## Phase 2 (GPU), fixed cells: static planning
Run at `6d26896` (`experiments/headroom/phase2.py`). Data in `results/headroom/phase2_*`.
- Machines: M4 (1× H100 + host + NVMe), M5 (4× RTX 4090, PCIe), M6 (8× H100, NVLink).
- Models: Llama-3.1-8B/70B and Qwen3-30B-A3B. BF16 throughout.
- Every contender keeps active KV in GPU memory, because vLLM can't decode from host-resident KV. Only weights may be offloaded.
- B0 is common vLLM practice (TP over all GPUs) and plays B1's role. L-static runs in engine mode.

| Comparison | n | Median | IQR | Max |
|---|---|---|---|---|
| Q1: L-static vs best of B0 and B2 | 56 | **1.00×** | 1.00–1.00× | 2.16× |
| L-static vs B0 (vLLM practice) | 56 | 1.00× | 1.00–1.35× | 2.26× |
| Q2: B3 vs B0 | 56 | 1.00× | — | 1.46× |

**Where it moves:** only Qwen3-30B-A3B on 8× H100, at **1.76× (skewed) to 2.06× (uniform) over TP=8**. Lamport picks expert-parallel / data-parallel layouts that B2's split search also finds. Everything else is 1.00×: on GPUs the weights and KV fit HBM, or the KV must stay there.

**Reading.**
- **Static placement adds nothing on GPUs,** as expected under decision 0003 (PCIe physics, KV pinned to HBM).
- **The GPU value of static planning is choosing the split for MoE** (EP/DP vs TP=all), ~2× on 8× H100.
- These are **uncalibrated** predictions (checks C and C-MoE fail). Collective latency in particular is underestimated, which changes the TP-vs-EP trade-off, so the 2× needs the GPU validation run.
- Q3-GPU (routing, admission and the KV policy on traces) is answered in its own section above: it fails N9.

## Is the split gain an artefact of optimistic link latency?
Trust check C-70B implies collective latency ~10× higher than the machine files assume. That could make the model overvalue wide TP, which is where many split gains come from. `experiments/headroom/latency_stress.py` reruns the core comparison with every topology level's hop latency multiplied (Corsair 2 and 4 cards, SN40L-16 × Llama-8B/70B, Qwen3-30B-A3B × 32k × concurrency 1/8/32; n = 14 cells).

| Hop latency | L-static vs B1 (vendor rules), median | IQR | Q1 (vs best of B1 and B2), median |
|---|---|---|---|
| ×1 (as assumed) | 1.92× | 1.68–2.78× | 1.09× |
| ×5 | 1.97× | 1.68–2.98× | 1.09× |
| ×10 | **2.33×** | 1.70–3.90× | 1.09× |

**The gain over vendor rules does not shrink. It grows with latency.** The planner adapts the split (narrower TP, more pipelining, or groups in flight) while the vendor rules stay fixed and pay the latency. The central Phase 1 finding is robust to the error that check C-70B exposed.
