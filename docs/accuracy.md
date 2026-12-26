# Accuracy statement

What Lamport's numbers can and cannot be trusted for, as of v0.5 (28 December 2026). The sources are the [headroom report](headroom-report.md), the [cost model](design/cost-model.md) and the test suite.

## Short version

- **Exact:** the mathematics. Parameter counts, the search and the placement are exact, and an independent reference implementation checks the cost model. The [exact parts](#exact-parts) section has the details.
- **Not yet calibrated by default:** absolute speed. Uncalibrated, predicted decode times are 40–57% too optimistic against 734 published vLLM measurements on six GPU nodes. Use uncalibrated predictions to **compare options on one machine**, not as promises of absolute speed.
- **Public calibrations** (`calibrations/public/`, [design](design/public-calibration.md)) fit three machine parameters separately to published vLLM and SGLang results (and jointly with prefill efficiency and serving overhead on vLLM machines that pass the held-out-run and held-out-model TPOT guards). vLLM held-out by benchmark run has median error 4–10% on five of six GPUs (15% on MI325X); on a model absent from the fit, it is 8–9% on H100, H200, B200, MI300X and MI355X, and 15% on MI325X. Against NVIDIA's and AMD's own published numbers, never fitted, it is 10–15%, down from 36–55%. The engine-specific files are not cross-engine validated: public measurements currently have no exactly matched vLLM/SGLang workloads for a ranking hit rate.
- **Holds up for ranking:** the experiments' main findings survive the error sources measured so far, and differences within 10% are reported as ties, not wins.
- **First runs on real hardware (13 December 2026):** 42 vLLM runs on 1× and 4× H100 SXM, replayed request for request through Lamport's serving simulator. TPOT is within 8% for Llama-3.1-8B (four configurations) and Qwen3-30B-A3B, and 18–41% optimistic for the 1B Gemma-3, whose fixed step cost the calibration underestimates. TP sizes and replicas were ranked correctly, and two planner errors were found and fixed. On NVLink GPUs no plan has yet beaten vLLM's default except by choosing replicas (1.70×, Gemma-3-1B). See [measured on hardware](#measured-on-hardware). Calibrating on your own hardware, with `lamport calibrate`, is still how absolute numbers become trustworthy.

## Exact parts

| Claim | Evidence |
|---|---|
| Parameter counts match the published checkpoints | Every pinned model (Llama 3.1/4, Gemma 2/3, Qwen3, Qwen3-Next, Mistral, gpt-oss, DeepSeek-V3/V3.2, Kimi-K2) is checked to the element against its safetensors index (`tests/python/test_model.py`, `crates/lamport-core/tests/models.rs`). |
| The cost model computes what its specification says | A second implementation, written independently in NumPy (`python/lamport/reference/`), agrees with the Rust core to 1e-9 on golden vectors and 150 random cases (`tests/python/test_rust_parity.py`). |
| The split search finds the best split | Pruning uses proven lower bounds. The result equals full enumeration (trust check D; `crates/lamport-core/tests/search.rs`, including with a TTFT limit). |
| Placement is optimal for the model | Weights, experts and KV are placed by an exact MILP (HiGHS), not a heuristic (decision 0008). |
| Inverse sizing finds the cheapest machine on the grid | It is checked against brute force over every machine on a grid (`tests/python/test_sizing.py`). |

Exact means exact *for the model*. If the model mis-estimates a machine, the plan is optimal for the wrong numbers, which is why calibration matters.

## Absolute accuracy (uncalibrated)

| Check | Reference | Lamport | Error |
|---|---|---|---|
| Llama-3.1-8B, 1× H100, batch 1 | 6.52 ms/token (NVIDIA NIM docs) | 5.22 ms | −20% |
| Llama-70B, 8× H100, TP8, batch 1 | 10.25 ms/token (NVIDIA NIM docs) | 6.52 ms | −36% |
| Qwen3-30B-A3B, 2× H100, concurrency 60 | 15.35 ms TPOT (third-party blog, vLLM) | 10.53 ms | −31% |
| Llama-3.1-8B, SN40L ×16 | ~1,100 tok/s (SambaNova, Hot Chips 2024) | 884–1,597 tok/s | −20% to +45%, set by the unknown host overhead per step |
| DeepSeek-R1, SN40L ×16, batch 1 | 198 tok/s per user, 5.05 ms (SambaNova, Feb 2025; precision not stated) | 5.58 ms at BF16 | +10%; within reach of the machine file's assumed link and host figures, or FP8 ([envelope audit](../experiments/envelope/README.md)) |
| Llama-3-70B, Corsair, "~2 ms/token" | d-Matrix claim, card count not stated | — | Can't be checked as stated |

**The model is optimistic on GPUs.** The likely causes are:
- peak memory bandwidth is assumed, where real decode kernels reach about 80–90%;
- collective latency is set about 10× too low: the 70B gap implies about 20 µs per small all-reduce, against the 2 µs assumed.

Both are parameters `lamport calibrate fit` estimates from measurements. Nothing was tuned to pass these checks.

**SN40L is the exception, and the envelope audit says why.** SambaNova's DeepSeek-R1 figure beats the uncalibrated BF16 model by 10%, where genuine GPU runs are slower than it. Any one of three assumptions closes the gap: the unpublished socket link, the host overhead per step, or FP8 instead of BF16, which removes the spill of weights to DDR. So the gap is a parameter to measure, not a missing term ([details](../experiments/envelope/README.md)).

## Ranking and comparisons

- **Ties.** Two plans within 10% of each other are reported as a tie, not as a winner. The 10% is measured on GPUs, from 1,280 pairs of configurations in published runs, each predicted by a calibration that never saw that run. Plans predicted 10% or less apart are ordered correctly only 79% of the time (43 pairs). Plans more than 10% apart are ordered correctly 98.9% of the time, and more than 20% apart 99.3%. Memory-centric chips are not yet measured.
- **Choosing a configuration.** On the same runs, Lamport picks the tensor-parallel size with the most output per GPU under a 20 ms TPOT target. Its pick was the best measured choice in 84% of 255 decisions. It missed the target in 7% of them (4% with a 10% safety margin). Always choosing TP=8, the safe rule, gave 56% less output per GPU ([details](design/public-calibration.md#ranking-and-choices)).
- **The ranking gain is robust to the main known error.** Multiplying every link latency by 10, the size of the GPU latency gap, does not shrink the gain of planned splits over vendor rules: the median goes from 1.92× to 2.33× ([headroom report](headroom-report.md#is-the-split-gain-an-artefact-of-optimistic-link-latency)).
- **What the experiments found.** Planned splits beat vendor rules by about 1.6–2.0×. MoE expert placement gives 1.2–2.4× on memory-centric chips. Tier placement for dense models gives about 1.01×, and runtime re-planning 1.00–1.06×, which is why it isn't built. All of these are predictions from the uncalibrated model. On 4× H100 SXM with NVLink, the first hardware runs found vLLM's default (TP over all GPUs) already best for every realistic model tried. The one measured gain over it came from replicas for a small model ([measured on hardware](#measured-on-hardware)). The predicted split gains for PCIe GPUs, larger machines and MoE models are not measured yet.

## Calibration

`lamport calibrate kit MACHINE` lists the measurements to run on your hardware:
- bandwidth per memory path;
- one layer over a grid of batch sizes and contexts;
- full decode and prefill steps;
- collective latency and bandwidth per topology level.

`lamport calibrate fit` turns them into a calibration file, with a 95% interval on every fitted value. `lamport plan --calibration` then plans on the calibrated machine and records the file's hash. The calibration file stays with you; nothing is sent anywhere.

Not fitted yet:
- contention under concurrent copies;
- the conversion rate;
- shape buckets;
- model-switch time.

## Public calibrations: measured held-out accuracy

`lamport calibrate public` fits achieved bandwidth, hop latency and host time per step to published end-to-end results ([design](design/public-calibration.md)). Held-out accuracy of mean TPOT on vLLM is measured three ways: by benchmark run, by model, and against other publishers never used in the fit. Median absolute error:

| Machine | Uncalibrated | Held-out run | Held-out model | External, never fitted |
|---|---|---|---|---|
| 8× H100 | 40% | 4% | 8% | 11% (NVIDIA NIM, 236 points) |
| 8× H200 | 45% | 6% | 7% | 15% (NVIDIA NIM, 81 points) |
| 8× B200 | 47% | 7% | 9% | — |
| 8× MI300X | 53% | 8% | 9% | 10% (AMD ROCm blog, 32 points) |
| 8× MI325X | 57% | 15% | 15% | — |
| 8× MI355X | 54% | 10% | 8% | — |

**Serving under load.** On the same 192 published runs as v0.5.0 (32–256 clients), median absolute throughput error per GPU ranges from 6% to 12% across machines with calibration and 55% to 113% without it. With serving overhead, median absolute TTFT error ranges from 14% to 29%. Predicted TTFT is still low by 2–27% on four machines (median signed errors of −2% on H100, −16% on H200, −27% on B200 and −13% on MI355X). MI300X is 1% low and MI325X is 2% high. **TTFT-bound capacity is optimistic.**

Before serving overhead, H100's median absolute TTFT error is 39% and its median signed error is −23%. Individual queues can err in the other direction. In [B200 run `imax-40030`](design/public-calibration.md#serving-under-load), the model predicts 9.70 s before overhead against 0.51 s measured. The [replay](design/public-calibration.md#serving-under-load), `plan`, `size` and `pd` share the same Rust prefill cost. A calibration can select a vLLM activation profile when it has no prefill fit. Validate TTFT-bound plans on the target engine.

**TTFT.** The [prefill fit](design/public-calibration.md#prefill-from-ttft) ships where it beats overhead alone on holdouts and passes the TPOT guards (joint TPOT + TTFT MAP fit on vLLM when held-out-run and held-out-model TPOT do not regress, otherwise stage 2). On MI300X and MI325X with vLLM, median TTFT error at concurrency ≤ 16 is 12–14% held out by run and 20–21% held out by model, against 64–66% uncalibrated; under load (192 runs, 32–256 clients), MI300X and MI325X median TTFT error drops to 9% each (13.4% mean across all six vLLM machines, 6.9% throughput error). The public replay adds the fitted per-request serving overhead (13–33 ms for vLLM). The planner leaves it out.

These figures describe vLLM as published (the versions are in each file), not your deployment. On B200 and AMD, a model outside the corpus can be off by a third, because MXFP4 experts and 4-bit weights reach a lower share of bandwidth than FP8 layers. The cost model's own targets apply to a calibration on your hardware: ≤ 15% TPOT error, ≤ 20% TTFT error, and ≥ 95% correct ranking for pairs predicted more than 20% apart. No such calibration has been run by the project. Public calibrations cover TTFT only through the prefill efficiency on the machines listed above; they do not model serving overhead.

## Measured on hardware

The project's first runs on real GPUs, 13 December 2026. Every run, with its exact vLLM flags and results, is in [`experiments/hardware/2026-12-13-h100.json`](../experiments/hardware/2026-12-13-h100.json).

**Setup:**
- 1× and 4× H100 80GB SXM (NVLink NV18), vLLM 0.32.0.
- `workloads/azure-conv-2023.yaml`: 64 closed-loop clients, 64 warm-up and 320 measured requests per run.
- Predictions use the H100 public calibration.

**Run order matters.** `lamport bench ab` runs its two arms once, in a fixed order. On the 1-GPU box the arm that ran first was faster in all three pairs, by 3–7% in TPOT, whichever arm it was. Every comparison below therefore ran in both orders, and only differences larger than the order effect count.

**Tensor-parallel size, Llama-3.1-8B, 4× H100:**

| | TP1 | TP2 | TP4 |
|---|---|---|---|
| Measured mean TPOT | 19.1 ms | 11.9 ms | 8.3–8.5 ms |
| Predicted (steady decode) | 11.35 ms | 8.20 ms | 5.94 ms |
| Predicted (serving simulator, same requests) | 18.0 ms | 12.0 ms | 9.07 ms |

The order is right, and the TP2/TP4 ratio is right to within 2% (1.38× predicted, 1.41× measured). The steady-decode figure, which `lamport plan` prints, is the decode step alone: it leaves out the ~1,000-token prompts that vLLM prefills inside the same steps, so it reads 30–40% low against this traffic. The fair prediction is the serving simulator run on the same requests (`python experiments/hardware/replay.py`: the same 64 + 320 requests from seed 0, 64 closed-loop clients, vLLM's 8,192-token step budget). It is within −6% to +8% of measurement for all four Llama-3.1-8B configurations.

**Replicas against tensor parallelism:**

| 4× H100, 64 clients | TP4 (vLLM default) | DP4 (4 replicas × 16 clients) | Predicted winner |
|---|---|---|---|
| Gemma-3-1B | 5.11–5.19 ms, 8,700 tok/s | **3.02–3.03 ms, 12,900 tok/s** | DP4 (2.50 vs 3.61 ms) ✓ |
| Llama-3.1-8B | **8.30–8.35 ms, 5,525 tok/s** | 9.54–9.58 ms, 4,155 tok/s | TP4 (5.94 vs 8.23 ms) ✓ |

The cost model chose correctly in both cases, but the split search did not consider replicas for dense models, so Lamport recommended PP4 for Gemma-3-1B instead. [Decision 0012](decisions/0012-dense-replicas-in-search.md) fixed the search: Lamport now plans DP4 for Gemma-3-1B, **1.70× faster per token than vLLM's default**, and keeps TP4 for Llama-3.1-8B.

**Pipeline parallelism, Gemma-3-1B, 4× H100:**

| | TP1 | PP2 | PP4 (even, or 8/8/8/2) |
|---|---|---|---|
| Measured mean TPOT | 5.9–6.2 ms | 7.4 ms | 12.2–12.7 ms |
| Steady decode, before decision 0013 | 2.80 ms | 2.85 ms | 2.90 ms |
| Steady decode, after | 2.80 ms | 4.05 ms | 6.51 ms |
| Serving simulator, same requests | 3.72 ms | 4.98 ms | 7.44 ms |

Each extra pipeline stage added about 2.2 ms, because vLLM runs every stage as its own worker step. [Decision 0013](decisions/0013-pp-stage-engine-overhead.md) charges the engine's step overhead per stage (1.2 ms on H100). That puts PP below every TP and DP option, as measured, but still under-charges each stage. The uneven layer split made no difference.

**Plan against default on one GPU** (Qwen3-30B-A3B, 1× H100): the plan differed from the default only in `--max-num-seqs 64`. Over three pairs it tied: the effect was about +1% TPOT, inside the order effect. Predicted TPOT was 26.7 ms, against 23.8–26.6 ms measured.

**What this shows:**
- **Ranking holds:** TP size, and TP against replicas, were ordered correctly in every case measured.
- **Absolute numbers hold for realistic models, not for a 1B model:** replayed request for request through the serving simulator, measured TPOT is within −6% to +8% for Llama-3.1-8B (TP1, TP2, TP4, DP4) and +8% for Qwen3-30B-A3B. Gemma-3-1B is 18–41% optimistic: about 2.3 ms per step is missing on one GPU, more with pipeline stages. That's a fixed step cost the public calibration, fitted on 8B–120B models, doesn't capture, and it's not yet attributed (sampling over Gemma's 262k-token vocabulary and its two attention types are candidates). Predictions for models under about 3B parameters are less reliable until it is. For the same reason TP1 is still ordered before TP4 for Gemma-3-1B, wrongly.
- **On NVLink GPUs the engine default is hard to beat:** Lamport agreed with TP over all GPUs for every realistic model tried. Its measured gain came from replicas for a small model. Predicted gains on PCIe GPUs and for MoE expert parallelism are not measured yet.

## FuriosaAI RNGD: against published figures

RNGD has no calibration yet. `machines/furiosa-rngd8.yaml` is built from FuriosaAI's documentation and its answers on [its forum](https://forums.furiosa.ai/t/551). FuriosaAI has published a few end-to-end figures. `python experiments/rngd/published_check.py` predicts them uncalibrated, with the same serving prediction public calibration uses: closed-loop decode, with the other requests' prompts mixed in.

| Published (FuriosaAI) | SDK | ms/token, published | ms/token, Lamport (uncalibrated) | Published / predicted |
|---|---|---|---|---|
| [Qwen3-32B FP8, 4 cards, batch 32](https://furiosa.ai/blog/rngd-serves-up-to-7-4x-more-slo-compliant-users-than-rtx-pro-6000) | March 2026 | 29 | 12.6–23.1 | 1.3–2.3× |
| Qwen3-32B FP8, 4 cards, batch 64 | March 2026 | 43 | 17.7–38.7 | 1.1–2.4× |
| Qwen3-32B FP8, 4 cards, batch 32 | February 2026 | 43 | 12.6–23.1 | 1.9–3.4× |
| Qwen3-32B FP8, 4 cards, batch 64 | February 2026 | 53 | 17.7–38.7 | 1.4–3.0× |
| [Llama-3.1-8B BF16, 1 card, 1 user](https://furiosa.ai/blog/press-release-furiosaai-ends-2024-on-a-high-note-llama-3-1-performance-sdk-release-leadership-expansion) | December 2024 | 17–25 | 10.8–11.1 | 1.5–2.3× |

Lamport is optimistic on RNGD, by about 1.1–2.4× against the current SDK. The range is wide because the posts don't give prompt and output lengths. The predictions span 1,024/1,024, 2,048/512 and 4,096/1,024 tokens, and at batch 32–64 the prompt work mixed into the steps decides most of the spread. Published ms/token is batch over output throughput, from rounded figures. The same hardware got 25–47% faster in one month of SDK releases, so RNGD's speed depends on the software as much as the chip, and a calibration holds only for the SDK version it was fitted on.

These figures are not fitted: their conditions are incomplete. A calibration needs runs with known lengths. `lamport calibrate import --from furiosa-perf` turns furiosa-perf results into a corpus that `lamport calibrate public` fits ([design](design/public-calibration.md#importing-furiosa-perf-results)).

## Tenstorrent Blackhole: against measured results

Blackhole has no calibration yet. `machines/tenstorrent-p150x4.yaml` and `machines/tenstorrent-p300x2.yaml` are built from Tenstorrent's documentation. Their link figures are corrected from Tenstorrent's answers in [vllm-tt-plugin discussion #424](https://github.com/tenstorrent/vllm-tt-plugin/discussions/424). Collectives use tt-metal's measured all-reduce fit ([CCL_bandwidth.md](https://github.com/tenstorrent/tt-metal/blob/40428ff7be5b6a5aab83beba137c849561f7584d/tech_reports/CCLs/CCL_bandwidth.md)).

tt-inference-server publishes measured results beside its theoretical targets ([model_performance_reference.json](https://github.com/tenstorrent/tt-inference-server/blob/9fd622e18121123282233bdf9f1c075787515097/reference_config/benchmarking/benchmark_targets/model_performance_reference.json)). `python experiments/tenstorrent/published_check.py` predicts the ones for a model Lamport ships, uncalibrated: Llama-3.1-8B-Instruct on p300x2 (TT-QuietBox 2, 4 chips, TP4). Each run sends all its prompts at once, so the prediction is a single batch, with no prompts arriving during decode. The weight format isn't stated, so both are shown. TPOT is 1000 / `tput_user`.

| ISL/OSL, concurrency | TPOT measured (ms) | Lamport, BF16 weights | Lamport, BLOCKFP8 | TTFT measured (ms) | Lamport, BF16 weights |
|---|---|---|---|---|---|
| 128/128, 1 | 7.6 | 8.2 (+8%) | 4.7 (−39%) | 29 | 11 (−62%) |
| 2048/128, 1 | 8.0 | 8.3 (+4%) | 4.8 (−40%) | 118 | 46 (−61%) |
| 8192/128, 1 | 8.6 | 8.7 (+1%) | 5.2 (−40%) | 573 | 186 (−68%) |
| 2048/128, 32 | 11.6 | 13.5 (+16%) | 10.0 (−14%) | 3434 | 753 (−78%) |

If the weights are BF16, decode is within 1–16%. If they are BLOCKFP8, Lamport is about 1.6× optimistic at one user. Prefill is 2.6–4.6× optimistic either way. Tenstorrent publishes only a BLOCKFP8 compute peak, so Lamport prices BF16 matmuls at that peak, and its serving overhead (`t0`) is zero until calibrated. One model on one machine is not an accuracy figure. `lamport calibrate import --from tt-inference-server` turns these results into a corpus to fit ([design](design/public-calibration.md#importing-tt-inference-server-results)). With only these 4 points, from one source, a fit has no held-out runs, so none ships yet.

### Every measured model

The same file, at a later commit, has measured p300x2 results for five more models Lamport ships: Gemma 4 and Qwen3.6, 22 points in all. `python experiments/tenstorrent/per_model.py model_performance_reference.json` predicts them all, uncalibrated, from the pinned file ([fb0c4be](https://github.com/tenstorrent/tt-inference-server/blob/fb0c4bef3c2a36a5c59a30797973ba02c20c4e56/reference_config/benchmarking/benchmark_targets/model_performance_reference.json)). Each cell is the median of predicted ÷ measured, so 1.00 is exact and below 1 is optimistic.

| Model | Type | Points | TPOT, BF16 weights | TPOT, BLOCKFP8 | TTFT, BF16 weights |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | dense | 4 | 1.06 | 0.61 | 0.35 |
| gemma-4-31B-it | dense | 5 | 1.08 | 0.59 | 0.23 |
| Qwen3.6-27B | dense | 1 | 1.34 | 0.73 | 0.18 |
| gemma-4-12B-it | dense | 6 | 0.77 | 0.44 | 0.26 |
| gemma-4-26B-A4B-it | MoE | 5 | 0.35 | 0.22 | 0.10 |
| Qwen3.6-35B-A3B | MoE | 1 | 0.17 | 0.11 | 0.17 |

- **Dense decode fits BF16 weights.** Three of the four dense models are within 8% at BF16; with BLOCKFP8 they would be 1.4–2.3× faster than measured. Lamport assumes BF16 for these runs until Tenstorrent says otherwise.
- **MoE decode is 3–6× slower than Lamport predicts, and the expert kernel explains most of it** (#358). Lamport reads only the routed experts' weights each step. At batch 1, Qwen3.6-35B-A3B measures 23 ms per token, against about 3 ms for the routed experts. Tenstorrent explains the cause in [tt-metal#55553](https://github.com/tenstorrent/tt-metal/issues/55553). In the dynamic-count `sparse_matmul`, every worker core loops over all of the device's expert slots, with a grid-wide round trip per slot, whether or not a token routes to it. Indexed mode avoids this.

  Lamport now has two calibrated terms per MoE layer: `expert_slot_s` per slot the device holds, and `expert_active_s` per active expert. Both are zero by default. Fitted on one model and predicting the other ([`experiments/tenstorrent/expert_slots.py`](../experiments/tenstorrent/expert_slots.py)):

  | Fit on | Slot, per layer | Held out | Held-out error |
  |---|---|---|---|
  | Gemma-4-26B-A4B, 5 points | 2.64 µs | Qwen3.6-35B-A3B | +35% |
  | Gemma-4-26B-A4B, the 4 points up to 8k tokens | 2.10 µs | Qwen3.6-35B-A3B | +15% |
  | Qwen3.6-35B-A3B, 1 point (active held) | 1.84 µs | Gemma-4-26B-A4B | 15.6% median |

  Uncalibrated, the error is −83% on Qwen and −65% on Gemma. The slot cost agrees across the two models to within 1.43×, though they differ in expert count (128 against 256) and depth (30 against 40). Both of #358's kill criteria pass: held-out error under 40%, and a slot ratio under 3×. One residual is not expert dispatch: Gemma's 32k-token point stays 41% fast, and its excess grows with context, so attention is underpriced there. Six points on two models are thin evidence, so no Tenstorrent calibration ships these terms yet.
- **TTFT is 3–10× optimistic** for every model, for the reasons above: BF16 prefill priced at the BLOCKFP8 peak, and no serving overhead.

Until the MoE path is understood, MoE points are kept out of any Tenstorrent calibration: a fit would absorb the gap into the bandwidth and overhead it shares with dense models. Fitting bandwidth, hop latency and overhead to the TPOT points at BF16 doesn't help yet, even in-sample. All 22 points give a median error of 27.6%, against 22.5% uncalibrated. The 16 dense points give 15.5%, against 14.7%. So no Tenstorrent calibration ships yet.

## What we do and don't claim

| We claim | We don't claim |
|---|---|
| Public calibrations' held-out errors, as measured above | That they hold for engine versions, formats or models the corpus doesn't cover |
| The plan is optimal under the model and machine file you give it | That predicted times match your hardware before calibration |
| A larger difference between two plans on one machine is more likely to be real than a smaller one | That a difference inside the 10% band is real |
| The engine flags match the pinned vLLM and SGLang versions | That they match other versions (`lamport serve` refuses flags outside its allow-list) |
| Every machine-file figure has a cited source and a confidence level | That vendor-claimed figures are correct |
