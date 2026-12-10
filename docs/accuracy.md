# Accuracy statement

What Lamport's numbers can and cannot be trusted for, as of v0.3 (December 2026). The sources are the [headroom report](headroom-report.md), the [cost model](design/cost-model.md) and the test suite.

## Short version

- **Exact:** the mathematics. Parameter counts, the search and the placement are exact, and an independent reference implementation checks the cost model. The [exact parts](#exact) section has the details.
- **Not yet calibrated:** absolute speed. Predicted times are wrong by up to about a third against published GPU measurements, and too optimistic. Use predictions to **compare options on one machine**, not as promises of absolute speed.
- **Holds up for ranking:** the experiments' main findings survive the error sources measured so far, and differences within 10% are reported as ties, not wins.
- **Not run on hardware by the project.** Calibration against your hardware, with `lamport calibrate`, is how absolute numbers become trustworthy.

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
| Llama-3-70B, Corsair, "~2 ms/token" | d-Matrix claim, card count not stated | — | Can't be checked as stated |

**The model is optimistic on GPUs.** The likely causes are:
- peak memory bandwidth is assumed, where real decode kernels reach about 80–90%;
- collective latency is set about 10× too low: the 70B gap implies about 20 µs per small all-reduce, against the 2 µs assumed.

Both are parameters `lamport calibrate fit` estimates from measurements. Nothing was tuned to pass these checks.

## Ranking and comparisons

- **Ties.** Two plans within 10% of each other are reported as a tie, not as a winner. The 10% is a placeholder until the paired error (the error of the ratio between two plans) is measured.
- **The ranking gain is robust to the main known error.** Multiplying every link latency by 10, the size of the GPU latency gap, does not shrink the gain of planned splits over vendor rules: the median goes from 1.92× to 2.33× ([headroom report](headroom-report.md#is-the-split-gain-an-artefact-of-optimistic-link-latency)).
- **What the experiments found.** Planned splits beat vendor rules by about 1.6–2.0×. MoE expert placement gives 1.2–2.4× on memory-centric chips. Tier placement for dense models gives about 1.01×, and runtime re-planning 1.00–1.06×, which is why it isn't built. All of these are predictions from the uncalibrated model.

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

**No calibrated accuracy figure is published yet.** The targets in the cost model's specification are ≤ 15% TPOT error and ≤ 20% TTFT error after calibration, and ≥ 95% correct ranking for pairs predicted more than 20% apart. They are targets until a calibration on real hardware measures them.

## What we do and don't claim

| We claim | We don't claim |
|---|---|
| The plan is optimal under the model and machine file you give it | That predicted times match your hardware before calibration |
| A larger difference between two plans on one machine is more likely to be real than a smaller one | That a difference inside the 10% band is real |
| The engine flags match the pinned vLLM and SGLang versions | That they match other versions (`lamport serve` refuses flags outside its allow-list) |
| Every machine-file figure has a cited source and a confidence level | That vendor-claimed figures are correct |
