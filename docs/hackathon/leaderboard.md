# Hackathon leaderboard

Scores come from `python experiments/hackathon/score.py`, re-run by a maintainer on each merged pull request. Challenges 3 and 4 are re-scored after the end date on published runs that nobody saw during the hackathon. Rules, challenges and the ₹5,00,000 prize pool: [HACKATHON.md](../../HACKATHON.md). The hackathon runs from 13 December 2026 to 10 January 2027.

## Baselines (main at 6864c14)

| # | Challenge | Baseline | Direction |
|---|---|---|---|
| 1 | Measure it for real | none measured yet | any honest result counts |
| 2 | Calibrate your GPU | H100 public calibration on NVIDIA NIM: 9.2% (uncalibrated 35.9%) | lower |
| 3 | TTFT under load | 29.0% (throughput guard 13.8%) | lower |
| 4 | Model transfer, B200 and AMD | 29.4% (held-out-run guard 16.4%) | lower |
| 5 | New hardware | MI355X file: 50% of figures not assumed (75% before [#67](https://github.com/inferphysics/lamport/issues/67) relabelled two hand-given figures from `measured` to `assumed`) | higher, plus a trust check |
| 6 | New models | parameter count exact | pass |
| 7 | Grow the corpus | no SGLang calibration yet | ship one, with its held-out error |
| 8 | Cheapest chip | 11,889 with 13 assumed figures (illustrative file, fractile-like grid, before the midpoint rule of [#68](https://github.com/inferphysics/lamport/issues/68)) | fewest assumed figures, then lowest cost |
| 9 | Planner speed | `cargo bench -p lamport-core` on CI | lower, results unchanged |

## Entries

Merged entries only, scored by a maintainer's re-run on `main`. A place isn't a prize: prizes are decided after the hackathon closes on 10 January 2027, and someone can still beat any entry before then. Challenges 3 and 4 are also re-scored on held-out runs after the close.

| Challenge | Who | Score | Notes | PR | Merged |
|---|---|---|---|---|---|
| 3 TTFT under load | @ntbaoheyhey | 22.0% (baseline 29.0%) | Throughput 12.3% (guard ≤ 14.3%), 186 runs. The replay now starts the measured requests on an idle queue, as InferenceX waits for its warm-up to finish before the clock starts; before, warm-up decodes ran into the measured window. Builds on #64. It changes the replay harness, so every Challenge 3 entry is scored with it on `main` from now on. Provisional until final held-out scoring. | [#103](https://github.com/inferphysics/lamport/pull/103) | 15 Dec |
| 3 TTFT under load | @muziyongshixin | 22.4% (baseline 29.0%); led until #103 | Throughput 12.0% (guard ≤ 14.3%), 186 runs, re-scored after the calibration refit in [#73](https://github.com/inferphysics/lamport/pull/73) and on the fixed replay seeds of [#80](https://github.com/inferphysics/lamport/pull/80). Block-scaled formats now use their native compute peak and attention runs at the activation format's peak. Provisional until final held-out scoring. | [#64](https://github.com/inferphysics/lamport/pull/64) | 13 Dec |
| 4 Model transfer | @lyjlcbhtq | 28.6% (baseline 29.4%) | Held-out run 16.3% (guard ≤ 16.4%). vLLM's ROCm build pads each MXFP4 expert shard after splitting it across TP (128 on v0.17–0.18, 256 on v0.19–0.23, from vLLM's allocation code), so the cost model charges the padded matrices on MI300X and MI325X. No fitted parameters; B200, MI355X, H100, H200 and the NIM controls are unchanged. Assumes the kernel works on the whole padded matrix (not measured). Re-run on the 12 Dec InferenceMAX snapshot. Entry written with OpenAI Codex, disclosed. Provisional until final held-out scoring. | [#154](https://github.com/inferphysics/lamport/pull/154) | 16 Dec |
| 5 New hardware | @zoupeng-ai | 92% sourced | `gb200-nvl72`: DGX GB200 NVL72, 72 Blackwell GPUs in one NVLink 5 domain, Grace LPDDR5X as a weights/KV tier over NVLink-C2C (as in `gh200`). Compute block assumed (uncalibrated efficiencies). Trust check against 10 InferenceMAX GB200 decode runs, fetched at run time: 11–72% off uncalibrated. Entry written with AI agents, disclosed. | [#166](https://github.com/inferphysics/lamport/pull/166) | 17 Dec |
| 5 New hardware | @Miniswarm | 89% sourced | `groqrack-64`: 64 GroqChip1 (TSP v1) across 8 GroqNodes on the RealScale network, links at the deployed 12.5 GB/s rate (ISCA 2022), plus the host's PCIe path and host-memory tier. Trust check against GroqCloud's published Llama 3 8B speed: Lamport predicts 35–275% too slow across three possible splits, reported as measured. Entry written by AI agents, disclosed. | [#145](https://github.com/inferphysics/lamport/pull/145) | 16 Dec |
| 5 New hardware | @lyjlcbhtq | 75% sourced | `tpu-v6e-8`: Google TPU v6e (Trillium), 2×4 slice with an approximate ICI mesh, plus `tpu-v6e-1` (80%, one chip). [#146](https://github.com/inferphysics/lamport/pull/146) added the host's PCIe Gen5 x8 path and a scratch-only host tier (67% → 75%). Trust checks against published TPU decode times: Lamport predicts 31–71% too fast, reported as measured. | [#71](https://github.com/inferphysics/lamport/pull/71), [#146](https://github.com/inferphysics/lamport/pull/146) | 16 Dec |
| 5 New hardware | @muziyongshixin | 67% sourced | `gaudi3x8-roce`: Intel Gaudi 3, 8 cards on a RoCE mesh, with Intel FP8 throughput trust checks. | [#57](https://github.com/inferphysics/lamport/pull/57) | 13 Dec |
| 6 New models | @muziyongshixin | pass | Qwen3.5 (`qwen3_5`, `qwen3_5_moe`), parameter counts exact against the published checkpoints. | [#58](https://github.com/inferphysics/lamport/pull/58) | 13 Dec |
| 6 New models | @Miniswarm | pass | Nemotron-H (`nemotron_h`): a Mamba-2 layer type and the Nemotron-Nano-9B/12B-v2 adapter, parameter counts exact against both checkpoints; state memory scales with batch, not context. Entry written with AI agents, disclosed. | [#164](https://github.com/inferphysics/lamport/pull/164) | 17 Dec |
| 7 Grow the corpus | @zoupeng-ai | SGLang shipped on 8× H200: 9% held-out run, 18% held-out model (uncalibrated 38%) | 30 SGLang Cookbook points for Gemma 4 (12B, 26B-A4B, 31B) on H200 and MI300X, all checked against the pinned page. Entry written with AI agents, disclosed. | [#168](https://github.com/inferphysics/lamport/pull/168) | 17 Dec |
| 7 Grow the corpus | @Miniswarm | SGLang shipped on 8× B200: 19% held-out run, 25% held-out model (uncalibrated 64%) | 27 sourced SGLang Cookbook points for Qwen3-235B-A22B (pinned commit), the second shipped SGLang calibration. Prefill calibrated too (TTFT 44% / 48% held out). Entry written by AI agents, disclosed. | [#147](https://github.com/inferphysics/lamport/pull/147) | 16 Dec |
| 7 Grow the corpus | @muziyongshixin | SGLang shipped on 8× MI300X: 28% held-out run, 32% held-out model (uncalibrated 70%) | 106 sourced SGLang points (SGLang Cookbook at pinned commits, LMSYS blog) across B200, MI300X, A100 and H100. B200's SGLang fit was reproducible but not shipped (55% held-out model) until #147. | [#60](https://github.com/inferphysics/lamport/pull/60) | 13 Dec |
| 8 Cheapest chip | @zoupeng-ai | 2,257 USD at 9.99 ms/token, 2 assumed figures | `silicon/n7-3ddram-sourced.yaml`: builds on #144's 7 nm basis; stacked-DRAM price derived from AccelStack (ICCAD 2025) but kept `assumed`, as is static power. Same assumed count as #144, lower cost. Entry written with AI agents, disclosed. | [#162](https://github.com/inferphysics/lamport/pull/162) | 17 Dec |
| 8 Cheapest chip | @Miniswarm | 2,378 USD at 9.99 ms/token, 2 assumed figures | `silicon/n7-atlas-sourced.yaml`: the whole file at 7 nm, so the ATLAS test-chip figures (arXiv 2604.08044) apply at their own node. Ranks first on fewer assumed figures, though it costs more than #59. Entry written by AI agents, disclosed. | [#144](https://github.com/inferphysics/lamport/pull/144) | 16 Dec |
| 8 Cheapest chip | @muziyongshixin | 2,258 USD at 9.99 ms/token, 7 assumed figures | `silicon/n3-sourced.yaml`: 26 figures, 19 sourced to papers, vendor documents and analyst estimates. Re-scored under the midpoint rule for ranges ([#68](https://github.com/inferphysics/lamport/issues/68)): was 2,249 with the low ends of three published ranges. | [#59](https://github.com/inferphysics/lamport/pull/59) | 13 Dec |
| 9 Planner speed | @Miniswarm | 4.9× faster on `search/moe-1t-h100x1024` (2.92 s → 0.59 s), results unchanged | `expected_max_normal` evaluates Φ once per distinct (μ, σ) instead of once per device; bit-identical to the old function (property tests against it). Maintainer re-run: `cargo bench -p lamport-core --bench search`, two interleaved rounds, base 959ae5f vs e5d5633 (the PR measured 6.5× on its machine). The dense search cases aren't sped up. Entry written by AI agents, disclosed. | [#159](https://github.com/inferphysics/lamport/pull/159) | 16 Dec |

Challenge 3 on `main` today: 21.6% TTFT (throughput 12.2%) with the committed calibration files; #154's MI300X and MI325X shapes moved it from 22.0%. Those files are out of date: regenerating them with `experiments/public_calibration/evaluate.py`, with no other change, gives 17.3% (throughput 11.1%). An entry that regenerates the calibrations is compared with 17.3%.

## Good first issues

Smaller tasks for a first pull request, each labelled `good first issue`. The first merged pull request on each one wins it.

| Issue | Task | First merged PR |
|---|---|---|
| [#41](https://github.com/inferphysics/lamport/issues/41) | Machine files for 8× L40S and 8× H100 PCIe hosts, built from the shipped datasheet figures the way the H200 and B200 files were. | [#54](https://github.com/inferphysics/lamport/pull/54) by @muziyongshixin, 13 Dec |
| [#42](https://github.com/inferphysics/lamport/issues/42) | `lamport calibrate public --list`: list the shipped public calibrations with their measured accuracy, read from `calibrations/public/index.json`. | [#53](https://github.com/inferphysics/lamport/pull/53) by @muziyongshixin, 14 Dec |
| [#43](https://github.com/inferphysics/lamport/issues/43) | A worked guide: plan Qwen3-30B-A3B on 2× H100 with `--calibration public`, then check it with `lamport bench ab`. | [#56](https://github.com/inferphysics/lamport/pull/56) by @muziyongshixin, 13 Dec |
| [#44](https://github.com/inferphysics/lamport/issues/44) | A JSON output option for `lamport calibrate public`, so the fit can be scripted. | open |
| [#45](https://github.com/inferphysics/lamport/issues/45) | NVIDIA's NIM page has A100 rows. Add them as an external check for an `a100x8-nvlink` calibration, once one exists. | [#158](https://github.com/inferphysics/lamport/pull/158) by @Miniswarm, 16 Dec: a reproducible-only SGLang fit for `a100x8-nvlink`, 11.0% median error on 32 NIM A100 rows it never saw (uncalibrated 40.5%). Not shipped: one model from one source. |

## How this page is updated

On every merged hackathon pull request, a maintainer:

1. re-runs the challenge's scorer on `main` after the merge (`python experiments/hackathon/score.py ...`, or the challenge's own check for 6, 7 and 9);
2. adds or updates the row above with the re-run score, not the one in the pull request;
3. posts the update in [Discussions](https://github.com/inferphysics/lamport/discussions/50), tagging the contributor.

This page is the only leaderboard. The [docs site](https://zenedgex.in/lamport/docs/hackathon/leaderboard/) publishes it, and the [hackathon page](https://zenedgex.in/lamport/hackathon/) links here.

Entries with exactly the same score share the place, and any prize for it is split equally ([#181](https://github.com/inferphysics/lamport/pull/181), from 17 December 2026; before that the earlier merged pull request won).
