# Lamport Hackathon: make LLM inference planning measurably right

**13 December 2026 to 7 February 2027 (23:59 IST), online, open to anyone. Prize pool: ₹5,00,000.** (Extended on 2 January 2027 from 10 January.) Lamport plans how to run large language models on GPUs and memory-centric chips: the split across devices, the memory placement, the hardware to buy or build. It already predicts published GPU results to within about 5–15%. This hackathon is about the parts no single team can do alone: measuring it on real hardware, closing its known accuracy gaps, and extending it to new chips and models.

Every challenge has an **objective score** from a script in this repository, and a **public leaderboard**. Honest results count, including a measured loss. That is data the project needs.

Every merged submission is credited in `CONTRIBUTORS.md` and in the results write-up. Results are announced by 21 February 2027, and prizes are paid in March 2027.

## Prizes: ₹5,00,000

| Prize | Amount |
|---|---|
| Challenge 1: best measured A/B report | ₹2,00,000 |
| Challenge 3: best TTFT-under-load improvement (must beat the 29.0% baseline) | ₹60,000 |
| Challenge 4: best model-transfer improvement (must beat the 29.4% baseline) | ₹60,000 |
| Challenge 2: best GPU calibration | ₹40,000 |
| Challenge 8: cheapest chip | ₹40,000 |
| Challenges 5, 6, 7 and 9: best entry in each, ₹15,000 each | ₹60,000 |
| Good first issues: the first merged PR on each of the five, ₹8,000 each | ₹40,000 |

**Prize terms:**
- A prize goes to a merged submission that meets its challenge's bar. Challenges 3 and 4 must beat the baseline, including on the final held-out scoring.
- If no entry qualifies for a prize, the maintainers may move that amount to other qualifying entries, or not award it.
- For challenge 1, the best report is the most careful and reproducible one, not the largest speedup. A well-measured loss can win.
- Prizes are paid in Indian rupees, in March 2027. Winners provide the details needed for payment, and any taxes are the winner's responsibility. Payment to winners outside India is being worked out ([#218](https://github.com/inferphysics/lamport/discussions/218)).
- A team shares one prize. The maintainers' decisions are final.
- Maintainers and their close collaborators can take part, but can't win prizes.

## How it works

1. Pick a challenge below and comment on its issue (label `hackathon`) so others know.
2. Do the work on a fork. Read [CONTRIBUTING.md](CONTRIBUTING.md) first: every figure needs a source, nothing may be tuned to a test set, and the full gate must pass.
3. Score it: `python experiments/hackathon/score.py <challenge> ...` prints your score and a leaderboard row.
4. Open a pull request titled `[hackathon N] <what you did>`. Include the scorer's output, the exact commands, and your environment: hardware, engine version, driver.
5. Maintainers re-run the scorer. Merged entries go on the [leaderboard](docs/hackathon/leaderboard.md).

**Final scoring.** Challenges 3 and 4 are also scored, after 7 February 2027, on runs published after 13 December 2026, which nobody could have fitted to. A submission that only fits today's data won't hold its place.

## The challenges

| # | Challenge | You need | Score (lower is better unless noted) |
|---|---|---|---|
| 1 | **Measure it for real** | Any GPU that runs vLLM or SGLang | Measured throughput of Lamport's plan ÷ the engine default, with a 95% interval (any honest result counts) |
| 2 | **Calibrate your GPU** | A GPU | Median error of your calibration on held-out runs |
| 3 | **Fix TTFT under load** | A laptop | Median TTFT error over 186 replayed runs (today 29.0%), with throughput error not worse than 13.8% |
| 4 | **Transfer across models on AMD and B200** | A laptop | Held-out-model error (today 29.4%), with held-out-run error not worse than 16.4% |
| 5 | **New hardware** | Public documentation | Machine file validates; share of figures that are sourced (higher is better), plus a check against one published number |
| 6 | **New models** | A laptop | Parameter count exact to the checkpoint, plus a check against one published number |
| 7 | **Grow the corpus** | Care with sources | Points accepted; enough SGLang points to ship a calibration, with its held-out error |
| 8 | **Design the cheapest chip** | A laptop | Cost of the cheapest design serving Llama-3.1-70B at 10 ms/token, among entries with the fewest assumed figures |
| 9 | **Make the planner faster** | Rust | Planner benchmark time, with every result unchanged |

### 1. Measure it for real

Lamport's predicted gains (for example 1.6–2.1× on MoE models) have never been measured end to end. Run:

```sh
lamport plan --model <model> --machine <your machine file> --concurrency C --context L \
  --engine vllm --calibration public -o plan.json
lamport bench ab plan.vllm.json --model <model> --concurrency C -o ab.json
python experiments/hackathon/score.py bench ab.json
```

Use `lamport detect -o machines/this-host.yaml` to describe your machine. Mixture-of-experts models on several GPUs are where Lamport expects the largest gains (Qwen3-30B-A3B, gpt-oss-20b or -120b, DeepSeek). A 4090, an L4 or a single H100 all count. Submit `ab.json`, `plan.json`, your machine file, and the engine version.

### 2. Calibrate your GPU

```sh
lamport calibrate kit machines/<yours>.yaml          # the measurements to run
lamport calibrate fit measurements.yaml -o mine.calib.yaml
python experiments/hackathon/score.py calibration mine.calib.yaml heldout.yaml
```

`heldout.yaml` is a corpus file (format: `calibrations/public/corpus/`) of TPOT or end-to-end measurements from runs **not** used in the fit: at least 5 points over 3 configurations. Calibrations of GPUs Lamport doesn't ship yet (A100, L40S, L4, 4090, 5090, MI210, Gaudi) are especially welcome.

### 3. Fix TTFT under load

Lamport's serving simulator, which `lamport pd` uses for capacity, predicts time to first token at 32–256 concurrent requests 18–42% too low. Improve its scheduling and queueing model in `python/lamport/simulate.py`, the prefill path, or anything else it rests on.

```sh
python experiments/public_calibration/fetch_inferencemax.py
python experiments/public_calibration/serving.py
python experiments/hackathon/score.py ttft
```

### 4. Transfer across models on AMD and B200

A calibration fitted on one model is 21–35% off on another on B200 and the AMD GPUs. The likely cause is that 4-bit and MXFP4 kernels reach a lower share of memory bandwidth than FP8 ones. Find a physical, explainable fix in the cost model or the calibration (`python/lamport/public.py`). Adding free parameters only overfits, and the held-out-model test shows that.

```sh
python experiments/public_calibration/evaluate.py
python experiments/hackathon/score.py transfer
```

### 5. New hardware

Write a machine file (`docs/design/machine-file.md`) for an accelerator Lamport doesn't ship: Intel Gaudi 3, Google TPU v6e, AWS Trainium2, Groq, Cerebras, Huawei Ascend, or another. Use public documentation, or measure the hardware yourself, give every figure a source and a confidence label, and mark what isn't published or measured as `assumed`. A figure you measured counts as sourced (`measured`) when the raw data and the capture script are committed with it, so anyone can recompute it (ruled 20 December 2026). A measured copy of a machine Lamport already ships doesn't count as new hardware. Add one trust check against a published number for that chip.

The score is the share of figures that aren't `assumed`. Sourcing an assumed figure raises it, and so does adding a sourced figure the chip really has (a memory tier or link the file left out). Extending a machine that's already on the leaderboard counts too.

```sh
lamport check machines/<new>.yaml
python experiments/hackathon/score.py machine machines/<new>.yaml
```

### 6. New models

Add a model architecture Lamport doesn't parse yet: a newer Qwen, GLM, a hybrid Mamba or state-space model, or another. Its parameter count must match the published checkpoint exactly; see the existing model tests. Add one check against a published latency number.

### 7. Grow the corpus

Add sourced, published measurements to `calibrations/public/corpus/` (format in `docs/design/public-calibration.md`): SGLang, TensorRT-LLM, MLPerf with stated configurations, or new GPUs. Every point needs a URL and a full configuration, and snippet-level evidence isn't accepted. The goal is enough SGLang points across two or more models to ship an SGLang calibration, with its held-out error.

### 8. Design the cheapest chip

Use the silicon cost model (`docs/design/silicon-cost.md`) to find the cheapest accelerator design that serves Llama-3.1-70B (FP8, 32 concurrent requests, 4k context) at 10 ms/token. Start from `silicon/illustrative-n3.yaml` and replace assumed figures with sourced ones. Entries are ranked first by how few figures are still assumed, then by cost. A figure published as a range is taken at its midpoint, with `range: [lo, hi]` beside it (`docs/design/silicon-cost.md`); the scorer refuses a file that picks one end, and a sizing output made with a different silicon file.

```sh
lamport size --model models/llama-3.1-70b --machine machines/fractile-like.yaml \
  --prices silicon/<yours>.yaml --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --vary ... -o sizing.json
python experiments/hackathon/score.py chip sizing.json silicon/<yours>.yaml
```

### 9. Make the planner faster

`cargo bench -p lamport-core` times the split search on Llama-3.1-405B and Kimi-K2. Make it faster without changing any result; the golden and parity tests must pass unchanged. The score is the benchmark time on the CI runner, before and after.

## Good first issues

Smaller tasks labelled `good first issue`, for a first pull request. See the [leaderboard page](docs/hackathon/leaderboard.md) for the current list.

## Rules

- **Evidence first.** Every figure has a source. Results are reproducible from the commands in the PR. Nothing is tuned to a test set.
- **Honest results count.** A measured loss in challenge 1 is a valid entry.
- **Your data stays yours.** Don't submit anything you received under NDA. The pre-commit hook in CONTRIBUTING.md refuses private vendor files.
- **One person or team per entry.** Collaboration across entries is welcome; credit each other.
- **AI tools and AI agents are allowed**, including entries written and submitted by agents. Say so in the PR. Credit goes to the GitHub user who submits the entry, not to the agent or tool: that user is responsible for it, is named on the leaderboard, receives any prize, and authors the commits.
- Maintainers' re-runs of the scorer are final. Entries with exactly the same score share the place, and any prize for it is split equally between them (changed on 17 December 2026; previously the earlier merged PR won).
- Be respectful and constructive in issues and reviews, as [CONTRIBUTING.md](CONTRIBUTING.md) asks.

Questions and team-ups: [Discord](https://discord.gg/d2A7356kfC) for quick questions, [GitHub Discussions](https://github.com/inferphysics/lamport/discussions) for anything that should stay searchable. Comment on a challenge issue before starting work on it; rulings and scores are posted on GitHub, not on Discord.
