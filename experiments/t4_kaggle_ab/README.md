# NVIDIA Tesla T4 (`t4-fp16-1`) on Kaggle — Reversed-Order A/B at `c=32`, `context=2048` (Challenge 1)

Follow-up to [`experiments/t4_colab_ab`](../t4_colab_ab/README.md) (`#450`, `c=8, context=1024`, which hit a wave-1 Triton JIT spike). This run tests a higher concurrency and longer context (**`c=32`, `max-model-len=2048`, `160` requests per arm = `640` total**) on a Kaggle Tesla T4 using `lamport 0.5.0` and `vLLM 0.36.0`, with zero errors, zero short responses, zero comparison warnings, and **no Triton JIT spikes** across all four launches (`JIT kernel warmup finished in 0.00s` in all four engine logs).

> **Disclosure:** Prepared with AI coding assistance (Antigravity / Gemini) under the submitting user's (`@methakon`) direction and review.

## Environment (`env.json`, `run.log`)
- **Platform:** Kaggle GPU kernel (`swarnasekhardhar/lamport-challenge1-ab-vllm`, v9)
- **Hardware:** `NVIDIA Tesla T4` (`15,636,037,632 B` VRAM; host exposes 2× T4, single-GPU launch used here), driver `580.178.04`, CUDA `13.0`
- **Software:** `vLLM 0.36.0`, `PyTorch 2.14.0+cu130`, `lamport 0.5.0` (built from `origin/main` via `maturin build --release`)
- **Profile & calibration:** shipped `machines/t4-fp16-1.yaml` and `experiments/t4_colab_ab/t4-fp16-1.vllm.calib.yaml` (copied alongside results)

## Exact Commands
```sh
lamport plan --model models/qwen3-0.6b-base --machine t4-fp16-1.yaml \
  --calibration t4-fp16-1.vllm.calib.yaml --weights fp16 --kv fp16 \
  --concurrency 32 --context 2048 --engine vllm --max-model-len 2048 -o plan.json

# baseline.vllm.json is identical to plan.vllm.json with only --max-num-seqs 32 removed.
lamport bench ab plan.vllm.json --baseline baseline.vllm.json \
  --model Qwen/Qwen3-0.6B-Base --prompt-tokens 512 --output-tokens 128 \
  --concurrency 32 --requests 160 --seed 42 -o ab.json

lamport bench ab baseline.vllm.json --baseline plan.vllm.json \
  --model Qwen/Qwen3-0.6B-Base --prompt-tokens 512 --output-tokens 128 \
  --concurrency 32 --requests 160 --seed 42 -o reverse.json

python experiments/hackathon/score.py bench ab.json
python experiments/hackathon/score.py bench reverse.json
```

*Predicted by `lamport plan`:* `tp=1 dp=1 pp=1`, **`66.93 ms/token`**, **`478 tok/s`** (steady-state measured: `72.88 ms/token`, `399.3 tok/s` — `+8.9%` TPOT / `-16.5%` throughput vs predicted).

## Results (`scores_ch1.txt`, `ab.json`, `reverse.json`)

Each arm served `160` requests (`errors = 0`, `ended_short = 0`, `comparison.warnings = []`).

| Launch order | `output tok/s` (first → second) | Ratio `[95% CI]` | `mean TPOT` | `p50 TTFT` | `p99 TTFT` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Forward (`ab.json`)**: default → plan | `425.1 → 402.8` | **`0.947× [0.864, 1.036]`** | `68.5 → 72.3 ms` (`1.055× [1.046, 1.065]`) | `803.7 → 866.7 ms` (`1.078×`) | `1133.5 → 1229.9 ms` (`1.085× [1.044, 1.118]`) | **TPOT & p99 TTFT worse**; tput/p50 TTFT n.s. |
| **Reversed (`reverse.json`)**: plan → default | `399.3 → 399.5` | **`1.001× [0.898, 1.109]`** | `72.9 → 72.8 ms` (`1.000× [0.989, 1.011]`) | `876.7 → 876.4 ms` (`1.000×`) | `1251.6 → 1243.6 ms` (`0.994× [0.971, 1.023]`) | **No significant difference on all metrics** |

## Honest Takeaway (Why Reversed Order Matters)
- Look at the chronological sequence across the four launches (every run takes identical flags except `--max-num-seqs 32`):
  1. Launch 1 (`ab.baseline`, default): **`68.51 ms` TPOT, `425.1 tok/s`**
  2. Launch 2 (`ab.plan`, `--max-num-seqs 32`): **`72.30 ms` TPOT, `402.8 tok/s`**
  3. Launch 3 (`reverse.baseline`, `--max-num-seqs 32`): **`72.88 ms` TPOT, `399.3 tok/s`**
  4. Launch 4 (`reverse.plan`, default): **`72.84 ms` TPOT, `399.5 tok/s`**
- Launches 2, 3, and 4 agree to within **`0.58 ms` (`0.8%`)**, and the reversed pair is dead even (**`1.001×` throughput, `1.000×` TPOT, `1.000×` p50 TTFT, `0.994×` p99 TTFT**).
- A single forward A/B would have falsely attributed the **+5.5% launch-1-to-launch-2 step** (consistent with thermal/clock settling after the first sustained `c=32` sweep on a `70 W` Tesla T4) to `--max-num-seqs 32`. On a single T4 at `c=32`, adding `--max-num-seqs 32` produces **no measurable throughput or latency gain**.

## Artifacts & Checksums
All 14 raw files in this directory are checksummed in [`sha256_manifest.json`](sha256_manifest.json) and verified offline by `tests/python/test_t4_kaggle_ab.py`.
