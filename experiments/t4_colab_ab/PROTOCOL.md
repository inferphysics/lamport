# Pre-registered protocol: NVIDIA Tesla T4 (`t4-fp16-1`) on Google Colab — Challenges 1 & 2

Written and committed **before** any Colab GPU timing was collected.
Author & submitter: `@nikhilcoder6769` (assisted by an AI coding agent, disclosed per `HACKATHON.md`).

## Target hardware & engine
- **Machine file:** `machines/t4-fp16-1.yaml` (single `NVIDIA Tesla T4`, 15.6 GiB GDDR6, Turing `sm_75`).
- **Engine:** `vLLM` (FP16 weights & KV via `--dtype half`, since `sm_75` has no native `bfloat16` Tensor Cores).
- **Models (both ungated and already in `models/`):**
  - Primary model: `qwen3-0.6b-base` (`Qwen/Qwen3-0.6B-Base`, FP16)
  - Cross-model held-out check: `smollm3-3b` (`HuggingFaceTB/SmolLM3-3B`, FP16)

## Challenge 2 — Calibrate `t4-fp16-1` (`₹40,000` pool)
Strictly disjoint split fixed before measurement:
- **Fit set (`fit.yaml`, 9 configs on `qwen3-0.6b-base`):**
  `concurrency ∈ {1, 4, 8}` × `isl ∈ {128, 512, 1024}`, `osl = 64` (2 warm-up + 5 timed streaming requests per config; median TPOT computed from SSE token timestamps).
- **Held-out in-model set (`heldout.yaml`, 10 configs on `qwen3-0.6b-base`):**
  `concurrency ∈ {2, 3, 5, 6, 7}` × `isl ∈ {256, 768}`, `osl = 64` (disjoint batches **and** disjoint prompt lengths; never seen by the fitter).
- **Held-out cross-model set (`crossmodel.yaml`, 6 configs on `smollm3-3b`):**
  `concurrency ∈ {1, 4, 8}` × `isl ∈ {256, 768}`, `osl = 64` (never seen by the fitter).
- **Fitting rule (frozen):**
  `lamport calibrate public fit.yaml --machine t4-fp16-1 --engine vllm --params bw,c0 -o t4-fp16-1.vllm.calib.yaml`
  (`hop` omitted because `t4-fp16-1` has `device_count: 1`).
- **Scorer:**
  `python experiments/hackathon/score.py calibration t4-fp16-1.vllm.calib.yaml heldout.yaml`
- Every timed and warm-up row is saved in `raw_fit.csv`, `raw_heldout.csv`, and `raw_crossmodel.csv`; no point is dropped unless vLLM OOMs or errors (which will be reported explicitly).

## Challenge 1 — Measured A/B in both launch orders (`₹2,00,000` pool)
- Generate plan on `t4-fp16-1` using the **frozen** `t4-fp16-1.vllm.calib.yaml` (fitted only on `fit.yaml`):
  `lamport plan --model models/qwen3-0.6b-base --machine machines/t4-fp16-1.yaml --concurrency 8 --context 1024 --weights fp16 --kv fp16 --engine vllm --calibration t4-fp16-1.vllm.calib.yaml -o plan.json`
- Compare `plan.vllm.json` against default single-GPU vLLM flags (`baseline.vllm.json`: `vllm serve Qwen/Qwen3-0.6B-Base --dtype half --max-model-len 1024`) with **`lamport bench ab`** in **both launch orders**:
  1. Forward pair (`ab.json`): `baseline → plan`
  2. Reversed pair (`reverse.json`): `plan → baseline`
- **Workload:** fixed `--prompt-tokens 512 --output-tokens 128 --concurrency 8 --requests 40 --seed 42`.
- **Scorer:**
  `python experiments/hackathon/score.py bench ab.json` and `python experiments/hackathon/score.py bench reverse.json`.
- Honest results count in full (including no difference, reversed-order drift, or a measured loss).

## Integrity rules
- Zero tuning to `heldout.yaml`, `crossmodel.yaml`, or A/B outputs.
- Full environment (`nvidia-smi`, driver, CUDA, PyTorch, vLLM, Python, Lamport commit SHA) recorded in `env.json`.
- All commands reproducible by clicking **Open in Colab** on `lamport_t4_ch1_ch2.ipynb`.
