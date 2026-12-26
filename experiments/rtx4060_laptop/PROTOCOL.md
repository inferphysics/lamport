# Single-Card CUDA Decode Calibration Protocol — Pure-DRAM Batched Regime (RTX 4060 Laptop GPU)

Challenge 2 of the Lamport Hackathon. This protocol, split, hardware probe
sizes, thermal/AC-power gate, and estimator are fixed before collecting any
measurements for this dataset.

## Scope & Physical Regime

Target hardware: single laptop `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB GDDR6,
128-bit bus, 8001 MHz = 16 Gbps = 256 GB/s nominal, 24 SMs Ada SM89, 32 MiB L2
cache, PCIe Gen4 ×8, ASUS TUF Gaming F15 FX507VV, Windows x64, NVIDIA driver
`610.88`).

An earlier exploratory low-concurrency calibration (`C = 1..8`, `ISL = 128..1024`)
reached 1.65% median error because small-batch CUDA dispatch switches kernels
across `C = 1..8` and short contexts partially reside in the 32 MiB L2 cache.
This independent pre-registered study targets the **DRAM-streaming,
homogeneous batched-GEMM regime** (`C ∈ [8, 24]`, `ISL ∈ [512, 1536]`, total KV
`~450 MiB` to `~4.4 GiB`, strictly exceeding the 32 MiB L2 cache by >14×).

## Workload

- Model: `Qwen/Qwen3-0.6B-Base` (pinned commit `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`,
  `model.safetensors` SHA-256 `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`)
  converted to F16 GGUF via `llama.cpp b13708` (`qwen3-06b-f16.gguf`, SHA-256
  `ffca4270dcff1002e810c396bf0ee6aa45429098189368d7578754f0a0ba29cd`).
- Engine: Windows x64 CUDA 12.4 `llama.cpp b13708` (commit `237d04487`),
  `llama-batched-bench.exe -dev CUDA0 -ngl 99 -fa on -ctk f16 -ctv f16 -kvo
  -no-kvu -t 2 -tb 2 --poll 0 --poll-batch 0 -c 43008 -b 2048 -ub 512`.

| Split | Concurrent sequences (`npl`) | Prompt tokens per sequence (`npp`) | Decode steps (`ntg`) | Points |
| --- | --- | --- | ---: | ---: |
| Fit | 8, 16, 24 | 512, 1024, 1536 | 64 | 9 |
| Held out | 10, 12, 14, 18, 20 | 768, 1280 | 64 | 10 |

Both concurrency and prompt length are strictly disjoint between fit and
held-out sets. A 32-token warm-up prompt per batch warms up each process and is
excluded from both splits (preserved in raw CSVs). Run 8 paired blocks
alternating split order and rotating prompt/batch order within each split.

## Independent Hardware Probes & Fit

1. **Dense compute (`probe.py`)**: Inline-PTX FP16 & BF16 warp MMA (FP32
   accumulators, 4 warm-up + 11 timed CUDA-event samples per format, exact
   output verification).
2. **Pure-DRAM sequential read (`probe.py`)**: 128-bit coalesced reads of
   **144, 288, and 384 MiB** (4.5× to 12× the 32 MiB L2 cache, 4 warm-up + 11
   timed trials per size = 33 trials total, verified against CPU XOR reduction).
3. **Fit & Freeze**: Fit `rtx4060-laptop-1.calib.yaml` using `lamport calibrate
   fit` on `probe.json` + the 9 `fit.csv` points only. Freeze before scoring
   the 10 `heldout.csv` points with stock `score.py calibration`. Never retune
   on held-out data.
