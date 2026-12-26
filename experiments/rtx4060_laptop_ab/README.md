# Measured A/B on 1× RTX 4060 Laptop (8 GB): Lamport `--cpu-offload-gb 0.56` vs Vendor-Default Resident Serving

[Challenge 1](https://github.com/inferphysics/lamport/issues/32) · [Protocol](PROTOCOL.md) · [Machine file](machines/rtx4060-laptop-1-host.yaml) · [Primary A/B](ab-dp.json) · [Reversed A/B](ab-pd.json) · [Order Control](ab-dd.json) · [Telemetry](telemetry.csv)

**Headline finding:** At the 8 GB VRAM KV-capacity boundary (`Qwen3-0.6B-Base`
BF16, `C = 28`, `ctx = 2048`), Lamport's `realisable: true` plan chooses
`--cpu-offload-gb 0.56` (predicting `49.31 ms/tok` / `568 tok/s`) to fit all 28
KV caches in VRAM simultaneously. On real hardware (`vLLM 0.34.0+cu132` on
Windows x64), that plan delivers **`0.101×` the output throughput of the vendor
default** (`48` vs `478 tok/s`, 95% CI `[0.078, 0.123]`), with **`11.58×` worse
mean TPOT** (`465.4` vs `40.2 ms`) and **`8.85×` worse median TTFT**
(`8,286.5` vs `936.5 ms`). The reversed order (`PD`) reproduces the exact same
10× gap (`0.099×` inverted), and the default-vs-default order control (`DD`)
shows only a `1.1%` null restart difference (`0.989× [0.806, 1.193]`).

## Why this matters (two planner gaps exposed)

Unlike earlier single-GPU Challenge 1 entries where Lamport's plan differed from
the vendor baseline only by `--max-num-seqs 8` (a no-op at 8 clients), here the
two launches differ in a **real, non-trivial memory-placement mechanism**:

- **Vendor baseline (`baseline.vllm.json`)**:
  `--tensor-parallel-size 1 --max-model-len 2048 --dtype bfloat16 --kv-cache-dtype bfloat16`
  vLLM startup log reports `Available KV cache memory: 4.81 GiB`
  (`44,992 tokens`, **`21.97×`** max concurrency at 2,048 tokens). Under `C = 28`
  closed-loop clients, vLLM keeps all weights resident in GDDR6 and smoothly
  queues the ~6 excess clients.
- **Lamport plan (`plan.vllm.json`, `realisable: true`)**:
  `--tensor-parallel-size 1 --max-num-seqs 28 --max-model-len 2048 --dtype bfloat16 --kv-cache-dtype bfloat16 --cpu-offload-gb 0.56`
  vLLM enables **`UVAOffloader`** (`Total CPU offloaded parameters: 0.56`),
  raising `Available KV cache memory` by `+0.94 GiB` to `5.75 GiB`
  (`53,824 tokens`, **`26.28×`** max concurrency at 2,048 tokens).

Two concrete planner/cost-model findings emerge from the measurements:

1. **vLLM `UVAOffloader` effective bandwidth is ~9.4× slower than Lamport's PCIe
   streaming model.** Lamport prices `0.56 GiB` over PCIe Gen4 ×8 (`15.75 GB/s`)
   at `~35.6 ms/step` (predicting `49.31 ms/tok`). In practice, vLLM's
   `UVAOffloader` performs fine-grained zero-copy PCIe reads from pinned host
   memory inside CUDA kernels without double-buffered layer prefetch, yielding
   `465.4 ms/tok` (~1.3 GB/s effective bandwidth).
2. **Missing resident-plus-admission-queueing alternative.** Because Lamport
   enforces `C × L` KV residency as a hard constraint, exceeding 8 GB by ~0.5 GB
   triggers `--cpu-offload-gb` rather than evaluating resident weights at
   `C_active ≈ 22` with admission queueing for the remaining 6 clients — even
   though resident queueing beats static offloading by **10× on throughput** and
   **8.8× on median TTFT**.

## Measured results (all three pre-registered pairs)

All runs used `Qwen/Qwen3-0.6B-Base` (commit `da87bfb`, `model.safetensors`
SHA-256 `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`),
`C = 28`, `--prompt-tokens 1920 --output-tokens 128`, 28 warm-ups + 140 counted
requests per arm, seed `406028`, `--gpu-memory-utilization 0.80`,
`--enforce-eager`, `--attention-backend TRITON_ATTN`, `VLLM_USE_FLASHINFER_SAMPLER=0`,
on AC power with thermal cooldown (`<= 68 C`) before every launch. Every arm
completed **140/140 requests with 0 failed, 0 ended short, and 0 warnings**.

| Pair | Launch Order | Output tok/s (Default / Plan) | Plan / Default [95% CI] | Mean TPOT (D / P) | Median TTFT (D / P) | p99 TTFT (D / P) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Primary** ([ab-dp.json](ab-dp.json)) | DP | 478 / 48 | **0.101×** `[0.078, 0.123]` | 40.2 / 465.4 ms | 936.5 / 8,286.5 ms | 3,866.1 / 22,058.4 ms |
| **Reversed** ([ab-pd.json](ab-pd.json)) | PD | 483 / 48 | **0.099×** (`1 / 10.093`) | 39.8 / 468.1 ms | 944.4 / 8,215.1 ms | 3,868.5 / 22,543.9 ms |
| **Order Control** ([ab-dd.json](ab-dd.json)) | DD | 482 / 476 | **0.989×** `[0.806, 1.193]` (2nd/1st) | 39.9 / 40.4 ms | 952.7 / 980.3 ms | 3,869.8 / 3,874.4 ms |

Order-corrected geometric mean throughput ratio: `sqrt(0.101 / 10.093) = 0.100×`.

## Official scorer output (Primary `ab-dp.json`)

```text
$ python experiments/hackathon/score.py bench experiments/rtx4060_laptop_ab/ab-dp.json
output tokens/s, plan / default: 0.101 (95% CI 0.078-0.123), worse
tpot_mean_s, plan / default: 11.582 (worse)
ttft_p50_s, plan / default: 8.849 (worse)
Every honest result counts, including no difference or a loss.

leaderboard row (paste into your PR):
| 1 measured A/B | @lyjlcbhtq | 0.101x [0.08, 0.12] | Qwen3-0.6B-Base, concurrency 28, 1x RTX 4060 Laptop (8 GB) | <PR link> |
```

## Offline verification (CPU only)

```sh
python experiments/hackathon/score.py bench experiments/rtx4060_laptop_ab/ab-dp.json
python experiments/rtx4060_laptop_ab/replay.py
```

## Host & Engine Environment

- Host: ASUS TUF Gaming F15 FX507VV, Intel Core i7-13700H, 16 GB RAM, Windows x64
- GPU: `NVIDIA GeForce RTX 4060 Laptop GPU` (8,188 MiB VRAM, PCIe Gen4 ×8,
  driver `610.88`, CUDA UMD `13.3`; dense MMA peak `27.5 TFLOP/s` measured separately)
- Engine: `vLLM 0.34.0+cu132` (Windows community port, `torch 2.14.1+cu132`,
  `flashinfer-python 0.7.3`, `triton-windows 3.8.0.post29`, `quack-kernels 0.6.5`,
  exact dependency snapshot in [windows-cu132.txt](windows-cu132.txt))
- Pre-scored compatibility note: `xgrammar` (`tvm_ffi`) failed to load its DLL
  from a non-ASCII path; moving the isolated `.venv-vllm` to an ASCII path
  resolved startup before any scored measurement. A short C=2 (`57 -> 13` tokens)
  startup probe verified KV allocation and clean shutdown and is excluded from
  all scored files.

## AI-authorship disclosure

Prepared, executed, and documented with an AI coding assistant (Antigravity)
authorized by `@lyjlcbhtq`. The human account holder owns the hardware, fork,
commits, and submission.
