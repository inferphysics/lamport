# Decode calibration for an NVIDIA GeForce RTX 4060 Laptop GPU

[Protocol](PROTOCOL.md) · [Fit measurements](fit.csv) · [Held-out measurements](heldout.csv) · [Independent GPU probes](probe.json) · [Telemetry](telemetry.csv)

One `Qwen3-0.6B-Base` model, one laptop GPU (`NVIDIA GeForce RTX 4060 Laptop GPU`,
8 GB GDDR6, 128-bit @ 8001 MHz = 256 GB/s nominal, 24 SMs Ada Lovelace SM89,
Windows x64, driver `610.88`), and synchronous `llama.cpp b13708` CUDA 12.4
batches in the pure-DRAM batched regime (`C ∈ [8, 24]`, `ISL ∈ [512, 1536]`).

## Held-out results

Fitting on the nine training points (`C ∈ {8, 16, 24} × ISL ∈ {512, 1024, 1536}`)
and independent pure-DRAM hardware probes (`144, 288, 384 MiB` — 4.5× to 12× the
32 MiB L2 cache) reduced median absolute relative error on the ten unseen
held-out configurations (`C ∈ {10, 12, 14, 18, 20} × ISL ∈ {768, 1280}`) from
**31.8% to 0.9%** (`0.91%`). The scorer skipped none.

| Batch | Prompt | Measured (ms) | MAD (ms) | Uncalibrated (ms) | Calibrated (ms) | Signed Error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 768 | 12.9651 | 0.1032 | 8.9306 | 13.0519 | +0.67% |
| 12 | 768 | 14.0976 | 0.1381 | 9.6574 | 14.4690 | +2.63% |
| 14 | 768 | 15.7482 | 0.0703 | 10.3842 | 15.8860 | +0.88% |
| 18 | 768 | 18.8779 | 0.2636 | 11.8378 | 18.7202 | -0.84% |
| 20 | 768 | 20.2226 | 0.2940 | 12.5646 | 20.1372 | -0.42% |
| 10 | 1280 | 15.9714 | 0.1797 | 11.2244 | 15.5968 | -2.35% |
| 12 | 1280 | 17.5085 | 0.2041 | 12.4099 | 17.5228 | +0.08% |
| 14 | 1280 | 19.6452 | 0.1282 | 13.5955 | 19.4489 | -1.00% |
| 18 | 1280 | 23.5253 | 0.1278 | 15.9666 | 23.3010 | -0.95% |
| 20 | 1280 | 25.5949 | 0.1425 | 17.1522 | 25.2270 | -1.44% |

All ten held-out points improve sharply over the uncalibrated baseline, with a
worst-case error of `+2.63%`. Fitted parameters:
- `tier_read_bytes_per_s.gddr`: `230.74 GB/s` (33 verified trials, 90.1% of 256 GB/s nominal)
- `c0_s`: `0.660 ms` (`n = 9`)
- `c1_s`: `0.311 ms/seq` (`n = 9`)

Leave-one-block-out sensitivity (`python experiments/rtx4060_laptop/sensitivity.py`,
omitting the same block from both splits and refitting eight times) spans
**0.731% to 1.124%**.

## Replay on a CPU

From the repository root with the Lamport development environment active:

```sh
python experiments/rtx4060_laptop/replay.py fit results/rtx4060_laptop
lamport calibrate fit results/rtx4060_laptop/measurements.yaml -o results/rtx4060_laptop/rtx4060-laptop-1.calib.yaml
python experiments/rtx4060_laptop/replay.py heldout results/rtx4060_laptop
python experiments/hackathon/score.py calibration results/rtx4060_laptop/rtx4060-laptop-1.calib.yaml results/rtx4060_laptop/heldout.yaml
python -m pytest -q experiments/rtx4060_laptop/test_replay.py
python experiments/rtx4060_laptop/sensitivity.py
```

To score the committed files directly:

```sh
python experiments/hackathon/score.py calibration experiments/rtx4060_laptop/rtx4060-laptop-1.calib.yaml experiments/rtx4060_laptop/heldout.yaml
```

## Measurements & Environment

Collected on 2026-12-25 UTC on AC power (enforced via `Win32_Battery` guard in
both `probe.py` and `collect.py`) on an ASUS TUF Gaming F15 FX507VV
(`Intel Core i7-13700H`, 16 GB RAM, `NVIDIA GeForce RTX 4060 Laptop GPU`,
8,188 MiB visible VRAM, NVIDIA driver `610.88`, CUDA UMD `13.3`) using
Windows x64 CUDA 12.4 `llama.cpp b13708` (commit `237d04487`), Python 3.12.10,
and NumPy 2.3.5.

| Input | SHA-256 |
| --- | --- |
| `llama-b13708-bin-win-cuda-12.4-x64.zip` | `d35637db6340d34be9f3ffaf90dc3e25a13dd7470b61faa920fb0c603b5ebefa` |
| `cudart-llama-bin-win-cuda-12.4-x64.zip` | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` |
| `Qwen/Qwen3-0.6B-Base` `model.safetensors` (`da87bfb`) | `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba` |
| `qwen3-06b-f16.gguf` (converted with `b13708`) | `ffca4270dcff1002e810c396bf0ee6aa45429098189368d7578754f0a0ba29cd` |

## AI-authorship disclosure

Prepared, executed, and documented with an AI coding assistant (Antigravity)
authorized by `@lyjlcbhtq`. The human account holder owns the hardware, fork,
commits, and submission.
