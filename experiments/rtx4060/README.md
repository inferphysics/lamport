# Decode calibration for a desktop RTX 4060

[Protocol](PROTOCOL.md) · [Fit measurements](fit.csv) · [Held-out measurements](heldout.csv) · [Independent GPU probes](probe.json)

One Qwen3-0.6B-Base model, one card and synchronous llama.cpp batches.
This experiment targets steps between tokens. It does not measure user-visible
latency, prompt scheduling, text generation quality or other serving engines.

## Held-out results

The [frozen fit](https://github.com/a88132100/lamport/commit/87a4ae5f5d4c9b840dcdad5f97fa78d2ba7713c4)
reduced median absolute relative error from **19.2% to 1.1%** across the
ten configurations. The scorer skipped none. All times below are
milliseconds per step. Error is predicted time divided by measured
time, minus one.

| Batch | Prompt | Measured | MAD | Baseline | Calibrated | Error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 256 | 6.1709 | 0.0194 | 5.2756 | 6.1487 | -0.36% |
| 3 | 256 | 6.4864 | 0.0096 | 5.4020 | 6.5338 | +0.73% |
| 5 | 256 | 7.0974 | 0.0066 | 5.6549 | 7.3040 | +2.91% |
| 6 | 256 | 7.2962 | 0.0119 | 5.7813 | 7.6891 | +5.38% |
| 7 | 256 | 8.0437 | 0.0113 | 5.9078 | 8.0742 | +0.38% |
| 2 | 768 | 6.6364 | 0.0213 | 5.7073 | 6.6213 | -0.23% |
| 3 | 768 | 7.1891 | 0.0162 | 6.0497 | 7.2428 | +0.75% |
| 5 | 768 | 8.3570 | 0.0154 | 6.7343 | 8.4857 | +1.54% |
| 6 | 768 | 8.7376 | 0.0147 | 7.0766 | 9.1071 | +4.23% |
| 7 | 768 | 10.3726 | 0.0168 | 7.4189 | 9.7286 | -6.21% |

All ten improve over the baseline. At batch 7 the fit is close for
a 256-token prompt and underestimates by 6.21% for 768 tokens. A single
linear overhead term cannot capture all shape effects. The fitted
intercept is 0.441 ms and the slope is 0.252 ms per sequence.

As an additional stability check, `python experiments/rtx4060/sensitivity.py`
drops the same block from both splits and refits eight times, holding the
independent GPU probes fixed. The resulting median absolute errors span
1.097% to 1.216%. This range describes sensitivity to one block within
this session. Transfer to other cards remains untested.

## Replay on a CPU

From the repository root with the Lamport development environment active, use
an empty directory. The first two commands only need the fit split, the
hardware probe and the machine and model files.

```sh
python experiments/rtx4060/replay.py fit results/rtx4060
lamport calibrate fit results/rtx4060/measurements.yaml -o results/rtx4060/rtx4060-1.calib.yaml
python experiments/rtx4060/replay.py heldout results/rtx4060
python experiments/hackathon/score.py calibration results/rtx4060/rtx4060-1.calib.yaml results/rtx4060/heldout.yaml
python -m pytest -q experiments/rtx4060/test_replay.py
```

The last script checks the split, TPOT units and fitted coefficients.
To score the submitted files directly, substitute `experiments/rtx4060`
for `results/rtx4060` in the scorer command.

## Measurements

Collected on 2026-12-17 UTC with the Windows x64 Vulkan build of
[llama.cpp b13368](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf),
a desktop GeForce RTX 4060, NVIDIA driver 610.88, Python 3.13.3 and NumPy 2.5.5.
The [split](https://github.com/a88132100/lamport/commit/18f46ebe76beb54b2ebb7f31b84b43c9d5c45590)
was committed before collecting any samples.

[probe.py](probe.py) JITs two small kernels with the CUDA driver. CUDA events
on the same stream bracket one kernel at a time. The first four launches
warm up each variant. The 11 subsequent times per variant are in milliseconds.
The last output is checked in full against the expected result.

* Eight independent chains of [dense warp MMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)
  use all ones and FP32 accumulators. Each launch has 192 blocks × 4 warps ×
  2,048 iterations × 8 instructions × (2 × 16 × 8 × 16) FLOPs.
  The fastest FP16 and BF16 samples give 30.002 and 29.997 TFLOP/s.
  These are empirical lower bounds on peak for the two data types.
* The read kernel uses 128-bit coalesced loads and a 768 KiB output checked
  against a CPU XOR reduction. It reads pseudo-random uint32 data, 11 runs
  per input size. Input copies and verification are outside the timer.
  The mean of all 33 input rates is 248.46 GB/s. The kit's interval treats
  these runs as independent even though they share a session and differ in size.

[collect.py](collect.py) checks the engine's log on every invocation.
All 29 layers are offloaded. The log also reports a 296.75 MiB CPU-mapped
model buffer. KV uses 1,568 MiB on Vulkan0. The GGUF has 197 F16 tensors and
113 F32 vectors. The loader warns that it marks token 128247 as a control
token. This benchmark supplies integer IDs directly and never tokenizes text.

The first 32-token prompt for each batch warms up the process. All 64-step
rows, including warm-ups, are transcribed from the benchmark JSONL.
`block` is the collection order. Constant settings are checked in code.
The benchmark's printed `t_tg` includes the step synchronizations and excludes
prefill. The prefill measurements include some slow starts. One busy-device
check between the halves of block 2 required resuming the second half.
No completed shape was removed or repeated.

For each point take the median of eight block means. Use the same plan
and context midpoint as `public.Predictor` with FP16 weights and KV.
`public._plan` uses BF16 for activations, a 16-bit proxy. The bandwidth-only
prediction's single stage excludes `t_cpu` and retains the default per-layer
cost. The residual fit can absorb effects such as launch overhead and
departures from the bandwidth model. Its intercept and slope do not
isolate CPU work. No change to any shared calibration or scoring code is needed.

## Repeat data collection

To reproduce the engine input, put `config.json`, `merges.txt`, `vocab.json`,
`tokenizer.json`, `tokenizer_config.json` and `model.safetensors` from
[the pinned snapshot](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
in a directory named `la-model`. No repository Python files are needed.
Use the b13368 checkout's own `gguf-py` and converter in a separate environment.
Conversion used Python 3.13.3, torch 2.11.0+cpu, transformers 4.57.6,
safetensors 0.8.0 and NumPy 2.2.6.

```sh
python llama.cpp/convert_hf_to_gguf.py la-model --model-name Qwen3-0.6B-Base --outtype f16 --outfile qwen3-06b-f16.gguf
```

| Input | SHA-256 |
| --- | --- |
| [Windows x64 Vulkan archive](https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-win-vulkan-x64.zip) | `77549767d85ad0fa04d8c5823394baad7b24ee032e2f444b065c65d51e125a07` |
| model.safetensors | `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba` |
| qwen3-06b-f16.gguf | `656a1542265095cfdf639fc351e886f1376155de4cb8c76ffdb6b0d3d34a897e` |

Return to the Lamport environment. Use fresh output paths outside the
checkout. Run the probe separately from inference. In a Windows terminal
that preserves UTF-8 output, assuming the engine and GGUF are alongside the
checkout, run the following from its root.

```sh
python experiments/rtx4060/probe.py > ../probe.json
python experiments/rtx4060/collect.py ../la-vulkan/llama-batched-bench.exe ../qwen3-06b-f16.gguf ../la-results 1
```

Repeat the second command with the final argument increasing from 2 through
8. If a device check interrupts a block, the same number resumes it by
skipping an already validated half. The collector guards the exact model
digest, card, driver, offload log, grid and token counts. It runs two CPU
threads and allocates about 3 GiB on the card. Recheck the environment
and measurements before using a different driver or model. The scorer
needs neither the GPU nor the converter.
