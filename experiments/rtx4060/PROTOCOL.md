# Single-card decode protocol

Challenge 2, [Lamport 0669e4f](https://github.com/inferphysics/lamport/tree/0669e4f7314d15580b8a22752a2d0b7a4dae1a08).
This split and estimator are fixed before taking measurements. The target is the
time for one synchronous token step at low concurrency on a desktop RTX 4060.
A single dense model, one engine, one device and no arrivals during decode limit
the scope of the result.

The submitting account authorized OpenAI Codex to prepare and run this experiment.

## Workload

Use [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
converted by [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)
to F16 GGUF. Use the Windows x64 Vulkan build of the same version,
FP16 KV, flash attention on, all layers offloaded and independent prompts.
The [benchmark](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/tools/batched-bench/batched-bench.cpp#L122-L234)
uses synthetic IDs, synchronizes after prefill and issues one token per
sequence per synchronized step in its default generation loop.

| Split | Concurrent sequences | Prompt tokens per sequence | Steps | Points |
| --- | --- | --- | ---: | ---: |
| Fit | 1, 4, 8 | 128, 512, 1024 | 64 | 9 |
| Held out | 2, 3, 5, 6, 7 | 256, 768 | 64 | 10 |

Take each Cartesian product. Both concurrency and prompt length are unseen
in the second set. This tests interpolation within the training range.
A 32-token prompt at each concurrency warms up each process and stays out
of both sets. Any setup smoke test uses only the 32-token prompt.

Run eight paired blocks. Alternate which split runs first and rotate
the order of prompts and batch sizes within each split. Preserve every
completed block, including slow runs. Stop on decoding failure, missing
shapes or incorrect offload. Keep fit and test data in separate files.

Use the median across blocks of `t_tg / tg` seconds as TPOT for each point.
Each observation averages 64 full-batch steps. Dividing by concurrency as
well would give inverse aggregate throughput. Report median absolute
deviation (MAD) across blocks and each held-out point's signed error.

## Independent measurements and fit

* For dense compute, time FP16 and BF16 tensor instructions with FP32
  accumulation on this card. Record 11 CUDA event samples per format
  after warm-up. Use the fastest checked rate as an empirical peak.
  Sustained transformer efficiencies remain assumptions.
* Time sequential reads of 48, 96 and 192 MiB of non-constant data,
  11 trials of each after warm-up. Verify the reduction against a CPU
  result. Count only input bytes. Keep every trial for the kit's
  average read rate. Both probes run separately from inference.
* Use Lamport's device prediction with this bandwidth and no fitted
  host term as the baseline for the nine fit points. Estimate the
  intercept and slope of the residual against concurrency with
  `lamport calibrate fit`. No layer or collective fit is claimed.
* Freeze the resulting file before scoring the other ten points.
  Use the stock Challenge 2 scorer, report its calibrated and
  uncalibrated median absolute relative errors and account for any
  skipped points. Do not retune on these comparisons.
