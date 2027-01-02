# Can one step correction cross a CUDA kernel boundary?

[Challenge 2 registration](https://github.com/inferphysics/lamport/issues/33#issuecomment-8139248771) · [Lamport base](https://github.com/inferphysics/lamport/tree/1198ddefbe1135c75baa8cd9220eac2bf94471db)

For a resident 3B model, can a measured memory rate and a linear correction in batch size predict decode time at unseen batch sizes and prompt lengths? How does the prediction fare at 16 sequences, where a different matrix kernel is eligible, compared with 32, the same distance outside the training range?

The [CUDA MMF predicate](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/mmf.cu#L138-L194) rejects ordinary projections above 16 columns. The [dispatcher](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/mmf.cuh#L654-L738) specializes up to 16. SmolLM3 has dense projections and no routed experts. Eligibility alone cannot tell us which kernel ran or establish causation. I have fixed this split before timing the model or the bandwidth probe.

## Inputs

- One desktop RTX 4090 on Windows x64, NVIDIA 616.92. Leave clocks, power and driver unchanged. The [single-device file](../../machines/rtx4090-1.yaml) uses the dense figures in [NVIDIA Ada, Appendix A](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=30). It drops the four-card profile's links and host tier and includes F16 KV for this engine. TP, PP and DP are one.
- [SmolLM3-3B](../../models/README.md#smollm3), [ggml-org F16](https://huggingface.co/ggml-org/SmolLM3-3B-GGUF/blob/4965cb60b150737b68a0408c36aeefb65078f894/SmolLM3-f16.gguf). Check SHA-256 `8e6ad54cf7426bd8318df06597357deef1bd758e27fbed2ed87ef39ed96e6f74`. The v3 header lists 253 F16 matrices and 73 F32 vectors, 3,075,098,624 elements in total. The [loader](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/models/smollm3.cpp#L3-L14) omits rotary embeddings every fourth layer. Lamport approximates all weights as two bytes and uses BF16 activation accounting.
- [llama.cpp b13708](https://github.com/ggml-org/llama.cpp/releases/tag/b13708), Windows x64 CUDA 12.4. Verify both release archives before use. `llama-b13708-bin-win-cuda-12.4-x64.zip` has SHA-256 `d35637db6340d34be9f3ffaf90dc3e25a13dd7470b61faa920fb0c603b5ebefa`. Its runtime `cudart-llama-bin-win-cuda-12.4-x64.zip` has SHA-256 `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`. Use only the supplied batched benchmark and its runtime libraries. Inputs are generated token IDs.
- One compatibility run at 3 sequences and 256 input tokens, outside all splits. Verify allocation, offload, timing fields and log checks. Retain diagnostic attempts, including failures. No result from this run enters any fit, decision on grids or score.

## Measurement

Run `lamport calibrate kit machines/rtx4090-1.yaml`. Measure only the resident GDDR read rate and synchronous steps. Leave the layer and collective sections empty. The separate bandwidth experiment reuses the [checked stream kernel](../rtx5070ti_laptop/probe.py) from #393. Use CUDA events, 512 blocks of 128 threads, four 16-byte loads per lane per trip and 384, 512 and 768 MiB inputs. Even 384 MiB exceeds five times this GPU's 72 MiB L2. For every size run four warm-ups followed by eleven observations. Check every output, byte count and both guard regions. Include all 33 timed readings in the fitter's mean of bytes per second. These rates include kernel bookkeeping.

For each row below, cross every batch with every prompt. A process handles one block. The GPU runs one process at a time. Test and boundary shapes share a process and are kept separate in reporting.

| Split | Batch sizes | Input tokens per sequence | Shapes | Blocks |
| --- | --- | --- | ---: | ---: |
| Fit | 18, 24, 30 | 384, 896, 1408 | 9 | 9 |
| Test | 20, 22, 26, 28 | 640, 1152 | 8 | 12 |
| Boundary | 16, 32 | 640, 1152 | 4 | 12 |

Use the sorted batch list per process, including both boundaries in evaluation. In block `k` starting at zero, rotate batches left by `k % batches` and prompts by `k // batches` positions. Each shape visits each position exactly once in its session. Prepend a 32-token warm-up prompt at each batch size. Keep those rows but exclude them from all scores. The binary also [warms up internally](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/batched-bench/batched-bench.cpp#L100-L113).

Use 1,536 KV slots **per sequence** in every process. The [benchmark](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/batched-bench/batched-bench.cpp#L55-L60) sets the number of sequence slots to the largest batch and [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-context.cpp#L464-L480) pads separate capacities to multiples of 256. Pass `-c 46080` for fit and `-c 49152` for evaluation. The [active KV length](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-kv-cache.cpp#L1451-L1464) also rounds up to a multiple of 256. All prompts start 128 tokens below such a boundary. The 128 steps after each prompt stay in a single padded length bucket. The Lamport predictor uses the actual mean context approximation, without rounding it to that bucket.

Run `llama-batched-bench` with CUDA0, all layers offloaded, Flash Attention on, F16 K and V, no unified KV, no shared prompts and synchronized parallel generation. Use two threads for both phases, zero polling, batch 2048 and microbatch 512. Time all [128 decode iterations](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/tools/batched-bench/batched-bench.cpp#L177-L233) together. Each iteration advances every sequence by one token. Divide elapsed generation seconds by 128, without dividing by concurrency. Exclude prefill, HTTP, queueing and sampling. This follows [the earlier CUDA experiment](../rtx4060_laptop/PROTOCOL.md) with a different model and an explicit cutoff check.

Check device, memory, load and temperature before launch. Do not start a block until the GPU has at least 16 GiB free, utilization at most 10% and temperature at most 60 °C. Preserve pre/post readings. Stop on a failed integrity, device, offload, log or timing consistency check. Fix collection errors transparently and preserve the attempted block. Do not discard an otherwise valid row for being slow. Do not adjust the machine or close another application to control variance.

## Freeze and score

1. Use the median across blocks for each shape. At the mean context `prompt + 128/2`, take the single stage time with the bandwidth-only calibration as predicted device time. Apply the stock `lamport calibrate fit` to the 33 bandwidth readings and the nine pairs of predicted and measured step times. The intercept and batch slope absorb backend overhead and model error. Report any clamping at load.
2. Commit the training observations, kit input, calibration and file digests before launching evaluation. Do not refit, change shapes or select a session by its results.
3. Score all eight test medians using the stock `score.py calibration`, metric `tpot`, `single_batch: true`. Report both raw and calibrated errors per shape, median absolute deviation of the timings, worst error, all four boundary medians separately and the combined 12-point result. Refit dropping one training block at a time and rescore dropping one evaluation block at a time as sensitivity checks. Neither replaces the frozen score.

The study tests interpolation and two neighboring batch sizes on one machine. It cannot establish server performance, generalization to another model or an optimal GPU setting.
