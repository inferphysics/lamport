# Speculative decoding against published measurements (#271)

`validate.py` compares Lamport's speculative-decoding model with two published sets of measurements on H200, the hardware both sources used. It runs uncalibrated and on the shipped public vLLM calibration. Nothing is fitted to the published numbers.

```sh
uv run python experiments/speculative/validate.py > experiments/speculative/results.md
```

## Results

See [results.md](results.md).

| Check | Published | Lamport, uncalibrated | Lamport, public vLLM calibration |
|---|---|---|---|
| DeepSeek-V3 MTP, 3-token window, acceptance length 2.18 | 1.60× | 1.33× | 1.40× |
| DeepSeek-V3 MTP, 4-token window, acceptance length 2.44 | 1.61× | 1.41× | 1.49× |
| Llama 70B + Llama 3.2 1B draft, k = 10 | 3.55× | implied acceptance 0.787 | 0.780 |
| Llama 70B + Llama 3.2 3B draft, k = 10 | 3.16× | implied acceptance 0.817 | 0.807 |
| Llama 70B + Llama 3.1 8B draft, k = 10 | 2.63× | implied acceptance 0.853 | 0.841 |

**MTP, with acceptance published.** The source is [LMSYS, 17 July 2025](https://www.lmsys.org/blog/2025-07-17-mtp): DeepSeek-V3 on 16× H200 in SGLang, 2 concurrent requests per rank at 65,536 input tokens.
- A 3-token window with mean acceptance length 2.18 gave 81.5 vs 51 tok/s per rank.
- A 4-token window with 2.44 gave 82.0.
- We plan the same per-device load on 8× H200 (16 requests), with a constant per-position acceptance that reproduces each length.
- Lamport predicts 7–17% less speed-up than measured. Likely causes:
  - SGLang's attention data parallelism with 16-way EP, which we plan on 8 devices;
  - the per-position rates, of which only their mean length is published;
  - the uncalibrated draft-pass cost.

**Draft models, acceptance not published.** The source is [NVIDIA, 17 December 2024](https://developer.nvidia.com/blog/boost-llama-3-3-70b-inference-throughput-3x-with-nvidia-tensorrt-llm-speculative-decoding): Llama 3.3 70B, which has Llama 3.1 70B's architecture, on one H200, FP8, batch 1, draft length 10, in TensorRT-LLM.
- The post gives no acceptance rates, so this is a consistency check, not a validation.
- The acceptance each published speed-up implies in Lamport is plausible for Llama 3.2/3.1 drafts.
- It rises with the draft's size, as it must: a larger draft predicts better but costs more per pass.

**What this doesn't show.** Neither source publishes per-position acceptance with batch scaling, so the batch dependence of the speed-up is untested. The largest effect there is on MoE models, where verify tokens touch more experts. Measured `bench ab` runs with speculation on and off would close that gap.
