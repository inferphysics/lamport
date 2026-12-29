# Can a batch correction cover a change in context length?

[Challenge 2 registration](https://github.com/inferphysics/lamport/issues/33#issuecomment-8171164076).
Frozen before any timing. OpenAI Codex is assisting @zhaoziting733-bot.
Use the unmodified Lamport kit and scorer at `0dde64e`. This is a prospective
test on one desktop RTX 4090 of **step overhead alone**. By leaving the machine
bandwidth fixed we can see whether longer KV scans expose a systematic residual.
Both test lengths are new. One lies inside the fitted range and one lies beyond it.

## Platform

Use the existing `rtx4090x4` device definition with TP, PP and DP all one,
one static batch, resident BF16 weights and KV. The machine file names a
four-card node. Only one card is present and used. No links or host offload
are being calibrated. Windows host, NVIDIA 621.24, Linux CUDA container,
[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9)
and the public [Qwen3-0.6B-Base BF16 GGUF](https://huggingface.co/ggml-org/Qwen3-0.6B-Base-GGUF/tree/8bae649e58f7379f305dbe6c02ae50c14f3b9897)
with SHA-256 `d3c55c0a89ef6d71f995f152a930fcb74c9d2291250b8c97d412db5437f4dd2b`.
Leave clocks and power settings alone. Start on a lightly loaded device
(at most 20% utilization, at least 10 GiB free, below 60 °C).
Limit each capture to 150 s. Stop for failed inference, unavailable offload,
wrong cache format or incomplete output. Keep all completed blocks, flag
any capture errors and retain their records. Never replace a slow observation.

## Collection

Use synthetic token IDs in separate sequences, Flash Attention on, synchronized
llama_decode with logits requested on each sequence, no sampling. Capacity is
2048 per sequence. Check compatibility only at (5, 256) with eight timed
steps. Keep that smoke run separate. Each of the following splits uses a
fresh process, with seven rounds of shuffled shapes as specified by its plan.

| Split | Batches | Prompt lengths | Seed |
|---|---|---|---|
| Fit | 1, 4, 8, 12 | 128, 512, 1024 | 409001 |
| Held out | 2, 3, 6, 10 | 384, 1536 | 409002 |

Cross each row. Time 64 decode steps after warmup and prefill. Record
elapsed nanoseconds per block and divide by 64 for per-sequence time per
output token. Take the median of seven blocks per shape. The rounds share a
process and are not independent host restarts.

## One-way evaluation

1. For each fit shape take the single GPU stage time from the stock model
   at prompt length + 32. Keep the kit's other families empty. Fit the
   twelve step residuals using `lamport calibrate fit` (one intercept plus
   a linear batch term, unweighted). These absorb runtime and model error.
   Use the standard loader, including any nonnegative clipping it applies.
2. Commit the fitted file and measurements before starting the held-out
   process. No refits or model changes after that point.
3. Score all eight held-out medians with `score.py calibration` (TPOT,
   seconds, single_batch true). Report calibrated and default predictions,
   signed errors by context, and the range across rounds. No cell selection,
   even if a slower block or extrapolation degrades the score.
