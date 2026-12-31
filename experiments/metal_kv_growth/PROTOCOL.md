# One more token, one more allocation?

[Challenge 2 registration](https://github.com/inferphysics/lamport/issues/33#issuecomment-8258082220).
Base `6cfd0770dfc9e1bd0dffc0bd10cce108084fd3c5`. This fixes the split,
collection order, estimator and controls **before timing**. My Challenge 1
experiment uses the same Apple M5 Ultra and checkpoint, vLLM with a paged
cache and different workloads. No timing, fitted parameter or raw file from
it will enter this study. OpenAI Codex is doing this work with @yonabeya's
authorisation.

## Question

MLX-LM's [KVCache](https://github.com/ml-explore/mlx-lm/blob/4cfc6478473b0668ede3eb0cc93f2a9181a15052/mlx_lm/models/cache.py#L339-L369)
allocates room in 256-token increments. When a new token exceeds capacity
it concatenates the old buffers with fresh storage. Qwen3 [calls this once
per layer](https://github.com/ml-explore/mlx-lm/blob/4cfc6478473b0668ede3eb0cc93f2a9181a15052/mlx_lm/models/qwen3.py#L85-L99).
Lamport estimates a step at the midpoint of a decode window. Two windows
one token apart have very similar mean context, but only one might grow
the cache. Does a single batch-overhead fit transfer to both? Can a good
mean hide a slow individual token?

## Scored workloads

One Apple M5 Ultra GPU, macOS, system Metal, MLX 0.32.5 and MLX-LM
`4cfc6478473b0668ede3eb0cc93f2a9181a15052`. One resident
[Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
in BF16, unquantised BF16 KV, TP 1. Synchronous, lockstep batches,
no HTTP traffic or continuous arrivals. Batch sizes 11 to 15 occupy
the last three-pass range of the [wide matrix-vector dispatch rule](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/matmul.cpp#L1443-L1466)
for eligible aligned BF16 projections. This is a reason to choose the range.
It is not a kernel trace. Attention and other operations can have distinct
thresholds.

For a capacity boundary T, begin with L live tokens per sequence and time
64 additional single-token steps. Both positions are scored equally.

* W (within) starts at L = T − 64 and ends exactly at capacity T.
* X (cross) starts at L = T − 63 and ends at T + 1. It should grow from T
  to T + 256 on the final step.

| Split | Batch sizes | T per sequence | Positions | Points |
|:--|:--|:--|:--|--:|
| Fit | 11, 15 | 512, 1,024, 1,536 | W, X | 12 |
| Test | 12, 13, 14 | 768, 1,280 | W, X | 12 |

Use the full Cartesian products. Both the batch sizes and the prompt
lengths change between splits. This is interpolation on one device and one
model. Do not drop crossings, even if their errors are large.

## Independent allocation control

At every test batch and T add R (reserve) with **the same input as X**.
After warm-up, extend all key and value buffers from T to T + 256 outside
the timer. Preserve the live values and offsets, force evaluation and then
time the same loop. Verify the resulting capacity at every layer.
R deliberately moves work outside the measured window. It cannot be used
to claim an end-to-end speedup. Keep it out of both fit and official score.

I expect X to have a slower last step than W and R. Compare X−R for the last
step, the average of the previous 63 and the full-window average. Repeat
for X−W. Take differences within each batch/boundary/block, then show the
median over blocks for each of six pairs. Report output ID fingerprint
agreement for X and R. X and W have different inputs.

## Capture and blocking

1. Repeat [#371's suite](../m4_pro_bf16/) on this GPU from scratch. Keep
   all three process orders, four warm-ups and 21 samples per case per
   process. Use its profile reducer for the machine and Metal's recommended
   working set for capacity. The machine uses the reducer's 512 MiB read.
   Use all 63 measured reads at each of 128, 256 and 512 MiB for the kit
   bandwidth. Supply actual input bytes and elapsed seconds.
2. Twelve blocks per split, each in a fresh process. Each block has six
   batch/boundary pairs. Cycle the order `0 1 5 2 4 3` by adding the block
   index modulo six to the lexicographically sorted pair indices. Thus
   each pair occupies each position twice. Within each pair, alternate
   WX/XW in training and cycle all six permutations of WXR in test. Shift
   the permutation by the pair index. A pair is adjacent within a block.
3. Start each process with an off-grid warm-up (batch 1, 128 prompt
   tokens, 16 greedy steps). Every cell has a fresh
   KV cache. Construct fixed-seed random token IDs. Use the same prefix for
   W and X. Prefill to L − 8, then run eight untimed greedy decode steps.
   Exclude prefill and all warm-up from every endpoint. Continue through
   EOS to measure a fixed amount of work.
4. Time each forward pass, argmax and synchronization with a monotonic
   nanosecond clock. Synchronize on the selected token before the next
   call. Run all layers and the full vocabulary projection. Record the
   individual intervals, input and output fingerprints, batch, length,
   cache capacity and host-level swap counts. No generated text or model
   weights in the archive.
5. Retain every valid block. Retry only for operational failure such as an
   invalid count, capacity, dtype, process error or incomplete capture. Log
   any such failures. No exclusion based on timings or residuals. Pause
   before starting the next process if less than 30% free is reported by
   `memory_pressure -Q`. A resumed block uses the same inputs and order.

## Fit once

Use the median of the twelve block means at each point. Each block mean
is total elapsed nanoseconds for 64 synchronous steps divided by 64. Use
`metric: tpot`, `statistic: median`, `single_batch: true`, ISL L and OSL 64.
Use the same rule in training and test.

Run `lamport calibrate kit`. Following [#356](https://github.com/inferphysics/lamport/pull/356),
use the bandwidth-only calibration to predict device time (one stage)
at L + 32. Fit the kit's batch overhead (`c0` and `c1`) from measured
minus device time with `lamport calibrate fit`. Preserve the stock solver
and any constraints it applies. No cache-growth coefficient or per-batch
correction. The kit suggests 3–5 fit batches. We use the two ends of the
dispatch interval, with six length/position combinations at each end.
This leaves all three interior batches unseen and cannot test curvature
in training. Use the same sole LPDDR tier rule as
[#285](https://github.com/inferphysics/lamport/pull/285), preserving mixed
tiers. Leave `experiments/hackathon/score.py` unchanged.

Publish the training data, calibration and predictions for **every** test
point before collecting test timings. Run the official scorer once the
data are complete. Report its median absolute relative error, the full
signed residual table and worst point. Show W and X separately as diagnostics
and, after scoring, repeat with index b removed from both fit and test
for each b = 0…11. Refit the two overheads each time with unchanged
microbenchmarks to assess sensitivity. These fits are diagnostic only.
Retain the frozen fit for the official result.
