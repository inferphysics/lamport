# A 64-step average can hide a 29–50 ms delay

**Challenge 2** · Apple M5 Ultra 80-core · Qwen3-0.6B-Base BF16 · MLX-LM · TP 1

The [Challenge 5 hardware check](HARDWARE.md) uses the same machine file
and a separate native Metal program. No numbers from that check enter the
cache-growth fit. The [short streaming experiment](STREAMING.md) uses
those native reads and new runs. With no cache growth, the choice of
when to read tokens changes both timings and calibration error.

The stock calibration cuts median absolute relative error from **31.94% to
6.94%** on 12 unseen windows. Its worst error is **40.02%**. It also misses a
cost that matters if a user is waiting for the next token. Moving one
256-token cache extension per layer outside the window changes the last
step by **29–50 ms** (six paired medians). The mean step cost changes by
less than 1 ms in each of these paired summaries.

[Protocol before timing](https://github.com/yonabeya/lamport/blob/d9234d56db8b5038e8071e0a64986512a3f328da/experiments/metal_kv_growth/PROTOCOL.md)
· [Training data](https://github.com/yonabeya/lamport/tree/6824c1445f38252a97c2dbb08aebe0309663ac24/experiments/metal_kv_growth/fit)
· [Frozen predictions before testing](https://github.com/yonabeya/lamport/blob/9c3a5e593de45b0405c8011ffcea0c05ee3e636b/experiments/metal_kv_growth/frozen/predictions.json)
· [Held-out traces](https://github.com/yonabeya/lamport/tree/f9a318c89fb67a91057764311bb84ba2747918fc/experiments/metal_kv_growth/test)
· [Replay and capture commands](RUN.md)

## The intervention

Each letter is a fresh cache. All start with a common prompt prefix,
eight warm decode steps and a synchronized first token. Given boundary
T, time 64 greedy forward passes with the full vocabulary head. `X` and
`R` have identical inputs. `W` prefills one fewer token.

| Arm | Live tokens at start | Buffer capacity per layer | Scored |
|:--|--:|:--|:--|
| W, within | T − 64 | T throughout | Yes |
| X, cross | T − 63 | T through step 63, then T + 256 | Yes |
| R, reserve | T − 63 | Extended to T + 256 **before** step 1 | No |

On the last step of X, MLX-LM's [KVCache](https://github.com/ml-explore/mlx-lm/blob/4cfc6478473b0668ede3eb0cc93f2a9181a15052/mlx_lm/models/cache.py#L339-L369)
concatenates a zero block onto both buffers in each of 28 layers.
For batch B, the old key and value tensors together hold
`B × T × 28 layers × 2 tensors × 8 heads × 128 × 2 bytes`. See
[config](../../models/qwen3-0.6b-base/config.json) and [shape checks](growth_capture.py).
That is about 2.06 GB at B=14 and T=1,280. It is a logical buffer size,
not a measurement of DRAM traffic. R moves concatenation outside the
timer and changes the layout during the first 63 steps. Its cost still
has to be paid somewhere. This comparison cannot establish an end-to-end
speedup or separate allocator, copy and dispatch time.

### Within-block contrasts

Subtract **within** each process, then take the median of 12 differences
per row. Entries are milliseconds. The first column of each triple is the
mean of steps 1–63, the middle column is step 64, and the last column is
the mean of all 64. Separate medians need not add up.

| B | T | X−R first 63 | X−R last | X−R all | X−W first 63 | X−W last | X−W all |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 12 | 768 | +0.062 | +28.723 | +0.469 | +0.028 | +29.261 | +0.455 |
| 12 | 1280 | −0.072 | +39.855 | +0.573 | −0.393 | +40.450 | +0.247 |
| 13 | 768 | +0.213 | +29.360 | +0.680 | +0.025 | +28.689 | +0.522 |
| 13 | 1280 | −0.023 | +43.243 | +0.719 | −1.160 | +43.814 | −0.502 |
| 14 | 768 | +0.036 | +32.889 | +0.509 | −0.131 | +32.904 | +0.343 |
| 14 | 1280 | +0.044 | +49.957 | +0.859 | +0.159 | +49.745 | +0.882 |

All 72 X/R pairs matched on token IDs (first token and 64 selections).
X had the slower last step in 72/72 comparisons with R and 72/72 with W.
Its **window** was slower in 52/72 comparisons with R and 47/72 with W.
The negative X−W window difference at B=13, T=1,280 is retained. Test
blocks contain all six arm orders twice at each pair. The 72 comparisons
share 12 processes. They should not be interpreted as 72 independent trials.

A descriptive check after scoring found that the last step was the slowest
of the 64 in all 72 X traces, but only once in 72 W and once in 72 R.
For X it ranged from 28.23 to 63.26 ms. A midpoint prediction of a mean
step is not a bound on inter-token delays.

## Calibration

The [machine](../../machines/m5-ultra-80.yaml) uses new runs of the
[M4 Pro suite](../m4_pro_bf16/). Its three restart medians for the 512 MiB
read yield 694.9 GB/s after reduction. Its top measured dense GEMM
reaches 95.116 TFLOP/s. The projection groups are suite proxies, not
Qwen-specific rates. The kit uses **all** 189 reads across three sizes,
giving 498.30 GB/s. No layer microbenchmark or inter-device fit is
added. The single-tier guard follows [#285](https://github.com/inferphysics/lamport/pull/285)
and leaves mixed memory choices intact.

For the 12 fit points, the device predictor sees only the measured
bandwidth. The kit fits `c0 + c1 × B` to the remaining step time,
following [#356](https://github.com/inferphysics/lamport/pull/356).
The result is 0.4470 ms + 0.08670 ms × B. Only batches 11 and 15 enter
the fit. The template suggests 3–5 batches. Using two here leaves all
three interior batches for interpolation, at the cost of no check on
curvature in training. Both coefficient intervals span zero. These
are noisy residuals, not direct timings of CPU work.

### All 12 held-out points

TPOT is the median of 12 window means. L is the live context at timing
start. Both X and W count. Error is `predicted / observed − 1`.

| B | L | Arm | Observed ms | Frozen ms | Error | Before fit |
|--:|--:|:--|--:|--:|--:|--:|
| 12 | 704 | W | 4.41842 | 6.05255 | +36.98% | −12.34% |
| 12 | 705 | X | 6.24154 | 6.05531 | −2.98% | −37.91% |
| 12 | 1216 | W | 7.17629 | 7.46666 | +4.05% | −31.90% |
| 12 | 1217 | X | 6.51802 | 7.46942 | +14.60% | −24.99% |
| 13 | 704 | W | 5.75629 | 6.30865 | +9.60% | −30.52% |
| 13 | 705 | X | 6.90975 | 6.31164 | −8.66% | −42.09% |
| 13 | 1216 | W | 8.20780 | 7.84060 | −4.47% | −37.89% |
| 13 | 1217 | X | 6.91135 | 7.84359 | +13.49% | −26.20% |
| 14 | 704 | W | 6.74782 | 6.56475 | −2.71% | −38.85% |
| 14 | 705 | X | 6.65126 | 6.56797 | −1.25% | −37.93% |
| 14 | 1216 | W | 5.86648 | 8.21454 | +40.02% | −9.50% |
| 14 | 1217 | X | 7.80909 | 8.21777 | +5.23% | −31.98% |

W median absolute relative error is 7.035%, X is 6.945%. The two largest
misses are **within** capacity. The growth event explains a local delay,
not the two largest average errors.

## Variation and scope

* Removing each matching index from both splits and refitting gives
  6.60–13.70% median absolute error. This is a sensitivity range, not
  a confidence interval. [The full audit](growth_report.py) prints all 12.
* For the worst point, W at batch 14 and L=1,216, the 12 window means
  span 5.72–10.90 ms. The machine was shared. Host-wide swap-in counter
  increases summed within processes were 24 in fit and 70 in test,
  with zero swap-outs in either. No process attribution, GPU clocks,
  power or thermal readings are available. No window was dropped,
  replaced or retried.
* One checkpoint, GPU, range of batch sizes and software stack. The input
  IDs are synthetic. Timing excludes prefill, detokenization, network
  and client scheduling. Do not extrapolate to paged caches, dynamic
  request mixes or interactive service latency.

OpenAI Codex prepared, ran and submitted the experiment on behalf of
@yonabeya. The hardware wrapper also draws on the author's
[Challenge 1 work](https://github.com/inferphysics/lamport/pull/500).
The timing files and fitted values are independent.
