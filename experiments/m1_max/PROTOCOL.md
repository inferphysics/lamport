# A single MLX GPU serving short prompts

This is a Challenge 2 interpolation test for the Apple M1 Max (24 GPU cores,
32 GB unified memory). The model stays resident. There is no separate host
copy, sharding or network. Small synchronized batches represent a queue of
short jobs decoded together. The calibration is specific to this regime.

## Measurements fixed before collecting the test split

Use the [Qwen3-0.6B-Base checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
and Lamport's configuration for that revision. Convert the released weights
to FP16 on load. Use unquantized FP16 KV and greedy decoding via MLX-LM
0.32.2 on MLX 0.33.0. Use the default GPU stream on AC power. Run each
capture by itself. No background inference, build or timing filter.

| Phase | Sequences | Prompt tokens per sequence | Timed steps |
| --- | --- | --- | ---: |
| Warm-up only | 2 through 8 | 32 | 64 |
| Fit | 2, 4, 6, 8 | 64, 192, 384 | 64 |
| Held out | 3, 5, 7 | 96, 144, 288, 352 | 64 |

Use every Cartesian product. Both dimensions of the held-out grid are unseen
during fitting. The generation for each cell fits inside the last 256-token
MLX-LM KV allocation made during prefill. This removes allocation-boundary
effects from the comparison. It does limit transfer to longer generations.

Each capture starts with the warm-up row. Each of 12 blocks then covers
all 12 cells once. Rotate the order with a balanced Latin square. Across
blocks each cell occupies each position once and follows each other cell
exactly once within a block. Keep every block, including slow timings.

Start with a fresh cache and deterministic synthetic token IDs per sequence.
Synchronize after prefill and the first greedy choice. Time 64 full-batch
forward passes with a synchronized greedy choice after each. Never shorten
on EOS. Divide wall time by 64 for seconds per output token per sequence.
Report the median and median absolute deviation across blocks for every cell.

## Fit and evaluation

1. Measure the dense FP16 rate at four square sizes with independently
   checked samples. Use the highest median of eleven times converted to
   FLOP/s per size. Use every checked streaming read sample for the
   calibration kit. Record the vendor bandwidth in the uncalibrated profile.
2. Fit the read path first. For each fit cell, compute one resident device
   step at the midpoint of the decode. Regress the measured residual on
   batch size with the stock calibration fit. No layer or link fit.
3. Freeze the calibration and record the commit before opening the
   held-out capture. Report every signed relative error and the official
   calibrated and uncalibrated medians. Any skipped point invalidates the
   comparison. Do not revise the fit, workload or split in response to this
   score.
