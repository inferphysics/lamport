# Does a short decode predict a long one on integrated Radeon graphics?

This plan precedes the timed runs. I checked device enumeration, AMD's specifications, the
Qwen3 configuration and how Lamport accounts for one layer on an existing example first.
OpenAI Codex is conducting the experiment for strongkeep-debug.

## Scope

Use the Radeon graphics built into a Ryzen 7 7800X3D, one AMD OpenCL device named
`gfx1036` with shared memory and FP16 support. Check the driver maximum against
[AMD's 2,200 MHz graphics frequency](https://www.amd.com/en/products/processors/desktops/ryzen/7000-series/amd-ryzen-7-7800X3d.html).
Record the driver's compute-unit count separately from AMD's two graphics cores.
Do not scale any fitted rate by either count or by the clock.

Use one in-order profiled queue. Allocate sixteen 128 MiB buffers together. Write and
read back a distinct pattern per address and buffer, checking all words after the final
write. Keep the buffers live and reuse them for the workload. Stop if verification fails.
Only claim that 2 GiB logical budget. Record the driver limits and available system
memory separately. Do not infer physical pinning or the largest possible working set.

## Measurements

Record three fresh processes, using seeds 731, 1103 and 1879. Rotate the case list by
five places per session. Keep three warmups and eleven samples per case. Time only
OpenCL END minus START in nanoseconds. Keep every recorded sample, including slow
ones. Use the median of the three session medians for each case. Archive the source,
raw intervals and validation statistics. Report aborted attempts and any deviations.

Use the [Qwen3-0.6B dimensions](../../models/qwen3-0.6b-base/config.json).
FP16 inputs and FP32 accumulation are a kernel experiment. No model weights or
inference service are involved. Check every output against a CPU calculation.
Use dyadic inputs for the projections and require exact sums. For scaled dot-product
attention allow at most 0.00002 absolute error, including softmax and the value mix.

| Quantity | Cases and calculation |
| --- | --- |
| Read rate | Stream one full 128 MiB buffer and check the reduction. Count input bytes only. |
| Decode | Four rows. Multiply by the packed QKV, output, gate/up and down matrices with (K,N) of (1024,4096), (2048,1024), (1024,6144), (3072,1024). Divide the sum of 2MKN by the sum of case times. |
| Prefill | Repeat the four projections with 96 rows. Use the same aggregate estimator. |
| Attention | Four requests, 16 query heads sharing eight KV heads, width 128, 256 cached tokens each. Include scaling and stable softmax. Count QK and PV, 4 × 4 × 16 × 128 × context FLOPs. |
| FP16 peak | Best observed projection rate across the eight training shapes and a 256 × 1024 × 2048 dense probe, using the same median rule. Divide the three fitted rates by this unrounded peak. Reject invalid efficiencies. |

## Held-out checks

Measure a 64 MiB read, the four 48-row projections and attention at 512, 1024 and 2048
tokens per request. These observations never set a rate. Do not retune after looking
at them. Report actual and predicted times and signed errors, including misses.

For four simultaneous decodes, compare the first layer's `t_comp` in Lamport to the
sum of the four projection medians and the corresponding measured attention median.
Also report how much of the incremental cost beyond 256 tokens the model predicts.
This compares the compute term only. It does not measure an end-to-end model step,
memory overlap, inter-kernel dependencies or CPU overhead. Separately, check the
planner's last feasible context for this batch against its FP16 KV growth per token.
