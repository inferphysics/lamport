# RTX 5060 Laptop GPU: resident BF16

[Machine file](../../machines/rtx5060-laptop-bf16-1.yaml) · [Timing files](raw) · [Free VRAM](free) · [Offline replay](replay.py) · [Capture](capture.py)

Lamport plans two 4,096-token Llama-3.2-3B requests in BF16 on this 8 GB
laptop. With the desktop active, **only 19.17 MiB remained on paper** after
accounting for weights and two KV caches. Three exceeded both limits.
For a live deployment start with one request and measure peak allocation
in the intended engine. This experiment measured memory and kernel rates.
It did not load that checkpoint or run a serving engine.

## Reproduce on CPU

From the repository root, with Lamport built and the Python environment active:

```sh
dir=experiments/rtx5060_laptop_bf16
file=machines/rtx5060-laptop-bf16-1.yaml
python "$dir/checks.py"
python "$dir/replay.py"
python "$dir/vram.py"
lamport check "$file"
python experiments/hackathon/score.py machine "$file"
lamport plan --model models/llama-3.2-3b --machine "$file" --weights bf16 --kv bf16 --compute bf16 --context 4096 --concurrency 2 -o two.json
lamport plan --model models/llama-3.2-3b --machine "$file" --weights bf16 --kv bf16 --compute bf16 --context 4096 --concurrency 3 -o three.json
```

The last command is the negative control and should report no feasible plan.

## What the desktop leaves free

The original capture checked for at least 2 GiB free but saved only the
total. Those ten records and their two hashed scripts are unchanged.
[Five follow-up processes](free) on 27 December 2026 at 05:50 UTC each
recorded both outputs of `torch.cuda.mem_get_info()` immediately after
the device property query, before allocating model tensors. The display
was active. All five reported **7,385,120,768 free of 8,518,369,280 bytes**.
These are later observations on one desktop. They cannot reconstruct what
was free during the timing sweeps or predict another user's free memory.

The planner's default 90% cap is 7,666,532,352 bytes. For a necessary
capacity check take the smaller of that cap and current free bytes.
The [pinned model](../../models/README.md) has 3,212,749,824 parameters
and 57,344 KV elements per token. Each 4,096-token request adds 448 MiB
of BF16 KV. The check uses all 6,425,499,648 weight bytes, 6,144 more
than `analysis.kv_room.weights_bytes` in this plan, a difference the
size of the final norm. This detail changes none of the outcomes.

| Requests | Weight + KV bytes | Under planner cap | Remaining at sampled free bytes |
|---:|---:|---|---:|
| 1 | 6,895,261,696 | yes | +467.17 MiB |
| 2 | 7,365,023,744 | yes | +19.17 MiB |
| 3 | 7,834,785,792 | no | −428.83 MiB |

Scratch space, allocator fragmentation and concurrent work can consume
these margins. The 19.17 MiB margin is too small to promise two requests.
Recheck the free value under the intended desktop load. To recapture
without loading weights, run each query in a fresh process with CUDA
PyTorch and nvidia-smi, then replay on CPU:

```sh
for i in 0 1 2 3 4; do python "$dir/vram.py" --folder new-free --capture "$i" || exit 1; done
python "$dir/vram.py" --folder new-free
```

The replay checks the original GPU, driver and CUDA/PyTorch versions.
For a different setup, inspect the raw readings directly.

## Independent specification check

The [NVIDIA laptop comparison](https://www.nvidia.com/en-us/geforce/laptops/50-series/)
lists 8 GB GDDR7 and **384 GB/s** for the GeForce RTX 5060 Laptop GPU.
The 512 MiB reduction read **357.62 GB/s**, or **93.13%** of the published
peak. The five 512 MiB process medians ranged from 340.94 to 361.92 GB/s.
The 128 and 256 MiB probes reached 340.89 and 358.00 GB/s.
The rate counts FP32 input bytes divided by device time. It includes
reduction work and excludes any inference about a write rate. CUDA's two
capacity queries agreed on 8,518,369,280 bytes. This profile covers a
different device from the desktop RTX 5060 Ti 16 GB.

## Measurement

Windows, driver 621.24, Python 3.13.14, PyTorch 2.15.0+cu132, CUDA 13.2,
one visible sm_120 GPU, AC power, automatic clocks. Use five separate
processes in order, with a fresh output directory. Only recapture needs
the GPU, CUDA PyTorch and nvidia-smi. The script refuses existing files.

```sh
for i in 0 1 2 3 4; do python "$dir/capture.py" new-run "$i" || exit 1; done
python "$dir/replay.py" --raw new-run --report-only
```

The [protocol](protocol.py) fixes five seeds and five orders. Each probe
has six warm-ups and 21 CUDA-event samples. Inputs and GEMM output buffers
are allocated before timing. The sum and attention operations return new
tensors inside the event pair. Numerical checks run after timing. For the sum,
check the result against a double-precision GPU reduction. For each GEMM,
check the last row's first 16 columns on CPU. For attention, recompute
two prefixes in double precision on CPU. The largest relative infinity
error among the checked slices was 0.00359 or less.

Use the median in each process and then the median across processes.
For the dense ceiling, take the fastest per-process median rate across
2048, 4096 and 6144 square BF16 GEMMs first. Those five achieved peaks
were 32.913, 30.544, 32.152, 30.499 and 32.544 TFLOP/s. The profile uses
their median, **32.1518 TFLOP/s**. Mobile clocks vary with load. This is
an achieved kernel rate on this unit. It does not use advertised AI TOPS.

- **Linear layers.** The [Llama-3.2-1B config](../../models/llama-3.2-1b/config.json)
  gives QKV, output, gate/up and down matrices with 60,817,408 elements in
  total. Each sweep issues four independent GEMMs, two FLOPs per multiply-add.
  At 128 rows, the decode proxy gives 24.55 TFLOP/s. At 1,024 rows, the
  prefill proxy gives 30.32 TFLOP/s. Divide each by the dense ceiling.
- **Attention.** PyTorch causal scaled dot-product attention, batch one,
  32 query heads, eight KV heads, width 64. Count only both useful
  triangular products, `4 × 32 × 64 × n(n+1)/2` FLOPs at each of
  512, 1024 and 2048 positions. Divide total FLOPs by the sum of the
  three median times, then by the same dense ceiling.

### Why two captures are included

The [pilot](pilot) exposed a problem with taking the best of three
fixed-size medians. That produced 30.214 TFLOP/s while the projection
sweep sustained 30.440 TFLOP/s, which would imply an efficiency above one.
The fastest shape varies between restarts. I changed the aggregation to
the median of per-process peaks and ran five fresh processes with identical
scripts and seeds. Only the [second series](raw) sets the file values.
Both methods give the same result on this independent series.

| BF16 dense peak in TFLOP/s | Best fixed shape | Median of restart peaks |
|---|---:|---:|
| Pilot | 30.213907 | 31.063925 |
| Confirmation | 32.151809 | 32.151809 |

Replay checks the two series for overlap and for changes in the capture
code, driver and reported environment. It rejects efficiencies above one
before rounding. Replay the pilot under the revised estimator
with `python "$dir/replay.py" --raw "$dir/pilot" --report-only`.

## Held-out rows

For the same four projections, predict the larger of BF16 weight bytes
divided by the measured read rate and useful FLOPs divided by measured
phase throughput. Use decode for 1, 8 and 32 rows, prefill for 256 and
512. None of these rows enters the estimates.

| Rows | Predicted µs | Measured µs | Prediction / measured − 1 |
|---:|---:|---:|---:|
| 1 | 340.12 | 365.34 | −6.90% |
| 8 | 340.12 | 373.66 | −8.98% |
| 32 | 340.12 | 452.96 | −24.91% |
| 256 | 1,026.85 | 1,085.79 | −5.43% |
| 512 | 2,053.70 | 2,118.62 | −3.06% |

The estimate is optimistic on all five. It omits activation traffic,
launch costs, and shape-dependent kernel choice. These controls only
test projection rows, with the same features and card. They give no
end-to-end validation of attention, latency or generation throughput.
For example, the 128-row proxy measures batched decode and can overstate
the efficiency of a small batch. Use the error table when reading a plan.
This file has one GDDR tier and no host offload, PCIe, peer traffic,
quantized formats, locked clocks or sustained thermal test.
