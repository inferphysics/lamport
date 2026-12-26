# Apple M4 Pro · one 20-core GPU · resident BF16

The [machine file](../../machines/m4-pro-20-bf16.yaml) describes a single
48 GiB M4 Pro running MLX on a MacBook Pro. The best measured dense rate
was **7.1046 TFLOP/s** on `gemm-3072`. A reduction over 512 MiB read
**217.11 GB/s** of logical input, **79.53%** of the
[273 GB/s Apple specifies](https://support.apple.com/en-us/121553).
Use these as effective rates for this stack. A synchronized Python call
includes dispatch, execution, reduction work where applicable and waiting.
The memory check counts the input once and cannot isolate DRAM traffic.
The specification only enters the comparison, never the machine calculation.

## What fits

MLX and `sysctl hw.memsize` agree on 51,539,607,552 physical bytes.
The path and tier represent the same shared pool. The tier budget is
**40,200,896,512 bytes (37.44 GiB)**, the
[recommended GPU working set](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize)
exposed by `mx.device_info(mx.gpu)`. The OS and applications share this
memory. Allow for runtime allocations, CPU activity and system pressure
before treating any particular plan as deployable. A separate host tier
would double count capacity. This profile covers resident BF16 only.
It does not model CPU offload, quantization, a multi-device fabric or
engine scheduling.

## Verify without Apple hardware

Run from a Lamport checkout with its development environment installed.

```sh
exp=experiments/m4_pro_bf16
uv run --no-sync python "$exp/replay.py"
uv run --no-sync python "$exp/checks.py"
uv run --no-sync lamport check machines/m4-pro-20-bf16.yaml
uv run --no-sync python experiments/hackathon/score.py machine machines/m4-pro-20-bf16.yaml
```

[Start 0](raw-0.json), [start 1](raw-1.json) and [start 2](raw-2.json)
contain the complete timings and a small allowlist of machine fields.
[Replay](replay.py) checks the host, shapes, process order, sample counts,
working set and all derived numbers against the YAML. [Tests](checks.py)
exercise the reduction and the independence of the holdout. Leave assertions
enabled.

## Collection

Capture window 2026-12-26T06:48:50Z to 2026-12-26T06:48:57Z. The run used macOS 27.2.1 (26B131)
with the bundled Metal driver, Python 3.12.13 and MLX 0.32.5 on AC power.
Each run starts a new interpreter, chooses GPU 0 and initializes fresh
arrays. [The suite](suite.py) runs forward, reversed, then rotated halfway.
The corresponding random seeds are 3600, 3601 and 3602. Input generation
and materialization finish before timing. Each call creates and evaluates
a fresh output synchronously. [Capture](capture.py) checks the last output
of each case for shape, dtype and finiteness.

For each shape and process discard the four warm-ups, then take the median
of 21 elapsed nanosecond counts. Use the median of these three medians.
The table reports one rate per process followed by the overall rate.

| Case | First | Second | Third | Overall |
| --- | ---: | ---: | ---: | ---: |
| `read-128` | 178.431 | 185.897 | 188.310 | 185.897 GB/s |
| `read-256` | 211.686 | 209.082 | 209.756 | 209.756 GB/s |
| `read-512` | 217.115 | 215.900 | 222.714 | 217.115 GB/s |
| `gemm-1024` | 5.035 | 4.159 | 4.844 | 4.844 TFLOP/s |
| `gemm-2048` | 6.778 | 5.535 | 6.837 | 6.778 TFLOP/s |
| `gemm-3072` | 7.254 | 6.058 | 7.105 | 7.105 TFLOP/s |
| `gemm-4096` | 7.035 | 7.045 | 7.108 | 7.045 TFLOP/s |
| `decode-qkv` | 4.350 | 4.491 | 4.350 | 4.350 TFLOP/s |
| `decode-out` | 3.423 | 3.410 | 3.555 | 3.423 TFLOP/s |
| `decode-gate-up` | 5.786 | 5.855 | 5.843 | 5.843 TFLOP/s |
| `decode-down` | 4.417 | 4.336 | 4.361 | 4.361 TFLOP/s |
| `prefill-qkv` | 6.824 | 6.825 | 6.795 | 6.824 TFLOP/s |
| `prefill-out` | 6.281 | 6.272 | 6.396 | 6.281 TFLOP/s |
| `prefill-gate-up` | 7.048 | 7.226 | 6.965 | 7.048 TFLOP/s |
| `prefill-down` | 6.883 | 6.864 | 6.790 | 6.864 TFLOP/s |
| `attention-256-1024` | 4.087 | 4.075 | 4.118 | 4.087 TFLOP/s |
| `attention-1024-2048` | 6.069 | 6.015 | 6.020 | 6.020 TFLOP/s |

- Reads use FP32 reduction over 128, 256 and 512 MiB. The largest input sets
  the read figure rounded to 0.1 decimal GB/s. Keep the smaller two for
  sensitivity to call overhead and working set size.
- For BF16 matrix multiplication use `2*M*K*N` dense FLOPs. For unmasked
  grouped-query attention use `4*B*H*Q*S*D` for the query-key and
  attention-value products, excluding softmax. There are 16 query heads,
  eight KV heads and 128 components per head. No sparsity multiplier.
- Use the highest rate across the 14 compute cases as the empirical
  ceiling, rounded to five significant figures. Decode and prefill each
  apply four projections at 128 and 1,024 rows respectively. The 128-row
  case measures batched compute. Small batches can be bandwidth bound.
  For each group divide total useful FLOPs by summed median times, then
  divide by the unrounded ceiling. Round once to five decimal places.
  These are workload-dependent efficiencies. No engine data enters them.

## Check a separate projection

Three further cases use a 4,096 by 16,384 BF16 weight matrix, 128 MiB,
with one, eight and 32 input rows. Exclude all three from the peak, read
rate and efficiency estimates. The check compares wall time with
`max(weight bytes / read rate, dense FLOPs / (peak * decode efficiency))`.
The signed error divides predicted time by measured time and subtracts
one. It omits activation traffic, KV, launch overhead and framework work
outside the projection.

```text
control-1 predicted 618.2 us, measured 814.6 us, error -24.1%
control-8 predicted 618.2 us, measured 1437.8 us, error -57.0%
control-32 predicted 882.9 us, measured 1459.2 us, error -39.5%
```

## Remeasure into an empty directory

```sh
exp=experiments/m4_pro_bf16
work="$(mktemp -d)"
uv venv --python 3.12.13 "$work/env"
uv pip install --python "$work/env/bin/python" mlx==0.32.5
for i in 0 1 2; do
  "$work/env/bin/python" "$exp/capture.py" "$i" -o "$work/raw-$i.json" || exit 1
done
uv run --no-sync python "$exp/replay.py" --raw "$work" --summary-only
```

New runs need not reproduce the exact medians. Performance varies with
power, temperature and other processes. The captures report host elapsed
time and do not measure clock state or hardware counters.
