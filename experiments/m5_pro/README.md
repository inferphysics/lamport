# M5 Pro resident FP16 measurements

[Challenge 5 registration](https://github.com/inferphysics/lamport/issues/36#issuecomment-8170780108) · [Machine file](../../machines/m5-pro-20-fp16.yaml)

One 20-core Apple M5 Pro GPU with 48 GiB of unified memory, running macOS 27.3
(26C62), system Metal and Metal Performance Shaders (MPS). Captured on 2026-12-29
with Xcode 27.3 (27C47), Apple Swift 6.4.4, arm64 and Lamport 0.5.0.
The scope is resident FP16 operations. There is no engine, model download or
offload path in this experiment.

## Reproduce on CPU

From the repository root, the first command uses only the Python standard library.
It checks the grid, timing counts, numeric checks and hardware fields and compares
the generated YAML byte for byte. The following commands use the project environment.

```sh
python experiments/m5_pro/replay.py
lamport check machines/m5-pro-20-fp16.yaml
python experiments/hackathon/score.py machine machines/m5-pro-20-fp16.yaml
pytest -q tests/python/test_m5_pro.py tests/python/test_machine.py -k m5
```

## Capture again on the same hardware

Use a fresh directory so the submitted runs remain available. The optional smoke
test exercises each kernel on small inputs. The probe stops submitting commands
after 30 seconds or when macOS reports serious or critical thermal pressure.

```sh
d=$(mktemp -d)
xcrun swiftc -O -module-cache-path "$d/modules" experiments/m5_pro/capture.swift -o "$d/probe"
"$d/probe" smoke
for i in 0 1 2; do
    "$d/probe" "$i" > "$d/run-$i.json" || exit 1
done
python experiments/m5_pro/replay.py --directory "$d" --write "$d/m5-pro-20-fp16.yaml"
```

The three process starts rotate the order of the 18 cases and use different
deterministic inputs. Each case has 14 successive command buffers, with one
completion wait per buffer. All durations are retained. The first three are
warmups. Take the median of the remaining 11 durations within each process,
then the median of those three medians per shape. The `ns` values are Metal
`gpuEndTime - gpuStartTime` in nanoseconds, rounded to the nearest integer.
CPU input generation, encoding, submission and scalar checks are outside the
device interval. The 756 recorded intervals sum to 0.565 GPU seconds.

## Source checks

- Apple [lists the 20-core GPU and 307 GB/s memory bandwidth](https://support.apple.com/en-us/148301)
  for the 18-core CPU configuration. The host probe found 20 GPU cores and
  one Metal device. The largest stream, 320 MiB, read **225.645 GB/s** of
  logical input, **73.50%** of Apple's bandwidth figure. The separate 96 and
  192 MiB streams reached 197.137 and 237.542 GB/s. The machine uses the
  largest buffer, even though the smaller 192 MiB case was faster.
- Each of 65,536 threads reduces striped vectors of four 32-bit words. The CPU
  checks every output word after the final sample. The numerator counts input
  bytes only. The kernel also writes 1 MiB and performs arithmetic. Cache hits,
  contention and clock changes affect the rate. No hardware DRAM traffic
  counter is inferred.
- The minimum [recommendedMaxWorkingSetSize](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize)
  across the starts was **40,200,896,512 bytes** (37.44 GiB). The OS reported
  **51,539,607,552 physical bytes**. Use the recommendation as a single budget
  shared by weights, KV and scratch. It is a performance guideline, with no
  guarantee that an allocation of that size will succeed. The schema uses
  `lpddr` for this unified path. No DRAM speed grade is inferred.

## Compute and independent projection checks

All inputs are seeded nonconstant FP16 numbers. For a case labelled
`role-M-K-N`, [MPS](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication)
multiplies an M × K input by the transpose of N × K weights. An ordinary
projection counts 2MKN useful operations. Each attention case also scales by
1/√K, normalizes each row with softmax, and multiplies the result by N × K
values. Count 4MKN operations for the two products and include the normalization
time. The capture compares three output cells per case with independent Double
calculations after the last sample. Absolute error must be below 0.005 for
projections and 0.0001 for attention. The raw checks store each reference and
device value.

The highest rate over the square, decode and prefill projections is
**26.3809 TFLOP/s**, achieved at 512 × 3072 × 4096. This is a measured rate
for these kernels. For each role, divide total useful operations by the sum
of the per-shape median times, then divide by that peak. The resulting
efficiencies are 0.313279 for decode, 0.894491 for prefill and 0.099699 for
attention. The roles represent the measured shape ranges. They include dispatch
and memory effects and do not isolate arithmetic utilization.

The following three projections use a different 48 MiB weight matrix and are
excluded from every fit. For a local consistency check, estimate seconds as
`max(2*(MK+KN+MN)/bandwidth, 2*MKN/(peak*efficiency))`, counting each matrix
once. Use the decode efficiency below 256 rows and prefill otherwise.
Signed error is estimate divided by observation minus one.

| M × K × N | Observed GPU time | Estimate | Signed error |
| --- | ---: | ---: | ---: |
| 1 × 4096 × 6144 | 215.000 µs | 223.147 µs | +3.79% |
| 24 × 4096 × 6144 | 212.667 µs | 225.235 µs | +5.91% |
| 384 × 4096 × 6144 | 730.250 µs | 819.042 µs | +12.16% |

All three estimates were high. This checks individual projections only.
The short captures also show substantial run-to-run spread. Applying the same
fit to each start separately yields 211.63–247.13 GB/s for the largest read
and 22.72–31.30 TFLOP/s for the best dense rate. Longer steady-state runs,
different kernels, competing unified-memory users and whole-model workloads
could behave differently.
