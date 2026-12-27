# How far does a measured Iris Xe profile transfer?

[`iris-xe-96-fp16-1`](../../machines/iris-xe-96-fp16-1.yaml) describes resident
FP16 kernels on one Core i7-1185G7 with shared DDR4. It fits a single-row
projection reasonably well. On the same 32 MiB weight matrix, the simple
bandwidth/compute estimate understates the 16-row time by **48.6%**.
Use this as a kernel profile. It has no engine calibration, launch overhead
model, CPU offload path, cross-device link or end-to-end serving measurement.

## Check it without a GPU

Run from the repository root. The first two commands need only Python 3.10+
and PyYAML. The last two use the normal Lamport environment.

```sh
python experiments/iris_xe_fp16/replay.py
python experiments/iris_xe_fp16/checks.py
lamport check machines/iris-xe-96-fp16-1.yaml
python experiments/hackathon/score.py machine machines/iris-xe-96-fp16-1.yaml
```

The replay validates the captures for [572](run-572.json), [913](run-913.json)
and [3509](run-3509.json), prints per-start results and compares the entire
regenerated mapping with the committed YAML. Use `--emit` to print the
machine alone. [protocol.py](protocol.py) defines every case and reduction
input. The logs pin that file and [kernels.cl](kernels.cl) by SHA-256 of their
UTF-8 text with LF line endings.

## Results from 27 December 2026

Each row below is a complete reduction. The last row first takes the median
duration across starts **for each case**, then computes the ratios. The 768
square projection gave the highest rate in each start.

| Start | 128 MiB read (GB/s) | Best FP16 (GFLOP/s) | Decode | Prefill | Attention |
|---|---:|---:|---:|---:|---:|
| 572 | 31.4458 | 574.953 | 0.797650 | 0.852687 | 0.630995 |
| 913 | 31.3162 | 624.157 | 0.808384 | 0.899910 | 0.629881 |
| 3509 | 30.7442 | 617.597 | 0.813403 | 0.895594 | 0.631715 |
| Profile | 31.3162 | 617.597 | 0.808282 | 0.893759 | 0.631715 |

### Checks against published limits

- [Intel’s i7-1185G7 specification](https://www.intel.com/content/www/us/en/products/sku/208664/intel-core-i71185g7-processor-12m-cache-up-to-4-80-ghz-with-ipu/specifications.html)
  lists 96 execution units and a maximum graphics frequency of 1.35 GHz.
  [OpenCL](https://registry.khronos.org/OpenCL/sdk/3.0/docs/man/html/clGetDeviceInfo.html)
  reports 96 compute units and 1,350 MHz on all three starts. These are device
  properties. Frequency during execution was not sampled.
- Intel lists up to two DDR4-3200 channels. Using 8 data bytes per transfer
  per channel gives a platform limit of `2 × 3200 × 8 / 1000 = 51.2 GB/s`.
  The 128 MiB read achieves **61.16%** of that. The 32 MiB control reaches
  35.774 GB/s. Both are logical read rates, including the cost of the checksum.
  Caches, other users of memory and the smaller footprint can affect them.
  [Windows memory inventory](https://learn.microsoft.com/en-us/windows/win32/cimwin32prov/win32-physicalmemory)
  reports two modules with `[SMBIOSMemoryType, ConfiguredClockSpeed, DataWidth]`
  of `[26, 2667, 64]`. The platform limit is only a reference. The inventory
  does not establish active channel interleaving or sustained bus speed.
- Intel’s [Xe-LP throughput table](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-2/intel-xe-gpu-architecture.html)
  gives 16 FP16 operations per EU per clock. Counting a full-width fused
  multiply-add as two FLOPs per lane, ideal issue at maximum clock would give
  `16 × 2 × 96 × 1.35 = 4147.2 GFLOP/s`. The fastest measured rate is
  **14.89%** of this conditional ceiling. The YAML uses the achieved rate.
  Its efficiencies are fractions of that measured rate, so multiplying peak
  by efficiency gives the observed rate for the group. Neither published
  ceiling enters the fit.

### One shared memory budget

Weights, KV and scratch all charge one DDR tier. The profile limits
the data to one allocation arena. The ceiling takes the minimum of these limits.

| Observation | Bytes |
|---|---:|
| OpenCL global memory | 15,542,566,912 |
| OpenCL maximum single allocation | 4,294,959,104 |
| Minimum available physical memory across six snapshots | 3,288,334,336 |

[GlobalMemoryStatusEx](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-memorystatusex)
gave 3,328/3,136, 3,328/3,200 and 3,328/3,200 MiB before/after each start,
rounded down to multiples of 64 MiB. Available RAM depends on other processes.
The 3,136 MiB budget is an upper bound for this policy at those observations.
The largest single buffer tested was 128 MiB, with 129 MiB of OpenCL buffers
live in that case. Allocation near the ceiling is unverified. Recheck memory
on the deployment host. The single visible GPU has zero inter-device hops.
The profile exposes only the tested precision and requires no HAL operations.

## Measurement protocol

[The capture](capture.py) uses one in-order queue. Each of three fresh processes
shuffles 17 cases with a fixed seed. It prepares the data once per case, runs
three warm-ups and saves all 15 timed repeats as well as the warm-ups. No
outliers were removed. For each case and start use the median of the 15
[device intervals](https://registry.khronos.org/OpenCL/sdk/3.0/docs/man/html/clGetEventProfilingInfo.html)
from the first kernel start to the last kernel end. The timer resolution here
was 52 ns. `wall_ns` spans the host enqueue through the last event wait.
Both exclude upload, allocation and readback. Only device time feeds the
profile. For example, short attention took 233.07 µs on device and 568.80 µs
including dispatch and synchronization.

- **Read** uses 65,536 lanes summing strided `uint4` vectors modulo 2³².
  Divide 128 MiB of input by its duration. The 1 MiB checksum output costs
  time but adds no read credit. The 32 MiB input tests size sensitivity.
- **Dense projections** accumulate FP16 fused multiply-adds in 4 × 8 output
  tiles. Count `2 M K N` for `[M,K] @ [K,N]`. Decode and prefill use 64 and
  512 rows respectively with QKV, output, up and down shapes in the protocol.
  Two square cases probe compute throughput.
- **Attention** uses eight heads of width 64 with 64 × 512 and 128 × 1024
  query/key lengths. It materializes FP16 scores, applies an unmasked scaled
  FP32 softmax with FP16 storage, then multiplies by V. Count both products
  (`4 H M K N`) across the elapsed time of all three kernels, including
  intervening gaps. There is no credit for the normalization FLOPs.
- **Reduction** takes the maximum useful FLOP/s over the square, decode,
  prefill and attention cases. For each group divide total useful FLOPs by
  total device time, then divide by the unrounded peak. Round rates to six
  significant digits and efficiencies to six decimals.
- **Verification** compares every final output element with a CPU calculation
  in each process. The projection inputs are seeded ±0.5 values. A dot
  product of at most 2,048 terms has exact quarter-unit partial sums in FP16.
  All 45 read and projection checks matched exactly. The six attention checks
  had maximum absolute error 0.000856 or less against the FP32 calculation
  (tolerance 0.004). A failure stops capture.

### Where the estimate misses

The last three cases in [the protocol](protocol.py) are independent controls.
All use a 2,048 × 8,192 FP16 weight matrix. For one row the kernel reads
transposed weights and reduces in FP32. Larger batches use the tiled kernel.
The check estimates `max(buffer bytes / read rate, FLOPs / decode rate)`,
counting each input and output once. It is a simple local calculation. The
machine scorer checks sourcing and validity only.

| Rows | Estimate (µs) | Device (µs) | Estimate / observed − 1 |
|---:|---:|---:|---:|
| 1 | 1,072.13 | 1,102.86 | −2.8% |
| 16 | 1,081.94 | 2,104.69 | −48.6% |
| 64 | 4,301.91 | 7,587.76 | −43.3% |

The 64-row shape reaches 283.019 GFLOP/s despite using the same row count
as the decode group. Wider weights and repeated tile reads can limit reuse.
No traffic counters were taken to isolate the cause. Neither the control
times nor host times affect the profile. [checks.py](checks.py) tests both
exclusions.

## Optional recapture on matching Windows hardware

The original host used Windows 11, Intel driver 32.0.101.7088, OpenCL 3.0 NEO,
`cl_khr_fp16`, CPython 3.13.13, NumPy 2.5.5 and PyOpenCL 2026.1.5. Use
an isolated environment with those packages and PyYAML. The kernels compile
as OpenCL C 1.2. No OpenCL dependency is needed in Lamport itself.

Run this in PowerShell with the Python environment active. Choose a new
output directory. `--verify` does one numerical pass without saving timings.

```powershell
$env:PYOPENCL_NO_CACHE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$lab = 'experiments/iris_xe_fp16'
$raw = New-Item -ItemType Directory -Path 'iris-fresh' -ErrorAction Stop
foreach ($s in 572,913,3509) {
    python "$lab/capture.py" --seed $s --out (Join-Path $raw.FullName "run-$s.json")
    if ($LASTEXITCODE) { throw 'Capture failed' }
}
python "$lab/replay.py" --raw $raw.FullName --emit
```

The capture checks the processor, DDR4 configuration and one visible unified
96-EU GPU. Exact timings, memory availability and resulting YAML will vary
on a fresh run. The replay of the committed samples is deterministic.
