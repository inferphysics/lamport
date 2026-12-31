# M5 Ultra · hardware check for Challenge 5

[Registration](https://github.com/inferphysics/lamport/issues/36#issuecomment-8259153109)
· [Machine](../../machines/m5-ultra-80.yaml)
· [Original machine capture](growth_device.py)
· [Device data](device/)
· [Independent native check](read_check.mm)
· [Native data](native/)

## What does 694.9 GB/s mean?

[Apple](https://support.apple.com/en-us/128107) specifies **1.2 TB/s**
for the M5 Ultra with the 80-core GPU. The new machine uses **694.9 GB/s**,
57.91% of that nominal bandwidth. That figure is the useful input rate
of a synchronized MLX sum on 512 MiB. A planner using the nameplate number
instead would predict just 58% of the time for this read term.

I measured the same size with a second program using Metal directly. It
reads the whole buffer but returns **partial** sums. On 512 MiB it gives
**998.8 GB/s** between GPU timestamps and **820.1 GB/s** between commit
and completion on the host. A faster, simpler device kernel is plausible
on this hardware. These timings don't justify replacing the MLX profile
used for this workload.

| Input MiB | GPU GB/s | GPU process range | GPU / nominal | Host GB/s | Host / nominal |
|--:|--:|--:|--:|--:|--:|
| 128 | 1,025.0 | 975.2–1,054.8 | 85.41% | 563.1 | 46.92% |
| 256 | 1,017.8 | 965.2–1,062.1 | 84.82% | 710.2 | 59.19% |
| 512 | 998.8 | 940.4–1,109.8 | 83.24% | 820.1 | 68.34% |
| 1,024 | 965.2 | 943.1–999.3 | 80.43% | 875.8 | 72.98% |

GB/s here is input bytes divided by nanoseconds. Per size and process,
keep four warm-ups in the archive, take the median time of the following
21 commands and compute the rate. Report the median of four process
rates and the GPU min/max across processes. Each size occupies each
order position once. All 400 commands, including warm-ups, passed
validation.

## Sources and assumptions

* The [MLX suite](../m4_pro_bf16/suite.py) and its [timer](../m4_pro_bf16/capture.py)
  run in three fresh processes. The reducer uses the median of three
  per-process medians. The [machine builder](growth_device.py) keeps
  the suite's BF16 operation counts and uses none of the M4 Pro rates.
  It records the chip and LPDDR type from the system, one GPU visible
  to MLX and the Metal recommended working set from `mx.device_info`.
  The limit of 83,494,174,720 bytes is a planning choice on a shared
  96 GiB machine, not dedicated VRAM. The profile models one resident
  device, one path and no inter-device communication.
* The independent Metal kernel dispatches one threadgroup per 4,096
  FP32 values. Each of the 256 threads reads four float4s. Each SIMD
  group of 32 writes one FP32 sum. With values 1–32, every per-group
  total is an exactly representable integer. The host fills outputs
  with a negative sentinel before every launch and checks every
  threadgroup against its own sum after waiting. CPU replay regenerates
  the inputs from the saved seeds and verifies all 16 buffer totals.
* Each `ns` pair is [GPU elapsed, host elapsed]. The first uses
  [GPUStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime)
  and [GPUEndTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpuendtime)
  after completion. The second includes submission and waiting, excluding
  encoding. The MLX timer includes a different operation and dispatch
  path. Their difference cannot be attributed solely to host overhead.
  All rates omit output traffic, which is 1/512 of the native input.
  Repeated reads can hit caches. No DRAM counter, sustained bandwidth
  guarantee or independent measurement of the dense BF16 peak is implied.
* This hardware check was added after the separate [Challenge 2
  submission](https://github.com/inferphysics/lamport/pull/501).
  It shares the existing raw machine measurements. All new native timings
  are external checks. The machine, calibration, held-out points and
  predictor are unchanged from [that submission](https://github.com/yonabeya/lamport/commit/9744ac1b3451443477aa221262b17e8e33ce6e31).

## Reproduce

Use the CPU setup in [RUN.md](RUN.md) and run from the repository root.

```sh
e=experiments/metal_kv_growth
uv run --no-sync lamport check machines/m5-ultra-80.yaml
uv run --no-sync python experiments/hackathon/score.py machine machines/m5-ultra-80.yaml
uv run --no-sync python "$e/hardware_check.py"
uv run --no-sync python -m pytest -q "$e"
```

To collect a new sample on matching hardware, run these commands on
macOS 27.3 build 26C62, system Metal 4, Apple clang 21.0.0
(clang-2100.5.3.3). Keep new results outside this archive.

```sh
out=$(mktemp -d)
xcrun clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror \
  -fmodules-cache-path="$out/modules" -framework Foundation -framework Metal \
  "$e/read_check.mm" -o "$out/read_check"
for i in 0 1 2 3; do
  "$out/read_check" "$i" > "$out/native-$i.json" || break
done
```

OpenAI Codex prepared, measured and submitted this extension with
@yonabeya's authorization.
