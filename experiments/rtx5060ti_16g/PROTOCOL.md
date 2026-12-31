# Dense compute peaks for one RTX 5060 Ti 16GB

Fixed before any timing. [Issue 350](https://github.com/inferphysics/lamport/issues/350) asks for measured dense rates, taken with the [rtx4060 probe](../rtx4060/probe.py) method, to replace the derived `peak_flops_per_s` in [rtx5060ti-16g-1.yaml](../../machines/rtx5060ti-16g-1.yaml). This experiment does that and nothing else.

## What is timed

One launch of a small kernel that repeats one [warp MMA instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma), eight independent chains per warp, in a grid of eight blocks of four warps for each of the 36 SMs. All operands are 1.0 and stay in registers. The chains start from 0 to 7, so that no compiler can merge them. The PTX (ISA 8.7, `sm_120a`) is compiled by the driver. All four instructions are dense, with M=16, N=8 and FP32 accumulators.

| Format | Instruction | Introduced | FLOPs each | File now, derived |
| --- | --- | --- | ---: | ---: |
| fp16 | `m16n8k16`, `f16` | PTX 7.0, sm_80 | 4,096 | 47.4e12 |
| bf16 | `m16n8k16`, `bf16` | PTX 7.0, sm_80 | 4,096 | 47.4e12 |
| fp8 | `m16n8k32`, `e4m3` | PTX 8.4, sm_89 | 8,192 | 94.9e12 |
| fp4 | `m16n8k64`, `e2m1`, NVFP4 scales (`ue4m3`, 4X) | PTX 8.7, sm_120a | 16,384 | 379.5e12 |

FLOPs are 2 x M x N x K, a multiply and an add per product. FP4 exists at this shape only with block scales, here 1.0. Scale factors are not counted. FP8 with FP16 accumulators is listed by NVIDIA at twice the FP32-accumulate rate. It is not timed, because the file's figures are FP32-accumulate.

The derived figures agree with a second route. Table 3 of the [RTX Blackwell whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) gives the RTX 5090 209.5, 209.5, 419 and 1,676 TFLOPS with FP32 accumulation, which over 170 SMs at 2,407 MHz is 512, 512, 1,024 and 4,096 FLOP per SM and clock. This card has 4,608 CUDA cores (36 SMs) and a 2.57 GHz boost clock on [NVIDIA's page](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/), so 47.4, 47.4, 94.7 and 379 TFLOP/s. The card may run above or below 2.57 GHz. Each MMA kernel therefore also reads its SM's cycle counter around the loop, and the report gives FLOP per SM and clock, the clock, and the rate rescaled to 2.57 GHz.

A fifth kernel reads 288 MiB of random data once with coalesced loads, as in the rtx4060 probe.

## Runs

* Five fresh processes, `capture.py 0` to `capture.py 4`. The order of the five kernels rotates by one each time, so each kernel takes every position once.
* Per kernel, 512 untimed launches, then 11 timed ones. CUDA events on the same stream bracket one launch. Compilation, copies and checks are outside.
* Clocks and the 180 W power limit are left as found. The temperature, power and reported clocks after each kernel are recorded.
* The display stays on. Close games, video and other GPU programs first. Before each process, take ten utilization readings one second apart and start only if the median is at most 15% and none is above 30%. Twenty readings of the bare desktop, taken while writing this, were 2 to 21% with a median of 7%.

## Reduction

* Within a process, take the fastest checked sample, as `rtx4060-1.yaml` does. The work is fixed, and the display and launch overhead can only slow it. The file wants a ceiling that the efficiencies then scale down.
* Across the five processes, take the median. The overall fastest would creep up with every extra process. For one process this is the rtx4060 rule. [PR 390](https://github.com/inferphysics/lamport/pull/390) also ended with a median of per-process peaks.
* Round to three significant figures. Report all five processes.
* Memory read: median of 11 samples, then of five processes, in input bytes per second against the 448 GB/s in the file.

## Checks and failures

* The output buffer is cleared before every timed launch and read back after it. Every product is 1, so each thread's sum must equal its number of products plus its starting values exactly, and twice the products must equal the FLOPs claimed. The read must match an XOR computed on the CPU.
* More than 1% above the whitepaper's FLOP per SM and clock means that the count or the cycle counter is wrong. A clock more than 1% above the card's reported maximum means that the event time is wrong. In either case nothing goes into the file until it is explained. A lower rate is reported as measured.
* A process that stops (busy GPU, CUDA error, wrong output) writes no file. Note it with its reason in the README and repeat the same number. A completed process is never dropped, repeated or replaced, including slow ones.
* If a format gives a wrong output twice, timing stops. Dropping that format is a change to this file and the scripts, committed before more samples are taken. Its derived figure then stays and the source says so.
* A read rate outside 80 to 100% of 448 GB/s is reported as an open question. It does not change the compute figures.

## What changes in the machine file

* `peak_flops_per_s` for the four formats becomes the measured rate at the clock the card ran at, higher or lower than now, with its `source.ref` and the comment above it.
* `efficiency` is not measured. It stays 0.7, 0.75 and 0.6, so the block stays `assumed`, as in `rtx4060-1.yaml`.
* Bandwidth (448 GB/s, `vendor_doc`), capacity, topology and power stay as they are.

## Limits

One card, one driver, WSL2 on Windows 11, with a display attached. These are peak instruction rates with operands in registers. They are not matrix-multiply library rates or inference speed. The event time includes the launch overhead, which weighs most on FP4, the shortest launch. Constant operands may draw less power than real data and so allow a higher clock. MXFP4 and the other FP8 and FP4 variants are not timed.

Setup checks before this commit printed only yes or no. No time or rate was printed or stored. The committed kernels compile, keep all eight MMA instructions per iteration in the driver's compiled code, read the cycle counter just outside the loop, and give exact outputs. An earlier draft, whose chains all started at zero, also rejected operands of 2.0, put eight blocks on each SM, and gave a cycle count over event time between 300 MHz and the card's 3,090 MHz maximum.

Prepared and run with Claude Code (Anthropic) for the submitting account.
