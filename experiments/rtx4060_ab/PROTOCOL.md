# A single-card serving comparison on Windows

This is my protocol for [challenge 1](https://github.com/inferphysics/lamport/issues/32#issuecomment-7817456695).
I am using OpenAI Codex to prepare, run and report it. The Lamport base is
[8fb5c02](https://github.com/inferphysics/lamport/tree/8fb5c02b04c83fdc315013667abf37490659176b).
The GPU is a single desktop GeForce RTX 4060, driver 610.88. I will use the
[Windows build of vLLM 0.34.0](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.34.0)
and BF16 [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
with BF16 KV. This is a fresh serving experiment. No results from the separate
llama.cpp decode calibration enter this fit or score.

## What can change on one card?

A dry plan on the uncalibrated machine places the whole model on one device.
The planner's launch limits active sequences to the requested concurrency.
The vendor baseline constructed by `bench.baseline_launch` leaves that cap
at the engine default. A closed loop already keeps at most eight requests in
flight. A large speedup would warrant investigating limits, timing and run order.
I will report a loss or a null result on the same terms as a win.

## Calibration before the A/B

At this revision `lamport detect` has no RTX 4060 datasheet entry. The public
calibration directory also has no matching vLLM file. I will use a local
machine file with the measured memory capacity and PCIe link, document each
estimate, and supply a reproducible public calibration inside this experiment.
The project-wide calibration index and detector stay unchanged.

1. Check that the engine can start, generate fixed token counts and release
   the loopback port. Short compatibility probes use different requests from
   the scored workload. They are excluded from the calibration and the score.
2. On one running vendor-baseline instance, collect twelve closed-loop
   calibration runs with Lamport's HTTP benchmark. Cross C = 1, 2, 4, 12 with
   96, 224 and 352 input tokens. Request 48 output tokens, C warm-ups and
   max(24, 8C) measured requests per run. Shuffle the twelve combinations
   with Python random seed 4060. Give run i, starting at zero, seed 6100 + i.
   Keep every valid run and publish the underlying per-request timings.
3. Fit only the effective bandwidth factor (`--params bw`) with
   `lamport calibrate public` on mean time per output token. A single small
   model cannot reliably separate a fixed step cost from weight reads.
   The factor absorbs runtime costs and has no interpretation as a measurement
   of hardware bandwidth. Report leave-one-run-out error on these twelve
   runs. All share one process, platform, model and engine.
4. Resolve the resulting calibration with `--calibration public` from this
   experiment's directory. Freeze it and the generated launch before timing
   the comparison. Use C = 8, context 256 and a common 512-token context limit.

## Scored workload

Run `lamport bench ab` with its own baseline builder. Use eight clients,
192 prompt tokens and 64 output tokens, temperature zero and fixed output
length, eight warm-ups and 256 measured requests per arm. Seed 40608
determines the prompt token IDs and comparison resampling. Both arms get
the same synthetic requests and one fresh server each. Bind only to loopback.
Use the same memory fraction (0.50), eager mode and Triton attention for the
two arms, as in calibration. These shared operating constraints leave room for
the Windows desktop and avoid requiring a system CUDA toolkit.

The first valid default-then-plan run is primary. Use the unmodified scorer
on its original JSON. Report output tokens/s and the plan/default ratio
with the scorer's 95% interval. Include TPOT and TTFT. The interval describes
within-run variation over ten time windows. It cannot capture restart variance.

Repeat in reverse order with fresh servers, exchanging the exact launch files,
and compare in the original direction as a sensitivity check. Preserve both
runs regardless of sign. No selection or averaging of the better arm. If the
direction changes, say so. Do not generalize to other devices or multi-GPU splits.

A valid run must use the stated launches and lengths, complete every request,
report full usage and have no benchmark warnings. Document any invalid attempts
and their cause. If a compatibility change to this protocol is necessary,
record it before starting the affected measurement.

## Windows compatibility note before measurement

The unscored startup probe exposed three Windows setup requirements. Use the
FlashInfer Python package needed by this port's import path, point its cache
and CUDA runtime to the experiment environment, and use MSVC for Triton's
host helper. FlashInfer's optional top-k/top-p warm-up tried to build a
sampling kernel with a missing CUDA compiler. Set
`VLLM_USE_FLASHINFER_SAMPLER=0` for **every** server, including calibration,
the baseline, the plan and the reverse check. The benchmark uses greedy
decoding at temperature zero throughout. No workload, scorer, model or
comparison flag has changed. All failures so far were before readiness.
