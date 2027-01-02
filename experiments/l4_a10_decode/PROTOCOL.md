# Single-card CUDA decode calibration: a rented NVIDIA L4, up to 16 sequences

Challenge 2. Split, main score, regime, repeats, estimator, gates and exclusion rules are fixed
here before any held-out point is measured. **Practice runs on this GPU model came first and
shaped this plan.** They are listed below, including the ones that went badly. Base: Lamport
`5954708`.

Adapted from the [RTX 5060 Ti study](../rtx5060ti/PROTOCOL.md) by
[Swastidp](https://github.com/Swastidp)
([PR #513](https://github.com/inferphysics/lamport/pull/513)), itself adapted from the
[RTX 4060 Laptop study](../rtx4060_laptop/PROTOCOL.md) by
[lyjlcbhtq](https://github.com/lyjlcbhtq)
([PR #356](https://github.com/inferphysics/lamport/pull/356)). The held-out grid, engine options,
block order, estimator and single-shot rule are theirs. No timing from either enters this fit.
Prepared with an AI coding assistant; the submitter pays for the hardware and is responsible.

**Change 1, 2 January 2027, before any held-out point was measured: the card is rented from Google
Cloud, not from Modal.** The run submitted to Modal at 08:36 UTC waited 23 minutes for a free L4,
never started, wrote no file and was cancelled at 08:59 UTC. The split, main score, estimator, gates
and exclusion rules are unchanged. The practice runs were on Modal with driver `620.70.10`, so the
machine and the driver now differ from practice. The engine, the model file and the Linux image are
the same. The first version of this file is in commit
[`dbce857`](https://github.com/Ankit1478/lamport/blob/dbce857/experiments/l4_a10_decode/PROTOCOL.md).

## Split and main score

| Split | Concurrent sequences | Prompt tokens per sequence | Steps | Points |
| --- | --- | --- | ---: | ---: |
| Fit | 8, 11, 13, 16 | 1536, 2048, 2560 | 64 | 12 |
| **Held out, main score** | 10, 12, 14 | 1792, 2304 | 64 | 6 |
| Held out, reported apart | 18, 20 | 1792, 2304 | 64 | 4 |

Together the held-out rows are exactly the held-out grid of #513. **The submitted score is the
median error of the six main points.** The four points above 16 sequences are measured in the same
processes, scored at the same time with the same calibration and published beside it, with the
median over all ten. They lie outside the studied range and we expect them to be worse.

Fit and held out share no batch size and no prompt length. Every main point lies inside the fitted
range. A 32-token prompt at each batch size warms each process up and is in neither split.

## Why the main score stops at 16

llama.cpp `b13708` multiplies F16 matrices with its own kernel only up to 16 columns, which here
means 16 sequences
([mmf.cu, line 181](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/mmf.cu#L181)).
Above that it calls cuBLAS. Lamport's calibration has one line, `c0 + c1 x batch`, for both. In
practice run 4 the L4's error changed sign there: +0.4% and +0.9% at 13 and 15 sequences, -0.9% and
-1.7% at 17 and 19.

What we don't claim:

- We read this in the code. We have not profiled which kernel runs.
- We looked for it **after** seeing the practice errors, and the practice data that suggested it
  cannot also prove it. The held-out run is the first real test.
- It does not explain the A10, which was 2% to 4% off at 11 and 13 sequences too.
- The score says nothing about more than 16 sequences, fewer than 8, short contexts, other models
  or other engines. It covers a narrower range than #513, so the two medians are not like for like.

## Practice runs, all before this file was fixed

None contains a held-out batch size or prompt length. `practice.py` prints every number here from
the raw files in `practice*-*/`.

| Run | Card | Studied | Tested | Median error |
| --- | --- | --- | --- | ---: |
| 1 | L4 | 8, 16, 24 | 9, 11, 13, 17, 21 | 1.32% |
| 1 | A10 | 8, 16, 24 | 9, 11, 13, 17, 21 | 2.15% |
| 2 | L4 | 16, 24, 32 | 22, 26, 28, 30 | 0.65% |
| 2 | A10 | 16, 24, 32 | 22, 26, 28, 30 | 2.45% |
| 3 | L4 | 9, 13, 17, 22 | 11, 15, 19, 21 | 0.76% |
| 4 | L4 | 8, 11, 16, 22, 24 | 9, 13, 15, 17, 19, 21 | 0.86% |

The same timings again, using batches up to 16 only, looked at afterwards:

| Run | Card | Studied | Tested | Median error |
| --- | --- | --- | --- | ---: |
| 1 | L4 | 8, 16 | 9, 11, 13 | 0.69% |
| 3 | L4 | 9, 13 | 11, 15 | 0.35% |
| 4 | L4 | 8, 11, 16 | 9, 13, 15 | 0.12% |
| 1 | A10 | 8, 16 | 9, 11, 13 | 2.13% |

- **What they changed.** The first plan was #513's grid on both cards. The A10 was dropped because
  its practice error stayed near 2%. The fit batches and the limit of 16 were chosen from these
  results. Several other study sets were tried on the same practice timings along the way.
- **The A10 is not entered.** Its two practice runs are its whole record here.
- L4 runs 2 and 3 hit their 12-minute limit, because the card had to cool to 65 C before every
  process. Only their complete rounds are used (3 and 2 of 4). The limit is now 72 C.
- The practice runs used earlier versions of this kit, so the kit hashes in their `run.json` differ
  from these files. The engine, model file and options were the same.
- Before the practice runs, each card was started once to check its name, driver and size.

## Hardware and engine

- One `NVIDIA L4` 24 GB (58 SMs, checked against the driver; 300 GB/s nominal), rented from Google
  Cloud: one new `g2-standard-8` virtual machine in `us-central1-a` with one whole card, 8 virtual
  CPU cores and 32 GB, Ubuntu 22.04, driver `580.196.07`. That Ubuntu is too old for this llama.cpp
  build, so everything runs in a Docker container of `python:3.12-slim-trixie`, the base image of
  the practice runs (`sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76`).
- No driver, clock or power setting is changed. The driver version is recorded at the start and must
  stay the same. Nothing else runs on the machine, and its automatic updates are stopped until the
  next boot.
- Before this change was published, we checked there that the kit works with this driver: the engine
  ran twice on one 32-token prompt and `probe.py` ran once. Their timings were not shown or kept.
- llama.cpp `b13708` (commit `237d04487`), `llama-batched-bench`, the project's own Linux **CUDA
  13.5** build. #513 used the Windows build of the same release.
- [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
  converted to F16 GGUF with the converter of the same commit. Its SHA-256 goes in `run.json`.
- Download addresses and hashes: [vm_run.sh](vm_run.sh). It accepts only a converted model file that is
  byte for byte the one of the practice runs.
- Flags: `-dev CUDA0 -ngl 99 -fa on -ctk f16 -ctv f16 -kvo -no-kvu -t 2 -tb 2 --poll 0
  --poll-batch 0 -b 2048 -ub 512`, with `-c` = 2816 cells x largest batch of the split.

Every prompt is a multiple of 256, so llama.cpp's padding is the same per sequence everywhere, as
#513 explains. The smallest point caches 1.3 GiB of KV and reads 1.1 GiB of weights, far more than
the 48 MiB L2 cache.

## Repeats and order

12 paired blocks, all in one go on one machine. Each block is two fresh processes, one per split. Odd
blocks run the fit split first, even blocks the held-out split first. Prompt and batch order rotate
by block.

## Gates, before every process and before the probe

Three `nvidia-smi` readings in a row, 2 s apart, must all show: the expected card and driver,
temperature at most 72 C, at least 11,000 MiB free, utilisation at most 10%. The collector waits up
to 10 minutes. #513 used 60 C; this is a passively cooled server card that we cannot cool ourselves.
Temperature, power, clocks, performance state and throttle reasons are logged before and after each
process. They are reported, and never used to drop data.

**Limits:** these are read between processes, not under load. The card has a 72 W power limit, and
in practice it reported the power cap as active right after most processes. Other customers may use
the rest of the physical server.

## Estimator

1. `probe.py`: sequential 128-bit reads of 232, 464 and 696 MiB, 4 warm-up and 11 timed trials
   each, checked against a CPU XOR. Dense FP16 and BF16 peaks are recorded too.
2. A point is the median over the 12 blocks of `t_tg / 64` seconds per step.
3. `lamport calibrate fit` on the 33 reads and the 12 fit points: tier read bandwidth, `c0` and
   `c1`. Nothing else is fitted. The machine file is fixed before measuring.
4. `score.py calibration` on the six main held-out points. MAD and signed error are reported for
   all ten.

## Exclusion rules

- None for slow or odd values. Every completed block, row and point stays.
- A process that fails or prints an incomplete grid records nothing. It is logged in
  `failures.txt` and the same half-block is run once more. If that fails too, the run stops.
- The run also stops after block 1 if 12 blocks would take more than 55 minutes, and the
  launcher ends it at 60 minutes.
- If the run stops, or the machine is lost, the whole run (both splits) is discarded and
  may be started again once from block 1, only if the cause is unrelated to the timings and no
  held-out value has been read. The write-up says so and keeps the evidence. If the second run stops
  too, the entry is reported as failed.

## Single shot

1. Before measuring: the split, the main score and the SHA-256 of this file are posted on issue
   #33. `vm_run.sh` refuses to measure unless it is given that SHA-256.
2. At the end the collector writes `hashes.json`: the SHA-256 of `fit.csv`, `heldout.csv`,
   `probe.json` and `run.json`. These are posted on issue #33 before the fit. The collector prints
   no timing.
3. Then `replay.py fit` uses `fit.csv` and `probe.json` only, and `replay.py freeze` records the
   hashes of the inputs, `heldout.csv`, the machine file and the calibration. `replay.py heldout`
   and `sensitivity.py` refuse to run if anything changed since the freeze.
4. The held-out set is scored once and that number is the submission, whatever it is. No second
   run, no other held-out set, no change afterwards to anything that moves the score, including
   which points count. Leave-one-block-out (`sensitivity.py`) is descriptive only.
