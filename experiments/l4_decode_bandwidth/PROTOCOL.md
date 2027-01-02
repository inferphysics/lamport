# Second L4 study: longer prompts, read bandwidth taken from the decode steps

Challenge 2. **This is a separate study, made after the result of the
[first one](../l4_a10_decode/README.md) was known.** The first study's held-out score, 0.44%, was
fixed in advance as its submission and stays so. This study does not replace it, and both are
published whatever this one gives. Everything below is fixed before any held-out point of this study
is measured.

It runs the [first study's kit](../l4_a10_decode/) unchanged, which is adapted from
[Swastidp](https://github.com/Swastidp)'s RTX 5060 Ti study
([#513](https://github.com/inferphysics/lamport/pull/513)) and
[lyjlcbhtq](https://github.com/lyjlcbhtq)'s RTX 4060 Laptop study
([#356](https://github.com/inferphysics/lamport/pull/356)). [study.py](study.py) holds every
difference. Prepared with an AI coding assistant; the submitter pays for the hardware and is
responsible.

## Question

The first study took the read bandwidth from a separate probe (252.6 GB/s). On its twelve fit points
the calibrated error then ran from high at short prompts to low at long ones, for every batch size.
Does taking the bandwidth from the decode steps themselves remove that, over a wider range of
prompts?

## Split

| Split | Concurrent sequences | Prompt tokens per sequence | Steps | Points |
| --- | --- | --- | ---: | ---: |
| Fit | 8, 11, 13, 16 | 1024, 2048, 3072 | 64 | 12 |
| **Held out** | 9, 10, 12, 14, 15 | 1280, 2816 | 64 | 10 |

**The score is the median absolute error over all ten held-out points.** None has been measured
before, on any card of ours. No timing at 1280 or 2816 tokens exists.

- The held-out batch sizes are **all** those from 8 to 16 that are not studied, so none is left out
  for being hard. They are not new: 10, 12 and 14 were held out in the first study, where 10 was the
  worst (+1.47% and +0.81%), and 9, 12 and 15 were tested in practice. Only the prompts are new.
- The fit batch sizes are those of the first study.
- Fit and held out share no batch size and no prompt length, and every held-out point lies inside the
  fitted range. Every prompt is a multiple of 256, as before.
- Nothing above 16 sequences is measured. The first study was 2.2% to 3.5% off there. The reason for
  stopping at 16, which [@strongkeep-debug](https://github.com/strongkeep-debug) named first on
  [issue 33](https://github.com/inferphysics/lamport/issues/33#issuecomment-8139248771), is in its
  [README](../l4_a10_decode/README.md).

## Estimator

1. A point is the median over the 8 blocks of `t_tg / 64` seconds per step.
2. **Read bandwidth, the one change.** For each of the four fit batch sizes: the KV bytes that 3072
   tokens hold more than 1024 (2048 tokens x 114,688 bytes x batch), divided by how much longer a step
   takes. These four rows are the `bandwidth` input of `lamport calibrate fit`, in place of the probe's
   33 reads. This is an effective rate for reading the cache while decoding, not a hardware limit, and
   Lamport applies it to the weights too.
3. `c0` and `c1` from the twelve fit points, by the same command. Nothing else is fitted. The machine
   file is `l4-1` as in the first study.
4. `score.py calibration` on the ten held-out points.

The probe still runs. The same held-out points are also scored with the first study's way of fitting,
and that number is published beside the score. It is not the submission, even if it is better.

## What we had seen when this was fixed

- All of the first study, including its held-out values.
- One practice run, [practice/](practice/), on the same machine on 2 January 2027: the fit grid above,
  tested at 9, 12 and 15 sequences with 1536 and 2560 tokens, 4 blocks. The rule was written down
  before it ran: go on only if the new way got below 0.44%. It gave **0.37%**, against 0.57% with the
  probe. `study.py practice` prints both. Six points are few, so we do not expect exactly this again.
- The same change tried on the first study's fit and practice timings. It helped across prompt lengths
  and hardly at all for new batch sizes.
- The practice run used a copy of `collect.py` with this grid and cache size written into it, so that
  file's hash in `practice/run.json` differs from the kit's.

We expect 0.3% to 0.5%. The size of the jumps between batch sizes should decide it.

## Hardware and engine

As in the first study's [protocol](../l4_a10_decode/PROTOCOL.md), on the same Google Cloud virtual
machine, which was stopped and started again in between: one `NVIDIA L4`, `g2-standard-8`, driver
`580.196.07`, llama.cpp `b13708` CUDA 13.5, the same F16 model file and the same Docker image. After a
stop the machine may be given another L4 card of the same type. `-c` is 3328 cells x the largest
batch of the split.

An automatic update had installed a newer Linux kernel without the NVIDIA driver, so the machine was
set to start the first study's kernel again (`6.8.0-1077-gcp`). Before this plan was published we
checked there that the kit works: the engine ran on one 32-token prompt and the probe ran, without
showing or keeping a timing.

## Repeats, gates and limits

- 8 paired blocks in one go. Each is two fresh processes, one per split, in alternating order. Prompt
  and batch order rotate by block.
- The gates before every process are the first study's (at most 72 C, 11,000 MiB free, at most 10%
  used). The collector waits up to 20 minutes, not 10, because the card once took four minutes to cool
  in practice.
- It stops after block 1 if 8 blocks would take more than 90 minutes, and the launcher ends it at 100.

## Exclusion rules and single shot

- No slow or odd value is dropped. A process that fails or prints an incomplete grid records nothing,
  is logged in `failures.txt`, and is run once more. If it fails again the run stops.
- A stopped run is discarded whole. It may be started again once, only for a cause unrelated to the
  timings and before any held-out value is read. The write-up says so. If that stops too, the study is
  reported as failed.
- The SHA-256 of this file is posted on issue 33 before measuring, and `study.py measure` refuses to
  run without it. The hashes of `fit.csv`, `heldout.csv`, `probe.json` and `run.json` are posted before
  the fit. The collector prints no timing.
- `study.py freeze` then hashes the inputs, the machine file and the calibration, and
  `study.py heldout` refuses if anything changed. The held-out set is scored once and published,
  better or worse than 0.44%. Nothing that moves the score changes afterwards.
