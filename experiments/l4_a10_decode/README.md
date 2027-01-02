# Decode calibration for one rented NVIDIA L4, up to 16 sequences

[Protocol](PROTOCOL.md) · [Fit data](l4/fit.csv) · [Held-out data](l4/heldout.csv) ·
[Probe](l4/probe.json) · [Telemetry](l4/telemetry.csv) · [Freeze record](l4/freeze.json)

One NVIDIA L4 24 GB on Google Cloud, `Qwen3-0.6B-Base` in F16, synchronous llama.cpp `b13708` decode
(CUDA 13.5, driver 580.196.07), prompts of 1536 to 2560 tokens.

## Held-out result

**Main score: the median absolute error on six unseen points fell from 28.4% uncalibrated to 0.4%
(0.44%).** The worst point is off by 1.47%. The set was scored once.

**On all ten points measured, including 18 and 20 sequences, it is 1.14%.** That is the figure to
compare with the 0.59% of [#513](https://github.com/inferphysics/lamport/pull/513).

| Batch | Prompt | Measured (ms) | MAD (ms) | Uncalibrated (ms) | Calibrated (ms) | Signed error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1792 | 16.2700 | 0.0254 | 11.6367 | 16.5090 | +1.47% |
| 12 | 1792 | 18.6332 | 0.0291 | 13.0413 | 18.5910 | -0.23% |
| 14 | 1792 | 20.5959 | 0.0272 | 14.4459 | 20.6729 | +0.37% |
| 10 | 2304 | 18.6826 | 0.0151 | 13.5940 | 18.8341 | +0.81% |
| 12 | 2304 | 21.4914 | 0.0181 | 15.3901 | 21.3810 | -0.51% |
| 14 | 2304 | 23.9471 | 0.0167 | 17.1862 | 23.9279 | -0.08% |

**Above 16 sequences it is much worse.** These four points were measured in the same processes and,
as the protocol says, are reported apart:

| Batch | Prompt | Measured (ms) | MAD (ms) | Uncalibrated (ms) | Calibrated (ms) | Signed error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 1792 | 25.4025 | 0.0283 | 17.2551 | 24.8368 | -2.23% |
| 20 | 1792 | 27.8875 | 0.0384 | 18.6597 | 26.9187 | -3.47% |
| 18 | 2304 | 29.6899 | 0.0140 | 20.7783 | 29.0218 | -2.25% |
| 20 | 2304 | 32.6679 | 0.0155 | 22.5744 | 31.5687 | -3.36% |

| Points | Median absolute error |
| --- | ---: |
| **Main score, 10 to 14 sequences (6)** | **0.44%** |
| 18 and 20 sequences (4) | 2.81% |
| All ten, the held-out grid of [#513](https://github.com/inferphysics/lamport/pull/513) | 1.14% |

**This is not a like-for-like win over #513.** That entry scored 0.59% on all ten batch and prompt
combinations, where this one scores 1.14%. Its fit covered batches up to 24, and this one stops
at 16.

- Fitted on twelve other points: read bandwidth 252.6 GB/s (84% of the 300 GB/s nominal, 33 probe
  reads), `c0` 1.239 ms per step, `c1` 0.213 ms per sequence.
- Omitting the same block from both splits and refitting, for each of the 12 blocks, gives 0.39% to
  0.49% ([sensitivity.py](sensitivity.py)).

## Why the line breaks at 16

[@strongkeep-debug](https://github.com/strongkeep-debug) named this cutoff
[on issue 33](https://github.com/inferphysics/lamport/issues/33#issuecomment-8139248771) on 28
December, before this study. Their RTX 4090 entry
([#458](https://github.com/inferphysics/lamport/pull/458)) fits above 16 sequences and is 8.83% to
9.35% too high at 16. They call the cutoff's role unproven. The AI session that prepared this study
had displayed their comment the day before it found the line in the code, and the protocol should
have credited them.

In llama.cpp `b13708`, F16 matrix products use the project's own kernel up to 16 columns and cuBLAS
above ([mmf.cu](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/ggml/src/ggml-cuda/mmf.cu#L181)).
Lamport's calibration has one line, `c0 + c1 x batch`. Fitted below the switch, it runs 2.2% to 3.5%
fast above it. That fits the explanation but does not prove it: the four points also lie outside the
fitted range, and no kernel was profiled. If it holds, a calibration for this engine should be fitted
and used on one side of 16.

## Practice runs and what was not entered

Six practice runs came first, four on an L4 and two on an A10, all on Modal and none with a held-out
batch size or prompt length. They shaped the fit batches and the limit of 16. The
[protocol](PROTOCOL.md#practice-runs-all-before-this-file-was-fixed) lists all of them and
[practice.py](practice.py) recomputes them from the raw files. As planned at the time, the L4 came
out at 0.65% to 1.32% and the A10 at 2.15% and 2.45%. The A10 was dropped for that reason, and the
limit of 16 does not explain its error.

## Disclosures

- **The held-out run moved from Modal to Google Cloud** before anything was measured, because Modal
  had no free L4 for 23 minutes. This was
  [posted](https://github.com/inferphysics/lamport/issues/33#issuecomment-8303803042) before the run.
  The driver is older than in practice (580.196.07 against 620.70.10).
- All 12 blocks completed without a failure or restart, and nothing was dropped or repeated. During
  the run only its progress, temperature and power log was read.
- The [raw-result hashes](https://github.com/inferphysics/lamport/issues/33#issuecomment-8304215374)
  were posted before the fit.
- **A second, separate study followed.** After this result we ran one with new held-out points, a wider
  range of prompts and the read bandwidth taken from decode steps. Its
  [plan](https://github.com/inferphysics/lamport/issues/33#issuecomment-8305676753) was posted before
  it ran, and it has its own pull request. Nothing from it enters this entry, and the 0.44% stays the
  submitted score, as the protocol says.
- The card was 62 to 78 C when it was read, between processes. Clocks and power under load were not
  recorded.
- The machine files `l4-1` and `a10-1` come with this study. `l4-1` was fixed before the run.
  [#537](https://github.com/inferphysics/lamport/pull/537) has since added `l4-bf16-1` with measured
  BF16 rates. It is for small-batch BF16 and is not used here.

Adapted from [../rtx5060ti](../rtx5060ti/) by [Swastidp](https://github.com/Swastidp) (#513), which
adapts [../rtx4060_laptop](../rtx4060_laptop/) by [lyjlcbhtq](https://github.com/lyjlcbhtq) (#356).
Prepared with an AI coding assistant.

## Check it without a GPU

```sh
python experiments/hackathon/score.py calibration experiments/l4_a10_decode/l4/l4-1.calib.yaml experiments/l4_a10_decode/l4/heldout.yaml
python experiments/l4_a10_decode/replay.py heldout l4     # both tables above
python experiments/l4_a10_decode/sensitivity.py l4
python experiments/l4_a10_decode/practice.py
python -m pytest -q experiments/l4_a10_decode/test_kit.py
```

To measure again on a Linux machine with an L4 and NVIDIA's container toolkit, move `l4/` away and
run `vm_run.sh setup`, `vm_run.sh smoke` and `vm_run.sh measure SHA256`. It took 22 minutes here.
