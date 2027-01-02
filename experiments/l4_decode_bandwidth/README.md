# L4 decode calibration with the read bandwidth taken from the decode steps

[Protocol](PROTOCOL.md) · [Fit data](l4/fit.csv) · [Held-out data](l4/heldout.csv) ·
[Telemetry](l4/telemetry.csv) · [Freeze record](l4/freeze.json) · [Practice run](practice/)

The second of two studies on one NVIDIA L4 24 GB on Google Cloud, with `Qwen3-0.6B-Base` in F16 and
synchronous llama.cpp `b13708` decode (CUDA 13.5, driver 580.196.07). The
[first](../l4_a10_decode/README.md) scored 0.44%. That stays its result, and this one does not replace
it.

## Held-out result

**The median absolute error on ten unseen points fell from 29.1% uncalibrated to 0.3% (0.32%).** The
worst point is off by 0.53%. The set was scored once. Fitted the first study's way, with the read
bandwidth from a separate probe, the same points give 0.61%.

| Batch | Prompt | Measured (ms) | MAD (ms) | Uncalibrated (ms) | Calibrated (ms) | **Signed error** | With the probe |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 1280 | 13.3158 | 0.0345 | 9.1728 | 13.2582 | -0.43% | +0.30% |
| 10 | 1280 | 14.1221 | 0.0314 | 9.6793 | 14.0573 | -0.46% | +0.31% |
| 12 | 1280 | 15.6945 | 0.0319 | 10.6925 | 15.6556 | -0.25% | +0.58% |
| 14 | 1280 | 17.2954 | 0.0314 | 11.7056 | 17.2538 | -0.24% | +0.64% |
| 15 | 1280 | 18.0261 | 0.0331 | 12.2122 | 18.0530 | +0.15% | +1.06% |
| 9 | 2816 | 19.8372 | 0.0076 | 14.4576 | 19.7312 | -0.53% | -1.03% |
| 10 | 2816 | 21.3401 | 0.0176 | 15.5514 | 21.2496 | -0.42% | -0.93% |
| 12 | 2816 | 24.3618 | 0.0184 | 17.7389 | 24.2863 | -0.31% | -0.85% |
| 14 | 2816 | 27.2329 | 0.0148 | 19.9265 | 27.3230 | +0.33% | -0.23% |
| 15 | 2816 | 28.7997 | 0.0082 | 21.0202 | 28.8414 | +0.14% | -0.42% |

- Fitted on twelve other points (batch 8, 11, 13, 16 x prompt 1024, 2048, 3072): read bandwidth
  244.9 GB/s, `c0` 1.059 ms per step, `c1` 0.185 ms per sequence.
- Omitting the same block from both splits and refitting, for each of the 8 blocks, gives 0.29% to
  0.37%.

## What changed, and why it helps

The probe reads plain arrays and measured 252.6 GB/s. Decode reads the KV cache more slowly: from the
extra time a step takes at 3072 tokens over 1024, the four fit batch sizes give 241.9, 244.6, 247.3
and 246.0 GB/s. With the probe's rate, Lamport gives too little time to each extra cached token, and
the fitted `c0` and `c1` make up for it only in the middle of the range. The last column shows it:
too slow at 1280 tokens, too fast at 2816.

These four rates go into `lamport calibrate fit` as its `bandwidth` rows. The command, Lamport's
model and its file format are unchanged, so anyone with fit points at two prompt lengths can do the
same.

It is closer than the probe at seven of the ten points. It is further off at 9 and 10 sequences with
1280 tokens, and at 14 with 2816.

## What it does not show

- **It is not a like-for-like win over [#513](https://github.com/inferphysics/lamport/pull/513)** (0.59%).
  That is another card, with batches of 10 to 20. Nothing here was measured above 16 sequences, where
  the first study was 2.2% to 3.5% off.
- **The batch sizes were not new to us.** Only the two prompt lengths were. The held-out set is every
  batch size from 8 to 16 that is not studied.
- **It came after the first study.** We chose the change after seeing that study's results and one
  practice run, in which it gave 0.37% against 0.57% for the probe on six points.
- 244.9 GB/s is an effective rate for this engine, model and card. It is not a hardware limit.
- Nothing here speaks for short prompts, batches below 8, other models or serving under load.
- 10 sequences was the worst batch size in the first study and is not here. We don't know why.

## Disclosures

- The [plan](https://github.com/inferphysics/lamport/issues/33#issuecomment-8305676753) was posted
  before the run, and the
  [raw-result hashes](https://github.com/inferphysics/lamport/issues/33#issuecomment-8305973565) before
  the fit.
- All 8 blocks completed in 15 minutes without a failure or restart, and nothing was dropped or
  repeated. During the run only its progress line was read.
- The card was 64 to 78 C when it was read, between processes. Clocks and power under load were not
  recorded.
- The machine was stopped between the two studies and started the same kernel and driver again.

The kit is the first study's, adapted from [Swastidp](https://github.com/Swastidp) (#513) and
[lyjlcbhtq](https://github.com/lyjlcbhtq) (#356).
[@strongkeep-debug](https://github.com/strongkeep-debug) was first to name the 16-column cutoff that
limits both studies. Prepared with an AI coding assistant.

## Check it without a GPU

```sh
python experiments/hackathon/score.py calibration experiments/l4_decode_bandwidth/l4/l4-1.calib.yaml experiments/l4_decode_bandwidth/l4/heldout.yaml
python experiments/l4_decode_bandwidth/study.py heldout    # the table above
python experiments/l4_decode_bandwidth/study.py blocks
python experiments/l4_decode_bandwidth/study.py practice
python -m pytest -q experiments/l4_decode_bandwidth/test_study.py
```
