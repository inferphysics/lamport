# Does a measured PCIe link help a two-card SGLang fit transfer?

On two RTX PRO 6000 Blackwell Max-Q cards the median absolute relative
error in time per output token (TPOT) falls from **45.69% to 16.96%** when
predicting a model left out of the fit. A theoretical line-rate control
does better at the median after refitting, at 14.47%. It does worse in the
tail. The largest miss comes from a model the fit makes worse.

[Machine](../../machines/rtx-pro-6000-maxq-x2-pcie.yaml) · [Data](../../calibrations/public/corpus/sglang_maxq_tp2.yaml) · [Calibration](../../calibrations/public/rtx-pro-6000-maxq-x2-pcie.sglang.calib.yaml) · [Checks](../../tests/python/test_sglang_tp2.py) · [Replay](#reproduce)

## What transfers

Each prediction below uses a fit that saw neither the test model nor any of
its other weight formats. Both Qwen3-32B files leave together. All 82
workloads fit in the uncalibrated planner. Statistics weight each setting
equally. The aggregate median uses all 82 errors. The 90th percentile
of those errors rises slightly from 61.32% uncalibrated to 61.47% fitted.

| Model held out | Settings | Uncalibrated | Fitted | Fitted p90 |
| --- | ---: | ---: | ---: | ---: |
| GLM-4.5-Air | 14 | 45.85% | 5.75% | 31.96% |
| GPT-OSS-120B | 14 | 43.97% | 7.77% | 20.11% |
| Llama-3.3-70B | 14 | 52.61% | 16.74% | 46.57% |
| Qwen3-32B | 28 | 29.16% | **44.62%** | 77.82% |
| Qwen3-Next-80B-A3B | 12 | 49.36% | 14.79% | 30.39% |

**Where the fit breaks.** For Qwen3-32B BF16 with one client, 1,024 input
tokens and 128 output tokens, the held-out prediction is 40.725 ms per
token against 22.657 ms measured. Even here, the choice of weight format
is informative. Pair the 14 BF16 settings with FP8 by input and output
length and concurrency. The model and the measurements favour FP8 in
all 14, though the model overstates the median BF16 / FP8 time ratio
(1.754× predicted, 1.493× observed). These paired comparisons were added
after inspecting the errors. They do not affect the fit.

## What the link measurement buys

The machine uses the dense peaks in NVIDIA's Table 4. Each card reports
97,887 MiB. The compute efficiencies are assumptions. A straight line
through all ten default CustomAllreduce timings gives 6.050 µs plus the
payload divided by 18.723 GB/s. Maximum residual is 1.003 µs. A separate
probe with PCIe IPC enabled gives 6.278 µs and 18.606 GB/s. The two-rank
one-shot cost uses the intercept once.

| Statistic and link | Uncalibrated | Leave out a file | Leave out a model | Model p90 |
| --- | ---: | ---: | ---: | ---: |
| Median, measured link | 45.69% | 17.06% | 16.96% | 61.47% |
| Median, Gen4 x16 line rate | 46.78% | 15.51% | 14.47% | 63.31% |
| Mean, measured link | 27.98% | 16.51% | 18.13% | 42.95% |

Each line refits the standard bandwidth, hop and per-step overhead terms.
The line-rate control changes only the starting link bandwidth to
16 GT/s × 16 × (128/130) ÷ 8. The measured link improves the starting
median by 1.09 percentage points. After refitting, the lead reverses.
Hop and per-step overhead are weakly identified. The fitted parameters
describe this deployment and cannot establish a hardware limit.

Only the first line ships. These fixed-length, multi-wave runs report
both median and mean TPOT. Median represents steady decode. Mean includes
replacement prefills in Lamport's predictor. The mean sensitivity run
reuses the same 82 settings and contributes no additional training points.

## Why the prefill efficiency stays at the default

An empty queue at sampled decode batches does not establish that prompts
entered immediately. The server reported a prefill queue in 34 of 82
settings, including 12 of the 54 used by the standard time-to-first-token
(TTFT) evaluation. This table splits the predictions **after** fitting.
Both stages leave out the whole raw file. The measurements are mean TTFT.

| Settings | Count | Uncalibrated | Overhead only | Overhead and prefill |
| --- | ---: | ---: | ---: | ---: |
| All with at most 16 clients | 54 | 75.19% | 63.38% | 64.27% |
| No prefill queue observed | 42 | 70.98% | 50.98% | 51.04% |
| Prefill queue observed | 12 | 91.75% | 87.39% | 68.11% |

Eleven of the twelve queued settings have 16 clients, versus seven of the
other 42. Concurrency and workload mix confound the comparison. With whole
models held out, the fitted prefill term also loses to overhead alone
(64.06% versus 63.63%). The evaluator therefore keeps the decode fit
and leaves prefill efficiency unchanged.

## From published logs to 82 settings

[rlaope's two-card sweeps](https://huggingface.co/datasets/rlaope/rtx-pro-6000-maxq-sglang-serving/tree/49373db0286941c38410ec3376fdbca06eccbbac/data/raw/two_gpu)
are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The original author collected the measurements on 26 November 2026. This
conversion filters runs, groups checkpoints, derives token lengths and
maps formats and architectures to Lamport. It includes derived metrics
only. The [single-card study](https://github.com/inferphysics/lamport/pull/412)
uses a different set of runs from the same publisher.

* Six TP2 files contain 14 settings each, all from one host and SGLang
  0.5.24.dev2112+g4cbe4cbf4. The [environment record](https://huggingface.co/datasets/rlaope/rtx-pro-6000-maxq-sglang-serving/blob/49373db0286941c38410ec3376fdbca06eccbbac/data/environment_2gpu.json)
  lists driver 590.48.01, PyTorch 2.14.1, CUDA 13.0, NCCL 2.30.7 and
  peer access over PCIe. The runs use DP1, PP1, EP1, BF16 KV and no
  speculation. Each raw file forms one source fold. No TP1 or DP2
  observations enter training or evaluation.
* The [replay](replay.py) matches the client rows to the run summaries and
  checks 9,708 generation responses between each cache flush and the first
  following server-info request. Both Qwen3-Next settings at 256 clients
  sampled 64 or 112 running requests with up to 144 waiting during decode.
  Both are excluded. All 3,993 decode samples in the other settings show
  the requested concurrency with zero waiting.
* Divide client token totals by completed requests. Llama inputs are 127,
  1,023 and 4,095 tokens. The 3.3-70B checkpoint uses Lamport's 3.1-70B
  shape alias. GPT-OSS has BF16 base weights and MXFP4 experts.
* The corpus has **246 measurements**. Each of the 82 workloads contributes
  median TPOT, mean TTFT and output throughput. Only the 82 TPOT measurements
  train the shipped calibration. There is no independent host validation.

## Reproduce

From the repository root after [setup](../../CONTRIBUTING.md#setup),
the following checks run on a CPU. The first command downloads the
16 pinned files if missing, checks their [digests](sha256.json), and
compares the converted data with the submitted corpus. Add `--write`
to regenerate that corpus. Omit `--source` from the second command for
an offline comparison of the two median TPOT fits.

```sh
uv run --no-sync python experiments/sglang_tp2/replay.py /tmp/maxq --fetch
uv run --no-sync python experiments/sglang_tp2/compare.py --source /tmp/maxq
uv run --no-sync python -m lamport.cli check machines/rtx-pro-6000-maxq-x2-pcie.yaml
uv run --no-sync python -m pytest -q tests/python/test_sglang_tp2.py tests/python/test_public_calibration.py
```

The [official evaluator](../public_calibration/README.md) refits all
machines and rewrites the calibration files and index. Run it in a
clean checkout after refreshing the InferenceX snapshot.

```sh
uv run --no-sync python experiments/public_calibration/fetch_inferencemax.py
uv run --no-sync python experiments/public_calibration/evaluate.py
```
