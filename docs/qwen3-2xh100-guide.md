# Worked guide: Qwen3-30B-A3B on 2× H100 with `--calibration public`

A complete walkthrough from model config to A/B verification: plan [Qwen3-30B-A3B](../models/qwen3-30b-a3b/config.json) on two H100 SXM5 GPUs using Lamport's shipped public calibration, read what the predicted numbers and accuracy bounds mean, inspect the vLLM launch command, and check the plan on real GPUs with `lamport bench ab`.

Everything in sections 1–4 runs on a laptop CPU with no GPU or network access. Section 5 runs on the 2× H100 host itself.

| Step | Command | Section |
|---|---|---|
| Plan with the shipped H100 calibration | `lamport plan ... --devices 2 --calibration public --engine vllm` | [1](#1-run-the-planner) |
| Read the numbers, ties and FP8 alternative | calibrated vs uncalibrated, BF16 vs FP8 | [2](#2-read-the-plan-and-its-predicted-numbers) |
| Know what the accuracy claims cover (and don't) | held-out error, Qwen3 spot check, TTFT caveats | [3](#3-accuracy-and-limits) |
| Inspect and run the vLLM launch command | `lamport serve ... --dry-run` | [4](#4-launch-with-lamport-serve) |
| Measure plan vs baseline on your GPUs | `lamport bench ab ...` | [5](#5-check-it-with-lamport-bench-ab) |

## Inputs

- **Model:** `models/qwen3-30b-a3b` — pinned `config.json` of `Qwen/Qwen3-30B-A3B` (`ad44e777`, checkpoint `total_size` 61,064,245,248 bytes, ~56.9 GiB in BF16). 48 MoE layers, 128 routed experts, 8 active per token, 32 attention heads, 4 KV heads.
- **Machine:** `machines/h100x8-nvlink.yaml` with `--devices 2` — a 2-GPU NVLink 4 slice (80 GB HBM3, 3.35 TB/s nominal HBM bandwidth, 450 GB/s per-direction NVLink per GPU).
  - Using `machines/h100x8-nvlink.yaml --devices 2` rather than a custom file lets `--calibration public` match the machine's `name` (`h100x8-nvlink`) to its shipped calibration. If your host is PCIe-only rather than NVLink SXM, generate a machine file with `lamport detect -o machines/this-host.yaml` and calibrate on your hardware instead — the NVLink public calibration does not describe a PCIe host.
- **Workload:** `workloads/azure-conv-2023.yaml` — lognormal fit to the Azure 2023 conversation trace (concurrency 64; prompt length median 1,020, p99 4,142; output length median 129, p99 601; steady-state mean context 1,357 tokens).
- **Calibration:** `--calibration public` — resolves `calibrations/public/h100x8-nvlink.vllm.calib.yaml` (SHA-256 `2ffb944a7bf4`), fitted to 85 published vLLM points from 5 InferenceMAX runs, and prints its measured accuracy from `calibrations/public/index.json`.

With a prebuilt release wheel installed, drop the `uv run` prefix from the commands below.

## 1. Run the planner

```sh
uv run lamport plan \
  --model models/qwen3-30b-a3b \
  --machine machines/h100x8-nvlink.yaml --devices 2 \
  --workload workloads/azure-conv-2023.yaml --tpot-target-ms 20 \
  --max-model-len 32768 --usd-per-device-hour 2.5 \
  --calibration public --engine vllm \
  -o qwen3-2xh100.json
```

The [current regression test](../tests/python/test_public_calibration.py) checks the same command after accounting for [replacement prompts](design/public-calibration.md#predicting-a-published-number). With [selected vocabulary projections and TP collectives](../experiments/public_calibration/README.md#which-positions-reach-the-vocabulary-projection) in the 17 December fit it gives **16.225 ms/token** (3,945 tok/s). The split and the 1.038× tie hold. The figures below use the older v0.3.1 fit.

Output (v0.3.1):

```text
public calibration for h100x8-nvlink (vllm): TPOT median error 5% on held-out benchmark runs, 9% on a held-out model, 10% against NVIDIA NIM (never fitted); fitted to published results, not your deployment
  TTFT: prefill left at the model's default (a fitted value didn't beat it on held-out data)
split: tp=2 dp=1 pp=1 ep=False groups=1
predicted: 16.689 ms/token, 3835 tok/s, 1.01x its split's lower bound (calibrated model, 2ffb944a7bf4)
stage 0 time: memory 74%, sync 15%, overhead 1%, head 1%, host 9%; layers limited by read:hbm 48
unloaded TTFT (1357-token prompt): 0.017 s; goodput at target 3835 tok/s; $0.362 per million tokens
memory per device (hbm, stage 0): weights 28.45, room for KV 38.61 of 67.06 GiB
under load (simulated, Poisson): keeps up to 20.80 req/s (decode alone: 23.77); at 80% of that, TTFT p50 28 ms, p99 65 ms, TPOT 16.1 ms
streaming from pcie at 20.00 ms/token: 908.2 MB/step overlapped, 165.6 MB/step serial
search: 5 splits, 3 placed, 2 pruned
ties (within the 10% paired-error band, count as no difference):
  tp=1 dp=2 pp=1 ep=True groups=1: 1.039x
  tp=2 dp=1 pp=1 ep=True groups=1: 1.083x
wrote qwen3-2xh100.json
vllm (realisable; verified against vLLM v0.34.0 (62d4bc3c)), 1 x 2 devices:
  vllm serve models/qwen3-30b-a3b --tensor-parallel-size 2 --max-num-seqs 64 --max-model-len 32768 --dtype bfloat16 --kv-cache-dtype bfloat16
wrote qwen3-2xh100.vllm.json
```

This writes two files:
- `qwen3-2xh100.json` — the full `plan-v1` IR with predictions, breakdown, placement and input SHA-256 hashes.
- `qwen3-2xh100.vllm.json` — the `engine-launch-v1` file that `lamport serve` and `lamport bench ab` consume.

## 2. Read the plan and its predicted numbers

### Why TP=2 wins, and what the ties mean

At concurrency 64, almost every one of Qwen3-30B-A3B's 128 routed experts is touched on each decode step (`1 − (1 − 8/128)^64 ≈ 98%`). Sharding the 56.9 GiB BF16 weights across both GPUs puts 28.45 GiB of weights on each H100 and leaves 38.61 GiB of HBM per GPU for KV cache (out of 67.06 GiB usable after Lamport's scratch and framework reserve). All 48 layers are limited by HBM read bandwidth (`read:hbm 48`).

Two other splits sit within the 10% paired-error band:
- `tp=1 dp=2 pp=1 ep=True` (`1.039×` slower, ~17.4 ms/token): attention runs replicated with data parallelism (32 sequences per rank), while experts are sharded across the 2 GPUs with expert parallelism.
- `tp=2 dp=1 pp=1 ep=True` (`1.083×` slower, ~18.1 ms/token): tensor-parallel attention plus expert-parallel routing.

Lamport lists them as **ties** rather than claiming TP=2 beats them. Across 1,280 measured GPU pairs in [the public calibration evaluation](design/public-calibration.md#ranking-and-choices), pairs predicted within 10% were ordered correctly only 79% of the time (against 98.9% when predicted more than 10% apart). If you care about the last few percent between `tp=2` and `tp=1 dp=2 ep=True`, measure both on your GPUs ([section 5](#comparing-a-tied-split)).

### What `--calibration public` changed

`calibrations/public/h100x8-nvlink.vllm.calib.yaml` replaces three machine assumptions with values fitted to published vLLM runs (with cluster-robust 95% intervals):

| Parameter | Uncalibrated default | Public calibration (95% CI) |
|---|---|---|
| HBM read bandwidth | 3.35 TB/s (100% nominal) | 2.73 TB/s (81%, [2.34, 3.18] TB/s) |
| NVLink hop latency (`alpha_s.node`) | 2.0 µs | 25.3 µs ([18.4, 34.9] µs) |
| Host time per step (`c0_s`) | 0.50 ms | 1.17 ms ([0.74, 1.86] ms) |
| Prefill compute efficiency | 0.75 | left at 0.75 (fitted value did not beat default held out) |

Running the exact same command without `--calibration public`, and with `--weights fp8 --kv fp8` for comparison:

| Configuration | Split | TPOT | Throughput | Stage 0 time (mem / sync / host) | Unloaded TTFT | Weights / KV room per GPU | $/Mtok (at $2.50/GPU-hr) |
|---|---|---|---|---|---|---|---|
| BF16, uncalibrated | `tp=2 dp=1` | 11.497 ms | 5,567 tok/s | 88% / 2% / 7% | 12 ms | 28.45 / 38.61 GiB | $0.249 |
| **BF16, `--calibration public`** | **`tp=2 dp=1`** | **16.689 ms** | **3,835 tok/s** | **74% / 15% / 9%** | **17 ms** | **28.45 / 38.61 GiB** | **$0.362** |
| FP8, `--calibration public` (`--weights fp8 --kv fp8`) | `tp=2 dp=1` | 10.485 ms | 6,104 tok/s | 59% / 24% / 14% | 11 ms | 14.22 / 52.83 GiB | $0.228 |

Without calibration, Lamport is 31% too fast on TPOT (11.5 ms vs 16.7 ms) because nominal HBM bandwidth is assumed, NVLink all-reduce latency is 12× too low (sync is 2% instead of 15%), and host overhead is under-counted. Switching weights and KV cache to FP8 halves the HBM weight read (14.22 GiB/GPU), cuts predicted TPOT to 10.485 ms, and raises simulated Poisson capacity from 20.76 req/s to 33.11 req/s (`tp=1 dp=2 ep=True` stays a tie at `1.034×`).

## 3. Accuracy and limits

The first two lines of `lamport plan` report the measured accuracy of `h100x8-nvlink.vllm.calib.yaml` from [the public calibration report](design/public-calibration.md#held-out-accuracy) and `calibrations/public/index.json`:

| Check (vLLM on 8× H100 SXM) | Median \|error\| | What it tells you for this plan |
|---|---|---|
| Held-out benchmark run (85 points, 5 runs) | 5% | Expected TPOT error on models in the fit corpus (Llama-3.3-70B, gpt-oss-120b, DeepSeek-R1) |
| **Held-out model** | **10%** (p90 19%, 92% within 20%) | **The row that applies to Qwen3-30B-A3B**, because Qwen3-30B-A3B was never in the fit corpus |
| External validation: NVIDIA NIM (236 points, never fitted) | 9% | Cross-publisher check including Llama-3.1-8B, absent from the fit |
| Serving simulator throughput under load (20 runs, C = 32–256) | 5% | Output tokens/s per GPU in `under load (simulated, Poisson)` |
| Serving simulator median TTFT under load (20 runs) | 45% low (23% low with +31 ms `t0`) | Simulated TTFT is optimistic; do not rely on it without measuring |

**Spot check on Qwen3-30B-A3B itself.** The [accuracy statement](accuracy.md#absolute-accuracy-uncalibrated) and `experiments/headroom/checks_gpu.py` (`C-MoE`) record one third-party vLLM measurement of Qwen3-30B-A3B BF16 on 2× H100 (TP=2, concurrency 60, ShareGPT prompts, 256 output tokens; midpoint decode context modelled as 428 tokens): **15.35 ms** mean TPOT.

```sh
uv run lamport plan --model models/qwen3-30b-a3b \
  --machine machines/h100x8-nvlink.yaml --devices 2 \
  --concurrency 60 --context 428 --calibration public -o /tmp/cmoe.json
```

- Uncalibrated: **10.535 ms** (−31% vs 15.35 ms — failed the ±20% trust check).
- With `--calibration public`: **15.546 ms** (+1.3% vs 15.35 ms), with Qwen3-30B-A3B unseen during fitting.

Take that spot check with its caveats: it is a single third-party blog run with an unrecorded vLLM version, an assumed 300-token ShareGPT prompt length, and continuous-batching prefill interference in the measured mean. The 10% held-out-model median error (19% at p90) is the honest expectation before you measure your own server.

**What this calibration does not cover:**
- **TTFT and serving overhead.** Prefill efficiency stays at the default (`0.75`), and Lamport's unloaded TTFT (`17 ms`) excludes per-request serving overhead (HTTP, tokenisation, scheduling, waiting for the step in flight), which fitted to ~31 ms on vLLM H100 runs.
- **Engine version drift.** The shipped H100 calibration was fitted to `vllm/vllm-openai:v0.18.0` and `v0.21.0`. Newer vLLM releases, different attention backends or FP8 kernels can shift both bandwidth utilisation and host step time.
- **Your deployment.** `--calibration public` describes published vLLM runs, not your host. Run `lamport calibrate kit` / `lamport calibrate fit` on your hardware if you need a deployment-specific calibration.

## 4. Launch with `lamport serve`

`qwen3-2xh100.vllm.json` records the exact engine flags, verification tag (`vLLM v0.34.0 (62d4bc3c)`), `realisable: true`, empty `approximations` and `unrealised` lists, and SHA-256 hashes of the model config, machine file, workload and calibration:

```json
{
  "schema": "engine-launch-v1",
  "engine": "vllm",
  "verified_against": "vLLM v0.34.0 (62d4bc3c)",
  "replicas": 1,
  "devices_per_replica": 2,
  "args": [
    "--tensor-parallel-size", "2",
    "--max-num-seqs", "64",
    "--max-model-len", "32768",
    "--dtype", "bfloat16",
    "--kv-cache-dtype", "bfloat16"
  ],
  "env": {},
  "realisable": true,
  "approximations": [],
  "unrealised": []
}
```

Because `models/qwen3-30b-a3b` holds only `config.json` (no weights), pass the Hugging Face model ID (`Qwen/Qwen3-30B-A3B`) or a local checkpoint path to `lamport serve`. Preview the command without starting vLLM:

```sh
uv run lamport serve qwen3-2xh100.vllm.json --model Qwen/Qwen3-30B-A3B --dry-run
```

```text
CUDA_VISIBLE_DEVICES=0,1 vllm serve Qwen/Qwen3-30B-A3B --tensor-parallel-size 2 --max-num-seqs 64 --max-model-len 32768 --dtype bfloat16 --kv-cache-dtype bfloat16 --port 8000
```

Drop `--dry-run` to start the server. Operator flags (authentication, host binding, custom port) go after `--`; `lamport serve` executes vLLM directly without a shell, accepts only allow-listed planned flags, and refuses extra flags that silently override a planned flag unless you pass `--allow-override`:

```sh
uv run lamport serve qwen3-2xh100.vllm.json --model Qwen/Qwen3-30B-A3B --port 8000 -- --host 0.0.0.0 --api-key "$KEY"
```

## 5. Check it with `lamport bench ab`

Before trusting the plan on production traffic, run an A/B check on your 2× H100 host:

```sh
uv run lamport bench ab qwen3-2xh100.vllm.json \
  --model Qwen/Qwen3-30B-A3B \
  --workload workloads/azure-conv-2023.yaml \
  -o ab-qwen3-2xh100.json
```

### What `lamport bench ab` runs

1. **Seeded workload.** Draws `max(100, 5 × concurrency)` measured requests plus `concurrency` warm-up requests from `workloads/azure-conv-2023.yaml` (here 320 measured + 64 warm-up = 384 requests at concurrency 64; override with `--requests`, `--concurrency`, or `--seed`). Requests longer than `--max-model-len 32768` are redrawn. Prompts use random token IDs so prefix caching cannot distort the comparison, and requests set `min_tokens` and `ignore_eos` so both arms generate identical output lengths.
2. **Baseline arm first.** Starts vLLM on `CUDA_VISIBLE_DEVICES=0,1` with the vendor-rule baseline — tensor parallelism over all 2 devices, keeping only the plan's input formats and context limit (`--tensor-parallel-size 2 --max-model-len 32768 --dtype bfloat16 --kv-cache-dtype bfloat16`) and leaving scheduling/parallelism at vLLM's defaults — waits for `GET /health`, sends the 384 requests, and stops the server.
3. **Plan arm second.** Starts vLLM on the same two GPUs with `qwen3-2xh100.vllm.json` (which sets `--max-num-seqs 64`), replays the exact same seeded requests, and stops the server.
4. **Comparison and logs.** Writes `ab-qwen3-2xh100.json` (both summaries, every per-request record, and bootstrap comparisons) plus server logs `ab-qwen3-2xh100.baseline.0.log` and `ab-qwen3-2xh100.plan.0.log`.

### Reading the output

`lamport bench ab` prints four ratios (`plan / baseline`), each with a 95% percentile-bootstrap confidence interval (2,000 resamples; throughput computed over 10 equal time windows, latencies resampled in blocks of the requests started in each window):

```text
metric              baseline        plan  plan/base  95% CI         verdict
output tokens/s          ...         ...      ...    [..., ...]     better | worse | within 1% | no significant difference
mean TPOT                ...         ...      ...    [..., ...]     ...
median TTFT              ...         ...      ...    [..., ...]     ...
p99 TTFT                 ...         ...      ...    [..., ...]     ...
```

- **Verdict:** a metric is called `better` or `worse` only when its 95% confidence interval excludes `1.000` and it changed by at least 1%. A smaller change whose interval excludes `1.000` prints `within 1%`: restarting the same engine moves median TTFT by 0.1–0.4% on a deterministic replay. Otherwise it prints `no significant difference` (for this BF16 plan, baseline and plan share `tp=2`, so the default A/B tests the effect of `--max-num-seqs 64` against vLLM's default batch cap).
- **Warnings:** lines prefixed with `!` flag failed requests or requests that ended shorter than their requested output length (`ended_short`, which happens if an engine ignores `min_tokens`/`ignore_eos` and makes throughput non-comparable). Do not trust a run that reports warnings.
- **Checking prediction accuracy against your run:** inspect `plan.summary.tpot_s.mean` and `plan.summary.output_tok_s` in `ab-qwen3-2xh100.json` against Lamport's calibrated prediction (16.689 ms TPOT, 3,835 tok/s). Note that `lamport bench ab` replays mixed prefill and decode at concurrency 64, whereas the planner's `predicted` TPOT is the steady-state decode step (and `under load` simulates Poisson arrivals). If your measured mean TPOT is far outside the ±9–19% held-out-model band, run `lamport calibrate kit machines/h100x8-nvlink.yaml` and `lamport calibrate fit` on your host.

### Comparing a tied split

Because `tp=1 dp=2 pp=1 ep=True` (`1.039×`) sits inside the 10% tie band, you can test it directly against the TP=2 plan by passing `--baseline qwen3-2xh100.vllm.json` with a second launch file `qwen3-2xh100-ep.vllm.json` whose `args` are:

```json
[
  "--tensor-parallel-size", "1",
  "--data-parallel-size", "2",
  "--enable-expert-parallel",
  "--max-num-seqs", "32",
  "--max-model-len", "32768",
  "--dtype", "bfloat16",
  "--kv-cache-dtype", "bfloat16"
]
```

```sh
uv run lamport bench ab qwen3-2xh100-ep.vllm.json \
  --baseline qwen3-2xh100.vllm.json \
  --model Qwen/Qwen3-30B-A3B \
  --workload workloads/azure-conv-2023.yaml \
  -o ab-qwen3-ep-vs-tp.json
```

Here `--max-num-seqs 32` is per attention-DP rank (`64 / 2 = 32`), matching how Lamport maps `dp=2, ep=True` for vLLM. Both arms serve the exact same seeded requests on the same two GPUs, so the 95% confidence interval tells you whether the tie breaks in favour of TP=2 or DP=2+EP on your vLLM build.

If you run `lamport bench ab` on real GPUs and want to share the measurement, `python experiments/hackathon/score.py bench ab-qwen3-2xh100.json` checks the result file and formats a summary row (see [HACKATHON.md](../HACKATHON.md#1-measure-it-for-real)).
