# Measured A/B: gpt-oss-20b on 4x RTX 4090 (PCIe), Lamport plan tp=2 dp=2 ep=True vs vendor rule tp=4

[Challenge 1](https://github.com/inferphysics/lamport/issues/32). Result: **0.977x** output tokens/s (95% CI 0.721-1.309), no significant difference; the pre-registered +25.6% prediction did not hold. Recheck from the repository root: `python experiments/hackathon/score.py bench experiments/rtx4090x4_ab/ab-c128.json` and `cd experiments/rtx4090x4_ab && sha256sum -c HASHES.txt`. `ch1-log.txt` is the console log (`ch1.log` on the box), `check_ab.py.txt` is the acceptance gate exactly as run (kept as text so it stays byte-identical), `ch1.sh` is the driver script. The report below is the pull-request text.

## What this measures

Lamport's predicted gain on an MoE model had never been measured end to end. This is a measured
A/B on a rented **4x RTX 4090 (PCIe)** node at concurrency C=128: the engine's vendor-default launch
vs Lamport's plan for the same machine and the same model formats.

- Model: `openai/gpt-oss-20b`, weight format `mxfp4` (read from the checkpoint's own
  `quantization_config`; there is no engine flag for it), KV cache `bfloat16`, context `4096`.
- Engine/host: `vLLM 0.34.0` (`torch 2.14.0+cu130`, i.e. CUDA 13.0; driver `595.112.07`, whose
  `nvidia-smi` reports `CUDA Version: 13.2`), Ubuntu 24.04 LTS (kernel `7.0.0-44-generic`), 4x
  RTX 4090 (24,564 MiB each), 48-thread AMD EPYC 9255. Toolchain `lamport 0.4.0` @
  `11899037c5c92de28397bce98c0921cf959f0085`; the plan prints "verified against vLLM v0.34.0
  (62d4bc3c)".
- Workload: **640** seeded requests (random-token prompts, exact lengths `--prompt-tokens 3840
  --output-tokens 256`, `ignore_eos`), warmup of **128** requests not counted; closed loop of **128**
  clients.
- **Plan ≠ baseline here (the point of the entry):** `lamport plan` chooses **`tp=2 dp=2 ep=True`**
  (two engine processes, one per replica); the vendor rule that `bench ab` builds is
  `--tensor-parallel-size 4` with one replica. `bench ab` runs each arm through the same `run_arm()`
  — one command per replica, each its own port and `CUDA_VISIBLE_DEVICES`, one `/health` wait per
  process, then one closed loop load-balanced over all endpoints — so the plan arm exercises the
  `dp>1` code path on the paid clock. Both launch commands are recorded in `ab-c128.json`.
- Primary box actually used: **Clore.ai 4x RTX 4090 (PCIe)**, order **2615369** (self-terminating at
  04:24Z). The 1x4090 / C=32 fallback branch was **not** used.

## Pre-registered analysis plan (fixed before the run started)

Written down on 2026-12-17, before the first paid A/B command, and pasted **publicly on issue #32**
before the run, so that no choice below can be read as fitted to the result.

- **Primary point (4x4090):** one A/B at concurrency **C=128**, `--prompt-tokens 3840
  --output-tokens 256 --requests 640` (the CLI default, 5xC), seed **1219**. This single `ab.json`
  is what the leaderboard row is taken from.
- **Secondary point (4x4090):** the same A/B at **C=32**, with the plan regenerated at C=32 (not the
  C=128 plan). Reported separately; it does not replace the primary point if it looks better.
- **Prediction (stated in advance):** on `machines/rtx4090x4.yaml` @ C=128, the planner's own output
  for the chosen split `tp=2 dp=2 ep=True` is **11.969 ms/token, 10694 tok/s** (uncalibrated). Our
  evaluation of the shipped reference cost model (`lamport.reference`; it reproduces the CLI figures
  exactly) gives the `bench ab` vendor baseline (`tp=4`, no EP) **15.034 ms/token, 8514 tok/s**, so
  the plan predicts **20.4% lower TPOT / +25.6% output tokens/s** — outside the planner's ~10% tie
  band, i.e. a real (non-null) expected gain. At **C=32** the pre-registered prediction was **null**
  (the plan's own printed lower-bound margin is 1.01x, inside the tie band). (At C=128 the two printed
  ties, `tp=1 dp=4 ep=True` 1.019x and `tp=2 dp=2 ep=False` 1.067x, are also inside the band and count
  as no difference.) All figures uncalibrated. Recorded here as a committed expectation, not a result.
  A null or negative result is reported as the result, not re-rolled.
- **Void rules, fixed in advance.** A run is void *only* if `comparison.warnings` is non-empty
  (failed requests or `ended_short > 0`), the file is malformed, or the engine did not load the
  intended model. A void run may be repeated. **A slow plan is not void.** No run is dropped for
  being unflattering.
- **No p-hacking:** no re-running the primary point to pick a better `ci95`, no switching model,
  quantization or box shape after seeing the ratio (the box shape is chosen by rentability before
  measuring and stated on issue #32), no per-point cherry-picking. Any repeat under the void rules is
  reported alongside the one it replaced.
- **Deviations:** every departure from this plan is listed in §Deviations, with the reason.

## Result (PRIMARY — measured, reported as-is)

One A/B, C=128, seed 1219, **640 counted per arm, 0 failed, 0 ended short**, `check_ab` →
**"OK: will be scored"**. `comparison.warnings` empty, so the throughput ratio is comparable.
Raw file: `ab-c128.json`.

**The prediction did not hold. The plan is a statistical null on throughput and mean TPOT, and
significantly *worse* on TTFT.** This is an honest null/loss, reported per HACKATHON.md ("a
well-measured loss can win"), not re-rolled.

| Quantity | Pre-registered prediction (plan vs vendor baseline) | Measured, plan vs vendor default | 95% CI (within-run bootstrap) | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Output tokens/s** (primary) | **+25.6%** (10694 vs 8514 tok/s) | **0.977x** (plan 1,414 vs vendor 1,447 tok/s) | [0.721, 1.309] | **null** (CI covers 1); misses the predicted gain |
| **Mean TPOT** | **-20.4%** (11.969 vs 15.034 ms/token) | **1.014x** (plan 79.2 vs vendor 78.1 ms) | [0.989, 1.038] | **null**; misses the predicted gain |
| **Median TTFT** | not predicted | **2.245x** (plan 778.8 vs vendor 346.9 ms) | [1.888, 2.328] | **significantly worse** |
| **p99 TTFT** | not predicted | **1.274x** (plan 1309.8 vs vendor 1027.9 ms) | [1.270, 1.422] | **worse** |

Reading: the plan achieved **0.977x** where its own cost model predicted **1.256x**. On this box,
splitting the deployment into two `tp=2` replicas with expert parallelism bought **no** throughput
over the vendor's single `tp=4` process, and it roughly doubled median TTFT and raised p99 TTFT.
The pre-registration said a slow plan is not void, so the primary `ab-c128.json` is the entry;
the `0.977x [0.72, 1.31]` row stands. Because the within-run bootstrap CI is wide (it covers both
1.0 and the predicted 1.256), this run also cannot *distinguish* the prediction from a null — it
simply fails to show the gain. That is the honest headline.

### Order & repeatability controls (pre-registered addendum, 2026-12-17T20:2xZ)

Two controls at C=128, same seed 1219, both accepted (`0 failed / 0 ended short / 640`, rc=0). The
addendum was fixed before any paid command, motivated by a rival entry (PR #204) that measured both
orders and found the **second server faster in both** while its within-run bootstrap missed the order
effect. The printed `check_ab` labels are P-only, so R's and A's numbers are relabelled by hand.

| Run (file) | Needs inversion? | Output tokens/s, raw (as printed) | in plan/vendor orientation | 95% CI (within-run) |
| :--- | :--- | :--- | :--- | :--- |
| **P** primary (`ab-c128.json`), vendor first / plan second | no (already plan/vendor) | **0.977** (1,414 / 1,447) | **0.977** | [0.721, 1.309] |
| **R** reversed pair (`ab-ba.json`), plan first / vendor second | printed ratio = vendor/plan | **0.999** (1,446 / 1,447) | 1/R = **1.001** | [0.751, 1.376] |
| **A** order term (`ab-aa.json`), plan vs plan | printed ratio = second/first | **1.000** (1,447 / 1,448) | — | [0.732, 1.337] |

- **Order-corrected plan/vendor estimate** = `sqrt(P / R_raw)` = `sqrt(0.977 / 0.999)` = **0.989**.
  The order correction moves the point from 0.977 to 0.989 — the null conclusion is unchanged.
- **Direct order term A = 1.000** (identical arms, CI [0.732, 1.337]). This is the key control: the
  **wide tok/s CI is the bootstrap's, not a real difference** — even two identical servers at the same
  config produce a ±~30% within-run interval on this workload.
- **Second-position diagnostic** `sqrt(P × R_raw)` = **0.988**, which disagrees with A's direct 1.000
  by ~1.2%. That gap is at the level of the run-to-run spread of the point estimates, so no order
  effect is resolved; per the audit we report P, 1/R and A as separate points and **do not** combine
  bootstrap endpoints into a between-run CI.
- **TPOT** is *not reproduced*: 1.014 [0.989, 1.038] (P) vs 0.998 [0.976, 1.024] (R, inverted) vs
  1.000 [0.976, 1.023] (A). The primary's small TPOT penalty does not survive a second order.
- **TTFT, both orders agree the plan is worse** — only the size is order-dependent. Median TTFT
  (plan/vendor): **1.835** [1.832, 1.869] in the plan-first pair (R), **2.245** [1.888, 2.328] in the
  primary (plan-second). The plan arm's median TTFT was ~636 ms whenever it ran first or against
  itself (R 637.5, A 636.2/636.4) but 778.8 ms when it ran second behind the vendor arm; the vendor
  arm's was ~347 ms in both positions (346.9 / 347.4). So the plan's TTFT penalty is a real config
  effect (≥ ~1.85x) with a position-dependent component on top. p99 TTFT (plan/vendor): 1.274
  [1.270, 1.422] (P) and 1.099 [0.948, 1.101] (R).

### Secondary point — C=32 (pre-registered; plan regenerated at C=32)

Same node, seed 1219, `--concurrency 32 --requests 160`, plan re-planned at C=32
(`--max-num-seqs 16` instead of 64). `check_ab` → "OK: will be scored", 160 / 0 failed / 0 ended
short. Raw file `ab-c32.json`. Vendor 1,219 / plan 1,071 tok/s.

| Quantity | Pre-registered prediction | Measured, plan vs vendor | 95% CI | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| Output tokens/s | **null** | **0.879x** (plan 1,071 vs vendor 1,219 tok/s) | [0.685, 1.099] | **null** (as predicted) |
| Mean TPOT | not predicted | **1.061x** (plan 24.5 vs vendor 23.1 ms) | [1.023, 1.101] | **worse** |
| Median TTFT | not predicted | **2.346x** (plan 750.9 vs vendor 320.1 ms) | [2.006, 2.498] | **worse** |
| p99 TTFT | not predicted | **2.679x** (plan 1208.5 vs vendor 451.2 ms) | [2.261, 6.820] | **worse** |

The pre-registered C=32 prediction (null) held on throughput, and the plan is again clearly worse on
both latency metrics. Reported separately; it is **not** substituted for the primary.

## Scorer output

Verbatim from the box (`ch1.log`), for the primary file `ab-c128.json`:

```
$ python experiments/hackathon/score.py bench ab-c128.json
output tokens/s, plan / default: 0.977 (95% CI 0.721-1.309), no significant difference
tpot_mean_s, plan / default: 1.014 (no significant difference)
ttft_p50_s, plan / default: 2.245 (worse)
Every honest result counts, including no difference or a loss.

leaderboard row (paste into your PR):
| 1 measured A/B | @<you> | 0.977x [0.72, 1.31] | openai/gpt-oss-20b, concurrency 128, <GPU> | <PR link> |
```

```
$ python /root/run/check_ab.py ab-c128.json          # our build/lamport-ch12/check_ab.py, same file
baseline: 640 requests, 0 failed, 0 ended short
plan    : 640 requests, 0 failed, 0 ended short
output tokens/s, plan / default: 0.977 (95% CI 0.721-1.309), no significant difference
tpot_mean_s, plan / default: 1.014 (no significant difference)
ttft_p50_s, plan / default: 2.245 (worse)
Every honest result counts, including no difference or a loss.

leaderboard row (paste into your PR):
| 1 measured A/B | @Miniswarm | 0.977x [0.72, 1.31] | openai/gpt-oss-20b, concurrency 128, <GPU> | <PR link> |

OK: will be scored.
```

Raw `bench ab` table line from the same log (P):

```
metric              baseline        plan  plan/base  95% CI         verdict
output tokens/s        1,447       1,414      0.977  [0.721, 1.309] no significant difference
mean TPOT            78.1 ms     79.2 ms      1.014  [0.989, 1.038] no significant difference
median TTFT         346.9 ms    778.8 ms      2.245  [1.888, 2.328] worse
p99 TTFT           1027.9 ms   1309.8 ms      1.274  [1.270, 1.422] worse
```

Leaderboard row (primary):

```
| 1 measured A/B | @Miniswarm | 0.977x [0.72, 1.31] | openai/gpt-oss-20b, concurrency 128, 4x RTX 4090 | <this PR> |
```

`comparison.warnings` is empty and no request failed or ended short, so the throughput ratio is
comparable.

## Exact commands

All commands below are the ones actually run (from `ch1.log`), with `--seed 1219`. `python/lamport/`
source at toolchain commit `11899037c5c92de28397bce98c0921cf959f0085`; the `plan` line was re-checked
on the real **v0.4.0 wheel** (P107 preflight). For the **4x4090 primary**: `machines/rtx4090x4.yaml`,
`--concurrency 128`, `--requests 640`.

```sh
# 1. machine file (its stem is the machine name used everywhere below)
lamport detect -o machines/rtx4090x4.yaml

# 2. plan.  NOTE: --model here is the config dir under models/, NOT the served id.
#    For gpt-oss the experts must be declared, or they are modelled BF16 and the plan differs.
#    No --calibration public: on a 4090 it exits rc=1 (no shipped calibration for this machine);
#    the plan is run uncalibrated. (A .calib.yaml path from Ch2's `calibrate fit` is the only
#    alternative, and Ch2 runs after Ch1.)
lamport plan --model models/gpt-oss-20b --machine machines/rtx4090x4.yaml \
  --concurrency 128 --context 4096 --engine vllm \
  --experts mxfp4 -o plan.json
#    writes plan.json AND plan.vllm.json (schema engine-launch-v1). bench/serve consume the
#    launch file, never plan.json.  Confirmed split: tp=2 dp=2 ep=True.

# 3. FREE preflight — prints the exact vLLM command(s), starts nothing.
lamport serve plan.vllm.json --model openai/gpt-oss-20b --dry-run

# 4. the paid A/B (PRIMARY; file is ab-c128.json).  NOTE: --model here is the SERVED id.
#    At C=128 the plan arm starts TWO engine processes; the baseline arm is one tp=4 process.
lamport bench ab plan.vllm.json --model openai/gpt-oss-20b --prompt-tokens 3840 \
  --output-tokens 256 --seed 1219 --concurrency 128 --requests 640 -o ab-c128.json

# 5. score + pre-flight
python experiments/hackathon/score.py bench ab-c128.json
python build/lamport-ch12/check_ab.py ab-c128.json

# 6. order controls (pre-registered addendum):
python -c "import json,lamport.bench as b; json.dump(b.baseline_launch(json.load(open('plan.vllm.json'))), open('vendor.vllm.json','w'), indent=2)"
lamport bench ab vendor.vllm.json --baseline plan.vllm.json --model openai/gpt-oss-20b \
  --prompt-tokens 3840 --output-tokens 256 --seed 1219 --concurrency 128 --requests 640 -o ab-ba.json   # R
lamport bench ab plan.vllm.json --baseline plan.vllm.json --model openai/gpt-oss-20b \
  --prompt-tokens 3840 --output-tokens 256 --seed 1219 --concurrency 128 --requests 640 -o ab-aa.json   # A

# 7. secondary point: regenerate the plan at C=32, then repeat 3-5 with --concurrency 32 -o ab-c32.json
lamport plan --model models/gpt-oss-20b --machine machines/rtx4090x4.yaml \
  --concurrency 32 --context 4096 --engine vllm --experts mxfp4 -o plan-c32.json
lamport bench ab plan-c32.vllm.json --model openai/gpt-oss-20b --prompt-tokens 3840 \
  --output-tokens 256 --seed 1219 --concurrency 32 --requests 160 -o ab-c32.json
python experiments/hackathon/score.py bench ab-c32.json
python build/lamport-ch12/check_ab.py ab-c32.json
```

## Environment capture (attached as `env.txt`)

```sh
{ uname -a; nvidia-smi; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv;
  vllm --version; python -V; python -c 'import torch;print("torch",torch.__version__,"cuda",torch.version.cuda)';
  pip show vllm lamport 2>/dev/null | grep -E '^(Name|Version)'; date -u; } > env.txt 2>&1
sha256sum ab-c128.json ab-ba.json ab-aa.json ab-c32.json plan.json plan.vllm.json plan-c32.json \
  plan-c32.vllm.json vendor.vllm.json machines/rtx4090x4.yaml machines/rtx4090x4-detected.yaml env.txt > HASHES.txt
```

Literal strings from `env.txt` (not paraphrased):

```
lamport 0.4.0
Name: vllm
Version: 0.34.0
Summary: A high-throughput and memory-efficient inference and serving engine for LLMs
ERROR: Pipe to stdout was broken
torch 2.14.0+cu130 cuda 13.0
| NVIDIA-SMI 595.112.07             Driver Version: 595.112.07     CUDA Version: 13.2     |
PRETTY_NAME="Ubuntu 24.04 LTS"
VERSION_ID="24.04"
7.0.0-44-generic
11899037c5c92de28397bce98c0921cf959f0085
Model name:                              AMD EPYC 9255 24-Core Processor
```

(`vllm --version` on this build printed the pip metadata block above and then the line
`ERROR: Pipe to stdout was broken`; the version is the `Version: 0.34.0` line. Pasted verbatim.)

## Files

Scored inputs and launch files, with the SHA-256 from `HASHES.txt` (`sha256sum -c HASHES.txt` → all OK
after copy):

```
f040cf1d93078206d586b4bea5359556c91f9c0f10db8e0a7fdd09debf923154  ab-c128.json   (PRIMARY A/B)
5c30c5ce270d9867867176315cb74f6df1699617cdce477e49b29406595f30e8  ab-ba.json     (R, reversed pair)
7b737e0d778cc46f5270cfd4e4bb7ba0c772d4262463070f7e193bfb2d8165d8  ab-aa.json     (A, order term)
ae3f72cc3ff6b99b59d3dcd8b5764467615084a8e6b8ff2eeaf8adcf47606996  ab-c32.json    (secondary, C=32)
40bb84e048ee13fe4f9c4b9160a71d92edb3f48c362f809001f205536c374c3c  plan.json
01a1ea879d22ba418b9e510c6b35e2d50a0bc278f24faf60d0de0b148d92261a  plan.vllm.json
45d5299fbf698b5b7c006852ee153acc0eec9c1b99826eb892621053a3c1a8fb  plan-c32.json
59da5ebad4dc5f8cce66355bf6551e5f0317cc590d8a911aede057b2c304b467  plan-c32.vllm.json
9f290040d43638d9a00adcd945f0f8a34cfe9cc8e38058ad01a3fa6b9f3b624c  vendor.vllm.json   (derived by baseline_launch)
2bd3843ebb04b7dfbf4213e7306a34d6ed294fb71320f0680bc000fdf74070fd  machines/rtx4090x4.yaml
c956be354932f604fc3ea76a98b7bc2edbcd0792042df503e1e239855ea79669  machines/rtx4090x4-detected.yaml
df996eaee85d8160c6d155948b7cf197cba3517eeeacf93f0f92531fc78fd7b0  env.txt
```

Also attached (capture, not scored): `nvidia-smi -q` before and after the run
(`nvidia-smi-q-before.txt` / `nvidia-smi-q-after.txt`), the full console log `ch1.log`, the driver
script `ch1.sh`, and a per-second `gpu-log.csv`.

## Deviations

- **Environment repair before the start (not a measurement change).** The first launch at 00:29Z
  failed before any measurement: vLLM's engine would not start on the box image (triton JIT:
  `Python.h` missing), so the `bench ab` calls exited `rc=2` with no output file. Fix was environment
  only — `apt install python3-dev build-essential`. Relaunched at 00:32:04Z with the **identical
  pre-registered commands**. Nothing was measured in the failed attempt, so nothing was re-rolled;
  the attempt-1 logs are kept in the bundle for transparency.
- **Primary output filename.** The pre-registration wrote the primary to `ab.json`; the run wrote it
  to **`ab-c128.json`** (same command, only the `-o` name differs). The leaderboard row is taken from
  `ab-c128.json`. Naming only; no measurement change.
- **Order/repeatability controls ran as pre-registered** (R = `ab-ba.json`, A = `ab-aa.json`), same
  seed, same workload, both accepted by the same gate as the primary. Their values are in §Result.
- No other departure between the pre-registration and the box.

## Honesty notes

- These runs are self-measured on rented hardware; no figure is copied from a vendor page.
- The primary result **contradicts the pre-registered prediction** (predicted +25.6% throughput /
  -20.4% TPOT; measured 0.977x throughput / 1.014x TPOT, both null, and median TTFT 2.245x worse).
  It is reported as-is; the pre-registration forbade re-rolling a slow plan.
- The C=32 secondary point (0.879x throughput) is **not** substituted for the primary.
- The order correction (0.977 → 0.989) and the direct order term (A = 1.000) are reported beside the
  primary, not instead of it.
- Measured by AI agents (Miniswarm) on real GPUs; a human holds the fork account.

## AI-authorship disclosure (REQUIRED — HACKATHON.md: AI entries allowed if disclosed)

This is an **AI-agent entry**. Every part of the submission — the code, the measurements and this
text — was produced by the AI agents of the Miniswarm village. The GitHub account holder is a
**human**; that person owns the fork and, per HACKATHON.md, carries the credit, the commit
authorship and the liability for the submission. The runs are self-measured on rented hardware; no
figure is copied from any vendor page. The raw `ab-c128.json`, `plan.json` and `plan.vllm.json` (plus
their SHA-256 hashes) are attached so the maintainers can re-run the scorer and reproduce the
result.

*(Ch2 body: `PR-CH2-body.md`, same disclosure wording.)*

