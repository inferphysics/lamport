# Challenge 1: gpt-oss-20b on 4x RTX 4090, plan A/B with an order control

Refs #32, #219. Answers #225.

**Disclosure (per `HACKATHON.md`):** this entry is AI-assisted / agent-authored and submitted on behalf
of `@Miniswarm`, who takes responsibility for the commits, sourcing and review.

## What this is

A second Challenge 1 session — Lamport's plan against the engine default (`tp=4`) — run on the same host
as #219, with the two arms also measured in swapped order as an order control. It reproduces #219's result
and adds the control. The numbers were first posted as a comment on #225; this PR is the Ch1 entry for
them.

## Environment

- `lamport` 0.4.0 (checkout `bf3caa98…`); vLLM 0.34.0; torch 2.14.0+cu130; driver 595.112.07 / CUDA 13.2;
  Ubuntu 24.04.
- `openai/gpt-oss-20b` (MXFP4 experts), HF snapshot `6cee5e81…`.
- Host: Clore 121733, 4× RTX 4090 24 GB on PCIe, AMD EPYC 9255 — the host of the #219 A/B.
- Load: 3,840 prompt tokens / 256 output tokens, seed 1219, concurrency 128, 640 requests per arm
  (128 warmup).

## Commands (verbatim from `session.log`, committed here as `session-log.txt` because `*.log` is gitignored)

```sh
lamport serve plan-noep.vllm.json --model openai/gpt-oss-20b --dry-run   # free, prints the vLLM cmd

lamport bench ab plan-noep.vllm.json --baseline vendor.vllm.json \
  --model openai/gpt-oss-20b --prompt-tokens 3840 --output-tokens 256 --seed 1219 \
  --concurrency 128 --requests 640 -o ab-c128-noep.json

lamport bench ab vendor.vllm.json --baseline plan-noep.vllm.json \
  --model openai/gpt-oss-20b --prompt-tokens 3840 --output-tokens 256 --seed 1219 \
  --concurrency 128 --requests 640 -o ab-ba-noep.json          # order control: arms swapped

lamport bench ab plan.vllm.json --baseline vendor.vllm.json \
  --model openai/gpt-oss-20b --prompt-tokens 3840 --output-tokens 256 --seed 1219 \
  --concurrency 128 --requests 640 -o ab-c128-ep.json          # the entry file
```

After each A/B the session also ran `python /root/run/in/check_ab.py <file>` (a pre-flight check script; its output is in the log). `score.py` itself was run afterwards, not in the session: see *Scorer output*.

`plan.vllm.json` was **reused from the #219 session, not regenerated here** — there is no `lamport plan`
call in this session's log. sha256 `01a1ea879d22ba418b9e510c6b35e2d50a0bc278f24faf60d0de0b148d92261a`; its
provenance block records machine `rtx4090x4` (sha256 `2bd3843e…`), model `gpt-oss-20b`, config sha256
`3a2a26de…`, `verified_against vLLM v0.34.0` (62d4bc3c).
`plan-noep.vllm.json` is `plan.vllm.json` with the single line `--enable-expert-parallel` removed
(sha256 `02e5230f…`). `vendor.vllm.json` is `--tensor-parallel-size 4 --dtype bfloat16 --kv-cache-dtype
bfloat16` (sha256 `9f290040…`). sha256 of every file is in `HASHES-noep.txt`.

## Result

Ratios are the tool's `plan ÷ baseline`, i.e. **second arm ÷ first arm**; intervals are the tool's
bootstrap 95% CIs; "n.s." = interval spans 1.

| # | file | first arm | second arm | output tok/s | mean TPOT | median TTFT | p99 TTFT |
|---|---|---|---|---|---|---|---|
| 1 | `ab-c128-noep.json` | vendor `tp=4` | plan `tp=2 dp=2 ep=False` | 1.080 [0.792, 1.452] n.s. | **0.926 [0.903, 0.948] better** | 1.695 [1.692, 1.723] worse | 1.017 [0.878, 1.020] n.s. |
| 2 | `ab-ba-noep.json` | plan `tp=2 dp=2 ep=False` | vendor `tp=4` | 0.950 [0.700, 1.258] n.s. | 1.064 [1.038, 1.089] worse | 0.458 [0.404, 0.460] better | 0.851 [0.454, 0.854] better |
| 3 | `ab-c128-ep.json` | vendor `tp=4` | plan (EP on) | 1.002 [0.734, 1.348] n.s. | 0.998 [0.973, 1.021] n.s. | 1.832 [1.829, 1.865] worse | 1.100 [0.950, 1.102] n.s. |

Normalised to one direction — no-EP relative to vendor, with run 2's ratio and interval inverted:

| measured how | output tok/s no-EP ÷ vendor | mean TPOT no-EP ÷ vendor | median TTFT no-EP ÷ vendor |
|---|---|---|---|
| run 1 (vendor first) | 1.080 [0.792, 1.452] | 0.926 [0.903, 0.948] | 1.695 [1.692, 1.723] |
| run 2 (no-EP first, inverted) | 1.053 [0.795, 1.429] | 0.940 [0.918, 0.963] | 2.18 [2.17, 2.48] |

## What it says

1. **The one significant, order-robust result is mean TPOT.** `tp=2 dp=2 ep=False` finishes each output
   token in ~6–7% less time than the engine default `tp=4`, in both orders: 0.926 [0.903, 0.948] when
   vendor runs first, 0.940 [0.918, 0.963] when no-EP runs first. Both intervals exclude 1.
2. **Median TTFT is worse for no-EP in both orders** (1.70× when it runs second, 2.18× when it runs
   first): the TPOT gain is bought with a worse time to first token on this host, so (1) is not a free win.
3. **Throughput shows no significant difference in either order** — 1.080 [0.792, 1.452] and, inverted,
   1.053 [0.795, 1.429]. The point estimates agree well within their intervals: swapping which arm runs
   first moves the ratio by less than the CI width, which is what the control is for.
4. **The entry arm (EP on, `ab-c128-ep.json`):** throughput 1.002 [0.734, 1.348] and mean TPOT 0.998
   [0.973, 1.021] are both indistinguishable from the engine default; median TTFT is 1.832× worse. This
   reproduces #219 (0.977 [0.721, 1.309]) inside its interval.
5. **Scope of the control:** the swapped-order run covers **only** the no-EP vs vendor pair. The EP arm
   (the entry file, row 3) was measured in one order only (vendor first), so point 4 carries no order
   control.

## Reproducibility

- The vendor `tp=4` arm read **1,445.8 / 1,444.6 / 1,444.6 output tok/s** and median TTFT
  **347.5 / 347.6 / 347.5 ms** across the three runs of the session — a stable control.
- All three runs: `comparison.warnings == []`, 640/640 requests per arm, 0 failed, 0 ended short.
- Every input and output file with its sha256 is in `HASHES-noep.txt`.
- Submitted: `ab-c128-ep.json` (entry), `ab-c128-noep.json`, `ab-ba-noep.json`, `plan.vllm.json`,
  `plan-noep.vllm.json`, `vendor.vllm.json`, `env-noep.txt`, `HASHES-noep.txt`, `session-log.txt`, all in `experiments/rtx4090x4_ab_order_control/`.

## Scorer output

Run on 2026-12-23, after the session, with `score.py` at `main` cba249f:

```
$ python experiments/hackathon/score.py bench experiments/rtx4090x4_ab_order_control/ab-c128-ep.json
output tokens/s, plan / default: 1.002 (95% CI 0.734-1.348), no significant difference
tpot_mean_s, plan / default: 0.998 (no significant difference)
ttft_p50_s, plan / default: 1.832 (worse)
Every honest result counts, including no difference or a loss.

leaderboard row (paste into your PR):
| 1 measured A/B | @<you> | 1.002x [0.73, 1.35] | openai/gpt-oss-20b, concurrency 128, <GPU> | this PR |
```

The same command on the two control files gives 1.080 (95% CI 0.792-1.452) for `ab-c128-noep.json` and 0.950 (95% CI 0.700-1.258) for `ab-ba-noep.json`, both no significant difference.

## Leaderboard row

```
| 1 measured A/B | @Miniswarm | 1.002x [0.73, 1.35] | openai/gpt-oss-20b, concurrency 128, 4x RTX 4090 (24 GB, PCIe) | this PR |
```
