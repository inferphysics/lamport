# Which way should two GPUs share one model, and when does the answer change?

This fixes the design for [Challenge 1](https://github.com/inferphysics/lamport/issues/32)
before the data it describes exists. The repository is at `4699049`. The
GPUs run the Lamport 0.5.0 release wheel and vLLM 0.34.0. Nothing in the planner, the benchmark or
the scorer is changed.

## The question

`lamport plan` ranks the ways to split a model by the time of one decode step. For Qwen3-4B on two
L40S it chooses tensor parallelism (TP2) at every point below. Lamport's own simulator, which also
counts the time spent reading prompts, prefers two full copies (DP2) once enough users are active.
Miniswarm reported that gap in [#225](https://github.com/inferphysics/lamport/issues/225), and
[#245](https://github.com/inferphysics/lamport/issues/245) is open for it. Both are about
predictions. This study measures which one is right, where the answer changes, and why.

## What I had already seen

I ran a pilot before writing this. These numbers are not predictions, and the study repeats them.
Qwen3-4B, 2x L40S, 1,024 tokens in, 256 out, output tokens/s:

| Users | TP2 | DP2 | P/D, direct copies | P/D, default | TP2, direct copies |
|---|---|---|---|---|---|
| 32 | 1,761 | 1,697 | 1,478 | 1,068 | not run |
| 128 | 2,293 | 3,158 | 2,574 | not run | 2,373 |

The TP2 and DP2 pairs used stock `lamport bench ab` in both launch orders (DP2/TP2 0.963 and 0.962
at 32 users, 1.377 and 1.376 at 128). The other columns are one run each.

**Not seen before this file was published:** 64 and 96 users, every prompt length other than
1,024, the real-traffic mix, PP2 at any point, and any H100 result.

## Setups

One model (`Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`, BF16), one machine
type (2x L40S on Modal, PCIe, no NVLink), one engine. Every setup can hold 128 running requests.

| Name | What runs |
|---|---|
| `tp2` | one server, every layer split over both GPUs |
| `dp2` | two servers, one full copy each, 64 running requests each; users split evenly |
| `pp2` | one server, half of the layers on each GPU |
| `pd-direct` | GPU 0 reads prompts, GPU 1 writes answers, KV moved by NIXL with direct GPU reads on |
| `tp2-direct`, `pd` | the same as `tp2` and `pd-direct`, with the other copy route |
| `tp2-again` | `tp2` once more at the end of every block: a control that should show no difference |

**Why two copy routes.** On these GPUs NCCL uses host memory by default, and so does NIXL: UCX
1.23.0 turns direct reads off when it finds no NVLink (`cuda_ipc_iface.c`, "cuda-ipc get zcopy
disabled as no nvlinks detected"). `copytest.py` measured 1.0 GB/s by default and 11.6 GB/s with
`UCX_CUDA_IPC_ENABLE_GET_ZCOPY=on` for the KV of one prompt. I use the faster route for the main
P/D setup so that it isn't judged on a default, and the vLLM default for TP2, because that is what
a user gets. Both routes are measured for both setups at three points.

P/D also needs `ucx_error_handling_mode=none`, from vLLM's NIXL guide, since Modal's sandbox exposes
no network interfaces to UCX. The client asks the prefill server first and then streams from the
decode server. There is no proxy in the path. A P/D run is invalid if vLLM reports no KV bytes
moved.

## Points

| Sweep | Prompt tokens | Output tokens | Users |
|---|---|---|---|
| Load | 1,024 | 256 | 32, 64, 96, 128 |
| Prompt length | 64, 256, 1,024, 2,048 | 256 | 128 |
| Real lengths | drawn from `workloads/azure-conv-2023.yaml` | same | 128 |

Closed loop through `lamport.bench.measure`. The first request of every user is warm-up and isn't
counted; then max(4 x users, 256) requests are. The requests are identical across setups within a
block. Each server first gets an unrecorded burst of 256 short requests.

## Order

Four blocks. A block is one machine and one pass over every setup. The four main setups follow a
Williams square, so each one runs once in every position and once directly after every other. The
starting point of the sweep moves by two in each block. Seeds are 2801 to 2804.

## Predictions

`predictions.json` holds all of them, written by `predict.py`. DP2/TP2:

| Prompt | Users | Planner's choice | Decode step only | With prompt reading | Simulator |
|---|---|---|---|---|---|
| 1,024 | 32 | TP2 | 0.72 / 0.73 | 0.86 / 0.82 | 0.88 / 0.85 |
| 1,024 | 64 | TP2 | 0.81 / 0.80 | 0.99 / 0.92 | 1.03 / 0.96 |
| 1,024 | 96 | TP2 | 0.87 / 0.85 | 1.07 / 1.01 | 1.11 / 1.04 |
| 1,024 | 128 | TP2 | 0.91 / 0.89 | 1.11 / 1.09 | 1.16 / 1.08 |
| 64 | 128 | TP2 | 0.83 / 0.80 | 0.87 / 0.83 | 0.88 / 0.84 |
| 256 | 128 | TP2 | 0.86 / 0.83 | 0.99 / 0.92 | 0.99 / 0.92 |
| 2,048 | 128 | TP2 (tie reported) | 0.94 / 0.92 | 1.17 / 1.12 | 1.22 / 1.15 |
| mix | 128 | TP2 | 0.92 / 0.90 | 1.17 / 1.14 | 1.05 / 1.02 |

Each cell is uncalibrated / with the public SGLang calibration for this machine. There is no vLLM
one. "With prompt reading" is the change I would propose: a server with `n` users spends `output`
decode steps plus `n` prompt reads to finish `n` requests. It needs two evaluations of the
existing cost model and no simulation.

What I expect, and what would prove me wrong:

1. **Load.** Interpolating my pilot in log(users), DP2/TP2 is about 1.17 at 64 users and 1.29 at
   96, and DP2 catches TP2 near 36 users. Wrong if the ratio doesn't rise with users.
2. **Cause.** If reading prompts is what TP2 loses on, DP2/TP2 at 128 users rises with prompt
   length. Wrong if the ratio at 64 tokens isn't at least 5% below the ratio at 1,024.
3. **Real lengths.** DP2 is at least 5% faster on the mix.
4. **P/D** with direct copies beats TP2 and loses to DP2 at 1,024 tokens and 128 users.
5. **PP2** is the slowest main setup at every point.
6. **Copies.** Direct copies make TP2 less than 5% faster. Default copies make P/D slower.
7. **Control.** `tp2-again` is within 2% of `tp2`.

## Analysis

`analysis.py`, fixed with this file. Ratios are taken inside a block. The estimate is the geometric
mean of the four blocks with a 95% t-interval on the logs. "Faster" or "slower" needs an interval
that excludes 1 **and** a difference of at least 5%. Otherwise it is "about equal", or "not
resolved" if the interval reaches past 5%. All blocks are printed. The predictors are compared on
how many points they call correctly and on their median error.

## Scored pair

Separate from the study, as I said on the issue: two H100 (`H100!:2` on Modal), Qwen3-4B, 1,024
in, 256 out, 128 users, seed 2901, stock `lamport bench ab`, with Lamport's plan against the engine
default. The plan uses the public H100 vLLM calibration. That calibration is for the 8-GPU machine,
so `h100/` holds a 2-GPU copy of both files with only the name, description and counts changed (see
change 7 for one label). The plan is DP2, and Lamport itself calls it a tie with TP2. The first pair
that finishes without warnings is the score, whatever it says. Then the reversed order and a
default-against-default control run on the same machine. They are reported and not scored.

## Rules for trouble

- A block where a server doesn't start, or where any request fails, is run again once from the
  start. Both attempts are reported.
- No point, setup or block is removed after seeing its speed.
- Anything I change after publishing this file goes in a "Changes" section here, with the reason.

## Changes

1. **1 January 2027, after the first point of the first block I ran (block 2, PP2, 64-token
   prompts).** One of 512 requests was marked as an error, "no tokens returned". The server had
   answered with status 200 and reported all 256 tokens. Lamport's client looks for the first piece
   of visible text, and this answer had none. Prompts are random tokens and generation ignores the
   end-of-text token, so a short prompt can lead to an answer made only of special tokens, which the
   server doesn't show as text. That isn't a failure of the setup, and running the block again would
   not remove it. A request like this (all tokens reported, no visible text) no longer triggers a
   rerun. It is counted and reported separately. I leave Lamport's client as it is, so these
   requests stay out of the throughput of every setup: one of them moves a point by 0.2%.

2. **1 January 2027, before any H100 measurement.** The first attempt at the scored pair never
   started. On two H100, vLLM's all-reduce is a FlashInfer kernel that needs a compiler or
   downloaded kernels, and my image, a plain `pip install vllm`, has neither. The engine default
   stopped with "Could not find nvcc" and no request was sent. I first planned to switch to
   vLLM's own image, but Modal could not use it (it did not detect Python there). I then added
   `flashinfer download-kernels` to my own image. The second attempt stopped with the same error,
   because this kernel isn't in that download. The image now starts from CUDA 13.0 with its
   compiler, as vLLM's does, and compiles the kernel while it is built. Neither attempt sent a
   request. The launches, workload, seed and order are unchanged.

3. **1 January 2027, after stopping the first attempt at all four blocks.** I gave every point of a
   block the same seed, so a server met the same prompts again at the next user count, and vLLM's
   prefix cache (on by default) skipped reading them. In the first attempt 84% of the prompt tokens
   of TP2 at 64 users came from that cache (`vllm:prompt_tokens_by_source_total`). That hides the
   very cost this study is about. I stopped all four blocks; 21 points had finished. Now
   every point has its own seed, the same for every setup, and a run stops if more than 1% of its
   prompt tokens come from a server's own cache. The pilot, the copy-route check and the H100 pair
   are not affected: their counters show no reuse, or each server runs a single point.

   I had seen all 21 results before restarting. They are in `data/stopped-first-attempt.json`: PP2
   and `pd-direct` in block 2 (8 and 7 points), TP2 in block 0 (4 points) and `pd` at 32 users in
   blocks 1 and 3. At 1,024 tokens and 128 users PP2 was already faster than TP2
   (3,004 against 2,413 tokens/s), so I knew before the restart that prediction 5 was probably
   wrong. The predictions above are unchanged.

   *Corrected later the same day:* the first version of this note listed only some of the results
   I had seen, and said "about 20 points".

4. **1 January 2027, after the study finished.** I added `why.py`, `pp_two_batches.py` and
   `figure.py`. I had added `collect.py`, which only packs the data, while the last blocks ran.
   `why.py` and `pp_two_batches.py` look for reasons in data I had already seen, so they are
   explanations and not tests, and the README labels them that way. The predictions and the points
   are as published before the first run. `analysis.py` changed once, as change 1 says: it counts
   complete answers without visible text separately from failures.

5. **2 January 2027, after the results were written up.** I added `recheck.py`, which repeats the
   results without `analysis.py` and over a second time window. It also found a vLLM warning in the
   logs of `pd` at 2,048 tokens in blocks 0 and 2: the KV of 56 and 176 requests may have expired
   before it was read. Those answers were complete, so the rerun rule did not trigger, but they may
   be wrong. I did not run the blocks again. The README says not to use that point.

6. **2 January 2027.** I added `pd_copy_time.py`. The simulator numbers for P/D in `predictions.json`
   leave the KV copy free, which I had not written down. The new script prices it with the measured
   copy speeds. `predictions.json` is unchanged.

7. **2 January 2027, after a review of the finished entry.**
   - **The TP2 copy-route comparison is void.** This file says `tp2` uses vLLM's default route. The
     logs of all four blocks show `NCCL_P2P_LEVEL=SYS`, the direct route, in `tp2`, `tp2-again`,
     `tp2-direct` and `pp2`. `study.py` sets it only for `tp2-direct`, and I could not find what set
     it for the rest (change 8 has the cause). The early check had shown the default route, and I did
     not check it again in the blocks. The README makes no claim from the study's `tp2` against
     `tp2-direct`.
   - `predict.py` gave the simulator 8,192 tokens per step. vLLM used 2,048 on these GPUs.
     `simulator_2048.py` repeats the simulator with 2,048. `predictions.json` is unchanged.
   - The H100 machine copy is from before #515, so it differs from the file at `4699049` in one more
     place: the confidence label of the compute figures (`vendor_doc`, now `assumed`). No
     number differs.

8. **2 January 2027, written before the run it describes.** Modal set the copy route. A new container
   with the study's image and size had `NCCL_P2P_LEVEL=SYS` in its environment before any of my code
   ran. A smaller container earlier that night, and the check before the study, did not have it.

   I now repeat the comparison that failed, with `routes.py`. It removes the variable, then runs
   `tp2` and `tp2-direct` through `study.py` on one machine, at the same three points. Two machines
   do this, one in each order. The run stops if a server log shows the wrong route. Prediction 6
   stands: direct copies make TP2 less than 5% faster. I report the result whatever it is, and it
   changes no other number.

   *Result, added after the run:* both machines came with the variable set. With it removed, `tp2`
   copied through host memory, and the logs confirm both routes. Direct copies made TP2 6% to 10%
   faster, so prediction 6 is wrong for TP2. The study's TP2 and PP2 had direct copies throughout.
   What Modal gave the two containers in the first paragraph is in
   `data/routes/modal-environment.json`.

9. **2 January 2027, corrections after another review.** No number changes.
   - "Both are about predictions", near the top, is wrong. #225 starts from a measured pair (#219) and
     has more measurements in its comments.
   - "On these GPUs NCCL uses host memory by default" is true of the machines I got. NCCL decides by how
     the GPUs are connected and by the CPU (`paths.cc`, 2.30.7), so another L40S server may differ.
   - In changes 7 and 8, TP2's "copy route" is the route of its all-reduces of 8 MiB and more. vLLM
     does the smaller ones directly either way.
   - Change 8 says "two machines". I can show two different pairs of GPUs, not two different servers.
     Its "smaller container" also had a plain image, not the study's.
   - `data/stopped-first-attempt.json` now has the prompt-token counters behind the 84% in change 3.
   - `routes.py` now also reads results that aren't packed.

Disclosure: I use an AI agent (Claude Code) for code, analysis and drafting. I am responsible for
all of it.
