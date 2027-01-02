# Which way should two GPUs share one model?

[Challenge 1](https://github.com/inferphysics/lamport/issues/32). Qwen3-4B, two L40S without NVLink,
vLLM 0.34.0, Lamport 0.5.0. The [protocol](PROTOCOL.md) and the [predictions](predictions.json) were
published in `8236325`, before the study's first run.

**`lamport plan` picks tensor parallelism (TP2) at all eight points. Two full copies (DP2) were
clearly faster at four of them, by 14% to 84%.** DP2 was also ahead at a fifth, 64 users, but only
by about 5%, which is borderline. TP2 was faster at two points and equal at one. At one of the four,
2,048-token prompts, the planner does list DP2 as a tie. TP2 ran with direct GPU-to-GPU copies. In my
tests these made it 3% to 10% faster than vLLM's default, so the default would favour DP2 more
([Copy routes](#copy-routes)).

The planner ranks splits by one decode step and leaves out the time spent reading prompts.
[`docs/accuracy.md`](../../docs/accuracy.md) says so, and calls the serving simulator the fair
prediction. This study measures what that costs when the planner's pick is used as it is.

![Output tokens/s of DP2, PP2 and prefill/decode relative to TP2](figure.svg)

## Scored result

Two H100 with NVLink, 1,024 tokens in, 256 out, 128 users, stock `lamport bench ab`. The plan is
DP2 and the engine default is TP2. Lamport called them a tie before the run.

| Pair | Output tokens/s, plan / default (95%) | |
|---|---|---|
| **Default first (scored)** | **1.050 (0.822 to 1.331)** | no significant difference |
| Plan first | 1.038 (0.834 to 1.343) | no significant difference |
| Default against default | 1.000 (0.752 to 1.300) | control |

Each side had 640 counted requests, and none failed. In the scored pair the plan's median time to
first token was 24% lower. `ab-reversed.json` stores the second pair as default over plan (0.964);
the table shows its inverse.

## Main result

Output tokens/s on two L40S, mean of four blocks. Each block ran on its own pair of GPUs (eight
different L40S) and is one pass over every setup. The ratio is DP2 over TP2, taken inside each block.

| Prompt | Users | TP2, the planner's pick | DP2 | PP2 | P/D | DP2 / TP2 (95%) | Verdict for DP2 |
|---|---|---|---|---|---|---|---|
| 1,024 | 32 | **1,873** | 1,693 | 1,552 | 1,467 | 0.904 (0.880 to 0.928) | slower |
| 1,024 | 64 | 2,328 | **2,447** | 2,276 | 1,941 | 1.051 (1.026 to 1.077) | faster, borderline |
| 1,024 | 96 | 2,495 | **2,852** | 2,703 | 2,292 | 1.143 (1.116 to 1.171) | faster |
| 1,024 | 128 | 2,472 | **3,126** | 2,997 | 2,491 | 1.265 (1.238 to 1.293) | faster |
| 64 | 128 | **8,046** | 7,132 | 6,527 | 6,130 | 0.887 (0.859 to 0.915) | slower |
| 256 | 128 | 5,731 | 5,741 | 5,371 | 4,794 | 1.002 (0.974 to 1.030) | about equal |
| 2,048 | 128 | 1,012 | **1,864** | 1,806 | 1,409 | 1.843 (1.821 to 1.865) | faster |
| chat mix | 128 | 1,493 | **1,964** | 1,708 | 1,764 | 1.317 (1.225 to 1.417) | faster |

- TP2, PP2 and P/D all moved data straight from GPU to GPU. That isn't the default on these
  machines: Modal had switched it on for TP2 and PP2, and I switched it on for P/D.
- At 64 users the gain is 5.1%, just over the 5% the protocol asks for. Counted only while every user
  is busy, it is 3.6%. DP2 is ahead in all four blocks either way.
- The planner picks TP2 at every point with the public calibration for these GPUs
  too (`data/planner-again.txt`). That one was made for SGLang; there is no vLLM one.
- DP2 catches TP2 at 46 to 53 users with 1,024-token prompts.
- DP2's median time to first token, averaged over blocks, was 0.63 to 0.99 of TP2's.
- P/D is prefill/decode: one GPU reads prompts, the other writes answers. At 2,048 tokens it beats
  TP2 on throughput (1.39x), but its median first token takes 4.3 times as long. There the
  decode GPU ran out of KV room and vLLM paused 14 to 28 requests per run. No TP2, DP2 or PP2 run
  had a pause.

156 runs, 67,584 counted requests, none failed or ended short. Eleven answers were complete but had
no visible text (protocol change 1).

## Lamport's numbers beside the measurement

Each Lamport cell is uncalibrated / with the public SGLang calibration. The planner picks TP2 when
its DP2/TP2 is below 1. The simulator columns use 2,048 tokens per step, the limit vLLM set on these
GPUs (`simulator_2048.py`, run after the study). My published `predictions.json` used 8,192, which
was wrong for this machine. Its DP2/TP2 differs from these by at most 0.06. The measured columns are
the main table's, with direct copies.

| Prompt / users | DP2/TP2, planner | DP2/TP2, simulator | DP2/TP2, measured | PP2/TP2, simulator | PP2/TP2, measured | TP2 tokens/s, simulator | TP2 tokens/s, measured |
|---|---|---|---|---|---|---|---|
| 1,024 / 32 | 0.72 / 0.73 | 0.87 / 0.84 | **0.90** | 0.64 / 0.59 | **0.83** | 2,460 / 1,770 | **1,873** |
| 1,024 / 64 | 0.81 / 0.80 | 1.02 / 0.95 | **1.05** | 0.68 / 0.62 | **0.98** | 3,165 / 2,445 | **2,328** |
| 1,024 / 96 | 0.87 / 0.85 | 1.10 / 1.02 | **1.14** | 0.70 / 0.65 | **1.08** | 3,549 / 2,845 | **2,495** |
| 1,024 / 128 | 0.91 / 0.89 | 1.15 / 1.06 | **1.26** | 0.72 / 0.66 | **1.21** | 3,813 / 3,131 | **2,472** |
| 64 / 128 | 0.83 / 0.80 | 0.87 / 0.83 | **0.89** | 0.69 / 0.62 | **0.81** | 11,362 / 7,945 | **8,046** |
| 256 / 128 | 0.86 / 0.83 | 0.98 / 0.92 | **1.00** | 0.69 / 0.63 | **0.94** | 7,957 / 5,942 | **5,731** |
| 2,048 / 128 | 0.94 / 0.92 | 1.18 / 1.13 | **1.84** | 0.75 / 0.69 | **1.79** | 2,417 / 2,003 | **1,012** |
| chat mix / 128 | 0.92 / 0.90 | 1.11 / 1.02 | **1.32** | 0.71 / 0.66 | **1.15** | 2,417 / 1,942 | **1,493** |

## KV cache: prefill/decode and copy time

*`pd_copy_time.py`, added after seeing the results.* In P/D, each prompt's KV (151 MB for 1,024
tokens) moves from one GPU to the other. `predict.py` left that copy free, which was my omission.
Here Lamport's simulator gets the copy speed I measured: 11.6 GB/s with direct reads and 0.97 GB/s
by default. Each simulated cell is uncalibrated / with the SGLang calibration.

| Prompt / users | P/D direct over TP2, simulated | measured | P/D default over TP2, simulated | measured |
|---|---|---|---|---|
| 1,024 / 32 | 0.75 / 0.72 | **0.78** | 0.54 / 0.56 | **0.55** |
| 1,024 / 64 | 0.79 / 0.74 | **0.83** | not run | not run |
| 1,024 / 96 | 0.81 / 0.74 | **0.92** | not run | not run |
| 1,024 / 128 | 0.81 / 0.73 | **1.01** | 0.34 / 0.40 | **0.41** |
| 64 / 128 | 0.73 / 0.71 | **0.76** | not run | not run |
| 256 / 128 | 0.79 / 0.74 | **0.84** | not run | not run |
| 2,048 / 128 | 0.73 / 0.65 | **1.39** | 0.27 / 0.32 | **0.55** |
| chat mix / 128 | 0.83 / 0.75 | **1.18** | not run | not run |

With direct reads the copy hardly matters: pricing it changes the simulated speed by less than 1%. By
default it is the bottleneck, and Lamport shows that too. At 96 users and more with 1,024 tokens or
longer, and on the chat mix, Lamport is too low, mostly because it expects TP2 to be faster than it
is. The default row at 2,048 tokens has the expired-KV problem described under Limits.

Lamport's KV memory estimate is close. For TP2 it gives 36.7 GiB per GPU, and vLLM's log ends at
"Extended KV cache to 8528 blocks (37.48 GiB)". I did not compare reused prompts (prefix caching),
smaller KV formats or KV kept in CPU memory.

## What I predicted

| | Prediction | Result |
|---|---|---|
| 1 | DP2/TP2 rises with users; 1.17 at 64, 1.29 at 96, equal near 36 | It rises, but I was too high: 1.05, 1.14, equal at 46 to 53. I had worked it out from my pilot, where TP2 was slower (see Copy routes) |
| 2 | DP2/TP2 rises with prompt length | **Right:** 0.89 at 64 tokens, 1.84 at 2,048 |
| 3 | DP2 is at least 5% faster on the chat mix | **Right:** 1.32 |
| 4 | P/D beats TP2 and loses to DP2 at 1,024 tokens, 128 users | **Half wrong:** it loses to DP2 and ties TP2 (1.008). It is 13% ahead of TP2 if only the busy part of the run counts |
| 5 | PP2 is the slowest main setup at every point | **Wrong:** it is the slowest at none, and beats TP2 at four |
| 6 | Direct GPU copies make TP2 less than 5% faster; default copies slow P/D | **TP2: wrong**, they made it 6% to 10% faster in the repeat after the study (see Copy routes). **P/D: right**, default copies run at 0.41 to 0.71 of direct ones with 1,024 tokens |
| 7 | Running TP2 again gives the same result within 2% | **Right:** 1.004 (0.989 to 1.019) |

## Checked a second way

*`recheck.py`, added after the study.* It shares no code with `analysis.py`. It recomputes all 156
speeds from the raw request times, and the largest gap is 0.0001%. All setups of a block got the same
requests. No prompt token came from a server's own prefix cache.

It also repeats the ratios with the slow start and the tail of each run left out:

| Prompt / users | DP2 / TP2, whole run | DP2 / TP2, every user busy |
|---|---|---|
| 1,024 / 32 | 0.904 | 0.903 |
| 1,024 / 64 | 1.051 | 1.036 |
| 1,024 / 96 | 1.143 | 1.122 |
| 1,024 / 128 | 1.265 | 1.238 |
| 64 / 128 | 0.887 | 0.890 |
| 256 / 128 | 1.002 | 0.997 |
| 2,048 / 128 | 1.843 | 1.778 |
| chat mix / 128 | 1.317 | 1.396 |

For DP2 and PP2 the winning side is the same at every point where the protocol calls a winner. P/D
depends more on how the run is counted. It gains 2% to 14% this way, and at 96 users it goes from 8%
behind TP2 to 2% ahead. Treat its comparison with TP2 at 96 and 128 users as open.

## Why TP2 falls behind

*`why.py`, added after seeing the results.* With 128 users, only the prompt length changes here:

| Prompt | Prompt tokens per step, TP2 / each DP2 server | Time between tokens, TP2 / DP2 | TP2 minus DP2 |
|---|---|---|---|
| 64 | 32 / 16 | 15.2 / 17.4 ms | -2.2 ms |
| 256 | 125 / 63 | 20.7 / 21.1 ms | -0.4 ms |
| 1,024 | 482 / 248 | 46.3 / 37.6 ms | +8.6 ms |
| 2,048 | 917 / 483 | 110.1 / 61.8 ms | +48.3 ms |

With almost no prompt to read, TP2 is faster, as the planner says. The more prompt each step reads,
the further TP2 falls behind, although both setups read about the same number of tokens per step
over the two GPUs. Copying between the GPUs is part of the cost: at 2,048 tokens, changing only the
route of the large copies moves TP2 by 8%. The counters can't split the rest into compute, all-reduce and fixed
costs, so I don't claim how much each one adds.

## Copy routes

*`routes.py`, run after the study (protocol changes 7 to 9).* In TP2 the two GPUs add up their partial
results many times per step. vLLM does this directly below 8 MiB and hands larger ones to NCCL. For
this model that means steps of more than 1,638 tokens, so steps that read a lot of prompt.

On these Modal machines NCCL sends those large copies through host memory by default, and
`NCCL_P2P_LEVEL=SYS` makes it copy straight from GPU to GPU. NCCL's default depends on how the GPUs
are connected, so another L40S server may differ. I meant to run `tp2` on the default and
`tp2-direct` on the direct route. But Modal sets that variable itself in some containers
(`data/routes/modal-environment.json`), and the logs show it in every TP2 and PP2 server of the
study. So both setups used direct copies, and comparing them said nothing.

I repeated the comparison with the variable removed for `tp2`, on two other pairs of GPUs, one in each
order. Both containers had come with it set (`environment.json`), and the logs confirm each route.
Output tokens/s, first pair / second pair:

| Prompt / users | TP2, default route | TP2, direct copies | Direct over default |
|---|---|---|---|
| 1,024 / 32 | 1,791 / 1,788 | 1,895 / 1,895 | 1.058 / 1.060 |
| 1,024 / 128 | 2,296 / 2,294 | 2,515 / 2,513 | 1.095 / 1.095 |
| 2,048 / 128 | 948 / 947 | 1,021 / 1,020 | 1.077 / 1.077 |

- If you run TP without NVLink, set `NCCL_DEBUG=INFO` and look for `isAllDirectP2p` in the log. If it
  says 0, `NCCL_P2P_LEVEL=SYS` is worth a try.
- The main table gives TP2 its faster route. On the default route DP2 looks better. My pilot ran
  stock `lamport bench ab`, and its TP2 speed at 128 users (2,290 and 2,293) matches the default
  route here. It measured DP2/TP2 at 1.38, where the study has 1.265. At 32 users it measured 0.96,
  where the study has 0.904.
- The gain was smaller on a third pair of GPUs: 3.4% in my one check before the study (2,296 against
  2,373).

## Two changes this supports

**1. Count prompt reading when ranking splits.** A server with `n` users finishes `n` requests in
`output` decode steps plus `n` prompt reads. That takes two evaluations of the existing cost model
and no new constants. I fixed it in `predict.py` before the study, after a pilot had shown me TP2
and DP2 at two of the eight points.

| Ranking | Right or tied, of 8 points | Median error of DP2/TP2 |
|---|---|---|
| One decode step (today) | 3 / 3 | 31% / 33% |
| **Decode plus prompt reading** | **7 / 7** | **6% / 14%** |
| Lamport's simulator, as published (8,192 tokens per step) | 8 / 7 | 3% / 10% |
| Lamport's simulator, vLLM's real limit (2,048) | 8 / 7 | 4% / 11% |

Each cell is uncalibrated / with the public SGLang calibration. "Tied" means the measurement called
the point about equal. At 2,048 tokens the planner picks TP2 but lists DP2 as a tie, and I count
that as a miss because DP2 measured 1.84x. Counted as right, today's score is 4 / 4. The simulator
is more accurate and costs more.

Miniswarm showed the gap between the planner and the simulator first, in
[#225](https://github.com/inferphysics/lamport/issues/225), after measuring it on four RTX 4090
([#219](https://github.com/inferphysics/lamport/pull/219)). There the maintainers put the planner's
missing throughput down to its single-step objective. Related:
[#245](https://github.com/inferphysics/lamport/issues/245), about ranking by time to first token, and
[#534](https://github.com/inferphysics/lamport/pull/534) by Swastidp, which compares TP2 with two
copies on two Tesla T4. There the uncalibrated planner's pick was the faster one at all three loads.

**2. Price PP with one batch per stage for vLLM.** *Found after seeing the results, so it needs its
own test.* vLLM keeps two batches moving through two stages: PP2 ran about twice as many steps as
TP2 for the same requests. Lamport assumes one batch unless `--groups` says otherwise. With prompt
reading counted as above, pricing two batches cuts the median error of PP2/TP2 from 41% to 2%
uncalibrated, and from 56% to 18% with the SGLang calibration. Run `pp_two_batches.py` to see it.

Neither change predicts the size of the gap at 2,048 tokens. The first gives 1.12 to 1.17 for
DP2/TP2, and I measured 1.84. The second gives 1.05 to 1.15 for PP2/TP2, and I measured 1.79.

## Limits

- One model, one GPU type, one cloud, one evening. I don't claim this for other hardware. On two
  H100 with NVLink the same two splits were too close to separate.
- Prompts are random tokens with no shared prefix, and the load is a closed loop.
- TP2 and PP2 did not run on vLLM's default copy route. I measured the default only for TP2, and only
  at three points. This doesn't affect the H100 pair in the same way: there vLLM's log lists an
  NVLink all-reduce (FlashInfer) before NCCL.
- TP2 and DP2 both use vLLM's default of 2,048 tokens per step **per server**, so DP2's two servers
  can read twice as many in total. I did not tune this limit for TP2. A higher one might help it.
- TP2 varies between GPU pairs more than DP2. At every fixed prompt length it was 3% to 4% slower in
  block 0 than in the other blocks, while DP2 stayed within 1.5%. I don't know why. Where the GPUs sit
  in the server may play a part, but I didn't record enough to say.
- **Don't use the default-route P/D speeds at 2,048 tokens** (setup `pd`, 128 users). In blocks 0 and
  2, vLLM logged 56 and 176 requests whose KV may have expired before the decode server read it, so
  those answers may be wrong. They finished with the right number of tokens, so my client didn't
  count them as failures. No other setup or point has this warning, and no conclusion here uses it.
- I stopped a first attempt at all four blocks because repeated prompts were hitting the prefix
  cache. Its 21 results are in `data/stopped-first-attempt.json`, and the reason is in protocol
  change 3.

## Check it

From the repository root, with Lamport 0.5.0 installed and no GPU:

```sh
python experiments/hackathon/score.py bench experiments/two_gpu_split/data/h100/ab.json
cd experiments/two_gpu_split
python collect.py unpack data /tmp/two_gpu_split
python analysis.py /tmp/two_gpu_split          # ratios, intervals, verdicts, ranking scores
python recheck.py /tmp/two_gpu_split           # the same results from separate code
python why.py /tmp/two_gpu_split               # where TP2 loses time
python pp_two_batches.py data/analysis.json    # PP with one and with two batches
python predict.py /tmp/predictions.json        # the predictions, again
python simulator_2048.py data/analysis.json    # the simulator with vLLM's real step limit
python pd_copy_time.py data/runs.json          # prefill/decode with the KV copy priced
python routes.py data/routes/again             # TP2 on both copy routes
cd ../..
lamport plan --model models/qwen3-4b --machine machines/l40sx2-pcie.yaml --concurrency 128 \
  --context 1152 --engine vllm                 # the planner's pick at 1,024 tokens, 128 users
# add --calibration calibrations/public/l40sx2-pcie.sglang.calib.yaml for the calibrated one
```

To measure it again on [Modal](https://modal.com) (my runs cost $27 in total, failed starts
included):

```sh
modal run experiments/two_gpu_split/smoke_modal.py::fetch         # the model, once
modal run experiments/two_gpu_split/study_modal.py --block 0      # then 1, 2 and 3
modal run experiments/two_gpu_split/scored_modal.py               # the H100 pairs
modal run experiments/two_gpu_split/routes_modal.py               # TP2 on both copy routes
```

Modal sets `NCCL_P2P_LEVEL=SYS` in some containers. Without it, `tp2` and `pp2` use NCCL's default
route, and TP2 comes out slower. `isAllDirectP2p` in a server's log shows which one you got: 1 is
direct. `python routes.py results/routes` prints the table for a new run of `routes_modal.py`.

| | |
|---|---|
| Study | 2x L40S 48 GB, PCIe, driver 620.70.10, 16 CPU cores, 32 GiB |
| Scored pair | 2x H100 80 GB HBM3, NVLink, driver 620.70.10 |
| Software | vLLM 0.34.0, torch 2.14.0, NCCL 2.30.7, NIXL 1.5.2, UCX 1.23.0 |
| Model | `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`, BF16 |

| Path | What it holds |
|---|---|
| `data/records.json.gz`, `data/runs.json` | every counted request; each run's summary and vLLM's counters |
| `data/h100/` | the scored pair, the reversed pair, the control, and their logs |
| `data/logs/`, `data/machines/` | server logs of all four blocks; packages and drivers |
| `data/pilot/`, `data/routes/` | the pilot; the copy-speed test, one check of each copy route before the study, and the repeat after it (`again/`) |
| `study.py`, `scored.py` | every setup, point, order and seed |
| `h100/` | the plan, the default and the machine file for the scored pair |

I used an AI agent (Claude Code) for code, analysis and drafting. I am responsible for all of it.
