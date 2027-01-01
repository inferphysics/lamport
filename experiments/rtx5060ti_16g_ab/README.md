# A cap on growing requests: 3.5% faster, and two thirds of it is a larger KV cache

On one desktop RTX 5060 Ti 16 GB, Lamport's plan for Qwen3-1.7B-Base differs from vLLM's default in one
flag, `--max-num-seqs 43`. With 48 clients and answers long enough to overflow the KV cache:

- **Score (first valid pair): 1.035× [0.782, 1.376], no significant difference** by the official scorer.
- **Across launches the gain repeats:** 1.034–1.035× in four pairs, both orders. Two default launches
  differed by 0.3%. On four new request sequences it was 1.019–1.035×.
- **Most of it isn't scheduling.** A lower cap also makes vLLM reserve less memory, so the plan had
  5.4% more KV cache. With equal caches the gain fell to **1.009 and 1.015×**, about a third.
- **It costs the first token.** Median TTFT was 2.0–2.9× the default's. Mean end-to-end time was 3–4%
  shorter.
- **The safest cap lost.** Sizing every request at its full length (18 slots) avoided all preemption and
  made 31% fewer tokens/s than the plan.

This is [challenge 1](https://github.com/inferphysics/lamport/issues/32). Claude Code (Anthropic), an AI
agent, designed, ran and wrote it for the submitter. It changes no planner, scorer or benchmark code.

## Recheck it without a GPU

With Lamport's development environment active, from the repository root:

```sh
python experiments/hackathon/score.py bench experiments/rtx5060ti_16g_ab/data/1-dp.json
python experiments/rtx5060ti_16g_ab/replay.py
python -m pytest -q experiments/rtx5060ti_16g_ab
```

`replay.py` redraws every request sequence from its seed, checks the launches, arguments and KV sizes,
recomputes all summaries, intervals and verdicts from the request records, applies the three decision
rules, and prints every number below. [REPRODUCE.md](REPRODUCE.md) has the GPU commands.

## What was compared

`workload.yaml` has 48 closed-loop clients, prompts of 256–1,280 tokens and answers of 512–2,816. All
48 requests start inside the KV cache and then outgrow it. vLLM's default admits 256 sequences, so here
it admits all 48 clients, preempts the newest when blocks run out, and computes it again later. Since
[#431](https://github.com/inferphysics/lamport/pull/431) the planner instead keeps the weights on the card
and queues the clients that don't fit. How many that is depends on how it counts a request's KV:

| Arm | Lamport command | Slots | tok/s | TPOT (ms) | Median TTFT (s) | Mean end-to-end (s) | Preemptions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default | none | 256 | 1,061–1,064 | 35.1–35.3 | 2.2–2.5 | 62.8–63.0 | 318–330 |
| **plan** | `--workload` (mean KV) | 43 | 1,100–1,101 | 31.9 | 6.4–6.5 | 60.5 | 62–64 |
| q99 | `--workload --kv-probability 0.99` | 37 | 1,044–1,045 | 28.7 | 15.0 | 63.3–63.4 | 0 |
| full | `--context 4096` | 18 | 754 | 19.5 | 55.8–55.9 | 88.5 | 0 |

Ranges are over launches with the cache on and seed 50601: six default, four plan, two q99, two full.
Each launch is a fresh server with 48 warm-ups and 192 counted requests, 326,544 counted output tokens.
Preemptions include the warm-ups. `q99` and `full` ran in pairs with each other, not with the plan, so
comparing them with the plan crosses pairs.

## Question 1: does the plan's cap beat the default?

Plan/default output tok/s, whichever ran first:

| Pairs | Ratios | Geometric mean |
| --- | --- | ---: |
| Cache on, seed 50601 (`1-dp`, `2-pd`, `8-pd`, `9-dp`) | 1.035, 1.034, 1.035, 1.035 | **1.035** |
| Default against default (`3-dd`) | 0.997 | |
| New sequences, seeds 50602–50605 (`s2`–`s5`) | 1.035, 1.021, 1.019, 1.028 | 1.026 |
| Equal KV caches (`k1-dp`, `k2-pd`) | 1.015, 1.009 | **1.012** |

By the [protocol](PROTOCOL.md)'s rule there is a difference: all four ratios are on one side of 1 and
further from it than `3-dd`. By the [first addendum](ADDENDUM.md)'s rule it holds beyond one request
sequence.

**Why does the scorer see nothing?** Its interval resamples ten time windows inside one launch. This run
has a ramp at the start and a long drain at the end, so windows differ far more than launches do. The
interval answers a different question from the repeats. It isn't wrong, and it is the score.

**The second difference between the arms.** I noticed it after the first 13 pairs. vLLM sizes the KV cache
after capturing CUDA graphs and measuring activations, and a lower cap shrinks both:

| Cap | KV cache from the same `--gpu-memory-utilization 0.78` |
| --- | ---: |
| none (256) | 76,288 tokens |
| 43 or 37 | 80,384 tokens |
| 18 | 80,896 tokens |

The [second addendum](ADDENDUM-2.md) fixed 1,192 blocks in both arms. The plan then preempted 154 and 159
times instead of 62–64, and 35% of the gain (by logarithm) was left. Its rule says the cap has an effect of
its own, but this rests on two pairs, and 1.2% isn't far above the 0.3% between identical launches. Anyone
comparing `--max-num-seqs` settings at a fixed memory fraction has the same confounder.

## Question 2: does the prefix cache decide it?

No. With `--no-enable-prefix-caching` the plan still led, 1.047× in both orders. Turning the cache off cost
the default 1.4% and the plan 0.3%, so the cache does soften preemption, but it doesn't change the winner.

The server's `prefix_cache_hits` stayed 0 in every arm. That doesn't show that preempted requests missed the
cache: vLLM 0.36.0 counts their hits separately (`preempted_hits` in `vllm/v1/metrics/stats.py`) and
doesn't export that count. I have no direct measure of how much was recomputed.

## Who waits

| Plan / default | Seed 50601, four pairs | New sequences, four pairs |
| --- | ---: | ---: |
| Median TTFT | 2.80–2.94 | 1.97–2.74 |
| p99 TTFT | 0.84–0.88 | 0.62–0.87 |
| Mean TPOT | 0.90 | 0.91–0.92 |
| Mean end-to-end | 0.96 | 0.96–0.97 |

Five of 48 clients queue, so a typical first token arrives about 4 s later. The slowest first tokens arrive
sooner. For a chat service the plan is the worse choice here; for batch work it is slightly better.

## What I expected and got wrong

Written down before the runs:

- The default preempts often and the plan much less: **yes**, about five times less.
- Throughput within 10%, more likely below the default: **within 10%, but above**.
- Lower TPOT and higher median TTFT for the plan: **yes**.
- Turning the cache off moves the ratio toward the plan: **yes**, by about one point.
- Equal KV caches leave a ratio between 1 and 1.035: **yes**.

## Observations for the planner

- **Slot counts ranked well, rates ran high.** The uncalibrated planner predicted 1,557 tok/s at 43 slots and
  1,484 at 37, 4.9% apart. Measured: 5.3% apart. With all 48 clients busy, measured rates were 1,345 and
  1,291–1,295, so the predictions are 15–16% high. The whole-run figures are lower because of the drain.
- **Mean KV was the better rule here.** Removing the last 62–64 preemptions with `--kv-probability 0.99` cost 5%.
  That is one workload on one card.
- **A queued plan is missed when offloading can't fit either.** For `--context 4096` on `host.yaml`, 24 clients
  give a resident plan with 18 slots and 6 queued clients. 32 and 48 clients give `no feasible plan: the model
  and KV do not fit this machine`, although the same 18 slots would serve them. The shipped
  `machines/rtx5060ti-16g-1.yaml`, which has no host tier, plans for 23 clients and fails at 24. I haven't
  changed this.

## Limits

- One card, one model, one workload shape, one engine version. The workload was chosen to cause preemption.
- No calibration exists for this card on vLLM, so the plan is uncalibrated. The launch files were verified
  against vLLM 0.34.0, and the engine is 0.36.0.
- `host.yaml` gives the planner the memory vLLM was given, 0.78 of the card. With the shipped file's full
  16 GB the same command plans all 48 clients, and the cap wouldn't bind.
- A desktop under WSL2 with a display attached. GPU use before each pair averaged 0–6%, and temperature
  peaked at 66 °C. I ran lint and short CPU tests during `s2-dp` and `k1-dp`.
- Both addenda were written after I had seen earlier results, and say so. The protocol and addenda were
  committed locally before their runs, not published, so their dates rest on my word.

## Attempts

All 15 pairs are here, in order, with no failed or short requests and no repeats. Before them came three
pilot launches (one cut off by a time limit, no number) and one smoke test, described in the protocol.

Two corrections. The second addendum says "all 13 pairs" have a default at 1,192 blocks and a plan at
1,256, but `3-dd`, `4-qf` and `7-fq` don't contain both arms. After the scored runs, `capture.py` had one
line split and an explicit `check=False` added for the linter, and `pcie.py` was tidied.

## Files

- [PROTOCOL.md](PROTOCOL.md), [ADDENDUM.md](ADDENDUM.md), [ADDENDUM-2.md](ADDENDUM-2.md): rules, each written
  before its runs. `capture.py`, `seeds.py`, `equal_kv.py`: the runs.
- `data/<pair>.json`: `lamport bench ab` output. `data/<pair>.watch.json`: `/metrics` twice a second,
  `nvidia-smi` every five, and the KV size from the server log. [publish.py](publish.py) made them and lists
  the one changed field (a local path).
- `plan`, `q99`, `full`, `default`: `.json` plans and `.vllm.json` launches. `host.yaml`, `pcie.py`: the
  machine. `environment.txt`: every engine package.
