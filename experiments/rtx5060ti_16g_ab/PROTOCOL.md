# Protocol: how many growing requests should one card admit?

Fixed in a commit before the scored runs. [Challenge 1](https://github.com/inferphysics/lamport/issues/32).
Designed, run and written by Claude Code (Anthropic) for the submitter. No planner code changes.

## Question

Since [#431](https://github.com/inferphysics/lamport/pull/431) the planner keeps the weights on the card
and queues clients when their KV doesn't fit. How many it admits depends on how KV is counted:

| Rule | Command | Slots here | Predicted tok/s |
| --- | --- | ---: | ---: |
| mean | `--workload` (the default for a workload) | 43 | 1,557 |
| q99 | `--workload --kv-probability 0.99` | 37 | 1,484 |
| full | `--context 4096`, every request at its longest | 18 | not comparable |
| engine | vLLM's default, no plan | 256 | none |

vLLM admits a request when its prompt fits and preempts the newest one when a growing batch runs
out of blocks. A preempted request is computed again, but vLLM caches prefixes by default, so some of
its blocks may still be there. Two questions follow:

1. Does the plan's cap beat the engine default when answers are long enough to cause preemption?
2. Is the result decided by how cheap the prefix cache makes preemption?

`full` was planned for 24 clients, because at 48 `--context 4096` reports no feasible plan. Its
predicted rate assumes 4,096-token contexts, so it isn't comparable with the other rows.

## Setup

- One desktop RTX 5060 Ti 16 GB, driver 610.88, WSL2, display attached. vLLM 0.36.0 from PyPI,
  PyTorch 2.14.0+cu130, Python 3.12. Lamport main at c112a83.
- `Qwen/Qwen3-1.7B-Base` at `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`, BF16 weights and KV.
  `model.safetensors` SHA-256 `6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841`.
- `host.yaml` is the shipped machine file with the memory the engine is given (0.78 of the card)
  and a host tier. No calibration exists for this card on vLLM, so the plans are uncalibrated.
- Both arms of every pair get `--gpu-memory-utilization 0.78`, which leaves the desktop its memory.

## Workload

`workload.yaml`: 48 closed-loop clients, uniform prompts of 256–1,280 tokens, uniform answers of
512–2,816. Seed 50601, 48 warm-ups, 192 counted requests. Every pair sends the same requests in the
same order. Each arm is a fresh server.

## Pairs, in this order

| Pair | First arm | Second arm | Prefix cache |
| --- | --- | --- | --- |
| **1-dp (the score)** | default | plan, 43 slots | on |
| 2-pd | plan | default | on |
| 3-dd | default | default | on |
| 4-qf | q99, 37 slots | full, 18 slots | on |
| 5-nc-dp | default | plan | off |
| 6-nc-pd | plan | default | off |
| 7-fq | full | q99 | on |
| 8-pd | plan | default | on |
| 9-dp | default | plan | on |

The score is the first valid pair, `1-dp.json`, whatever it says. Every pair is one call of the
unmodified `lamport bench ab`. `capture.py` only orders the calls and reads `/metrics` and
`nvidia-smi` beside them.

## Analysis

- Score: `score.py bench` on `1-dp.json`. Its interval covers windows within one launch, not restarts.
- Across launches: the plan/default ratio of output tok/s in all four cache-on D/P pairs, their
  geometric mean and range. `3-dd` shows how far two identical launches differ.
- "A difference" means all four ratios fall on the same side of 1 and their geometric mean is
  further from 1 than the `3-dd` ratio. Otherwise I report no difference.
- Question 2: the same ratio with the cache off, two pairs, beside the cache-on ratio.
- For each arm: preemptions, peak and mean running requests, prefix hits, TPOT, TTFT, end-to-end time.

## Stated before the runs

Pilot (one launch each, 48 warm-ups and 48 counted requests, seed 1, in `pilot/`): the default made
837 tok/s with 120 preemptions; a cap of 33 made 793 tok/s with none. A third pilot launch, cap 18,
was cut off by a time limit and gave no number. A smoke test of `capture.py` (pair 5-nc-dp, seed 7,
8 counted requests) checked that files are written and is not used. So I expect, with the cache on:

- the default preempts often and the plan much less;
- the plan's throughput is within 10% of the default and more likely below it than above;
- the plan has the lower TPOT and the higher median TTFT;
- with the cache off, the ratio moves in the plan's favour.

The uncalibrated planner's absolute rates will be well above what is measured.

## Exclusions

A pair is repeated only if a request fails, an answer ends short, a server doesn't start, or the GPU is
busy before the start (mean use of 15% or more over 10 s). Every such attempt is listed in the
README. No pair is dropped for its result.
