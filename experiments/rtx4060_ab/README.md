# Does a cap of eight sequences help at eight clients?

**No repeatable gain here.** On one desktop RTX 4060 running Qwen3-0.6B-Base
via vLLM on Windows, the first comparison measured **1.010×** default
throughput (95% interval **0.983–1.036**). With the launch order reversed,
the plan lost (**0.968×**, **0.947–0.993**). The second server was faster
in both pairs. Two pairs cannot determine whether order, other run-to-run
variation or the scheduler setting caused the difference.

This is [challenge 1](https://github.com/inferphysics/lamport/issues/32).
OpenAI Codex prepared, ran and checked these experiments for @a88132100.
The [protocol](PROTOCOL.md), [training data](training.jsonl) and
[frozen launch](https://github.com/a88132100/lamport/commit/6cce9a76d5059eba078f87b316cd108ba309ae65)
preceded the scored measurements. The first valid pair is the score.

## Recheck in a Lamport development environment

No GPU, vLLM, model files or network required. Use the checkout containing
this experiment with the [base revision](https://github.com/inferphysics/lamport/tree/8fb5c02b04c83fdc315013667abf37490659176b)
of Lamport (0.4.0). From the repository root, with its environment active:

```sh
python experiments/hackathon/score.py bench experiments/rtx4060_ab/ab.json
python -m pytest -q experiments/rtx4060_ab/test_serving.py
cd experiments/rtx4060_ab
python replay.py
```

The first command is the official scorer. The tests rebuild the training
corpus and verify its digest, the machine and calibration digests in the plan,
the launch differences and all four sets of timings. They also exercise
short generations, reversed labels, stale summaries and modified scores.
[replay.py](replay.py) recomputes both comparisons from individual records.

## What changed

The model fits on one device. There is one replica, TP = PP = DP = 1.
The only launch difference from Lamport's [default](baseline.vllm.json)
is `--max-num-seqs 8` in the [plan](plan.vllm.json). The closed-loop
load generator already limits concurrency to eight. This tests the effect
of explicitly setting that scheduler limit. It cannot test multi-GPU splits.

Both arms used BF16 weights and KV, maximum length 512, eager mode, Triton
attention, a 0.50 memory fraction and the same greedy sampling path. The
baseline is the engine default **within those constraints**. The planner's
generic 90% capacity allowance differs from the server fraction. There was
no placement choice to change and every request fit.

| Run in wall-clock order | Seconds | Output tokens/s | Mean TPOT (ms) | Median TTFT (ms) | p99 TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| [Primary](ab.json), default | 58.2249 | 281.39 | 27.4 | 91.3 | 123.0 |
| Primary, plan | 57.6365 | 284.26 | 27.2 | 88.9 | 111.1 |
| [Reverse](reverse.json), plan | 58.1092 | 281.95 | 27.4 | 90.9 | 119.3 |
| Reverse, default | 56.2253 | 291.40 | 26.5 | 91.0 | 128.3 |

Each row used a fresh server, eight warm-ups and 256 measured requests,
192 synthetic prompt tokens and 64 output tokens per request, seed 40608.
The four arms produced 65,536 measured output tokens in total. No failures,
short completions, comparison warnings or discarded A/B attempts. Failed
setup probes and a short pilot used no scored data (see [setup](WINDOWS.md)).

**Direction matters.** In the untouched reverse JSON the first arm is
named `baseline` even though it ran the plan. The stored ratio is
default/plan. The replay swaps the arguments to `bench.compare` and
resamples in the plan/default direction for the reverse result above.

**Uncertainty.** The scorer resamples ten equal time windows per arm 2,000
times. Its throughput interval describes variation within those runs.
It excludes server restarts and cannot account for the sign reversal. The
protocol expected `--seed 40608` to set both random streams. In this
[version of bench.ab](https://github.com/inferphysics/lamport/blob/8fb5c02b04c83fdc315013667abf37490659176b/python/lamport/bench.py#L496-L518)
it sets the prompts, while comparison uses the default seed 0. The scores
above preserve that behavior. Replaying with comparison seed 40608 gives
[0.9853, 1.0356] and [0.9460, 0.9933], respectively. Both verdicts stand.

## What the calibration predicts

There was no matching stock calibration. I used the public calibration
workflow with a local [machine](machines/desktop-rtx4060-1.yaml) and
[published measurements](training.jsonl) on this same computer. The
generated file's generic header refers to other deployments. Here the
separation is by workload and server process. No change to the global
calibration directory, detector, model or scorer.

[Training](capture.py) used a single default server. The shuffled grid
crosses 1, 2, 4 and 12 clients with 96, 224 and 352 prompt tokens, always
generating 48 tokens. The twelve runs have 528 measured requests and 57
warm-ups. [assemble.py](assemble.py) assigns a URL ending in a distinct
line number to each run. The twelve source folds in [fit.json](fit.json)
therefore estimate transfer across workload shapes on this one server.
No points were dropped.

Only the effective bandwidth factor was fit. The estimate of 0.1864
absorbs runtime overhead and cannot be read as physical memory efficiency.
Leaving out one run at a time reduces median absolute relative TPOT error
from 78.49% to 5.25% (p90 from 80.21% to 14.29%). For the unseen C=8
workload, the [frozen prediction](plan.json) at context 256 was 28.85 ms
per output token and 277.33 tokens/s. The plans measured 27.20 and 27.40
ms respectively. A prediction close to observed latency does not imply
a benefit over the default.

See [WINDOWS.md](WINDOWS.md) for sources, package versions, model revision,
the CPU-only refit and the actual measurement commands.
