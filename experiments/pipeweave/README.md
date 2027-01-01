# Can fixed batches predict a separate serving benchmark?

The [12 SGLang TPOT points](../../calibrations/public/corpus/pipeweave.yaml)
come from Zhang et al., [PipeWeave, ISCA 2026](https://arxiv.org/pdf/2601.14910#page=12)
([artifact](https://github.com/zksainx/pipeweave/blob/6cac920915b59947150f1d6d5732d29ef2948fe6/README.md),
[Apache-2.0](https://github.com/zksainx/pipeweave/blob/6cac920915b59947150f1d6d5732d29ef2948fe6/LICENSE)). Each GPU has four batches
from Table IX and two additional Qwen batches in the same files. Only
the four table batches enter the PipeWeave fits. The extra batches share
prompts with Llama and serve as matched checks. No inference runs or
calibrations are installed by the experiment.

## Evidence and limits

* [Raw logs](https://github.com/zksainx/pipeweave/tree/6cac920915b59947150f1d6d5732d29ef2948fe6/e2e/real)
  are keyed by TP, GPU and `run_name`. The
  [comparison script](https://github.com/zksainx/pipeweave/blob/6cac920915b59947150f1d6d5732d29ef2948fe6/compare_pred_real.py#L204-L235)
  links these files to the workloads. It selects a run by prediction error.
  Here the target is the median of all five reported per-run medians, in
  seconds, including iteration zero. No predicted value enters extraction.
  The corpus date is the pinned artifact commit date.
* [TP2](https://github.com/zksainx/pipeweave/blob/6cac920915b59947150f1d6d5732d29ef2948fe6/tp2.sh) and [TP4](https://github.com/zksainx/pipeweave/blob/6cac920915b59947150f1d6d5732d29ef2948fe6/tp4.sh) map
  A100 to FA2 workloads and H100 to FA3. The
  [generator](https://github.com/zksainx/pipeweave/blob/6cac920915b59947150f1d6d5732d29ef2948fe6/workload_generator.py#L268-L358)
  specifies one prefill and OSL − 1 decode steps. Each request gains one
  token per step. We check all those lengths and the throughput identities
  for prefill, median decode and total time. The logs count all generated
  tokens in `total_decode_tokens`, including the first. A prefill latency
  for the whole batch cannot establish per-request TTFT.
* Table IX identifies SGLang and reference 59 cites 0.5.3. Its
  [one-batch benchmark](https://github.com/sgl-project/sglang/blob/a4a3d8239365d2fc16e2dc707605373ea3f35ded/python/sglang/bench_one_batch.py#L452-L494)
  times decode from the second token. The artifact has additional fields for
  variable lengths. The installed build, launch flags, actual kernel backend
  and driver are unreported.
* The [Qwen](https://github.com/zksainx/pipeweave/blob/6cac920915b59947150f1d6d5732d29ef2948fe6/config/Qwen3-32B.json) and
  [Llama](https://github.com/zksainx/pipeweave/blob/6cac920915b59947150f1d6d5732d29ef2948fe6/config/Llama-3.1-70B.json)
  configs specify BF16. Their dimensions match Lamport's models. We assume
  unquantized weights and BF16 KV based on the
  [defaults](https://github.com/sgl-project/sglang/blob/a4a3d8239365d2fc16e2dc707605373ea3f35ded/python/sglang/srt/server_args.py#L179-L182),
  [model dtype](https://github.com/sgl-project/sglang/blob/a4a3d8239365d2fc16e2dc707605373ea3f35ded/python/sglang/srt/configs/model_config.py#L695-L727)
  and [cache selection](https://github.com/sgl-project/sglang/blob/a4a3d8239365d2fc16e2dc707605373ea3f35ded/python/sglang/srt/model_executor/model_runner.py#L1397-L1409).
  The [A100](https://github.com/zksainx/pipeweave/blob/6cac920915b59947150f1d6d5732d29ef2948fe6/hardware/A100.json) specifies SXM4 80 GB.
  The [H100](https://github.com/zksainx/pipeweave/blob/6cac920915b59947150f1d6d5732d29ef2948fe6/hardware/H100.json) lists 132 SMs and
  3352.32 GB/s. We use TP2 and TP4 subsets of the corresponding NVLink
  machines, assuming one node. The physical fabric and host card count
  are unverified.

## Why use the mean prompt length?

| Workload | Batch | Prompt tokens | ISL rounded | Log input_len (max) | OSL |
|---|---:|---:|---:|---:|---:|
| arxiv_12 | 12 | 32,350 | 2,696 | 3,851 | 182 |
| splitwise_48 | 48 | 16,266 | 339 | 887 | 143 |
| arxiv_16 | 16 | 35,152 | 2,197 | 3,846 | 41 |
| splitwise_64 | 64 | 60,296 | 942 | 4,090 | 18 |

We replay each decode step with all individual KV lengths and take the
median predicted cycle. Across all twelve batches, the scalar ISL based on
total tokens differs from this prediction by at most 0.0024% (rounded).
Using the maximum for every request inflates A100 Qwen splitwise_64 from
21.314 to 34.264 ms. This happens to land near the measured 34.249 ms
because it hides a separate underprediction. The scalar reduction is
chosen by workload fidelity, independently of hardware timings.

## Transfer

Median absolute relative TPOT error (p90 in parentheses). Fits use the
public evaluator's bandwidth, hop and fixed step time. A run is one full
source URL. On the four table points each model has its own TP and file,
so run and model holdouts are the same split. Holding out a dataset removes
either all arxiv or all splitwise batches across both models.

| Fit | Points / URLs | Base | In fit | Held run | Held model | Held dataset |
|---|---:|---:|---:|---:|---:|---:|
| A100 Table IX | 4 / 2 | 36.41% | 5.61% | 10.39% (14.06%) | 10.39% (14.06%) | 5.50% |
| H100 Table IX | 4 / 2 | 29.57% | 1.31% | 2.22% (3.68%) | 2.22% (3.68%) | 2.51% |
| A100 Table IX + Cookbook | 10 / 3 | 39.86% | 5.83% | 20.41% (33.10%) | 23.00% (35.83%) | — |

| Train | Test | n | Base | Fitted |
|---|---|---:|---:|---:|
| A100 Table IX | Matched Qwen batches | 2 | 34.66% | 5.17% |
| H100 Table IX | Matched Qwen batches | 2 | 29.86% | 1.42% |
| A100 Table IX | SGLang Cookbook, TP8 | 6 | 46.05% | 21.81% |
| H100 Table IX | ServeRoofline test, TP1 | 12 | 22.78% | 12.00% |
| A100 Cookbook | Table IX Qwen, TP2 | 2 | 32.68% | 47.58% |
| A100 Cookbook | Table IX Llama, TP4 | 2 | 38.77% | 30.99% |

The matched batches are from the same TP2 logs and cannot count as new
runs. The publisher checks are stronger. Even there, the A100 direction
matters. Training on Cookbook alone makes the Qwen error worse. With just
four batches per GPU, hop and host time are both unidentified. Mixing in
the Cookbook moves the fitted A100 hop from about 2 to 42 µs. These
results and the missing launch metadata support keeping both fits
experimental. The shipped index and automatic calibration selection stay
unchanged.

A secondary check uses the existing NIM rows, whose engine is unspecified.
On the 32 feasible A100 rows (4 excluded), median error is 40.5% at base,
21.0% with Table IX, 11.0% with Cookbook and 4.0% with both. On 236 H100
rows (70 excluded) Table IX takes 35.9% to 18.4%. No NIM or ServeRoofline
test point contributes to fitting or parameter selection.

## Reproduction

From the repository root after [setup](../../CONTRIBUTING.md#setup),
`uv run python -m experiments.pipeweave.score` uses the committed corpora.
For independent reconstruction and the full context replay, fetch only
the 20 pinned JSON/JSONL files. All inputs are checked against
[SHA-256 hashes](sha256.txt) before parsing.

```sh
tmp=$(mktemp -d)
src="$tmp/pipeweave"
rev=6cac920915b59947150f1d6d5732d29ef2948fe6
while read -r sha path; do
  mkdir -p "$src/$(dirname "$path")"
  curl -fsSL "https://raw.githubusercontent.com/zksainx/pipeweave/$rev/$path" -o "$src/$path" || exit 1
done < experiments/pipeweave/sha256.txt
uv run python -m experiments.pipeweave.extract "$src"
uv run python -m experiments.pipeweave.score --source "$src" --export "$tmp/fits"
uv run pytest -q tests/python/test_pipeweave.py
```

Extraction compares the corpus byte for byte. Pass `--write` to regenerate.
The optional export creates a fresh directory for checking the released
file loader. The hackathon calibration scorer here is an independent check
of the two publisher holdouts.

```sh
corpus=calibrations/public/corpus
uv run python experiments/hackathon/score.py calibration "$tmp/fits/a100.calib.yaml" "$corpus/sglang.yaml"
uv run python experiments/hackathon/score.py calibration "$tmp/fits/h100.calib.yaml" "$corpus/serveroofline-test.yaml"
for fit in a100 a100-cookbook a100-combined h100; do
  uv run python experiments/hackathon/score.py calibration "$tmp/fits/$fit.calib.yaml" "$corpus/nim.yaml"
done
```
