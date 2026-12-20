# Plan and launch settings

This walkthrough uses the shipped Qwen3-30B-A3B config, an H100 machine file, and an Azure
conversation workload. It shows the complete flow from planning to a launch command.

Run it from the repository root.

## 1. Create a plan

```sh
lamport plan \
  --model models/qwen3-30b-a3b \
  --machine machines/h100x8-nvlink.yaml \
  --workload workloads/azure-conv-2023.yaml \
  --tpot-target-ms 20 \
  --engine vllm \
  -o plan.vllm.json
```

With a source checkout, put `uv run --no-sync` before `lamport`. The command writes the plan and
the engine-launch file:

```text
split: tp=4 dp=2 pp=1 ep=True groups=1
predicted: 4.213 ms/token, 15189 tok/s, 1.01x its split's lower bound (uncalibrated model)
stage 0 time: memory 65%, sync 9%, overhead 6%, head 1%, host 19%; layers limited by read:hbm 48
unloaded TTFT (1357-token prompt): 0.006 s; goodput at target 15189 tok/s
energy: 1489 tok/s per kW, 0.672 J per output token at 10.20 kW (devices at full rate, the rest idle; power figures: assumed)
memory per device (hbm, stage 0): weights 7.49, room for KV 59.57 of 67.06 GiB
under load (simulated, Poisson): keeps up to 67.68 req/s (decode alone: 94.16); at 80% of that, TTFT p50 9 ms, p99 27 ms, TPOT 4.6 ms
streaming from pcie at 20.00 ms/token: 955.5 MB/step overlapped, 789.3 MB/step serial
search: 19 splits, 4 placed, 15 pruned
ties (within the 10% paired-error band, count as no difference):
  tp=2 dp=4 pp=1 ep=True groups=1: 1.041x
  tp=8 dp=1 pp=1 ep=False groups=1: 1.078x
  tp=8 dp=1 pp=1 ep=True groups=1: 1.089x
wrote plan.vllm.json
vllm (realisable; verified against vLLM v0.34.0 (62d4bc3c)), 1 x 8 devices:
  vllm serve models/qwen3-30b-a3b --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel --max-num-seqs 32 --dtype bfloat16 --kv-cache-dtype bfloat16
wrote plan.vllm.vllm.json
```

The split and performance figures are predictions. The plan also records the model, machine,
workload, and placement assumptions in `plan.vllm.json`.

## 2. Inspect the generated launch settings

The plan command writes `plan.vllm.vllm.json`, an `engine-launch-v1` file. Do not pass
`plan.vllm.json` to `lamport serve`; that file is the deployment plan, not the launch file.

```sh
lamport serve plan.vllm.vllm.json \
  --model Qwen/Qwen3-30B-A3B \
  --dry-run
```

```text
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 vllm serve Qwen/Qwen3-30B-A3B --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel --max-num-seqs 32 --dtype bfloat16 --kv-cache-dtype bfloat16 --port 8000
```

Remove `--dry-run` to start vLLM. Lamport checks the launch against its allow-list and uses the
device placement in the generated file.

## 3. Add A/B measurement

After the engine is running or when you have a server endpoint, compare the plan with the engine
default on the same devices:

```sh
lamport bench ab plan.vllm.vllm.json \
  --model Qwen/Qwen3-30B-A3B \
  --workload workloads/azure-conv-2023.yaml
```

This command writes `bench-ab.json` by default. The benchmark is hardware-dependent and therefore
is not included in this shipped walkthrough.

## 4. Compare serving engines

When the machine has public calibrations for both engines, request them together. Lamport searches
each engine's legal split space independently and writes a `plan-comparison-v1` document to the
requested output. Each engine's plan and launch file is included; launch files remain
`<output>.<engine>.json`. Optional vendor-neutral and framework exports are written with the
engine name added before the extension.

```sh
lamport plan \
  --model models/qwen3-30b-a3b \
  --machine machines/h200x8-nvlink.yaml \
  --workload workloads/azure-conv-2023.yaml \
  --engine vllm \
  --engine sglang \
  --calibration public \
  -o plan.compare.json
```

`--calibration public` resolves each engine's own calibration. For fitted calibration files, give
one `--engine-calibration ENGINE=FILE` per engine. An engine without a calibration is reported and
excluded from the comparison, not ranked using an uncalibrated prediction. If fewer than two
calibrated feasible plans remain, Lamport reports that no cross-engine pick can be made. Plans
within the measured 10% tie band are reported as a tie, with both launch candidates retained in
the comparison document for measurement. A winning comparison names its different
profile sharding groups, per-step overhead and memory-bound time; these are plan-term differences,
not a causal counterfactual.

The public InferenceX snapshot currently has no exactly matched vLLM/SGLang workloads for a
cross-engine hit-rate estimate. After refreshing it, run
`python experiments/public_calibration/engine_ranking.py`; it reports the hit rate and every miss,
or explicitly reports when the matched sample is empty.
