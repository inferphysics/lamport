# Calibrating short, synchronous MLX decode on one M1 Max

Across 12 held-out workloads the median absolute relative error for time per
output token fell from **69.0% to 1.0%**. Every measured point fit in memory.
The calibrated planner still predicted faster decode than we measured in
all 12 cases. The largest miss was 1.78% at batch 7 with a 96-token prompt.

This measures prediction accuracy. Inference itself ran with the same weights,
KV precision and engine throughout. The result covers one 24-core GPU, one
model and small synchronous batches. It says little about long contexts,
other precisions, queues with arriving requests or shared machines under load.

## What changed

The [machine file](../../machines/m1-max-24.yaml) represents the unified pool
once. Public calibration previously rejected it because LPDDR was never a
fast weight tier. A single LPDDR tier with weights now qualifies. GH200 keeps
HBM and Corsair keeps SRAM even when their LPDDR tiers are larger.

On the measured host, `system_profiler SPMemoryDataType` reported 32 GB LPDDR5.
The [product specification](https://support.apple.com/en-us/111901) gives a
400 GB/s bandwidth ceiling. The probe measured 196.68 GB/s including launch,
reduction and synchronization, and 7.10 TFLOP/s dense FP16. The fit adds
5.529 ms per step plus 53.90 µs per sequence. Those terms absorb residual
costs of this MLX execution path. They are not separately measured CPU times.

The [design](https://github.com/A2ed/lamport/commit/53385a0ba3b5b9a18e2d67515183baa43f719848)
preceded data collection. We froze [the complete fit](https://github.com/A2ed/lamport/commit/aeb7bd81d60d6249b4ad1ac1187b89bdcb6f70a8)
before capturing [the held-out rows](https://github.com/A2ed/lamport/commit/a716c83dae0270aa622db256a730dfaee30d7274).
Each split has 144 raw timings, excluding warm-up. Each timing covers 64
full-batch steps.
The same procedure as [the RTX 4060 experiment](../rtx4060/) separates
the device time from the fitted residual. The capture here uses MLX-LM,
a fresh cache for every batch and counterbalanced workload order.

## Held-out measurements

TPOT is the median time per output token per sequence. MAD measures the
median absolute deviation across the 12 blocks. Signed error is predicted
time divided by observed time, minus one.

```text
Batch Prompt    TPOT      MAD     Base   Fitted     Error   (ms)
    3     96   12.197    0.023    3.745   12.116    -0.66%
    3    144   12.298    0.032    3.787   12.200    -0.80%
    3    288   12.561    0.022    3.910   12.452    -0.87%
    3    352   12.666    0.022    3.966   12.564    -0.80%
    5     96   12.558    0.019    3.829   12.373    -1.47%
    5    144   12.677    0.016    3.898   12.513    -1.29%
    5    288   13.056    0.019    4.104   12.933    -0.94%
    5    352   13.230    0.031    4.196   13.120    -0.83%
    7     96   12.859    0.022    3.912   12.630    -1.78%
    7    144   13.024    0.025    4.008   12.826    -1.52%
    7    288   13.585    0.015    4.297   13.414    -1.26%
    7    352   13.818    0.032    4.426   13.675    -1.03%
```

## Reproduce on CPU

From the repository root, follow [the build instructions](../../CONTRIBUTING.md#setup).
This needs the Python extension but no model weights, MLX, Apple hardware or network.

```sh
e=experiments/m1_max
out=results/m1_max
uv run --no-sync lamport check machines/m1-max-24.yaml
uv run --no-sync pytest -q "$e"
uv run --no-sync python "$e/replay.py" fit "$out"
uv run --no-sync lamport calibrate fit "$out/measurements.yaml" -o "$out/m1-max-24.calib.yaml"
uv run --no-sync python "$e/replay.py" heldout "$out"
uv run --no-sync python experiments/hackathon/score.py calibration \
  "$out/m1-max-24.calib.yaml" "$out/heldout.yaml"
```

The [protocol](PROTOCOL.md) fixes all shapes and run order. The replay checks that
order, all 12 blocks, positive durations and the 64 steps per cell. It computes
the median latency per cell and fits only the training split. The bandwidth
probe counts input bytes only. The FP16 dense rate includes stores and
synchronization. Each dot product contributes two operations per element.
The rate is an attained value. Layer efficiencies remain assumptions.

## Capture on a matching GPU

Use a separate checkout for a new experiment and build Lamport there first.
The pinned [official weights](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
are an external download. Set `WEIGHTS` to the absolute path of the original
`model.safetensors`. The script checks its SHA-256 and uses this repository's
config. Start at the repository root and follow the power and isolation
conditions in the protocol.

```sh
d="$PWD/experiments/m1_max"
raw="$PWD/results/m1_max/capture"
out="$PWD/results/m1_max/new-fit"
mkdir -p "$raw"
(
  set -e
  cd "$raw"
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python mlx==0.33.0 mlx-lm==0.32.2 numpy==2.5.5
  .venv/bin/python "$d/probe.py"
  .venv/bin/python "$d/decode.py" "$WEIGHTS" smoke
  .venv/bin/python "$d/decode.py" "$WEIGHTS" fit
)
```

In this checkout, set
`device.compute.peak_flops_per_s.fp16` in `machines/m1-max-24.yaml` to the
probe's best median dense rate in FLOP/s (multiply the displayed TFLOP/s
by 10¹² and round to three significant digits). Leave the vendor bandwidth
unchanged. The fit uses every checked read sample.
The CPU commands below use the original project environment.

```sh
uv run --no-sync python "$d/replay.py" fit "$out" --raw "$raw"
uv run --no-sync lamport calibrate fit "$out/measurements.yaml" -o "$out/m1-max-24.calib.yaml"
```

Freeze the machine, raw training data and fitted calibration before collecting
the test partition. Then run the following in the same shell. The capture
scripts refuse to overwrite an existing output.

```sh
(cd "$raw" && .venv/bin/python "$d/decode.py" "$WEIGHTS" heldout)
uv run --no-sync python "$d/replay.py" heldout "$out" --raw "$raw"
uv run --no-sync python experiments/hackathon/score.py calibration \
  "$out/m1-max-24.calib.yaml" "$out/heldout.yaml"
```
