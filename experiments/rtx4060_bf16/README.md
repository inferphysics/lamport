# Desktop RTX 4060, resident BF16

[Machine](../../machines/rtx4060-bf16-1.yaml) · [Raw CUDA event times](timings.json) · [Capture](capture.py) · [Replay](check.py)

Use this single-card profile for memory fit and an optimistic device time. A desktop
application, the CUDA context and an engine need their own memory. The single GDDR
tier excludes host offload. PCIe, peer links, quantized weights and engine calibration
are outside the measurement. The laptop and Ti variants are different cards.

```sh
uv run --no-sync lamport check machines/rtx4060-bf16-1.yaml
uv run --no-sync python experiments/rtx4060_bf16/check.py
uv run --no-sync pytest -q tests/python/test_rtx4060_bf16.py
```

These checks use the built extension. They need neither a GPU nor a download. For a
single 2,048-token context, the shipped Gemma 3 1B BF16 decoder fits. The 4B one
exceeds the default GDDR limit. The limit is 90% of the CUDA-visible capacity under
[Lamport's default reserve](../../crates/lamport-core/src/cost/mod.rs).

## What was measured

One Windows desktop RTX 4060, driver 610.88, Python 3.12.12, PyTorch 2.14.1+cu132.
CUDA reported 24 SMs and 8,585,216,000 bytes. We use that total directly, before
subtracting any runtime allocations. A single visible device requires no inter-device
hop. This describes the allocation and says nothing about physical PCIe latency.

For a fresh capture run the first command below in a CUDA-enabled PyTorch environment
with the efficient SDPA backend. Run the second in the Lamport environment. Use UTF-8
for the redirected JSON. A fresh run does not overwrite the machine.

```sh
python experiments/rtx4060_bf16/capture.py > fresh.json
uv run --no-sync python experiments/rtx4060_bf16/check.py --timings fresh.json
```

Seed 4060, BF16 inputs, dense matrix products with reduced-precision reduction disabled,
four warmups per kernel. Each of nine rounds rotates the starting kernel. Each event
interval spans seven calls on one CUDA stream. Divide the median interval by seven.
Intervals include device scheduling noise. Clocks were not locked. For example, the
256-row projection took 312–414 µs per call across rounds.

| Input to the machine | Shape | Median µs | Derived value |
|---|---|---:|---:|
| Weight stream | 1 × 8192 × 8192 | 611.33 | 219.551 GB/s |
| Dense peak | 4096 × 4096 × 4096 | 4429.09 | 31.031 TFLOP/s |
| Decode projection | 256 × 2048 × 8192 | 344.50 | 0.803530 |
| Prefill projection | 2048 × 2048 × 8192 | 2259.24 | 0.980219 |
| Causal attention | 1 batch, 16 heads, 2048 tokens, width 128 | 1057.65 | 0.523461 |

Projection shapes are M × K × N. The stream counts only the 128 MiB of weights
in a one-row matmul. The effective bulk rate absorbs launch time. There is no
extra dependent-access term. The empirical dense ceiling is the best median
2MKN FLOP/s across square, decode and prefill. Each efficiency divides the
corresponding measured rate by this unrounded ceiling. Attention counts 4 FLOP
per head element per pair for QK and AV. It uses [Lamport's causal pair
count](../../crates/lamport-core/src/cost/inventory.rs) of T²/2. Softmax costs
time but adds no credited FLOPs here. The three efficiencies are specific to
these kernel shapes.

## Independent checks

- [NVIDIA's desktop specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/)
  give 3,072 CUDA cores, 2.46 GHz boost and a 128-bit bus. [MSI's reference
  board](https://storage-asset.msi.com/datasheet/vga/global/GeForce-RTX-4060-VENTUS-2X-BLACK-8G.pdf) lists 17 Gbit/s per pin.
  That gives 272 GB/s theoretical. The reported DDR clock and width give
  2 × 8,501 MHz × 128 bits / 8 = 272.032 GB/s. Neither enters the measured stream.
- The [NVIDIA Ada white paper, Table 2, pp. 29–31](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-v2.1.pdf#page=29)
  gives 165.2 dense BF16 TFLOP/s with FP32 accumulation at 128 SM and 2.52 GHz
  for a 4090. Scaling by SM count and nominal clock gives 30.24 TFLOP/s for
  this card. The measured value is 2.6% higher. This cross-SKU estimate is
  only a sanity check. Actual clock history is unknown.
- [Published RTX 4060 bandwidthTest under Nanos](https://lyd.im/archives/accelerating-nanos-unikernel-applications-with-nvidia-gpu-drivers)
  reports 232,091.7 MB/s for a 32 MiB device copy. The local 128 MiB copy
  achieved 228.861 GB/s, 1.4% below the decimal reading. The read stream is
  5.4% below it. The [CUDA sample](https://github.com/NVIDIA/cuda-samples/blob/v12.2/Samples/1_Utilities/bandwidthTest/bandwidthTest.cu#L779-L784)
  counts both directions of the copy. The published binary's revision is
  unspecified, so the replay also prints the binary-unit interpretation.
  Transfer size, OS, driver and access pattern differ.

The smaller kernels below never enter the fitted rates. Each prediction is the
work at the smaller shape divided by the measured rate at the larger shape.

| Separate kernel | Predicted µs | Measured µs | Time error |
|---|---:|---:|---:|
| Decode, 128 rows | 172.25 | 220.74 | −22.0% |
| Prefill, 1024 rows | 1129.62 | 1178.19 | −4.1% |
| Attention, 1024 tokens | 264.41 | 329.73 | −19.8% |

The smaller kernels run less efficiently. A [second process](replicate.json)
repeated the entire capture with the same settings. It measured 226.321 GB/s
and 30.058 TFLOP/s. Relative to the first run, the stream, square, decode,
prefill and attention rates moved +3.1%, −3.1%, +2.6%, −1.8% and −4.9%.
Pass `--timings experiments/rtx4060_bf16/replicate.json` to replay it. Only
the first capture supplies the machine constants.

End-to-end generation also pays for kernel launches, scheduling and runtime
overhead. In a [separate serving experiment](https://github.com/inferphysics/lamport/pull/204)
on the same desktop, Qwen3-0.6B-Base with eight clients took 26.47–27.43 ms
per output token. A synchronized closed-loop simulation with this machine
and stock costs gives 7.05 ms. Use the [same config](https://raw.githubusercontent.com/a88132100/lamport/1fba5368d85f448b929f3fe88b90f52e62257b88/models/qwen3-0.6b-base/config.json)
with one colocated BF16 instance, 8 slots and a 2,048-token budget (enough for all
eight prompts). Simulate 264 requests of 192 input and 64 output tokens at
concurrency 8 and discard the first eight. This is a substantial underestimate.
Measure and calibrate the target engine before using the profile for latency planning.
