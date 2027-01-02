# Will this request fit on the smallest Inf2?

An EC2 `inf2.xlarge` has a single Inferentia2 chip. Keeping a Llama 2 7B
checkpoint and eight 4,095-token histories in 16-bit storage leaves about
259 MiB after the planner's default reserve. A ninth history exceeds
that budget. Runtime overhead or uneven placement can easily consume
the small margin on the eighth.

The example also checks whether peak bandwidth usefully predicts
inter-token time. **Allowing only 16 ms per decode would miss all three
published observations by a wide margin.** Use this profile for sizing.
Budget for latency using measurements of the intended compiled workload.

## Reproduce

From the repository root with Lamport installed, run

```sh
lamport check machines/inf2-xlarge.yaml
python experiments/hackathon/score.py machine machines/inf2-xlarge.yaml
python experiments/inferentia2/check.py
python -m pytest -q tests/python/test_inferentia2.py
```

The check runs locally on the CPU. It constructs a temporary dimensions-only
config for the existing Llama adapter. It needs no weights, Neuron SDK,
network access or EC2 instance.

## What counts as one device?

Sources checked on 20 December 2026.

1. [Amazon EC2 Inf2 Architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/inf2-arch.html).
   Use the xlarge row. It lists a single chip and no NeuronLink fabric
   inside the instance. The host's 16 GiB is separate and excluded.
2. [Inferentia2 Architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/inferentia2.html).
   AWS gives the same whole-chip totals for two NeuronCore-v2 cores
   together. Charge 32 GiB of physical HBM, 820 GiB/s (880,468,295,680 B/s)
   and 190 TFLOP/s for BF16 or FP16 exactly once. Model weights, KV and
   scratch on this one path. An unset memory startup term gives a
   streaming estimate. There is no sustained-rate measurement here.
3. [NKI architecture guide, SDK 2.26](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.26.0/general/nki/arch/trainium_inferentia2_arch.html).
   The accelerator overview uses **GB/s** for 820. The TensorE section
   describes 128 by 128 dense matmul hardware with 16-bit inputs, FP32
   accumulation and 92 TFLOP/s per engine. The alternative in the example
   uses 820,000,000,000 B/s and two times 92 TFLOP/s. The primary profile
   follows the whole-instance and chip tables above. Keeping both readings
   visible puts a bound on how much this documentation difference changes
   the example.

`vendor_doc` on compute identifies the source of the chip's dense peak.
The three efficiency values are Lamport's generic starting assumptions,
copied unchanged from the machine builder in
[`detect.py`](../../python/lamport/detect.py). AWS did not measure them for
this profile. No calibration is loaded. The single-device representation
also omits any communication cost between the cores *within* one chip,
compiler scheduling and per-core memory constraints. A fit is aggregate.
It does not establish that Neuron will compile or run a particular shape.

## Check against a deployment

[Hugging Face's Llama 2 measurements](https://huggingface.co/blog/inferentia-llama2)
identify the **7B-B** budget deployment on one `inf2.xlarge`, two NeuronCores,
batch one. All three cases end at 1,024 tokens. The two tables have
opposite axes. Match encoding time by **prompt** and end-to-end time by
**new tokens**. The first output is already included in encoding.

For each row the observed mean in milliseconds is
`1000 * (end_to_end_s - encoding_s) / (new_tokens - 1)`.
Both times are rounded to tenths, so these are estimates. The 255-step
row alone can move by about 0.39 ms/token from rounding.
The corresponding planner call has one prior KV length per step, from the
prompt length through 1,022 inclusive. The two cores are represented by
one device with TP1. This is a 16-bit payload comparison. The script uses
BF16, and FP16 has the same payload size and dense peak in this profile.
The source's compiler example uses FP16. Exact build options and the
internal partition of the budget artifact are not inferred from it.

| Prompt | New | Encoding s | End-to-end s | Decode steps | Observed ms | Profile ms | NKI alternative ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 768 | 0.3 | 47.3 | 767 | 61.28 | 16.05 | 17.19 |
| 512 | 512 | 0.4 | 31.7 | 511 | 61.25 | 16.13 | 17.27 |
| 768 | 256 | 0.5 | 15.9 | 255 | 60.39 | 16.21 | 17.35 |

The primary estimate is 73.2–73.8% below the published mean. Changing
the two vendor figures adds about 1.14 ms. It cannot explain an observed
gap of 44–45 ms. A full-stack generation time includes work outside this
model. The tables cannot distinguish host overhead, graph execution,
core imbalance or effective bandwidth. No value was fit to these timings.

## Check the byte count separately

The [Llama 2 7B dimensions](https://huggingface.co/NousResearch/Llama-2-7b-hf/resolve/7ad23d9117291149fa565d76d35eda0c532589ac/config.json)
give 32 layers of width 4,096, 32 KV heads and untied embeddings.
Counting both embeddings, the four attention and three gated MLP
matrices in each layer, and all the norm scales gives 6,738,415,616
parameters. The script checks this against the adapter's parameter
count. For `n` requests with `t` prior tokens, a direct 16-bit payload
estimate in bytes is

```text
2 × 6,738,415,616 + n × t × 32 layers × 2 (K,V) × 4,096 elements × 2 bytes
```

With the default 90% of 32 GiB available, the expression and the planner
agree on these boundaries. The script checks both sides of each one.

| Prior tokens per request | Largest batch that fits | First batch over budget |
| ---: | ---: | ---: |
| 1,023 | 32 | 33 |
| 2,047 | 16 | 17 |
| 4,095 | 8 | 9 |

Each additional 4,095-token history costs 2,146,959,360 B.
At batch eight the expression gives 30,652,506,112 B
and the step inventory gives 30,652,497,920 B. The 8,192 B difference
equals one 16-bit final norm vector. The model parameter total includes
that vector. The step inventory charges the layer tensors and the input
and output matrices. Both counts produce the same boundary here. Neither
is a serialized file size or a measurement of free device memory.

The regression test uses a second, shipped model (Llama 3.1 8B). Its
eight KV heads give a 1 GiB increment for one 8,192-token request.
Thirteen such histories fit the default budget and fourteen do not.
