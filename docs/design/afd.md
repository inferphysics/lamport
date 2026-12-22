# Attention-FFN disaggregation

`lamport afd` compares decode with **attention-FFN disaggregation (AFD)** against colocated decode for the same requests. In AFD, as MegaScale-Infer and Step-3 run it:
- each layer's attention runs on `r` attention instances, and its feed-forward network (dense MLP or experts) on one FFN instance;
- activations cross between the two twice per layer;
- the FFN instance gets the tokens of every attention instance, so it reads expert weights once for a larger batch;
- splitting each attention instance's requests into `m` micro-batches overlaps attention, transfer and FFN ("ping-pong").

It runs on one machine file, or with attention on one and the FFN on another (`--ffn-machine`).


**Calibration.** `--calibration FILE|public` calibrates every cost model the command builds (`--ffn-calibration` for `--ffn-machine`); the output says whether the model is calibrated ([public calibration](public-calibration.md)).

## How it is costed

Both halves use Lamport's cost model unchanged. `Inventory::part` (Rust; `CostModel.part` in Python) splits every layer in two:

| Half | Keeps |
|---|---|
| Attention | attention projections, norms, KV cache, recurrent state, attention FLOPs; the embedding, LM head and vision encoder |
| FFN | dense MLP, shared and routed experts, router; no KV, no head |

Each half then gets the same tier placement, reads, compute, collectives and expert load statistics as any other plan. Each instance also pays its own per-layer overhead, and each half all-reduces only its own output under tensor parallelism. The all-reduce count now follows from which halves a layer has, and whole layers keep exactly the previous count. `crates/lamport-core/tests/afd.rs` checks two things on dense, MoE, MLA and hybrid linear-attention models:
- the halves partition every layer's tensors;
- their stored bytes per tier add up to the whole model's.

For `B` requests, `r` attention instances of `a` devices, an FFN instance of `f` devices and `m` micro-batches:

- **Attention instance:** the exact split and placement search for `⌈B/r⌉` requests on `a` devices, timed on a micro-batch of `⌈B/(r·m)⌉`.
- **FFN instance:** the exact search on `f` devices, timed on a micro-batch of `⌈B/m⌉` tokens.
- **Transfer per layer and micro-batch:** `2·(latency + tokens·hidden·2 B / (bandwidth·min(r·a, f)))`, for the activations to the FFN and back in BF16.
  - On one machine, the latency and per-device bandwidth come from its slowest topology level.
  - Across two machines, they are the link you give: `--link-bytes-per-s`, `--link-latency-us`.
- **Step per layer:** `max(m·max(T_attn, T_ffn, T_xfer), T_attn + T_xfer + T_ffn)`. That is the slowest stage once per micro-batch, but never less than one micro-batch's full path. The attention instance's head and host time are added on top. The FFN instance's host time is assumed to overlap.
- **TPOT** is the step time, since every request advances one token per step. Throughput is `B / TPOT`.

Every `(r, a, f, m)` is evaluated, with `a` and `f` dividing the device count and the instances fitting the machine (or each machine). The verdict is "disaggregate" when the best AFD TPOT beats the best colocated TPOT by more than 10%.

**Why not the closed-form ratio.** arXiv 2601.21351 gives a closed form for the optimal attention-to-FFN ratio. It assumes latency linear in batch size and geometrically distributed output lengths, and its authors validated it only on a simulator. Lamport's per-layer costs aren't linear (rooflines, tiers, expert statistics), and enumerating `r` costs a few plans per value, so the enumeration is exact where the formula would be approximate.

## Results

Decode of `B` requests at a 2,048-token context, FP8 weights and KV:

| Model, machine, B | Colocated TPOT | Best AFD TPOT | AFD layout |
|---|---|---|---|
| Qwen3-30B-A3B, 8× H100, 256 | **4.76 ms** | 6.09 ms | 4 attention × 1 GPU + FFN on 4 GPUs, 2 micro-batches (FFN-bound) |
| Llama-3.1-8B, 8× H100, 64 | **2.24 ms** | 2.30 ms | 1 attention × 4 GPUs + FFN on 4 GPUs, 2 micro-batches |
| Qwen3-30B-A3B, attention on 16 Corsair chiplets, FFN on 8× H100, 64 (link 64 GB/s, 5 µs, assumed) | 49.2 ms (Corsair) / **2.90 ms** (H100) | 12.4 ms | 4 attention × 4 chiplets + FFN on 8 GPUs, expert parallel |

Colocated decode wins all three:
- **On one node of identical GPUs,** AFD halves each side's devices and gains little from the larger FFN batch. This agrees with AFD-Ledger (arXiv 2608.04502), which selected AFD in only 7 of 36 settings.
- **Across machines,** AFD makes the Corsair machine about 4× faster, but the H100 node alone is faster still. This compares speed only. Which to buy is a cost question, and the machine files' prices and formats decide it. The Corsair file suits MXINT4 better than FP8.

AFD should be decided per workload and machine pair rather than assumed. That is what the command does.

## Deployment record

`--deployment FILE` writes the recommended layout, when the verdict is to disaggregate, as a `deployment-v2` record of kind `afd` ([deployment record](deployment-record.md#attention-ffn-records), #284). It has `attention` and `ffn` roles with each half's plan IR, the instances and devices sized here, and the activations link each way. It carries no launch settings, for the reason under Limits.

## Limits

- **Decode only.** Prefill is not disaggregated this way; `lamport pd` covers prefill/decode.
- **Not validated against a running AFD system.** None is open and reproducible in vLLM or SGLang, so Lamport writes no launch settings for AFD.
- **Uniform micro-batches and attention instances.** Requests are split evenly and at one context length. Real attention load varies as KV caches grow, which the AFD papers report costs about 15% at large ratios.
- **The transfer model is simple.** It assumes a point-to-point exchange spread over `min(r·a, f)` devices at the stated bandwidth, with no contention model across machines.
- **No LoRA.** Adapters are not costed with AFD.
