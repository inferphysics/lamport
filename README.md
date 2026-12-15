<div align="center">

# Lamport

### Decide where every byte of an LLM lives, then measure whether you were right.

An open-source deployment planner and hardware sizer for LLM inference.

[![CI](https://img.shields.io/github/actions/workflow/status/inferphysics/lamport/ci.yml?branch=main&label=CI)](https://github.com/inferphysics/lamport/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/inferphysics/lamport)](https://github.com/inferphysics/lamport/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-zenedgex.in%2Flamport-3F6B12)](https://zenedgex.in/lamport/docs/)
[![Hackathon](https://img.shields.io/badge/hackathon-%E2%82%B95%2C00%2C000%20in%20prizes-6a9a2c)](HACKATHON.md)

**[Documentation](https://zenedgex.in/lamport/docs/)** · [Install](#install) · [Quickstart](#quickstart) · [Evidence](#evidence) · [Contribute](#contribute)

</div>

---

Give Lamport a Hugging Face config, a machine file and a workload. It returns:

- **the split** across devices (TP, DP, PP, EP) and the card count,
- **the placement** of weights, experts and KV cache across memory tiers,
- **the vLLM or SGLang command** that runs it, and a prediction of how fast it will be.

Then `lamport bench ab` checks the plan against the engine's default on your own GPUs.

| | |
|---|---|
| **Exact** | The search provably keeps the best split; placement is an optimal MILP. Near-equal options are reported as ties. |
| **Explains itself** | Where the time goes (memory, compute, sync, host), the gap to a lower bound, and the cost per million tokens. |
| **Honest** | Every number is labelled predicted or measured, with its error, including what didn't work. |
| **Pre-silicon** | Sweep SRAM, bandwidth or card count on a chip that doesn't exist yet, and find the cheapest design that meets a latency target. |

## Install

| Option | Command |
|---|---|
| **Prebuilt wheel** (Linux, Windows; Python ≥ 3.10) | `pip install <wheel URL from the` [latest release](https://github.com/inferphysics/lamport/releases/latest)`>` |
| **Dev container** (needs only Docker) | VS Code: *Dev Containers: Reopen in Container*, or `docker pull ghcr.io/inferphysics/lamport-dev:main` ([details](CONTRIBUTING.md#dev-container)) |
| **From source** (Rust ≥ 1.89, uv, CMake, libclang) | `uv sync && uv run maturin develop --uv --release` |

Clone the repository either way: the examples use its `models/`, `machines/` and `workloads/` files. Not on PyPI.

## Quickstart

Plan a MoE model on 8×H100 for a real traffic mix:

```sh
git clone https://github.com/inferphysics/lamport && cd lamport
lamport plan --model models/qwen3-30b-a3b --machine machines/h100x8-nvlink.yaml \
  --workload workloads/azure-conv-2023.yaml --tpot-target-ms 20 --engine vllm
```
```text
split: tp=4 dp=2 pp=1 ep=True groups=1
predicted: 4.213 ms/token, 15189 tok/s, 1.01x its split's lower bound (uncalibrated model)
stage 0 time: memory 65%, sync 9%, overhead 6%, head 1%, host 19%
vllm (realisable; verified against vLLM v0.34.0 (62d4bc3c)), 1 x 8 devices:
  vllm serve models/qwen3-30b-a3b --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel ...
```

Run it, and measure it against vLLM's default on the same GPUs:

```sh
lamport serve plan.vllm.json --model Qwen/Qwen3-30B-A3B
lamport bench ab plan.vllm.json --model Qwen/Qwen3-30B-A3B --workload workloads/azure-conv-2023.yaml
```

Size hardware before it exists: Llama-3.1-70B on a 2-card Corsair as SRAM grows.

```sh
lamport size --model models/llama-3.1-70b --machine machines/corsair-2card-bridged.yaml \
  --vary tier.sram.capacity_bytes=1GB,2GB,4GB,8GB --concurrency 8 --context 4096 --weights mxint4 --kv fp8
```
```text
tier.sram.capacity_bytes   ms/token   split          bottleneck
                     1GB     44.964   tp16 dp1 pp1   read:lpddr_bus
                     2GB     25.965   tp16 dp1 pp1   read:lpddr_bus
                     4GB      1.662   tp4 dp1 pp4    compute
```

Once the weights fit in SRAM, the bottleneck moves to compute and the best split changes.

**More:** prefill/decode disaggregation (`lamport pd`), attention-FFN split (`lamport afd`), calibration (`lamport calibrate`), reports and exports. See the [CLI reference](https://zenedgex.in/lamport/docs/reference/cli/).

## Hardware and models

- **Machines:** 8× H100, H200, B200, A100, MI300X, MI325X, MI355X; L40S and H100 PCIe; Gaudi 3; TPU v6e; d-Matrix Corsair; SambaNova SN40L; Tenstorrent Blackhole; FuriosaAI RNGD; Rebellions Rebel100. `lamport detect` writes a machine file for any NVIDIA or AMD host. [All machines](https://zenedgex.in/lamport/docs/hardware/).
- **Models:** any Hugging Face config of the Llama, Mistral, Qwen 2/3/3.5/Next, Mixtral, Gemma 2/3, gpt-oss, DeepSeek V2/V3 and Kimi-K2 families, including MoE, MLA, sliding-window and linear attention.

## Evidence

Predictions are uncalibrated by default. Calibrations fitted to published results ship for six GPU nodes. Full detail: [accuracy statement](docs/accuracy.md).

| Check | Result |
|---|---|
| TPOT error on held-out published runs, calibrated | **5–15%** median (29% on MI325X); 42–60% uncalibrated |
| Ordering two configurations predicted > 10% apart | **98.7%** correct (1,197 pairs) |
| Own runs, 4× H100: Gemma-3-1B | Lamport's plan **1.70× faster** than vLLM's default |
| Own runs, 4× H100: Llama-3.1-8B | Lamport keeps the default, which measured best |
| Known gap | Small models: TPOT 18–41% optimistic ([#96](https://github.com/inferphysics/lamport/issues/96)) |

## Contribute

- **[Hackathon](HACKATHON.md)**, 13 Dec 2026 to 10 Jan 2027, ₹5,00,000 in prizes: nine scored challenges, most need only a laptop.
- **Open research problems** ([`help wanted`](https://github.com/inferphysics/lamport/labels/help%20wanted)): goodput, chunked prefill, prefix caching, speculative decoding, mixed GPU fleets.
- **Have a GPU?** Run `lamport bench ab` and send the result, good or bad.

Setup and rules: [CONTRIBUTING.md](CONTRIBUTING.md). Changes: [CHANGELOG.md](CHANGELOG.md).

## License

[Apache 2.0](LICENSE).
