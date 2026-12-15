<div align="center">

# Lamport

### Decide where every byte of an LLM lives, then measure whether you were right.

An open-source deployment planner and hardware sizer for LLM inference: the split across devices, the card count, which memory tier holds which weights, experts and KV cache, and the exact vLLM or SGLang command that runs it.

[![CI](https://img.shields.io/github/actions/workflow/status/inferphysics/lamport/ci.yml?branch=main&label=CI)](https://github.com/inferphysics/lamport/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/inferphysics/lamport)](https://github.com/inferphysics/lamport/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Rust](https://img.shields.io/badge/core-Rust-orange)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![Hackathon](https://img.shields.io/badge/hackathon-%E2%82%B95%2C00%2C000%20in%20prizes-6a9a2c)](HACKATHON.md)

[What's new](#whats-new) · [Quickstart](#quickstart) · [What it does](#what-it-does) · [Evidence](#evidence) · [How it works](#how-it-works) · [Contribute](#contribute) · [Docs](#documentation)

</div>

---

Serving a model well comes down to decisions that are usually made by rule of thumb: how to split it across devices (TP, DP, PP, EP), how many cards to use, which memory tier holds which weights, experts and KV cache, and which engine flags express all of that. On memory-centric accelerators such as d-Matrix Corsair, SambaNova SN40L or Fractile, where speed is set by *where bytes live*, those choices decide whether a model is fast or slow. On GPUs they decide how much of the hardware you actually use.

Lamport makes those decisions from first principles. Give it a Hugging Face config, a machine file and a workload. It searches the split space with exact pruning, places weights, experts and KV with a MILP, and returns the plan, what it's predicted to do, why, and the command that runs it. Then `lamport bench ab` checks the plan against the engine's default on your own GPUs.

| | |
|---|---|
| **Exact, not heuristic** | The search provably keeps the best split; placement is an optimal MILP. Options within the model's error band are reported as ties, not wins. |
| **Explains itself** | Every plan says where its time goes (memory, compute, sync, host), how far it is from a proven lower bound, and what it costs per million tokens. |
| **Honest about accuracy** | Every number is labelled predicted or measured, with its error against published and our own hardware runs, including what didn't work. |
| **Before silicon exists** | Sweep SRAM, bandwidth or card count on a machine that hasn't taped out, and find the cheapest design that meets a latency target. |

Lamport never compiles and never changes model math.

## What's new

**December 2026**

- **First measurements on real hardware.** 42 vLLM runs on 1× and 4× H100 SXM, every one published with its flags in [`experiments/hardware/`](experiments/hardware/). Lamport ordered Llama-3.1-8B's TP sizes, and replicas against TP for both models tested, correctly. On Gemma-3-1B, its plan (four replicas) is **1.70× faster per token than vLLM's default** (TP4); on Llama-3.1-8B it keeps the default, which measured 1.15× faster than replicas. [Accuracy statement](docs/accuracy.md#measured-on-hardware).
- **Two planner errors found by those runs, and fixed.** The split search now considers independent replicas for dense models ([decision 0012](docs/decisions/0012-dense-replicas-in-search.md)), and pipeline stages pay the engine's per-stage step overhead ([decision 0013](docs/decisions/0013-pp-stage-engine-overhead.md)).
- **New hardware from contributors:** Google TPU v6e (1 and 8 chips), Intel Gaudi 3 (8 cards over RoCE), and 8× L40S and 8× H100 PCIe hosts. Silicon cost figures published as a range now use the midpoint, and datasheet-built machine files are no longer labelled measured.
- **`lamport calibrate public --list`** shows every shipped calibration with its measured accuracy.
- **[Hackathon](HACKATHON.md), 13 December 2026 to 10 January 2027, ₹5,00,000 in prizes:** nine scored challenges, from measuring Lamport's plans on your own GPU to designing the cheapest chip. Entries are already on the [leaderboard](docs/hackathon/leaderboard.md).

## Quickstart

**Install a prebuilt wheel** from the [latest release](https://github.com/inferphysics/lamport/releases/latest) (Linux x86_64 and aarch64, Windows x64; Python ≥ 3.10. The macOS wheel is still pending GitHub runner capacity, so build from source on macOS for now), and clone the repository for the model, machine and workload files the examples use:

```sh
pip install https://github.com/inferphysics/lamport/releases/download/v0.4.0/lamport-0.4.0-cp310-abi3-manylinux_2_28_x86_64.whl
git clone https://github.com/inferphysics/lamport && cd lamport
```

Pick the wheel for your platform from the release page. The wheel is the release; `main` may be ahead of it. To run `main`, or on another platform, **build from source** (Rust ≥ 1.89, [uv](https://docs.astral.sh/uv/), CMake and LLVM/libclang, [details](#development)):

```sh
git clone https://github.com/inferphysics/lamport && cd lamport
uv sync && uv run maturin develop --uv --release
```

Or skip the toolchain: the **[dev container](#dev-container)** needs only Docker.

With a wheel installed, drop the `uv run` prefix from the commands below.

**Plan a MoE model on an 8×H100 node for a real traffic mix, and get the launch commands:**

```sh
uv run lamport plan --model models/qwen3-30b-a3b --machine machines/h100x8-nvlink.yaml \
  --workload workloads/azure-conv-2023.yaml --tpot-target-ms 20 \
  --engine vllm --engine sglang --max-model-len 32768 --usd-per-device-hour 2.5
```
```text
split: tp=4 dp=2 pp=1 ep=True groups=1
predicted: 4.213 ms/token, 15189 tok/s, 1.01x its split's lower bound (uncalibrated model)
stage 0 time: memory 65%, sync 9%, overhead 6%, head 1%, host 19%; layers limited by read:hbm 48
unloaded TTFT (1357-token prompt): 0.006 s; goodput at target 15189 tok/s; $0.366 per million tokens
memory per device (hbm, stage 0): weights 7.49, room for KV 59.57 of 67.06 GiB
under load (simulated, Poisson): keeps up to 67.68 req/s (decode alone: 94.16); at 80% of that, TTFT p50 9 ms, p99 33 ms, TPOT 4.6 ms
streaming from pcie at 20.00 ms/token: 955.5 MB/step overlapped, 789.3 MB/step serial
search: 19 splits, 4 placed, 15 pruned
ties (within the 10% paired-error band, count as no difference):
  tp=2 dp=4 pp=1 ep=True groups=1: 1.041x
  tp=8 dp=1 pp=1 ep=False groups=1: 1.078x
  tp=8 dp=1 pp=1 ep=True groups=1: 1.089x
vllm (realisable; verified against vLLM v0.34.0 (62d4bc3c)), 1 x 8 devices:
  vllm serve models/qwen3-30b-a3b --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel --max-num-seqs 32 --max-model-len 32768 --dtype bfloat16 --kv-cache-dtype bfloat16
sglang (realisable; verified against SGLang v1.0.0 (168f85b3)), 1 x 8 devices:
  python -m sglang.launch_server --model-path models/qwen3-30b-a3b --tp-size 8 --attn-dp-size 2 --ep-size 8 --max-running-requests 64 --context-length 32768 --dtype bfloat16 --kv-cache-dtype bfloat16
```

Then run it. `lamport serve` executes only allow-listed, range-checked flags, with no shell, and starts each replica on its own GPUs and port:

```sh
uv run lamport serve plan.vllm.json --model Qwen/Qwen3-30B-A3B -- --api-key "$KEY"
```

Check the gain on your own GPUs before you trust it. `lamport bench ab` starts the engine twice on the same devices, once with tensor parallelism over all of them (the usual default) and once with the plan, and sends both the same seeded requests drawn from a workload file. It reports the plan/baseline ratio of throughput, TPOT and TTFT, each with a 95% bootstrap confidence interval, and only calls a difference when the interval excludes no change:

```sh
uv run lamport bench ab plan.vllm.json --model Qwen/Qwen3-30B-A3B --workload workloads/azure-conv-2023.yaml
```

The same plan maps to different flags on each engine. In SGLang 1.0, attention data parallelism sits *inside* the tensor-parallel group; in vLLM, the expert-parallel group is TP × DP. Lamport maps each engine from the plan, not flag for flag, using flags read from each engine's source.

**Size hardware before it exists.** How fast is Llama-3.1-70B on a 2-card Corsair as on-chip SRAM grows?

```sh
uv run lamport size --model models/llama-3.1-70b --machine machines/corsair-2card-bridged.yaml \
  --vary tier.sram.capacity_bytes=1GB,2GB,4GB,8GB --concurrency 8 --context 4096 --weights mxint4 --kv fp8
```
```text
        tier.sram.capacity_bytes   ms/token      tok/s  split            bottleneck
                             1GB     44.964        178  tp16 dp1 pp1     read:lpddr_bus
                             2GB     25.965        308  tp16 dp1 pp1     read:lpddr_bus
                             4GB      1.662       4815  tp4 dp1 pp4      compute
                             8GB      1.662       4815  tp4 dp1 pp4      compute
```

Once the weights fit in SRAM, the bottleneck moves from LPDDR to compute and the best split changes with it. That cliff is what a hardware team needs to see before tape-out.


## What it does

| | |
|---|---|
| **Plan** | `lamport plan` searches TP/DP/PP/EP splits and in-flight groups, with lower-bound pruning that provably keeps the best split. It places weights, experts and KV across memory tiers optimally (a MILP on [HiGHS](https://highs.dev)), rebalances uneven pipeline stages, and replicates hot MoE experts with balanced placement. Plans whose predictions differ by less than the model's error band are reported as ties, not as a winner. |
| **Explain** | Every plan carries its analysis: the slowest stage's time by cause (memory, compute, sync, host), the gap to a proven lower bound, streaming bounds per slow memory path, unloaded TTFT, goodput at a TPOT target and $ per million tokens. |
| **Deploy** | `--engine vllm\|sglang` writes the launch arguments and environment, including uneven pipeline partitions, expert parallelism, EPLB redundant experts and weight offload. Anything an engine rounds or can't express is listed, never dropped silently. `lamport serve` runs it: allow-listed flags only, one GPU slice and port per replica, and plans an engine can't realise are refused. `lamport bench ab` measures the plan against the engine's default on your hardware. |
| **Disaggregate?** | `lamport pd` sizes prefill and decode pools on a machine for a workload and TTFT/TPOT targets, and compares them with colocated instances queued the same way: disaggregate or not, and how many devices on each side. With `--engine` it writes the launch settings for each pool (KV connector, roles, disjoint GPUs and ports) and prints the router command; `--simulate N` checks both layouts by trace simulation. `--calibration FILE|public` calibrates every cost model it uses. `--tail` plans to P99 targets instead: a layout's rate is accepted only when replicated simulations put the 95% upper confidence bound of each P99 within it, with Poisson arrivals or a replayed trace (BurstGPT, Azure, Mooncake) ([design](docs/design/tail.md)). |
| **Split attention from FFN?** | `lamport afd` compares attention-FFN disaggregation (attention instances and an FFN instance exchanging activations each layer, with ping-pong micro-batches) against colocated decode, on one machine or with attention on one machine file and the FFN on another; every layout is planned exactly by the same cost model ([design](docs/design/afd.md)). |
| **Size** | `lamport size` sweeps a machine parameter (tier capacity or bandwidth, link bandwidth or latency, card count, peak compute, efficiency) and shows how the best plan and its bottleneck move. With a TPOT target (and optionally a TTFT target) and a [price file](docs/design/sizing.md), it finds the cheapest machine on a grid of several parameters, exactly, and reports which resources bind and what one more step of each would buy. `--frontier` lists every cost/TPOT trade-off on the grid; with a calibration, `--confidence 0.95` finds the cheapest machine that meets the target with that confidence over the measured values and certifies when no cheaper one can; `--floors` gives the least of each resource any machine needs, off the grid too. With a `silicon-v1` file in place of linear prices, cheapest means cheapest to build: die area, yield, memory, packaging and power. Designs over the reticle or a power cap are excluded ([silicon cost model](docs/design/silicon-cost.md)). |
| **Report** | `lamport report` puts a plan, a sizing run, a calibration and every machine-file assumption (with its source) into one Markdown file, with the hash of every input. For pilots and design reviews. |
| **Calibrate** | `lamport calibrate kit` lists the measurements a vendor runs privately; `fit` turns them into a calibration file with 95% confidence intervals, which `lamport plan --calibration` uses. Without hardware, `--calibration public` uses a calibration fitted to published results and prints its measured accuracy. `calibrate public` fits a new one. Fitted vLLM calibrations ship for 8× H100, H200, B200, MI300X, MI325X and MI355X, each with its measured held-out error ([design](docs/design/public-calibration.md)). |
| **Export** | A vendor-neutral plan export with per-layer-group memory budgets, and [translation notes](docs/design/export-translation-notes.md) to documented controls on Corsair, SN40L and a Fractile-like design. `--export-shardy` and `--export-dtensor` write the plan as a JAX/Shardy mesh with per-weight shardings and memory kinds, or as a PyTorch `DeviceMesh` with a tensor-parallel plan and DTensor placements. Weights use transformers' parameter names, and whatever a format can't express is listed in the file's notes. CI loads both exports into JAX and PyTorch. |

**Inputs, all strictly validated:**

- **Machines** (`machines/`, [format](docs/design/machine-file.md)): on a GPU host, `lamport detect -o machines/this-host.yaml` generates one from `nvidia-smi` or `amd-smi` and sourced datasheets (NVIDIA H100/H200/B200/GB200, A100, L40S, L40, L4, A10, RTX 4090/5090; AMD Instinct MI300X, MI325X, MI350X, MI355X, MI210). Shipped: d-Matrix Corsair (1, 2 and 4 cards), SambaNova SN40L (8 and 16 sockets), Tenstorrent Blackhole (4× p150), FuriosaAI RNGD (8 cards), Rebellions Rebel100 (8 cards), Intel Gaudi 3 (8 cards, RoCE), Google TPU v6e (1 and 8 chips), a Fractile-like design, H100 PCIe host, 8×H100, 8×H200, 8×B200 and 8×A100 NVLink, 8×H100 and 8×L40S PCIe, 8×MI300X, 8×MI325X and 8×MI355X Infinity Fabric, 4×RTX 4090. The Blackhole, RNGD and Rebel100 files come from public documentation only, with unpublished figures marked `assumed`. Exact units and a source on every figure.
- **Models** (`models/`): any Hugging Face config of type llama, mistral, qwen2, qwen3, qwen3_moe, mixtral, gemma2, gemma3, llama4, qwen3_next, qwen3_5, qwen3_5_moe, gpt_oss, deepseek_v2/v3/v32 or kimi_k2, including MLA, MoE, MTP, sliding-window and chunked attention, DeepSeek's sparse attention and Qwen3-Next/Qwen3.5's linear attention (Gated DeltaNet, with its per-request recurrent state; `--state fp32` sets the state's format). Gemma 3's vision encoder is counted too: its weights in memory, and per-image encoder time when a workload sets `images_per_request`. LoRA serving (`--max-loras N --max-lora-rank R`) reserves the adapters' preallocated slots, charges their reads and FLOPs, reports the memory left for KV, and sets each engine's LoRA flags. Mixed formats such as gpt-oss's MXFP4 experts with BF16 attention use `--experts mxfp4`. Parameter counts match the published checkpoints exactly. Pinned configs ship for Llama 3.1 8B/70B/405B, Llama 4 Scout and Maverick, Gemma 2 9B/27B, Gemma 3 1B/4B/27B, Qwen3-30B-A3B, Qwen3-Next-80B-A3B, Qwen3.5 4B/27B/35B-A3B/397B-A17B, Mistral-7B, gpt-oss 20B/120B, DeepSeek-V3/V3.2 and Kimi-K2.
- **Workloads** (`workloads/`, `schemas/workload-v1.json`): length distributions, trace samples, expert skew and a TPOT target. Fits to the public Azure 2023 and Mooncake traces are included.

All outputs are versioned JSON with a schema in [`schemas/`](schemas/) and provenance (model, machine, workload and calibration hashes).

## Evidence

Before building the product, we tested whether planning is worth it, in a [pre-registered experiment](docs/headroom-test.md) with stated thresholds and strong baselines. [Full report](docs/headroom-report.md).

| Question | Result (median, uncalibrated model) |
|---|---|
| Lamport's static plan vs the vendor's own rules | **1.58×** (≥ 1.3× in every sensitivity sample; grows with link latency) |
| MoE expert placement on memory-centric chips | **1.2–2.4×** (DeepSeek-V3 on SN40L: 2.4×) |
| MoE split choice on 8×H100 (EP/DP vs TP=8) | 1.8–2.1× |
| Dense models, vs the best uniform split | 1.01×: the gain is the split, not tier placement |
| Runtime re-planning / KV tiering | 1.00–1.06×: below the bar, so it was **not built** ([decision 0009](docs/decisions/0009-narrow-to-planner.md)) |

Those are predictions. Against **published measurements** on GPUs, with every prediction from a calibration that never saw the run being predicted ([details](docs/design/public-calibration.md)):

| Question | Result |
|---|---|
| Absolute TPOT error, benchmark run held out | 5–15% median (29% on MI325X), against 42–60% uncalibrated |
| Ordering two configurations predicted > 10% apart | **98.7%** correct (1,197 pairs); within 10% it's 67%, hence the tie band |
| Throughput under load: 186 runs at 32–256 concurrent requests, replayed through the serving simulator | Output per GPU **5–22%** off (uncalibrated: 62–122%). TTFT under load is under-predicted by 12–42% |
| Choosing TP for the most output per GPU under a 20 ms TPOT target | Lamport's pick was the best measured choice in **86%** of 254 decisions (7% missed the target; 4% with a 10% margin). Always choosing TP=8 gave **56% less output per GPU** |

And on **our own hardware runs** (vLLM 0.32.0, 4× H100 SXM, a real conversation trace, 64 clients; [details](docs/accuracy.md#measured-on-hardware)):

| Question | Result |
|---|---|
| Replicas against TP4, Gemma-3-1B | Lamport picks 4 replicas: **1.70× lower TPOT**, 1.48× more tokens/s than vLLM's default |
| Replicas against TP4, Llama-3.1-8B | Lamport keeps TP4, which measured 1.15× faster than replicas |
| TPOT, replayed request for request through the serving simulator | Within 8% for Llama-3.1-8B (4 configurations) and Qwen3-30B-A3B; **18–41% optimistic for Gemma-3-1B**, an open gap ([#96](https://github.com/inferphysics/lamport/issues/96)) |
| Plan against default on 1× H100, Qwen3-30B-A3B | A tie (about 1%, inside the run-order effect) |

On NVLink GPUs the engine default is hard to beat for realistic models: so far Lamport's measured gain comes from choosing replicas for a small model. Predicted gains on PCIe GPUs and for MoE expert parallelism are not measured yet.

We publish what didn't work alongside what did. Results are reproducible from `experiments/headroom/`, `experiments/public_calibration/` and `experiments/hardware/`.

## How it works

```mermaid
flowchart LR
    A[HF config] --> S[Model spec]
    B[Machine file] --> C
    W[Workload] --> T[Steady-state batch]
    S --> C[Cost model<br/>layerwise · dataflow · in-memory compute]
    T --> C
    C --> X[Split search<br/>bounds + LP pruning]
    X --> P[Placement MILP<br/>HiGHS]
    P --> R[Plan IR + analysis]
    R --> E1[vLLM / SGLang launch]
    R --> E2[Vendor-neutral export]
    R --> E3[Sizing sweeps]
```

- **One analytic cost model** ([spec](docs/design/cost-model.md)) for three kinds of hardware: layer-by-layer GPUs, dataflow pipelines (SN40L) and in-memory compute (Corsair). It models expected touched experts under skewed routing, the slowest expert-parallel device, pipeline micro-batches, speculative and MTP decoding, shape buckets and per-path contention.
- **A Rust core with a NumPy reference.** Every change is checked against golden vectors and randomised parity tests to 1e-9. One cost-model step takes about 90 µs for a dense model.
- **Fast search.** Planning Llama-3.1-405B on 64 devices takes about 1 s; Kimi-K2 (1T parameters, MoE) on 1,024 GPUs about 3 s on a laptop CPU. Both are tracked in CI benchmarks.

## Status and limits

**v0.4.0.** Lamport is a planner, not a runtime: plans are applied as launch settings (`lamport serve`) and checked on your hardware (`lamport bench`).

- **Predictions are uncalibrated by default** ([accuracy statement](docs/accuracy.md)): 39–60% optimistic against 1,116 published GPU measurements.
  - The shipped public calibrations bring the held-out error to 5–15% by benchmark run (29% on MI325X) and 8–37% on a model outside the corpus. Against NVIDIA's and AMD's own numbers, never fitted, the error is 5–17%.
  - [Calibration](docs/design/machine-file.md) on your hardware is still the reference.
- **Small models are less reliable:** on our H100 runs, absolute TPOT for Gemma-3-1B is 18–41% optimistic, from a fixed per-step cost not yet attributed ([#96](https://github.com/inferphysics/lamport/issues/96)). Replicas against TP were still ranked correctly, but TP1 is wrongly ordered before TP4 for it.
- **Not modelled yet:** memory budgets on vendor compilers. TTFT under load comes from a trace simulation over the cost model (Poisson or bursty arrivals), not from measurements. No vendor documents such a control yet, so budgets are advisory in the export.
- **Not on PyPI.** Prebuilt wheels are attached to each GitHub release; other platforms build from source.

## Contribute

Lamport gets better with every measurement and every idea someone brings. Good places to start:

- **[The hackathon](HACKATHON.md)**: nine challenges, each with a scoring script, most needing only a laptop. Comment on a challenge issue before you start.
- **Research problems, open to the best algorithm** (`help wanted`): rank plans by [goodput under latency targets](https://github.com/inferphysics/lamport/issues/91), choose the [chunked-prefill token budget](https://github.com/inferphysics/lamport/issues/92), model [prefix caching](https://github.com/inferphysics/lamport/issues/93) and [speculative decoding](https://github.com/inferphysics/lamport/issues/94), plan across [several GPU types](https://github.com/inferphysics/lamport/issues/95), and find [the missing per-step cost on small models](https://github.com/inferphysics/lamport/issues/96). Each issue has the research behind it and a way to check your work without a GPU.
- **A GPU and an afternoon:** run `lamport bench ab` on your hardware and send the result, good or bad.

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks and the rules for each area.

## Documentation

| | |
|---|---|
| [Worked guide: Qwen3-30B-A3B on 2× H100](docs/qwen3-2xh100-guide.md) | Plan with `--calibration public`, read the accuracy statement, launch with vLLM, and check it with `lamport bench ab` |
| [Accuracy](docs/accuracy.md) | What is exact, what isn't calibrated yet, and what we claim |
| [Vendor guide](docs/vendor-guide.md) · [Pilots](docs/pilot.md) | Machine files, sizing, calibration and HAL for accelerator vendors, keeping data private; what a pilot engagement covers |
| [Architecture](docs/architecture.md) | Components, data flow, interfaces |
| [Cost model](docs/design/cost-model.md) | Every formula, and the interpretations the reference fixes |
| [Machine files](docs/design/machine-file.md) | Format, units, sources, calibration |
| [Sizing](docs/design/sizing.md) | Sweeps, and the cheapest machine meeting a TPOT target under a price file |
| [HAL](docs/hal.md) | How accelerator vendors connect (levels L0/L1), in process or isolated over a local socket (`lamport hal-serve`), with a reference backend and `lamport hal-conformance` |
| [Silicon cost model](docs/design/silicon-cost.md) | Die area, yield, memory, packaging and power as the cost of a pre-silicon design |
| [Public calibration](docs/design/public-calibration.md) | Calibrations fitted to published results: corpus, method, held-out accuracy and limits |
| [Engine and vendor translation](docs/design/export-translation-notes.md) | vLLM, SGLang, Corsair, SN40L mappings |
| [Requirements](docs/requirements.md) · [Decisions](docs/decisions/) · [Principles](docs/engineering-principles.md) | Why things are the way they are |

## Development

Requirements: Rust (stable, ≥ 1.89), [uv](https://docs.astral.sh/uv/), CMake, and libclang (LLVM) for the HiGHS bindings. On Windows: `winget install LLVM.LLVM`, and if it isn't found automatically, set `LIBCLANG_PATH=C:\Program Files\LLVM\bin`.

```sh
uv sync                                  # Python environment and dev tools
uv run maturin develop --uv --release    # build the Rust core into the environment
cargo test --workspace                   # Rust tests
uv run pytest                            # Python tests, including Rust/reference parity
uv run lamport check machines/*.yaml     # validate the machine files
```

### Dev container

If installing Rust, CMake and libclang is a problem (Windows, locked-down machines), use the dev container: Docker is the only requirement. Every push to `main` and every release publishes a ready-built image, `ghcr.io/inferphysics/lamport-dev` (tags `main`, `sha-<commit>` and the version).

- **VS Code:** install the Dev Containers extension, open the repository and run **Dev Containers: Reopen in Container**.
- **Any shell:** from the repository root,

```sh
docker pull ghcr.io/inferphysics/lamport-dev:main
docker run -it --rm -v "$PWD:/workspaces/lamport" \
  -v lamport-dev-venv:/home/dev/venv -v lamport-dev-target:/home/dev/target \
  ghcr.io/inferphysics/lamport-dev:main \
  bash -c "uv sync --locked && uv run --no-sync maturin develop --uv --release && exec bash"
```

In PowerShell, write `${PWD}` for `$PWD` and end lines with a backtick instead of `\`. Inside, the commands above work as written, for example `uv run --no-sync pytest -q`. Build output stays in the named volumes, not in your checkout. Details and building the image yourself: [CONTRIBUTING.md](CONTRIBUTING.md#dev-container).

## License

[Apache 2.0](LICENSE).
