<div align="center">

<img src=".github/assets/banner.svg" alt="Lamport: decide which machine runs what and where every byte lives, then measure whether you were right" width="100%">

<br>

[![CI](https://img.shields.io/github/actions/workflow/status/inferphysics/lamport/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/inferphysics/lamport/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/inferphysics/lamport?style=flat-square&color=3F6B12)](https://github.com/inferphysics/lamport/releases)
[![Docs](https://img.shields.io/badge/docs-zenedgex.in%2Flamport-3F6B12?style=flat-square)](https://zenedgex.in/lamport/docs/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)
![Rust](https://img.shields.io/badge/core-Rust-orange?style=flat-square)
[![Hackathon](https://img.shields.io/badge/hackathon-%E2%82%B95%2C00%2C000%20in%20prizes-6a9a2c?style=flat-square)](HACKATHON.md)
[![Discord](https://img.shields.io/badge/chat-Discord-5865F2?style=flat-square&logo=discord&logoColor=white)](https://discord.gg/d2A7356kfC)

**[Documentation](https://zenedgex.in/lamport/docs/)** &nbsp;·&nbsp; [Install](#install) &nbsp;·&nbsp; [Quickstart](#quickstart) &nbsp;·&nbsp; [How it works](#how-it-works) &nbsp;·&nbsp; [Evidence](#evidence) &nbsp;·&nbsp; [Contribute](#contribute)

</div>

---

**Lamport is an open-source LLM inference planner for GPU and accelerator fleets: what runs where, how many machines, and vLLM/SGLang launch settings.** Give it a Hugging Face config, machine files and a workload. It picks each machine's split and where weights, experts and KV cache live, and across machine types, which machines run prefill, decode or whole requests. It writes the launch command, a deployment record for NVIDIA Dynamo or llm-d, and a prediction you can check on your own hardware.

<table>
<tr>
<td width="20%" valign="top"><b>🎯 Exact</b><br><sub>The search provably keeps the best split; placement is an optimal MILP. Near-equal options are reported as ties, not wins.</sub></td>
<td width="20%" valign="top"><b>🔀 Mixed hardware</b><br><sub>Prefill on one vendor, decode on another, or any number of machine pools: one deterministic solve picks the machines, the KV hand-offs and the cheapest mix at your prices.</sub></td>
<td width="20%" valign="top"><b>🔍 Explains itself</b><br><sub>Where the time goes (memory, compute, sync, host), the gap to a proven lower bound, which pool or link binds, and the cost per million tokens.</sub></td>
<td width="20%" valign="top"><b>📏 Honest</b><br><sub>Every number is labelled predicted or measured, with its error, including what didn't work.</sub></td>
<td width="20%" valign="top"><b>🧪 Pre-silicon</b><br><sub>Sweep SRAM, bandwidth or card count on a chip that doesn't exist yet, and find the cheapest design meeting a latency target.</sub></td>
</tr>
</table>

## Install

| | Best for | Needs |
|---|---|---|
| **[A. Prebuilt wheel](#a-prebuilt-wheel)** | Using Lamport | Python ≥ 3.10 (Linux x86_64/aarch64, Windows x64) |
| **[B. Dev container](#b-dev-container)** | Contributing without installing a toolchain | Docker |
| **[C. From source](#c-from-source)** | Contributing, macOS, running `main` | Rust, uv, CMake, libclang |

Every path ends the same way: clone the repository, because the examples read its `models/`, `machines/` and `workloads/` files. Lamport is not on PyPI.

### A. Prebuilt wheel

```sh
# Linux x86_64 (for aarch64 or Windows, pick the matching file below)
pip install https://github.com/inferphysics/lamport/releases/download/v0.5.0/lamport-0.5.0-cp310-abi3-manylinux_2_28_x86_64.whl
git clone https://github.com/inferphysics/lamport && cd lamport
lamport --version
```

| Platform | Wheel (from the [v0.5.0 release](https://github.com/inferphysics/lamport/releases/tag/v0.5.0)) |
|---|---|
| Linux x86_64 | `lamport-0.5.0-cp310-abi3-manylinux_2_28_x86_64.whl` |
| Linux aarch64 | `lamport-0.5.0-cp310-abi3-manylinux_2_28_aarch64.whl` |
| Windows x64 | `lamport-0.5.0-cp310-abi3-win_amd64.whl` |
| macOS | No wheel yet: use B or C |

The wheel is the release; `main` may be ahead of it. Each release also ships an SBOM and build provenance.

### B. Dev container

Everything needed to build and test, in a ready-built image: `ghcr.io/inferphysics/lamport-dev` (published from `main` and every release).

**VS Code:** install the *Dev Containers* extension, clone the repository, open it and run **Dev Containers: Reopen in Container**. The first start pulls the image and builds Lamport; then open a terminal and go.

**Any shell:**

```sh
git clone https://github.com/inferphysics/lamport && cd lamport
docker pull ghcr.io/inferphysics/lamport-dev:main
docker run -it --rm -v "$PWD:/workspaces/lamport" \
  -v lamport-dev-venv:/home/dev/venv -v lamport-dev-target:/home/dev/target \
  ghcr.io/inferphysics/lamport-dev:main \
  bash -c "uv sync --locked && uv run --no-sync maturin develop --uv --release && exec bash"
```

<details>
<summary>PowerShell (Windows)</summary>

```powershell
git clone https://github.com/inferphysics/lamport; cd lamport
docker pull ghcr.io/inferphysics/lamport-dev:main
docker run -it --rm -v "${PWD}:/workspaces/lamport" `
  -v lamport-dev-venv:/home/dev/venv -v lamport-dev-target:/home/dev/target `
  ghcr.io/inferphysics/lamport-dev:main `
  bash -c "uv sync --locked && uv run --no-sync maturin develop --uv --release && exec bash"
```
</details>

Build output stays in the named volumes, not in your checkout. To build the image yourself: `docker build -f .devcontainer/Dockerfile -t lamport-dev .`

### C. From source

**1. Install the toolchain:** Rust ≥ 1.89, [uv](https://docs.astral.sh/uv/), CMake, and libclang (the HiGHS solver bindings need the last two).

<details>
<summary><b>Linux</b> (Debian/Ubuntu, Fedora)</summary>

```sh
sudo apt install build-essential cmake clang libclang-dev     # Fedora: sudo dnf install gcc-c++ cmake clang-devel
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```
</details>

<details>
<summary><b>macOS</b></summary>

```sh
xcode-select --install
brew install cmake llvm uv
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"   # if the build can't find libclang
```
</details>

<details>
<summary><b>Windows</b></summary>

```powershell
winget install Microsoft.VisualStudio.2022.BuildTools   # add the "Desktop development with C++" workload
winget install Rustlang.Rustup
winget install astral-sh.uv
winget install Kitware.CMake
winget install LLVM.LLVM
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"        # if the build can't find libclang
```
</details>

**2. Build:**

```sh
git clone https://github.com/inferphysics/lamport && cd lamport
uv sync                                   # Python environment and dev tools
uv run maturin develop --uv --release     # build the Rust core into it
uv run lamport --version
```

After changing Rust code, run `maturin develop` again. To build a wheel instead: `uv run maturin build --release` (written to `target/wheels/`).

### Run the checks

The same checks CI runs:

```sh
cargo fmt --all --check && cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked                    # Rust tests
uv run ruff check python tests experiments tools   # lint
uv run mypy                                        # types
uv run pytest -q                                   # Python tests, incl. Rust/reference parity
uv run lamport check machines/*.yaml               # validate machine files
```

## Quickstart

> With a wheel installed, drop the `uv run` prefix.

**Plan** a MoE model on 8×H100 for a real traffic mix, and get the launch command:

```sh
uv run lamport plan --model models/qwen3-30b-a3b --machine machines/h100x8-nvlink.yaml \
  --workload workloads/azure-conv-2023.yaml --tpot-target-ms 20 --engine vllm
```
```text
split: tp=4 dp=2 pp=1 ep=True groups=1
predicted: 4.201 ms/token, 15233 tok/s, 1.01x its split's lower bound (uncalibrated model)
stage 0 time: memory 65%, sync 9%, overhead 6%, head 1%, host 20%
vllm (realisable; verified against vLLM v0.34.0 (62d4bc3c)), 1 x 8 devices:
  vllm serve models/qwen3-30b-a3b --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel ...
```

**Run** it, then **measure** it against vLLM's default on the same GPUs (95% confidence intervals):

```sh
uv run lamport serve plan.vllm.json --model Qwen/Qwen3-30B-A3B
uv run lamport bench ab plan.vllm.json --model Qwen/Qwen3-30B-A3B --workload workloads/azure-conv-2023.yaml
```

**Size** hardware before it exists: Llama-3.1-70B on a 2-card Corsair as SRAM grows.

```sh
uv run lamport size --model models/llama-3.1-70b --machine machines/corsair-2card-bridged.yaml \
  --vary tier.sram.capacity_bytes=1GB,2GB,4GB,8GB --concurrency 8 --context 4096 --weights mxint4 --kv fp8
```
```text
tier.sram.capacity_bytes   ms/token   split          bottleneck
                     1GB     44.964   tp16 dp1 pp1   read:lpddr_bus
                     2GB     25.965   tp16 dp1 pp1   read:lpddr_bus
                     4GB      1.662   tp4 dp1 pp4    compute
```

Once the weights fit in SRAM, the bottleneck moves to compute and the best split changes: the cliff a hardware team needs to see before tape-out.

**Mix** machine types: GPU prefill handing its KV to SN40L decode, compared with running each machine on its own. Or describe any number of pools and links in a graph file, and let the outer solve place prefill, decode and whole-request instances across them:

```sh
uv run lamport pd --model models/llama-3.1-8b --machine machines/h100x8-nvlink.yaml \
  --decode-machine machines/sn40l-8.yaml --link-bytes-per-s 50GB/s \
  --workload workloads/azure-code-2023.yaml --ttft-target-ms 300 --tpot-target-ms 20
uv run lamport pd --deployment-graph graphs/h100-a100-sn40l.yaml --model models/llama-3.1-8b \
  --workload workloads/azure-code-2023.yaml --ttft-target-ms 300 --tpot-target-ms 20
```

Each reports the layout, which pool or link binds, and (with `--target-rps` and prices) the cheapest number of machines of each type. `--deployment` writes it as one deployment record; two-machine records export to Dynamo or llm-d with `lamport export`.

| Command | What it does |
|---|---|
| `plan` | Split, placement, prediction and engine flags |
| `serve` · `bench ab` | Launch a plan; A/B it against the engine default |
| `size` | Sweep or find the cheapest machine meeting TPOT/TTFT targets |
| `pd` · `afd` | Prefill/decode and attention/FFN disaggregation: whether, how many devices, and across machine types (`--decode-machine`, `--deployment-graph`) |
| `export` | A deployment record as NVIDIA Dynamo or llm-d manifests |
| `calibrate` | Fit to your measurements or to published results |
| `detect` · `report` | Machine file for this host; one-file report for reviews |

Full options: [CLI reference](https://zenedgex.in/lamport/docs/reference/cli/).

### Tutorials

| Tutorial | What you will run |
|---|---|
| [Plan and launch settings](docs/tutorials/plan-and-launch.md) | Plan a shipped model on H100s, inspect the recommendation, and dry-run the vLLM launch command |
| [P/D sizing](docs/tutorials/pd-sizing.md) | Compare colocated and prefill/decode layouts at mean TTFT and TPOT targets |
| [HAL conformance](docs/tutorials/hal-conformance.md) | Run the shipped HAL L0 and L1 fixtures in process and through the socket |

## How it works

<img src=".github/assets/how-it-works.svg" alt="How Lamport works: describe the model, the machines and fleet, the workload and calibration; the Rust core models costs, searches splits, places memory, solves the fleet across machine types and simulates load; use the plan to launch engines, size hardware and fleets, and export deployment records; verify with bench ab and feed measurements back through calibrate fit" width="100%">

| Step | What happens |
|---|---|
| **1 · Describe** | A model is built from its Hugging Face config, with exact parameter counts. Hardware is a YAML machine file: memory tiers, links and compute peaks, each with a cited source and a confidence label. Workloads come from public traces (Azure, Mooncake). A calibration is optional: `--calibration public` uses one fitted to published results, or fit your own. |
| **2 · Decide** | One analytic cost model prices a decode or prefill step on any split. The search enumerates TP/DP/PP/EP and prunes with proven lower bounds, so the best split is kept. A MILP places weights, experts and KV across tiers. A trace simulator predicts TTFT and TPOT under load. Across machine types, an outer MILP picks whole machines per pool, the instance size on each, where each prefill hands its KV and what each link carries, at the highest rate or the lowest cost ([heterogeneous graph](docs/design/heterogeneous-graph.md)). Options within the model's error band are reported as ties. |
| **3 · Use** | Every plan explains where its time goes and how far it is from the bound. `lamport serve` launches it on vLLM or SGLang with allow-listed flags. `lamport size` finds the cheapest machine for a latency target, before silicon exists. |
| **4 · Verify** | `lamport bench ab` runs the plan against the engine's default on the same devices, with 95% confidence intervals. Measurements feed `lamport calibrate fit`, which tightens the next plan. |

**Under the hood:** a Rust core with a Python CLI and API, checked against an independent NumPy reference to 1e-9 on every change. Planning Kimi-K2 (1T parameters) on 1,024 GPUs takes about 3 s on a laptop. Lamport never compiles kernels and never changes model math. More: [architecture](docs/architecture.md) · [cost model](docs/design/cost-model.md) · [machine files](docs/design/machine-file.md).

**Hardware:** 8× H100, H200, B200, A100, MI300X, MI325X, MI355X · L40S, H100 PCIe · Gaudi 3 · TPU v6e · d-Matrix Corsair · SambaNova SN40L · Tenstorrent Blackhole · FuriosaAI RNGD · Rebellions Rebel100 · desktop cards: RTX 4060, 4060 Ti 16GB, 5060 Ti 16GB, 4090, Intel Arc Pro B60. `lamport detect` writes a file for any NVIDIA or AMD host. [All machines](https://zenedgex.in/lamport/docs/hardware/).

**Models:** any Hugging Face config in the Llama, Mistral, [BLOOM](models/README.md#bloom), Qwen 2/3/3.5/Next, [original Qwen text decoders](models/README.md#first-generation-qwen), Mixtral, Gemma 2/3, [GPT-NeoX and Pythia](models/README.md#gpt-neox-and-pythia), gpt-oss, DeepSeek V2/V3 and Kimi-K2 families, including MoE, MLA, sliding-window and linear attention.

## For accelerator vendors

Lamport connects to your hardware through the **HAL**, a small interface you implement over your own runtime. You keep your compiler, kernels and engine plugin; Lamport adds planning, sizing and calibration on top.

<img src=".github/assets/hal.svg" alt="How accelerator vendors connect through the HAL: Lamport's planner, calibration and vendor-neutral export talk to your backend in process or isolated behind lamport hal-serve; L0 is describe, metrics and estimate, L1 adds reserve, release, compile, load and run; lamport hal-conformance gates each level; your engine plugin keeps serving; vendor data stays in a private workspace" width="100%">

| Level | You implement | You get | Effort |
|---|---|---|---|
| **L0** | `describe`, `metrics`, `estimate` (optional) | Pre-silicon and customer sizing, calibration from your measurements, checked predictions, the vendor-neutral plan export | About one engineer-week |
| **L1** | + `reserve`/`release`, `compile`, `load`/`run` | Lamport's per-tier memory budgets applied by your compiler, as hints with a reported result | Depends on your compiler; scoped in a pilot |

```sh
lamport vendor init ~/acme-lamport --name acme-x1 --from machines/fractile-like.yaml   # private workspace
lamport hal-conformance acme_hal:fixture --remote -o results.json                    # 12 checks, isolated
lamport hal-serve acme_hal:fixture --listen tcp:127.0.0.1:7700                       # serve your backend
lamport plan ... --export acme-x1.export.json                                        # plan for your compiler
```

A reference backend over a machine file passes L0 and L1, in process and through the socket. Guides: [vendor guide](docs/vendor-guide.md) · [HAL spec](docs/hal.md) · [pilots](docs/pilot.md).

## Evidence

Predictions are uncalibrated by default; calibrations fitted to published results ship for 15 machine and engine pairs: vLLM on six GPU nodes, plus SGLang and TensorRT-LLM. Everything is in the [accuracy statement](docs/accuracy.md), including what didn't work.

| Check | Result |
|---|---|
| TPOT error on held-out published runs, calibrated | **4–13%** median (24% on MI325X), against 40–57% uncalibrated |
| Ordering two configurations predicted > 10% apart | **98.9%** correct over 1,237 pairs |
| Own runs on 4× H100: Gemma-3-1B | Lamport's plan **1.70× faster** per token than vLLM's default |
| Own runs on 4× H100: Llama-3.1-8B | Lamport kept the default, which measured best |
| Known gap | Small models: TPOT 18–41% optimistic ([#96](https://github.com/inferphysics/lamport/issues/96)) |

## Contribute

- 🏆 **[Hackathon](HACKATHON.md)**, 13 Dec 2026 – 10 Jan 2027, ₹5,00,000 in prizes: nine scored challenges, most need only a laptop. [Leaderboard](docs/hackathon/leaderboard.md).
- 🔬 **Open research problems** ([`help wanted`](https://github.com/inferphysics/lamport/labels/help%20wanted)): goodput, chunked prefill, prefix caching, speculative decoding, mixed GPU fleets.
- 🖥️ **Have a GPU?** Run `lamport bench ab` and send the result, good or bad.
- 💬 **Questions, ideas, team-ups:** [Discord](https://discord.gg/d2A7356kfC) or [GitHub Discussions](https://github.com/inferphysics/lamport/discussions).

Rules for each area: [CONTRIBUTING.md](CONTRIBUTING.md) · Changes: [CHANGELOG.md](CHANGELOG.md) · Security: [SECURITY.md](SECURITY.md)

## License

[Apache 2.0](LICENSE)
