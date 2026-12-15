<div align="center">

<img src=".github/assets/banner.svg" alt="Lamport: decide where every byte of an LLM lives, then measure whether you were right" width="100%">

<br>

[![CI](https://img.shields.io/github/actions/workflow/status/inferphysics/lamport/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/inferphysics/lamport/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/inferphysics/lamport?style=flat-square&color=3F6B12)](https://github.com/inferphysics/lamport/releases)
[![Docs](https://img.shields.io/badge/docs-zenedgex.in%2Flamport-3F6B12?style=flat-square)](https://zenedgex.in/lamport/docs/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)
![Rust](https://img.shields.io/badge/core-Rust-orange?style=flat-square)
[![Hackathon](https://img.shields.io/badge/hackathon-%E2%82%B95%2C00%2C000%20in%20prizes-6a9a2c?style=flat-square)](HACKATHON.md)

**[Documentation](https://zenedgex.in/lamport/docs/)** &nbsp;·&nbsp; [Install](#install) &nbsp;·&nbsp; [Quickstart](#quickstart) &nbsp;·&nbsp; [How it works](#how-it-works) &nbsp;·&nbsp; [Evidence](#evidence) &nbsp;·&nbsp; [Contribute](#contribute)

</div>

---

**Lamport is an open-source deployment planner and hardware sizer for LLM inference.** Give it a Hugging Face config, a machine file and a workload. It returns the split across devices, where weights, experts and KV cache live, the exact vLLM or SGLang command, and a prediction you can check on your own hardware.

<table>
<tr>
<td width="25%" valign="top"><b>🎯 Exact</b><br><sub>The search provably keeps the best split; placement is an optimal MILP. Near-equal options are reported as ties, not wins.</sub></td>
<td width="25%" valign="top"><b>🔍 Explains itself</b><br><sub>Where the time goes (memory, compute, sync, host), the gap to a proven lower bound, and the cost per million tokens.</sub></td>
<td width="25%" valign="top"><b>📏 Honest</b><br><sub>Every number is labelled predicted or measured, with its error, including what didn't work.</sub></td>
<td width="25%" valign="top"><b>🧪 Pre-silicon</b><br><sub>Sweep SRAM, bandwidth or card count on a chip that doesn't exist yet, and find the cheapest design meeting a latency target.</sub></td>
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
pip install https://github.com/inferphysics/lamport/releases/download/v0.4.0/lamport-0.4.0-cp310-abi3-manylinux_2_28_x86_64.whl
git clone https://github.com/inferphysics/lamport && cd lamport
lamport --version
```

| Platform | Wheel (from the [v0.4.0 release](https://github.com/inferphysics/lamport/releases/tag/v0.4.0)) |
|---|---|
| Linux x86_64 | `lamport-0.4.0-cp310-abi3-manylinux_2_28_x86_64.whl` |
| Linux aarch64 | `lamport-0.4.0-cp310-abi3-manylinux_2_28_aarch64.whl` |
| Windows x64 | `lamport-0.4.0-cp310-abi3-win_amd64.whl` |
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
predicted: 4.213 ms/token, 15189 tok/s, 1.01x its split's lower bound (uncalibrated model)
stage 0 time: memory 65%, sync 9%, overhead 6%, head 1%, host 19%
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

| Command | What it does |
|---|---|
| `plan` | Split, placement, prediction and engine flags |
| `serve` · `bench ab` | Launch a plan; A/B it against the engine default |
| `size` | Sweep or find the cheapest machine meeting TPOT/TTFT targets |
| `pd` · `afd` | Prefill/decode and attention/FFN disaggregation: whether, and how many devices |
| `calibrate` | Fit to your measurements or to published results |
| `detect` · `report` | Machine file for this host; one-file report for reviews |

Full options: [CLI reference](https://zenedgex.in/lamport/docs/reference/cli/).

## How it works

```mermaid
flowchart LR
    A[HF config] --> C[Cost model]
    B[Machine file] --> C
    W[Workload] --> C
    C --> X[Split search<br/>exact pruning]
    X --> P[Placement MILP<br/>HiGHS]
    P --> R[Plan + analysis]
    R --> E1[vLLM / SGLang command]
    R --> E2[Sizing · export · report]
```

One analytic cost model covers GPUs, dataflow chips (SN40L) and in-memory compute (Corsair), in a Rust core checked against a NumPy reference to 1e-9. Planning Kimi-K2 (1T parameters) on 1,024 GPUs takes about 3 s on a laptop. [Architecture](docs/architecture.md) · [cost model](docs/design/cost-model.md).

**Hardware:** 8× H100, H200, B200, A100, MI300X, MI325X, MI355X · L40S, H100 PCIe · Gaudi 3 · TPU v6e · d-Matrix Corsair · SambaNova SN40L · Tenstorrent Blackhole · FuriosaAI RNGD · Rebellions Rebel100. `lamport detect` writes a file for any NVIDIA or AMD host. [All machines](https://zenedgex.in/lamport/docs/hardware/).

**Models:** any Hugging Face config in the Llama, Mistral, Qwen 2/3/3.5/Next, Mixtral, Gemma 2/3, gpt-oss, DeepSeek V2/V3 and Kimi-K2 families, including MoE, MLA, sliding-window and linear attention.

## Evidence

Predictions are uncalibrated by default; calibrations fitted to published results ship for six GPU nodes. Everything is in the [accuracy statement](docs/accuracy.md), including what didn't work.

| Check | Result |
|---|---|
| TPOT error on held-out published runs, calibrated | **5–15%** median (29% on MI325X), against 42–60% uncalibrated |
| Ordering two configurations predicted > 10% apart | **98.7%** correct over 1,197 pairs |
| Own runs on 4× H100: Gemma-3-1B | Lamport's plan **1.70× faster** per token than vLLM's default |
| Own runs on 4× H100: Llama-3.1-8B | Lamport kept the default, which measured best |
| Known gap | Small models: TPOT 18–41% optimistic ([#96](https://github.com/inferphysics/lamport/issues/96)) |

## Contribute

- 🏆 **[Hackathon](HACKATHON.md)**, 13 Dec 2026 – 10 Jan 2027, ₹5,00,000 in prizes: nine scored challenges, most need only a laptop. [Leaderboard](docs/hackathon/leaderboard.md).
- 🔬 **Open research problems** ([`help wanted`](https://github.com/inferphysics/lamport/labels/help%20wanted)): goodput, chunked prefill, prefix caching, speculative decoding, mixed GPU fleets.
- 🖥️ **Have a GPU?** Run `lamport bench ab` and send the result, good or bad.

Rules for each area: [CONTRIBUTING.md](CONTRIBUTING.md) · Changes: [CHANGELOG.md](CHANGELOG.md) · Security: [SECURITY.md](SECURITY.md)

## License

[Apache 2.0](LICENSE)
