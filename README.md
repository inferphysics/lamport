# Lamport

The memory-aware planning, sizing and orchestration layer for LLM inference.

Lamport sits under vLLM and SGLang. It decides **what lives where**: weights and KV cache across memory tiers, how the model is split across devices, and how many instances of each plan to run. At runtime it keeps those decisions right as traffic changes, through the KV cache policy, admission, routing across pools and pool sizing. It works on GPUs and, through a small hardware abstraction layer (HAL), on memory-centric accelerators.

Lamport's primary target is **memory-centric accelerators**: chips whose speed is set by where bytes live across on-package memory tiers. GPUs under vLLM/SGLang are where it is validated and adopted first.

Lamport never compiles and never changes model math.

Status: design phase. Start with:
- [docs/architecture.md](docs/architecture.md)
- [docs/requirements.md](docs/requirements.md)
- [docs/engineering-principles.md](docs/engineering-principles.md)

License: Apache 2.0.

## Development

Requirements: Rust (stable, ≥ 1.89), [uv](https://docs.astral.sh/uv/), CMake, and libclang (LLVM) for the HiGHS solver bindings. On Windows: `winget install LLVM.LLVM` and, if it isn't found automatically, set `LIBCLANG_PATH=C:\Program Files\LLVM\bin`.

```sh
uv sync                                  # Python environment and dev tools
uv run maturin develop --uv              # build the Rust core into the environment
cargo test --workspace                   # Rust tests
uv run pytest                            # Python tests, including Rust/reference parity
uv run lamport check machines/*.yaml     # validate the public machine files
```
