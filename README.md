# Lamport

The memory-aware deployment planner and sizer for LLM inference.

Given a model, a machine and a workload, Lamport chooses **how to deploy it**: the split across devices (TP/DP/PP/EP), the card count, where experts, weights and KV cache live across memory tiers, and what hardware to build or buy. It exports the plan as settings for vLLM, SGLang or a vendor's own stack. It works on GPUs and, through a small hardware abstraction layer (HAL), on memory-centric accelerators.

Lamport's primary target is **memory-centric accelerators**: chips whose speed is set by where bytes live across on-package memory tiers. GPUs under vLLM/SGLang are where it is validated and adopted first.

Lamport never compiles and never changes model math.

**Status: v0.1.0**, covering the planner, sizing and vendor deliverables (scope in `docs/decisions/0009-narrow-to-planner.md`; evidence in `docs/headroom-report.md`). Every prediction comes from an **uncalibrated** cost model until it is validated on hardware: use it to rank options, not as a promise of absolute speed.

| Command | What it does |
|---|---|
| `lamport check machines/*.yaml` | Validate machine files: exact units, vendor totals within 1%, sources on every figure |
| `lamport plan --model M --machine F --concurrency B --context C [-o plan.json] [--export export.json]` | Search splits (TP/DP/PP/EP, in-flight groups) and place weights, experts and KV across memory tiers optimally. Writes the plan IR (`schemas/plan-v1.json`) and, optionally, the vendor-neutral export (`schemas/plan-export-v1.json`). Reports ties within the model's error band, and an analysis: bottleneck breakdown, streaming bounds per slow path, unloaded TTFT, goodput at `--tpot-target-ms`, and $ per million tokens with `--usd-per-device-hour` |
| `lamport plan ... --engine vllm --engine sglang [--max-model-len N]` | Also write engine launch settings (`schemas/engine-launch-v1.json`): the exact `vllm serve` / SGLang arguments and environment for the plan, plus what the engine rounds or can't express |
| `lamport plan --workload workloads/azure-conv-2023.yaml ...` | Plan for a workload file (`schemas/workload-v1.json`) instead of one concurrency and context: length distributions, expert skew, TPOT target. `workloads/` has fits to public traces |
| `lamport size --model M --machine F --vary tier.sram.capacity_bytes=250MB,1GB,... ...` | Pre-silicon sizing: how the best plan changes as one machine parameter varies |
| `lamport calibrate kit F` / `lamport calibrate fit RESULTS` | Vendor calibration kit: the measurements to run privately, and the fit to `<name>.calib.yaml`. Use it with `lamport plan --calibration` |

Example:
```sh
lamport plan --model models/deepseek-v3 --machine machines/sn40l-16.yaml --concurrency 8 --context 32768 -o plan.json --export export.json
```

Design and evidence:
- [docs/architecture.md](docs/architecture.md)
- [docs/requirements.md](docs/requirements.md)
- [docs/engineering-principles.md](docs/engineering-principles.md)
- [docs/headroom-report.md](docs/headroom-report.md): what the planner gains, and where it doesn't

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
