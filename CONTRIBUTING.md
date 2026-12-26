# Contributing to Lamport

Thanks for helping. Lamport is a deployment planner and sizer for LLM inference: it chooses the split, card count and memory placement, sizes hardware before it exists, and exports the plan as engine settings or a vendor-neutral file. Its value rests on its numbers being right and traceable, so most of this guide is about evidence.

Good places to start: issues labelled [`good first issue`](https://github.com/inferphysics/lamport/issues?q=is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/inferphysics/lamport/issues?q=is%3Aopen+label%3A%22help+wanted%22). Comment on an issue before starting larger work, so two people don't build the same thing. For quick questions, join the [Discord](https://discord.gg/d2A7356kfC).

## Scope

- **In scope:** the planner, sizing, calibration, model and machine coverage, engine launch settings (`lamport serve`, `lamport bench`), prefill/decode sizing, exports, and the HAL for accelerator vendors.
- **Out of scope:** a runtime layer (KV eviction policies, admission, routing, live re-planning). These were tested and dropped, see [decision 0009](docs/decisions/0009-narrow-to-planner.md). Reopening one needs a pre-registered test that passes the bars set there, not just a pull request.

## Setup

You need Rust (stable, ≥ 1.89), [uv](https://docs.astral.sh/uv/), CMake, and libclang (LLVM) for the HiGHS bindings. On Windows, `winget install LLVM.LLVM`, and set `LIBCLANG_PATH=C:\Program Files\LLVM\bin` if it isn't found.

```sh
uv sync                                  # Python environment and dev tools
uv run maturin develop --uv --release    # build the Rust core into the environment
```

Rebuild with `maturin develop` after changing Rust code; the Python tests use the built extension.

Only want to *run* Lamport? The release wheels install with `pip` and need no Rust, CMake or libclang (see the README).

### Dev container

If installing the toolchain is a problem (Windows, locked-down machines), use the dev container instead: Docker is the only requirement. In VS Code, install the Dev Containers extension, open the repository and run **Dev Containers: Reopen in Container**. The first start builds the environment (reusing layers from `ghcr.io/inferphysics/lamport-dev` when it can) and runs `uv sync` and `maturin develop`. Then the usual commands work, for example `uv run --no-sync pytest -q`.

Without VS Code, use the published image (built from `main` by `.github/workflows/devcontainer.yml`):

```sh
docker pull ghcr.io/inferphysics/lamport-dev:main
docker run -it --rm -v "$PWD:/workspaces/lamport" \
  -v lamport-dev-venv:/home/dev/venv -v lamport-dev-target:/home/dev/target \
  ghcr.io/inferphysics/lamport-dev:main \
  bash -c "uv sync --locked && uv run --no-sync maturin develop --uv --release && exec bash"
```

To build the image yourself instead (for example after changing the Dockerfile), run `docker build -f .devcontainer/Dockerfile -t lamport-dev .` and use `lamport-dev` in place of the image name.

(In PowerShell, use `${PWD}` in place of `$PWD`.) Build output stays in the named volumes, not in your checkout, because the host's `.venv` holds host-OS binaries and builds through a Windows or macOS bind mount are slow.

Install the pre-commit guard, which refuses commits that add files from a private vendor workspace (a directory holding a `.lamport-private` marker):

```sh
cp tools/hooks/pre-commit .git/hooks/pre-commit
```

Never commit vendor machine files, prices or calibration data received in confidence, even with the hook installed.

## Checks

Pull requests run these on Linux; Windows and macOS run weekly and on release tags. Run them before pushing:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
uv run ruff check python tests experiments
uv run ruff format --check python tests experiments
uv run mypy
uv run pytest -q -n auto   # parallel; drop -n auto to debug one test
uv run lamport check machines/*.yaml
```

If you change a type that has a JSON Schema in `schemas/`, regenerate the schemas with `UPDATE_SCHEMAS=1 cargo test -p lamport-core` and commit them; a test fails when they drift.

## Rules by area

**Cost model** (`crates/lamport-core/src/cost/`):
- Every change also goes into the independent NumPy reference (`python/lamport/reference/`). The Rust core must match it to 1e-9: `tests/python/test_rust_parity.py` checks random plans, and `golden/` holds fixed vectors.
- Lower bounds used by the search (`split_bound`, `lp_bound`) must stay valid lower bounds. `tests/python/test_bounds.py` checks this.
- Record any interpretation the code fixes in [`docs/design/cost-model.md`](docs/design/cost-model.md) §14.

**Models** (`crates/lamport-core/src/model/hf.rs`, `models/`):
- Pin each new config under `models/<name>/config.json` at an exact Hugging Face revision, and add it to the table in `models/README.md`.
- Parameter counts must match the checkpoint's `total_size` exactly (`crates/lamport-core/tests/models.rs`). Where the checkpoint mixes formats, as gpt-oss does, count the bytes of each format.
- The reference model (`python/lamport/reference/model.py` and `layers.py`) gets the same architecture; `tests/python/test_model.py` compares the two for every pinned config.

**Hardware** (`machines/`, `python/lamport/gpu_specs.py`):
- Every figure carries a source and a confidence (`measured`, `vendor_doc` or `assumed`), see [`docs/design/machine-file.md`](docs/design/machine-file.md).
- Use primary sources: the vendor's own data sheet, white paper or product page. Peak FLOPS must be dense; halve a sparse figure only where the vendor's footnote says so. If no primary source gives a figure, leave the device out rather than guess.

**Engines** (`crates/lamport-core/src/engine.rs`, `python/lamport/serve.py`):
- Check each flag against the engine's argument parser at a named release, and cite the commit.
- A new flag also goes into the `lamport serve` allow-list with a strict value check.
- Anything an engine can't express or rounds is reported in the launch file (`unrealised` or `approximations`), never dropped silently.

**Workloads** (`workloads/`): record the trace's repository, revision and file hash in `source`.

## Pull requests

- One topic per pull request, with tests that would fail without the change.
- Claims need evidence. If a change improves a prediction, show the numbers and how they were measured. If something is assumed, label it as assumed.
- Keep unrelated reformatting out of the diff.
- By contributing you agree that your contribution is licensed under the [Apache License 2.0](LICENSE), like the rest of the project.

## Reporting problems

Use the issue forms. For a wrong prediction, include the exact command, the model, machine and workload files (or their names if shipped), the Lamport version (`lamport --version`), and what you measured, with the engine and its version.
