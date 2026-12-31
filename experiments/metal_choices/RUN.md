# Reproduce the Metal choices experiment

## Score or audit on CPU

Start in the repository root with the [development environment](../../CONTRIBUTING.md).
The engine, checkpoint, network and Apple hardware are unnecessary for these checks.
Use normal Python with assertions enabled. The archive was made on
[6cfd077](https://github.com/inferphysics/lamport/tree/6cfd0770dfc9e1bd0dffc0bd10cce108084fd3c5).
For exact replay, use that Lamport revision with this experiment folder.

```sh
e=experiments/metal_choices
uv run --no-sync python experiments/hackathon/score.py bench "$e/ab.json"
uv run --no-sync python -m pytest -q "$e"
uv run --no-sync python "$e/choice_replay.py"
```

The last command checks the device reduction, calibration inputs, held-out
predictions, planner exports, resolved settings, per-request data, SSE counts,
aggregate counters, pair orientations and block contrasts. Use `--until plans`
or `--until stock` to stop earlier. The audit reruns the planner in a temporary
directory. A later change to the planner or calibration can legitimately
invalidate the exact replay. The scorer alone just needs [ab.json](ab.json).

## Check the two follow-ups on CPU

Use the same checkout and variable `e` as above. These commands check
the plots and audit the two sets of archived waves. The limits
calculation is a secondary analysis of the second set.

~~~sh
uv run --no-sync python "$e/choice_plot.py" --check
uv run --no-sync python "$e/order_replay.py"
uv run --no-sync python "$e/order_plot.py" --check
uv run --no-sync python "$e/decision_replay.py"
uv run --no-sync python "$e/decision_limits.py"
uv run --no-sync python "$e/decision_plot.py" --check
~~~

For fresh GPU collection use the [known needs schedule](ORDER.md)
or the [unknown needs schedule](DECISION.md) in a separate measurement
directory after the setup below.

## Repeat collection

The following commands target a fresh directory on a matching Mac. This is
a single-host experiment. Record any differences before collecting. The
original used macOS 27.3 (26C62), the system Metal driver, one Apple M5 Ultra
80-core GPU, 96 GiB unified memory, native arm64 CPython 3.12.13 and Rust
1.101.0. The [engine manifest](backend.json) gives the package versions and
resolved settings. The `+cpu` wheel supplies the macOS vLLM core. Check
the Metal MLX worker and loaded kernels in each run's evidence.

Use Bash, a short scratch path for IPC, CMake and libclang. The original
controller was built from the checkout in release mode with maturin. The
engine runs from its own Python environment, matching the
[pinned packages in #430](../metal_arrivals/metal.txt). Both used fresh
application homes, telemetry disabled and loopback networking during serving.

```bash
set -euo pipefail
R="$PWD"
E="$R/experiments/metal_choices"
D=$(mktemp -d /tmp/choices.XXXXXXXX)
mkdir -p "$D"/{t,pyhome,models/models/qwen3-0.6b-base,dist}
export UV_PROJECT_ENVIRONMENT="$D/dev" UV_CACHE_DIR="$D/cache"
export TMPDIR="$D/t" CARGO_TARGET_DIR="$D/target"
export LIBCLANG_PATH="$(xcode-select -p)/Toolchains/XcodeDefault.xctoolchain/usr/lib"
uv sync --frozen --no-install-project --python 3.12.13
"$D/dev/bin/maturin" build --release --locked --interpreter "$D/dev/bin/python" --out "$D/dist"
uv pip install --no-deps --python "$D/dev/bin/python" "$D"/dist/lamport*.whl
uv venv "$D/engine" --python 3.12.13
uv pip install --python "$D/engine/bin/python" -r "$E/../metal_arrivals/metal.txt"
cd "$D/models"
cp "$R/models/qwen3-0.6b-base/config.json" models/qwen3-0.6b-base/
```

Fetch the eight files of the [Apache-2.0 checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
Check every digest against the project's existing manifest. Use only the names,
sizes and hashes from that manifest. Its per-file revision fields refer to a
different host. There is no remote model code.

```bash
"$D/dev/bin/python" - "$E/../metal_arrivals/checkpoint.json" <<'PY'
import hashlib, json, pathlib, shutil, sys, urllib.request
p = pathlib.Path("Qwen3-0.6B-Base")
p.mkdir()
revision = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
for item in json.loads(pathlib.Path(sys.argv[1]).read_text()):
    name = item["Path"]
    assert pathlib.Path(name).name == name and name not in {".", ".."}
    target = p / name
    url = f"https://huggingface.co/Qwen/{p}/resolve/{revision}/{name}"
    with urllib.request.urlopen(url) as r, target.open("xb") as out:
        shutil.copyfileobj(r, out)
    assert target.stat().st_size == item["Size"]
    with target.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == item["Sha256"]
PY
```

Use a clean environment for the measurement commands. The original run
also used a local OS sandbox to restrict network and file access.

```bash
export PATH="$D/dev/bin:$D/engine/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export HOME="$D/pyhome" XDG_CACHE_HOME="$D/pyhome/.cache" HF_HOME="$D/pyhome/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 VLLM_LOGGING_LEVEL=INFO
export VLLM_CACHE_ROOT="$HOME/vc" VLLM_CONFIG_ROOT="$HOME/vd" PYTHONNOUSERSITE=1
export VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HOST_IP=127.0.0.1 VLLM_LOOPBACK_IP=127.0.0.1 VLLM_RPC_BASE_PATH="$D/t"
export NO_PROXY=127.0.0.1,localhost,::1 RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPYCACHEPREFIX="$HOME/pc" PYTHONUNBUFFERED=1
for i in 0 1 2
do
  "$D/engine/bin/python" "$E/choice_device.py" "$i"
done
python "$E/choice_device.py" build
lamport check machines/m5-ultra-80.yaml
python "$E/choice_fit.py" collect
```

Run one GPU server at a time. Keep logs local. A fresh run has different
timings and needs its own training provenance. For a new run the script references its adjacent training file. The
archived pass supplied the source commit only after publishing the original
measurements.

```bash
python "$E/choice_fit.py" freeze
python "$E/choice_pairs.py" 0 1
python "$R/experiments/hackathon/score.py" bench ab.json
python "$E/choice_pairs.py" 1 10
python "$E/choice_waves.py" 0 14
```

The archived fit used `freeze 8f796774fba5c370a86c1690d64f67302b117b02`.
Collection uses half-open index ranges. It refuses to overwrite
results. The CLI selects an available loopback port at each invocation.
For the exact first command and both server checks see
[proof/stock-00.json](proof/stock-00.json).

## Reading the files

* [training.json](training.json) contains the twelve default cells in
  collection order. The per-request records exclude the warm-ups. Each
  [corpus point](corpus.json) comes from one reconstructed mean. The
  [excluded 1,024-token preflight](excluded/preflight.json) is retained
  separately and rejected by the budget check.
* [ab.json](ab.json) is the unedited stock CLI result. Files in
  [pairs](pairs/) are the other nine complete results with less whitespace.
  Replay restores the CLI indentation and checks [all ten
  digests](stock-digests.json). The files in [proof](proof/) contain the
  command line and checks from both server logs in chronological order.
  The two DD controls use the same launch file twice. Reversed RD pairs
  use an explicit baseline and the D launch in the second slot.
* [waves](waves/) has one file per launch named `BB-L.json`, with a
  two-digit block and nominal label. `arm` gives the executed configuration.
  Every launch has a zero counter snapshot and 20 waves. Repetition −1
  contains four warm-up waves. Each wave has an ordered `calls` list and
  **cumulative** engine counters. Subtract the preceding snapshot, including
  for warm-ups. Divide wait seconds by the number of child sequences in that
  wave to get mean engine queue time per child.
* Each call is `[prompt_group, child_offset, seed, prompt_fingerprint,
  begin_us, sent_us, done_us, usage_prompt_tokens, usage_output_tokens,
  children]`. A child is `[first_token_us, length_finish_us, token_count,
  output_fingerprint]`. Its logical index is its array index plus
  `child_offset`. Times are integer microseconds since the common release
  of that wave, using the client's monotonic clock. `done_us` is the
  stream's `[DONE]` event. Choice finishes can precede that event.
* Both fingerprints are the first 24 hex characters of SHA-256 over a JSON
  array of integer IDs with no whitespace. Regenerate inputs with
  [prompts](choices_design.py). Output text, generated IDs, random cache
  salts and unfiltered machine logs are omitted. The compact fingerprints
  permit comparisons but cannot independently reconstruct generated text.
* `before` and `after` record UTC time, system-wide swap-outs and the
  percentage from `memory_pressure -Q`. Stock snapshots span both starts.
  Wave snapshots span one launch. Each `server` record stores an allowlist
  of runtime messages and request/error/warning counts. It is a summary,
  not a full trace of the scheduler.

Regenerate or verify the descriptive chart with the Python standard library.

```sh
e=experiments/metal_choices
python "$e/choice_plot.py" --check
python "$e/choice_plot.py" > /tmp/metal-choices.svg
```

For a fresh collection run `python "$E/choice_replay.py" --root .` in the
measurement directory with the development environment on `PATH`. The plot
script accepts the same `--root`. Only the archived checkout has the original
stock digests and SVG.
