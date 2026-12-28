# Reproduction

## CPU audit

Start in the repository root. The trainer, planner, launch code, benchmark
and scorer here refer to Lamport `1b329a28265b52b3ed31dff81023f41a93c65198`.
With a checkout at a later revision, use that revision of Lamport plus this
experiment directory to reproduce the original predictions. Install the
[development toolchain](../../CONTRIBUTING.md). No model download, server,
Metal plugin or GPU is needed for these checks.

```sh
uv sync --locked --python 3.12
uv run --no-sync maturin develop --uv --release
exp=experiments/metal_arrivals
uv run --no-sync pytest -q "$exp"
uv run --no-sync python experiments/hackathon/score.py bench "$exp/ab.json"
uv run --no-sync python "$exp/audit.py" > /tmp/metal-arrivals-replay.json
uv run --no-sync python "$exp/figure.py" /tmp/metal-arrivals-replay.json > /tmp/arrivals.svg
cmp /tmp/arrivals.svg "$exp/arrivals.svg"
```

For a separate check with only the Python 3.10+ standard library, run
`python3 "$exp/independent.py" "$exp"`. It computes the ten window rates by
differencing cumulative token counts, resamples 2,000 times, and checks
the resulting ratios and intervals. It also recomputes the two main
interactions directly from scheduled times and vLLM counter differences.
The experiment tests compare those estimates with the full audit.

The audit reconstructs the device profile, checks the holdout split, reruns
the fit, both forecasts and `lamport plan`, and checks the launch settings,
stock comparisons and server evidence. It outputs all block effects, including
the shams, as JSON. The only supported training tier is this machine's single
resident LPDDR pool. [fit.py](fit.py) selects it in a scoped context.
The profile under `calibrations/public` is local to this experiment. No
calibration ships in Lamport for this host at the measured revision.

### Interpreter check

The 3.12.14 capture used [Python 3.12's more accurate floating-point sum](https://docs.python.org/3.12/library/functions.html#sum).
On Python 3.10.20 the largest observed relative difference in the stock
mean-based comparisons was 1.23 × 10⁻¹⁵ (rounded up). On the recording
interpreter the summaries and comparisons reproduce exactly.

On 3.10 and 3.11 only, [replay_sums.py](replay_sums.py) checks the native
positive-sum reductions against the binary64 rounding bound
`k u / (1 − k u)`, with `u = 2^-53` and `k = 2n + 16` for two n-term
means, division and interval interpolation. It then requires **exact**
agreement of the archived mean-based fields with a second calculation using
`math.fsum` and the stock bootstrap draws. The other fields, including
counts, verdicts, first-text metrics and warnings, stay exact. CLI output
hashes and the training corpus check stay exact as well. The compatibility
checks change no raw data, benchmark code, score or decision. They were
added after the measurement when replaying the archive on Python 3.10.

## Repeat collection on matching hardware

Use a new short path on macOS. The controller and engine have separate
interpreters. These shell commands use Bash. The released
[vLLM macOS core](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
and [Metal plugin](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0)
are pinned by wheel hash in [metal.txt](metal.txt). This is the vendor's
`+cpu` core with a separate MLX GPU worker. Verify the worker, loaded model,
Metal attention kernels and KV layout in the log, not the wheel name.

```sh
set -euo pipefail
root=$PWD
exp="$root/experiments/metal_arrivals"
w=$(mktemp -d /private/tmp/arrivals.XXXXXXXX)
mkdir -p "$w"/{t,home,live/models/qwen3-0.6b-base}
export UV_PROJECT_ENVIRONMENT="$w/dev" UV_CACHE_DIR="$w/uv-cache" TMPDIR="$w/t"
export CARGO_TARGET_DIR="$w/build" CARGO_BUILD_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
export LIBCLANG_PATH=/Library/Developer/CommandLineTools/usr/lib
export RUSTUP_TOOLCHAIN=1.100.0
uv sync --locked --python 3.12.14
uv run --no-sync maturin develop --uv --release
uv venv "$w/serve" --python 3.12.14
uv pip install --python "$w/serve/bin/python" -r "$exp/metal.txt"
cp "$exp/offline.sh" "$w/offline"
cp models/qwen3-0.6b-base/config.json "$w/live/models/qwen3-0.6b-base/"
cd "$w/live"
```

Download just the files in [checkpoint.json](checkpoint.json) from
[Qwen's public ModelScope repository](https://modelscope.cn/models/Qwen/Qwen3-0.6B-Base).
The pinned per-file revisions and SHA-256 values identify the bytes. The
[Apache 2.0 checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/model.safetensors)
has the same weight digest. The [Lamport config](../../models/qwen3-0.6b-base/config.json)
is byte-identical to the downloaded config. The 310 BF16 tensors total
1,192,099,840 payload bytes. No remote model code or authentication is required.

```sh
"$w/dev/bin/python" - "$exp/checkpoint.json" <<'PY'
import hashlib,json,pathlib,sys,urllib.request,shutil
model = pathlib.Path("Qwen3-0.6B-Base")
model.mkdir()
for row in json.loads(pathlib.Path(sys.argv[1]).read_text()):
    name = row["Path"]
    path = model/name if name != "LICENSE" else pathlib.Path("Qwen-LICENSE")
    url = f"https://modelscope.cn/models/Qwen/{model}/resolve/{row['Revision']}/{name}"
    with urllib.request.urlopen(url) as response, path.open("xb") as f:
        shutil.copyfileobj(response,f)
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest() == row["Sha256"]
PY
"$w/offline" python "$exp/collect.py" verify
"$w/offline" python "$exp/collect.py" training
```

[offline.sh](offline.sh) starts with an empty environment, disables model-hub
access and usage reporting, and selects MLX GPU. Keep the model, full logs,
caches and environments out of Git. `lamport detect` looks for `nvidia-smi`
on this machine, so `training` runs [device.py](device.py) in three fresh
processes using the [existing suite](../m4_pro_bf16/) and generates
`machines/m4-pro-16.yaml`. It then runs an uncalibrated plan and measures
the twelve training cells on the default server. The two calibration inputs
with a midpoint at the design point supply the separate queue estimate.

The original run published `training.json` first, then used the 40-character
training commit for its source URL. For a new collection use your own data
location in [fit.py](fit.py) before running `freeze`. For an offline
reconstruction of this report use `audit.py` above, which takes the existing
URL directly from the corpus. No publication is needed to verify the results.

```sh
"$w/offline" python "$exp/collect.py" freeze "$training_commit"
"$w/offline" python "$exp/audit.py" --root "$PWD" --stage freeze
```

The final plan command inside `freeze` is

```sh
"$w/offline" lamport plan --model models/qwen3-0.6b-base \
  --machine machines/m4-pro-16.yaml --devices 1 --concurrency 4 \
  --context 192 --max-model-len 1024 --engine vllm --calibration public -o plan.json
```

Freeze the launch files, config and forecasts. Check the host is on AC and
no competing benchmarks are running. Keep the same shell and working directory.
The collector stops on errors and refuses to overwrite prior records.
The endpoints of a `series` are zero-based, start inclusive, stop exclusive.

```sh
"$w/offline" python "$exp/collect.py" series 0 10
"$w/offline" python "$root/experiments/hackathon/score.py" bench ab.json
"$w/offline" python "$exp/collect.py" series 10 66
"$w/offline" python "$exp/audit.py" --root "$PWD" > replay.json
```

The first command runs ten **stock** comparisons in frozen order. The primary
command it executes is shown below for transparency. Do not repeat the score
by running it a second time. `port` is a free loopback port selected by the
controller. [The first pair's evidence](evidence/pair-00.json) records its argv.

```sh
"$w/offline" lamport bench ab plan.vllm.json --model Qwen3-0.6B-Base \
  --concurrency 4 --prompt-tokens 128 --output-tokens 64 --requests 128 \
  --seed 321600 --startup-timeout 240 --port "$port" -o ab.json -- \
  --host 127.0.0.1 --kv-cache-memory-bytes 1073741824
```

See [the protocol](PROTOCOL.md) for reversed order, negative controls and
stop rules. The primary, DP and DD files are the CLI's unmodified JSON.
For PD, the CLI writes `closed/NN.raw` locally. For the public JSON the
collector swaps the complete arms, sets default as denominator and invokes
the stock comparator. The sidecar holds the original comparison and hash.
The audit reverses the swap, restores the original comparison, reconstructs
the exact CLI bytes, checks their hash, then verifies both comparisons.
The scheduled experiment uses [clocked.py](clocked.py) on separately launched
servers. In `clock/*.json` each `rows` array holds 96 records in request order.
Each record contains, in order, the start of the HTTP call, completion of
the send, first nonempty text and end of stream (µs relative to the scheduled
origin), prompt and output token counts from usage, finish reason and the
stream terminator flag. First text can lag the first server token.
`before` and `after` are allowlisted cumulative `/metrics` counters around
the timed window. `evidence/*.json` contains the server-log checks and
[whole-system observations](witness.py). AGX rows contain elapsed seconds
and device utilization percent, sampled roughly every two seconds.
