# Reproduce the M4 Pro experiment

The [protocol](PROTOCOL.md) fixes the primary comparison, retry policy and
paired analysis. The raw JSON files hold elapsed times and counts. No
checkpoint tensors or server logs are needed to audit them.

## Verify the submitted data on CPU

Use an environment built from Lamport at
[074acfe](https://github.com/inferphysics/lamport/tree/074acfe991d2eb64241f9683c2a6cd9e0b45ecf2)
as in [CONTRIBUTING.md](../../CONTRIBUTING.md). This experiment adds files
under `experiments/` only. From the root of this submission run

```sh
repo="$PWD"
exp="$repo/experiments/m4_pro_prompt_mix"
uv run --no-sync python "$exp/checks.py"
uv run --no-sync python "$exp/audit.py" > /tmp/m4-pro-paired.json
uv run --no-sync python experiments/hackathon/score.py bench "$exp/ab.json"
uv run --no-sync python "$exp/chart.py" </tmp/m4-pro-paired.json >/tmp/m4-pro-pairs.svg
```

Keep assertions enabled. Replay uses the project's original `bench.summarise`
and `bench.compare` on both sets of 240 primary and reverse records. The
reverse file has plan in slot `baseline` and default in slot `plan`.
The audit checks this first, then reorients the comparison. It also matches
the training records to the 18 fit inputs and their canonical hash, checks
the launch and calibration provenance, rebuilds all paired ratios and
resamples whole launch pairs. The original analysis used Python 3.12.13
on arm64 macOS. CPython 3.12 [changed float summation](https://docs.python.org/3/library/functions.html#sum).
On 3.10.20 Linux arm64 the largest observed difference when recomputing
the saved statistics was five units in the last place (ULPs). For Python
3.10 and 3.11 the audit accepts at most eight ULPs in recomputed floating
statistics. It uses exact comparisons there on 3.12 and later. The stored
data, integer counts, strings, verdicts and file hashes are never adjusted.

## Collect a fresh run on Metal

Use a 20-core M4 Pro with 48 GiB, macOS 27.2.1 build 26B131, on AC.
The Metal driver is bundled with the OS. Use the scripts in this submission
and an otherwise unchanged checkout of the above revision. Have Rust,
CMake, libclang and uv available. The capture used uv 0.12.3. Start in a new
shell in the repository root. Use a fresh working directory each time.

```sh
set -eu
repo="$PWD"
exp="$repo/experiments/m4_pro_prompt_mix"
base=074acfe991d2eb64241f9683c2a6cd9e0b45ecf2
git fetch https://github.com/inferphysics/lamport.git refs/pull/285/head
git cat-file -e 'cba03668774cec745f3a32f0ccf0ef68eb7fb3fd^{commit}'
uv sync --locked --no-install-project --python 3.12.13
uv run --no-sync maturin develop --uv --release --locked
work="$(mktemp -d)"
engine="$work/engine"
uv venv --python 3.12.13 "$engine"
uv pip install --python "$engine/bin/python" -r "$repo/experiments/m1_max_ab/serving.txt"
uv pip check --python "$engine/bin/python"
cd "$work"
"$engine/bin/python" "$exp/checkpoint.py"
"$engine/bin/python" "$exp/checkpoint.py" --offline
. "$repo/.venv/bin/activate"
export PATH="$VIRTUAL_ENV/bin:$engine/bin:$PATH"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1
export VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu VLLM_LOGGING_LEVEL=INFO
export VLLM_HOST_IP=127.0.0.1 VLLM_LOOPBACK_IP=127.0.0.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
```

The [serving lock](../m1_max_ab/serving.txt) pins the two macOS wheels
and MLX-LM revision. The `+cpu` suffix is on the vLLM wheel. The Metal
plugin selects the MLX GPU backend. See [scheduler.json](scheduler.json)
for resolved versions and [server.json](server.json) for the markers required
on every start. Capture used a clean environment with loopback network
access only after fetching inputs. A fresh network-enabled checkout needs the
pinned files from Hugging Face. The helper requests the public files without
an account token and checks their sizes and hashes.

### Training

`lamport detect` requires `nvidia-smi` on this revision. This machine uses
Metal. The hand-written [profile](m4-pro-20.yaml) uses the
[Apple bandwidth](https://support.apple.com/en-us/121553), the measured
physical capacity and a local proxy for dense BF16 compute. It explicitly
marks its efficiency assumptions. `gemm.py` remeasures the proxy as a
diagnostic. Keep the original machine file to replicate this experiment.

```sh
"$engine/bin/python" "$exp/gemm.py" >gemm-check.json
mkdir -p machines
cp "$exp/m4-pro-20.yaml" machines/
lamport plan --model models/qwen3-1.7b-base --machine machines/m4-pro-20.yaml \
  --devices 1 --concurrency 6 --context 160 --max-model-len 2048 --engine vllm -o dry.json
for i in 0 1 2; do python "$exp/capture.py" train "$i"; done
```

Now execute the shell block in [FIT.md](FIT.md) from `$work`, in this same
shell. It builds the public calibration and both launch files. The isolated
copy with LPDDR support is used **only** for the fit. The original source
URLs identify the committed training samples. To publish a fresh capture
under different source URLs, update `evidence.py` and the raw revision in
`audit.py` before fitting. Keep separate records for different machines and
captures.

### Primary measurement and restarts

```sh
python "$exp/official.py" forward
python "$repo/experiments/hackathon/score.py" bench ab.json
python "$exp/official.py" reverse
for i in 0 1 2 3 4 5 6; do python "$exp/capture.py" pair "$i" || exit 1; done
python "$exp/server.py" >server.json
cp "$exp"/{checkpoint.json,gemm.json,m4-pro-20.yaml} .
PYTHONPATH="$exp" python -c 'import audit, json, pathlib; print(json.dumps(audit.audit(pathlib.Path.cwd()), indent=2))' >analysis.json
```

Use Bash for the brace expansion above. Budget several hours including
downloads. `official.py` invokes stock `lamport bench ab`. It chooses a free
local port, fixes the startup timeout to 240 seconds and passes
`--host 127.0.0.1 --kv-cache-memory-bytes 2147483648` identically to
both arms. The 14 retained extra starts use the same client and server helpers.
After these, run `python "$exp/capture.py" pair 7` separately to attempt
the eighth pair. Preserve all failed logs before retrying in a clean
directory. We observed three failures in condition D, on the default arm,
and stopped with only seven complete pairs. The [summary](retry.json)
keeps the failures. The published replay explicitly limits itself to the
same seven pairs even if the eighth happens to work elsewhere.
`server.py` checks private logs locally and emits only counts, common
markers and the resolved options apart from ephemeral ports. An outside
reviewer can verify these summaries against the published request counts,
but verification against the original logs requires access to those logs.

### Investigate the failed prompt separately

The first two failures only retained aggregate counts. The third used a
copy of the capture script that also printed the failing record's index,
error and generated count **after** the stock call completed. The current
script includes that diagnostic, redacting any error besides the one
observed. Every successful call takes the original path.

After the main measurements, from the same measurement directory with
the same two Python environments, run

```sh
python "$exp/stream_probe.py" >stream-probe.json
python "$exp/stream_probe.py" --decoder-python "$engine/bin/python" >decode-probe.json
```

Each probe starts a fresh default server. It regenerates the exact
prompt from the original seed and the failure index recorded in
[retry.json](retry.json), allowing for the twelve warm-up requests. The
four sequential requests are a stock call, a duplicate of its request
body with stream counters, a request for token IDs and one that also
disables special-token filtering. With `--decoder-python`, the last
response's IDs are passed through a local pipe to the engine interpreter
for independent batch and incremental decoding. The saved summaries
contain no generated text, input tokens or returned token IDs. The
single-request probes do not test the frequency of this failure.
