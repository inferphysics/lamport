# How to reproduce the comparison

Use the version in this PR, based on Lamport [0dde64e](https://github.com/inferphysics/lamport/tree/0dde64e14a047a09db50c14a8dd5f6b3499b442a)
(0.5.0). Use LF checkouts. The repository attributes already request this.
For exact replay use **CPython 3.11.16**. Some summary fields depend on
the order of floating-point additions in Python's `sum`. A different
runtime may round the last bit differently. There is also a smaller, tolerance-based
[CI test](../../tests/python/test_short_arrival_evidence.py).

## 1. Replay on CPU

From the checkout root with the repository's usual build prerequisites.
I used Rust 1.101.0, uv 0.12.6 and Linux x86-64.

```bash
set -euo pipefail
export CARGO_PROFILE_RELEASE_DEBUG=0 RAYON_NUM_THREADS=2
uv sync --locked --python 3.11.16 --no-install-project
uv sync --python 3.11.16 --frozen --no-build-isolation-package lamport
repo=$PWD
E=experiments/rtx4090_admission
e=$repo/$E
py=$repo/.venv/bin/python
lc=$repo/.venv/bin/lamport
"$py" "$e/replay.py"
"$py" "$e/grid_audit.py"
"$py" "$e/sim_check.py"
"$py" experiments/hackathon/score.py bench "$E/ab.json"
"$py" experiments/hackathon/score.py bench "$E/direct.json"
"$py" -m pytest -q "$E" tests/python/test_short_arrival_evidence.py
```

The full replay checks the hashes, rebuilds the training corpus and predictions,
recomputes workload summaries, verifies every trigger, restores D/P order,
repeats the bootstrap and checks the primary result and the separate CLI run.
The `--inputs-only` option checks just the published inputs. The scorer itself
reads the comparison in the JSON and does **not** do all these checks.
The [separate audit](grid_audit.py) verifies the numeric settings summary
and [follow-up](FOLLOWUP.md), reconstructs request times and compares
observed dispatches with the simple case in the report.
The [simulator check](sim_check.py) rebuilds the cost-model plan and runs
the existing simulator with idealized release times. Both are retrospective.

## 2. Refit without using any evaluation data

To check all fitted values and the export in a fresh directory, continue in
the same shell. No vLLM or GPU is needed for this step.

```bash
w=$(mktemp -d)
mkdir -p "$w/$E/calibrations/public"
ln -s "$repo/models" "$w/models"
ln -s "$repo/machines" "$w/machines"
cd "$w/$E"
mx=rtx4090-admission
dest=calibrations/public/$mx.vllm.calib.yaml
"$py" "$e/corpus.py" 37a93d2aa5b6a2e178de69f258cc54f8d93a365f > corpus.yaml
cmp corpus.yaml "$e/corpus.yaml"
"$lc" calibrate public corpus.yaml --root ../.. --machine "$mx" --engine vllm \
  --params bw --held-out --json -o "$dest" > fit.json
for s in 160 1024; do
  if [ "$s" = 160 ]; then out=step.json; else out=plan.json; fi
  "$lc" plan --model ../../models/qwen3-0.6b-base --machine "../../machines/$mx.yaml" \
    --concurrency 8 --context "$s" --weights bf16 --kv bf16 --compute bf16 \
    --max-model-len 1024 --engine vllm --calibration public -o "$out"
done
for f in fit.json "$dest" plan.json plan.vllm.json step.json; do
  cmp "$f" "$e/$f"
done
cd "$repo"
```

I obtained byte matches locally. If a different build changes low floating-point
bits, inspect those differences before using its predictions. Run in the
directory shown so `--calibration public` picks up the **experiment-local**
file. Loading the repository's normal public calibration from its root is
a different experiment.

### Detection

This was a Windows desktop with a single GeForce RTX 4090, 24,564 MiB,
driver 616.92. Both Python environments ran on Ubuntu 26.04 under WSL2,
kernel `6.18.33.2-microsoft-standard-WSL2`. GPU name, capacity, maximum link
generation and width came from the Windows host.

```text
nvidia-smi --query-gpu=index,name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader,nounits
nvidia-smi topo -m
```

I retained the single GPU matrix entry in [topology.txt](topology.txt).
There is no inter-GPU link. I used the Linux guest's `MemTotal` converted
to bytes at detection, since that was the memory visible to the server. It may
vary slightly on restart. Neither arm uses CPU offload.

```bash
"$lc" detect --name rtx4090-admission --from "$e/gpus.csv" "$e/topology.txt" \
  --host-memory-bytes 16315478016 -o "$w/detected.yaml"
cmp "$w/detected.yaml" machines/rtx4090-admission.yaml
"$lc" plan --model models/qwen3-0.6b-base --machine machines/rtx4090-admission.yaml \
  --concurrency 8 --context 1024 --weights bf16 --kv bf16 --compute bf16 \
  --max-model-len 1024 --engine vllm -o "$w/base.json"
cmp "$w/base.vllm.json" "$e/uncalibrated.vllm.json"
```

The stock exporter records its own validation target (vLLM v0.34.0) in
`verified_against`. The servers in this study used **v0.36.0**. The installed
engine argument parser matched the [released source](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/engine/arg_utils.py#L1804-L1810)
for that tag (Git blob `745d2b812e3d473411b4c00c13eaa66e7c60b5b8`).
See also lines 1004 and 1018 for precision and maximum length, 1248 for TP,
and 1436–1448 for memory fraction and KV precision. Both launches accepted
all exported flags as written.

## 3. Fresh measurements on hardware

Use a new empty directory outside the repository for each study, with
enough space for the extra Python environment, a 1.2 GB checkpoint and
compiler caches. Leave the original data alone. To repeat the same experiment
use the **published** plan in both commands below. A new training run is a
new observation, and fitting it would change the forecasts.

The server environment was separate from Lamport. I resolved wheels from
PyPI with `--exclude-newer 2026-12-27T00:00:00Z` and installed them with
hash checking. [server-requirements.txt](server-requirements.txt) lists
all 199 installed distributions. The vLLM release was 0.36.0, PyTorch
reported 2.14.0+cu130, and Transformers was 5.27.1. These commands recreate that environment.

```bash
scratch=$(mktemp -d)
cd "$scratch"
umask 077
uv venv --python 3.11.16 vllm
uv --no-config pip compile "$e/server-requirements.txt" --python vllm/bin/python \
  --default-index https://pypi.org/simple --only-binary :all: \
  --exclude-newer 2026-12-27T00:00:00Z --generate-hashes -o runtime.lock
uv --no-config pip install --python vllm/bin/python --only-binary :all: \
  --default-index https://pypi.org/simple --require-hashes --no-deps -r runtime.lock
uv pip check --python vllm/bin/python
rev=da87bfb608c14b7cf20ba1ce41287e8de496c0cd
mkdir Qwen3-0.6B-Base
for f in LICENSE config.json generation_config.json merges.txt model.safetensors \
         tokenizer.json tokenizer_config.json vocab.json; do
  curl -fLsS "https://huggingface.co/Qwen/Qwen3-0.6B-Base/resolve/$rev/$f" \
    -o "Qwen3-0.6B-Base/$f"
done
sha256sum -c "$e/checkpoint.sha256"
```

Use a quiet GPU. No power limit or clock changes. Review
[server.py](server.py) on other systems. It checks this driver and card,
polls the WSL sensor and stops for low reserves or high temperature.
For each study launch it starts one offline server, binds loopback on an
unused port, checks authentication, and takes a sample when healthy, after
each workload and after shutdown. The server inherits a short allowlist of
environment variables. The disk compiler caches are shared across restarts.
Warm-up requests precede each timing.

```bash
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 VLLM_HOST_IP=127.0.0.1
export HF_HOME="$PWD/hf" VLLM_CONFIG_ROOT="$PWD/config" VLLM_CACHE_ROOT="$PWD/resident"
export CUDA_CACHE_PATH="$PWD/cucache" TRITON_CACHE_DIR="$PWD/triton"
export TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -c 0
renice -n 17 -p "$$" >/dev/null
"$py" -Bu "$e/closed_loop.py"
"$py" -Bu "$e/evidence.py" training training train-copy
mkdir trials
for i in {1..10}; do
  "$py" -Bu "$e/capture.py" "$i" "trials/$(printf 'pair-%02d' "$i")"
done
"$py" -Bu "$e/evidence.py" pairs trials observations > observations.sha256
"$py" -Bu "$e/log_settings.py" --from-logs trials > settings.jsonl
```

The command sequence above recreates the inputs for a new analysis. In
the original study I also validated each pair immediately after capture
with `evidence.export_launch`, before going to the next pair. I kept the
raw server logs local and extracted the two grid lists, graph memory and
a few booleans per process with [log_settings.py](log_settings.py). These
[data](settings.jsonl) cover the original 20 launches. The recorded grids
are the engine's resolved settings. They describe which sizes can use a
CUDA graph. Dispatch measurements come from the follow-up below.

### Independent CLI run

Run after the ten pairs from the same scratch directory. The stock
`bench ab` CLI does not pass an API key through to its client. The
[launcher](direct.py) creates a separate Linux network namespace, enables
only its loopback interface and drops all capabilities before starting
the CLI as the current unprivileged user. It needs util-linux and iproute2.
The first command checks this setup without starting vLLM.

```bash
"$py" -Bu "$e/direct.py" check
"$py" -Bu "$e/direct.py"
"$py" "$repo/experiments/hackathon/score.py" bench direct-check/direct.json
```

The inner command, shown for clarity, is run **inside** that namespace.

```bash
"$lc" bench ab "$e/plan.vllm.json" --model Qwen3-0.6B-Base \
  --engine-bin "$PWD/vllm/bin/vllm" --prompt-tokens 512 --output-tokens 128 \
  --concurrency 8 --requests 96 --seed 280101 -o "$PWD/direct-check/direct.json" \
  -- --host 127.0.0.1 --gpu-memory-utilization 0.32 --disable-log-requests \
  --disable-uvicorn-access-log --disable-fastapi-docs --enable-per-request-metrics \
  --enable-prompt-tokens-details
```

### Separate prefill check (optional)

After the CLI run, stay in the same scratch directory with the same
environment. See the [design](FOLLOWUP.md) for the three grids.

```bash
"$py" -Bu "$e/prefill_grid.py" collect
"$py" -Bu "$e/prefill_grid.py" pack
"$py" -Bu "$e/prefill_grid.py" report
sha256sum settings.jsonl grids/grid-{1,2}-{A,B,C}.jsonl > supplement.sha256
```

Each [grid file](grids) starts with grid settings and dispatch counts,
then the host record and 21 trials in schedule order. The dispatch columns
are actual tokens, padded tokens, mode, count. These are sums over the log
intervals, including warm-up. Neither log extractor stores raw log lines.
The configuration can appear in both the command and resolved settings.
The parser accepts identical repeats and rejects missing or conflicting
lists. I fixed this parsing issue while the six launches were in progress.
No workload or serving setting changed. No launch was repeated.

### Score a fresh series

The scores for the registered study use the chronological first pair.
To generate a *new* primary output and compare it with your direct run
use these commands in the scratch directory.

```bash
"$py" - "$e" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from replay import check_pairs, frozen
from direct import verify
from lamport import bench
predictions, _ = frozen()
start_after = json.loads(Path("train-copy/training-host.json").read_bytes())["post"]["utc"]
check_pairs(Path("observations"), predictions, start_after, Path("new.json"))
print(bench.report(verify(json.loads(Path("direct-check/direct.json").read_bytes()))))
PY
"$py" "$repo/experiments/hackathon/score.py" bench new.json
```

Use the original `--export` switch only on the published measurements to
reconstruct `ab.json` at a fresh path. Runtime timestamps, ports and the
resulting scores will differ on a new capture.

## Record layout

Each [observation file](observations) is one process. The number after the
pair is the chronological slot even when P came first. Each line is one
compact JSON object. Times marked `utc` are UTC wall-clock samples.
Never subtract wall-clock times to compute a request latency.

| Line | Data | Time units |
| ---: | --- | --- |
| 1 | Startup, health, shutdown, memory and KV capacity | UTC and sensor units in keys |
| 2 | Stock result and counter deltas, including warm-up in the counters only | seconds since client start in each request |
| 3–18 | Probes in [trial order](design.py), stream records and counter deltas | client µs since trial start, engine ms |

For each stream, `gaps[0]` is the first ID-bearing event, followed by
time differences. `multi` records exceptions to one ID per event as
zero-based event index and ID count. `text` marks the first nonempty text
and `end` the end seen by the client. The newcomer, if any, is last.
`server_ms` follows [METRICS](streaming.py) in order. vLLM measures queue
time to scheduling and the next interval to the first token separately.
See [vLLM timing](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/generate/base/serving.py#L41-L102)
and [stream output](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/openai/completion/serving.py#L635-L708).
The client clock starts just before the HTTP request. It includes connection
setup, network and processing time and any wait for visible text.
