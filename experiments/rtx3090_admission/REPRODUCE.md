# Reproduce the single-card study

## CPU replay

Use a Linux checkout containing this directory. Run from the repository
root. The first two commands build Lamport as in [CONTRIBUTING](../../CONTRIBUTING.md).
The remaining checks read local files and need no GPU or model weights.

```sh
uv sync --locked
uv run --no-sync maturin develop --uv --release --locked
p=experiments/rtx3090_admission
uv run --no-sync python experiments/hackathon/score.py bench "$p/ab.json"
uv run --no-sync python "$p/replay.py"
uv run --no-sync python "$p/phases.py"
uv run --no-sync python "$p/checks.py"
```

The first three lines of scorer output are

```text
output tokens/s, plan / default: 1.008 (95% CI 0.722-1.377), no significant difference
tpot_mean_s, plan / default: 1.052 (no significant difference)
ttft_p50_s, plan / default: 0.730 (better)
```

[replay.py](replay.py) verifies the model and machine hashes in both plans,
the intervention, the 11 launch pairs, all counted requests, the official
statistics and the [decision rules](PROTOCOL.md). It prints a JSON object
per pair followed by the aggregate decision. The expected values are
`stable_throughput_direction=0`, `extra_service_and_control_original=false`
and `extra_service_and_control=true`. That last value uses the corrected
memory check. Retain all three.

[phases.py](phases.py) prints the secondary measurement for every pair.
Within each arm, `client_means_s` gives mean time to first token, mean time
from first to last token, then their total. Server `mean_seconds` gives
queue, prefill and decode time per completion. Subtract the cumulative
durations at 16 successes from those at 80 and divide by 64. Both ends
require at least two polls with matching counts, input lengths and
durations. Mixed observations invalidate that endpoint. `paired_ranges_s`
also shows the range of differences using every shared supported endpoint
after 16 up to 80. A null mean marks missing evidence.

[checks.py](checks.py) runs eight tests on in-memory copies and temporary
files. It also checks the monitor with a simulated child process. Examples include exchanging the roles, removing a request,
dropping a device interval, corrupting a counter and losing the equal-budget
control. Other tests cover mismatched clocks, interrupted logs, pressure
and unrecognized GPU processes. The recorded files stay intact.

## Environment

The timed runs used one NVIDIA GeForce RTX 3090 reporting a 250 W power
limit, driver 595.91.07, Linux x86-64 and an Ubuntu 24.04.5 user space.
Python 3.13.18, vLLM 0.34.0, PyTorch 2.14.0+cu130, CUDA runtime 13.0.96,
Transformers 5.19.0, Triton 3.8.0, NumPy 2.4.3 and Lamport 0.5.0 were
installed. The attention backend reported `FLASH_ATTN`. These are observed
versions and settings. The machine file used for planning describes another
card of the same model. Its rates came from an earlier experiment on that card.

The replay hashes the [recorded input](recorded-machine.txt), a byte-for-byte
copy of [the file used to generate both launches](https://github.com/inferphysics/lamport/blob/e6535a18967ae875fec657625ce18e4135c2bd97/machines/rtx3090-bf16-1.yaml).
[PR #515](https://github.com/inferphysics/lamport/pull/515) corrected the
source label for the default compute efficiencies. That edit changed the
file digest. Those efficiencies are **UNVERIFIED** assumptions. The archived
copy serves only to check provenance. The scorer uses the recorded requests
and timings. Use the [current machine file](../../machines/rtx3090-bf16-1.yaml)
for new plans.

On the captured one-card input, `lamport detect --from` stopped with
`no datasheet entry for 'NVIDIA GeForce RTX 3090'`. The public calibration
request stopped with `no public calibration for rtx3090-bf16-1 on vllm`.
I used the existing machine description and recorded the resulting
uncalibrated plan. Neither missing input was filled with an estimate.

The source inputs for planning, [the client](../../python/lamport/bench.py),
[the launcher](../../python/lamport/serve.py) and the scorer came from
[Lamport e6535a1](https://github.com/inferphysics/lamport/tree/e6535a18967ae875fec657625ce18e4135c2bd97).
The [plan](plan.json) is explicitly uncalibrated. Its decode estimate
does not price the timed closed-loop workload with repeated long prefills.

## Generate new measurements

The commands below are for a separate GPU run. Start in the repository
root with a Python environment containing that Lamport release, the
experiment scripts and the server packages above. Use a local snapshot
of [Qwen/Qwen3-4B at 1cfa9a7](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c).
Set `model` to the snapshot directory. The server sees one GPU. Leave
loopback port 8231 free. Use a fresh working directory for each run.
The pilots below also need exclusive use of the assigned GPU. Keep the
local model snapshot and the compilation cache across launches.

```sh
p=experiments/rtx3090_admission
out=$(mktemp -d)
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_HOST_IP=127.0.0.1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MAX_JOBS=1 TORCHINDUCTOR_COMPILE_THREADS=1 HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
make_plan() {
    lamport plan --machine machines/rtx3090-bf16-1.yaml --model models/qwen3-4b \
        --devices 1 --engine vllm --weights bf16 --kv bf16 --concurrency 16 \
        --context "$1" --max-model-len 8192 -o "$out/$2.json"
}
make_plan 1024 pilot
python "$p/pilot.py" "$out/pilot.vllm.json" "$out/first" DP --model "$model"
python "$p/pilot.py" "$out/pilot.vllm.json" "$out/second" PD --model "$model"
```

The two [pilot](pilot.py) invocations run two readiness generations per
launch with 96 input and eight output tokens. Compare the reported block
counts with [pilot.tsv](pilot.tsv). These runs select capacity only. To
repeat the recorded workload use the fixed lengths below. If the pilot
gives different capacities, report the difference. In particular the
prompt lengths may no longer cross a residency boundary.

Use Linux with physical CPU cores, SMT disabled and the NVIDIA driver
available to Python. Set `cores` to the two reserved CPU numbers separated
by a comma. Set `gpu` to the physical NVML index of the assigned card.
The monitor needs the host PID namespace to verify process ancestry.
When a visibility mask is present, it must already name the single
permitted GPU by UUID. A different mask stops the run. The monitor
requires the observed 250 W limit and never changes it.

```sh
make_plan 5824 plan
for seed in 320301 320302 320303 320304 320305 320311 320312 320321 320322 320401 320402
do
    raw="$out/$seed-a"
    taskset -c "$cores" nice -n 19 python "$p/monitor.py" "$gpu" "$raw.log" \
        python "$p/client.py" "$out/plan.vllm.json" "$raw" --model "$model" --seed "$seed" || break
    python "$p/export_tsv.py" "$out/plan.vllm.json" "$raw" "$raw.log" "$raw-tables" \
        --seed "$seed" --attempt a || break
    python experiments/hackathon/score.py bench "$raw/pair.json" || break
done
```

An interrupted run leaves its log and any partial observations. Keep them
and repeat only that seed in a new directory with a new attempt letter.
The recorded measurements used an isolated network namespace and a host
wrapper. On another host, arrange device and network isolation separately.
The server listens on loopback. The commands above assume sole access to
that port and exclusive scheduling of the GPU.

[client.py](client.py) calls Lamport's original `requests_from`, `run_arm`,
`measure` and `compare`. A wrapper records the two monotonic timestamps
around `measure`, without modifying request dispatch. Both arms use the
same synthetic requests. There are 96 requests, 16 clients and 64 output
tokens each. Lamport excludes the first 16 requests by index, so some
warm-up work can overlap counted work. All 2,112 completion calls across
the 22 timed launches returned HTTP 200. Each of the 1,760 counted
records contains 64 generated tokens and no error.

The scripts start fresh engines on loopback using local weights, a warm
on-disk compilation cache, spawn for vLLM workers, a single compilation
thread and single-threaded BLAS and OpenMP. Tensor parallelism is one,
maximum model length 8,192 and GPU memory utilization 0.90. Both weights
and KV use BF16. See each arm's exact `launch_tail` in the
[observations](observations/). For the two equal-budget pairs the client
checks that the server actually used 1,384 blocks. The engine control
is confined to those two experiments.

## Monitor and file layout

Each new pair writes `pair.json` plus the launch arguments after the model
path, engine logs, raw server counter polls and monotonic clock boundaries
for each arm. Keep those local. The recorded submission excludes deployment
paths, endpoints and process IDs. [ab.json](ab.json) is the primary input.
The other ten [pairs](pairs/) use the same format. In a PD run the
`plan` field is still the plan. In the restart test that field contains the
second default launch. `order` identifies that exceptional comparison.

[monitor.py](monitor.py) is a portable version of the external monitor
used during acquisition. I separated the local launcher and allocation
checks from the measurement code. It samples the driver and CPU counters
about every 400 ms. It records no process IDs. Every completed pair ran
on the same two CPU cores within the pair. Other GPUs and other cores
could be busy. The study never joins a partial pair to a later launch.

[export_tsv.py](export_tsv.py) reads the monitor trace, engine logs,
command tails, client timestamps and counter polls. It validates the pair
and writes five files in a fresh directory. Exporting the recorded inputs
reproduced all 55 observation files byte for byte. This is a check on the
data reduction. New measurements will have different times and samples.

For each seed the [observation directory](observations/) contains

* `<seed>.json` with call durations, argument tails, HTTP completion counts,
  sample counts and the pressure and coverage decisions.
* `<seed>-device.tsv` with consecutive intervals touching the client call
  at roughly 400 ms spacing. The time origin is the start of `measure`.
  CPU columns are interval fractions. Memory, power, clocks, temperature
  and utilization are polls near the right endpoint. The
  [protocol](PROTOCOL.md#clocks-and-interruptions) gives the pressure tests.
* `<seed>-server.tsv` and `<seed>-phases.tsv` with aggregate vLLM counters
  from loopback polls about every 500 ms. Role, index, relative nanoseconds
  and success count join the two tables. All in-call polls are included.
  [The phase check](phases.py) reports gaps, unstable readings and the last
  observed completion count instead of assuming the last poll closed the run.
* `<seed>-memory.json` with numeric fields extracted from the two startup
  logs by [kv_account.py](kv_account.py). The equal-budget launches
  report the override directly. No native budget is inferred for them.

[attempts.tsv](attempts.tsv) records both successful and interrupted attempts
at the measurement runner. The last sample time is relative to the monitor
start. Empty means no such sample. The two initial monitor failures occurred
before any arm started. I added a separate label for an unexpected GPU
client when exporting the ledger. This changed no trial or scoring rule.
