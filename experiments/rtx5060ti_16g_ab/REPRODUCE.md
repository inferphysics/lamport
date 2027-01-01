# Reproduce on a GPU

About three hours on an RTX 5060 Ti 16 GB. Run from the repository root.

```sh
# 1. Engine, in its own environment (Python 3.12, NVIDIA driver 610.88)
uv venv --python 3.12 .vllm && uv pip install --python .vllm/bin/python -r experiments/rtx5060ti_16g_ab/environment.txt

# 2. Model, at the pinned revision
hf download Qwen/Qwen3-1.7B-Base --revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1 --local-dir qwen3-1.7b-base
sha256sum qwen3-1.7b-base/model.safetensors   # 6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841

# 3. Plans (already in this directory; this writes them again)
E=experiments/rtx5060ti_16g_ab
A="--model models/qwen3-1.7b-base --machine $E/host.yaml --max-model-len 4096 --engine vllm"
lamport plan $A --workload $E/workload.yaml --sim-requests 0 -o $E/plan.json
lamport plan $A --workload $E/workload.yaml --sim-requests 0 --kv-probability 0.99 -o $E/q99.json
lamport plan $A --concurrency 24 --context 4096 -o $E/full.json

# 4. The runs: nine pairs, four new sequences, two with equal KV caches
python $E/capture.py  raw1 qwen3-1.7b-base .vllm/bin/vllm
python $E/seeds.py    raw2 qwen3-1.7b-base .vllm/bin/vllm
python $E/equal_kv.py raw3 qwen3-1.7b-base .vllm/bin/vllm

# 5. Copy into data/ and check
python $E/publish.py raw1 raw2 raw3
python $E/replay.py
```

`default.vllm.json` is `lamport.bench.baseline_launch` of `plan.vllm.json`: the plan without its cap.

The scored pair is one stock command, which `capture.py` builds:

```sh
lamport bench ab $E/plan.vllm.json --baseline $E/default.vllm.json --model qwen3-1.7b-base \
  --workload $E/workload.yaml --requests 192 --seed 50601 --port 8123 --engine-bin .vllm/bin/vllm \
  -o raw1/1-dp.json -- --gpu-memory-utilization 0.78
```

`capture.py` waits for ten seconds of GPU use under 15% before each pair and skips pairs already in the
output directory, so an interrupted run resumes. I used the commands in step 4 with my own paths, and
installed the engine with `uv pip install vllm==0.36.0`; `environment.txt` is what that gave. I haven't
tested installing from `environment.txt` on a clean machine.

`replay.py` expects the KV sizes of this card and budget. On another card it stops at that check.
