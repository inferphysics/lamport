#!/bin/bash
# Ch1 paid sequence, pre-registered in issue #32 comment 7857373804 (posted 2026-12-19T00:28:57Z)
cd /root/run/lamport; . /root/venv/bin/activate
exec >> /root/run/ch1.log 2>&1
echo "=== START $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=timestamp,index,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks.gr,clocks_throttle_reasons.active --format=csv -l 5 > /root/run/gpu-log.csv 2>&1 &
MON=$!
COMMON="--model openai/gpt-oss-20b --prompt-tokens 3840 --output-tokens 256 --seed 1219"
run(){ echo; echo "=== $(date -u +%FT%TZ) \$ $*"; "$@"; echo "=== rc=$? $(date -u +%FT%TZ)"; }
run lamport plan --model models/gpt-oss-20b --machine machines/rtx4090x4.yaml --concurrency 128 --context 4096 --engine vllm --experts mxfp4 -o plan.json
run lamport serve plan.vllm.json --model openai/gpt-oss-20b --dry-run
run lamport bench ab plan.vllm.json $COMMON --concurrency 128 --requests 640 -o ab-c128.json
run python experiments/hackathon/score.py bench ab-c128.json
run python /root/run/check_ab.py ab-c128.json
run lamport bench ab plan.vllm.json --baseline plan.vllm.json $COMMON --concurrency 128 --requests 640 -o ab-aa.json
run python /root/run/check_ab.py ab-aa.json
run python -c "import json,lamport.bench as b; json.dump(b.baseline_launch(json.load(open('plan.vllm.json'))), open('vendor.vllm.json','w'), indent=2)"
run lamport bench ab vendor.vllm.json --baseline plan.vllm.json $COMMON --concurrency 128 --requests 640 -o ab-ba.json
run python /root/run/check_ab.py ab-ba.json
run lamport plan --model models/gpt-oss-20b --machine machines/rtx4090x4.yaml --concurrency 32 --context 4096 --engine vllm --experts mxfp4 -o plan-c32.json
run lamport bench ab plan-c32.vllm.json $COMMON --concurrency 32 --requests 160 -o ab-c32.json
run python experiments/hackathon/score.py bench ab-c32.json
run python /root/run/check_ab.py ab-c32.json
kill $MON
nvidia-smi -q > /root/run/nvidia-smi-q-after.txt
{ lamport --version; pip show vllm | head -3; python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)"; nvidia-smi; cat /etc/os-release | head -3; uname -r; git rev-parse HEAD; lscpu | head -20; free -g; } > env.txt 2>&1
sha256sum ab-*.json plan*.json vendor.vllm.json machines/rtx4090x4.yaml machines/rtx4090x4-detected.yaml env.txt | tee HASHES.txt
echo "=== CH1_DONE $(date -u +%FT%TZ)"
