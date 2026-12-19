#!/bin/bash
# Ch2 paid sequence on ONE card (CUDA_VISIBLE_DEVICES=0), grid pre-registered in CH2-GRID-PREREG-2026-12-17 / issue #33 comment.
cd /root/run/ch2; . /root/venv/bin/activate
exec >> /root/run/ch2/ch2.log 2>&1
echo "=== WAITING for CH1_DONE $(date -u +%FT%TZ)"
while ! grep -q CH1_DONE /root/run/ch1.log; do sleep 10; done
sleep 20
echo "=== START $(date -u +%FT%TZ)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=timestamp,index,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks.gr,clocks_throttle_reasons.active --format=csv -l 5 > gpu-log-ch2.csv 2>&1 &
MON=$!
run(){ echo; echo "=== $(date -u +%FT%TZ) \$ $*"; "$@"; echo "=== rc=$? $(date -u +%FT%TZ)"; }
echo "=== transfer probes (idle card, before model load)"
python transfer.py > transfers.yml 2> transfers.log; echo "=== rc=$? transfers"; cat transfers.yml
L=/root/run/lamport
(cd $L && run lamport plan --model models/gpt-oss-20b --machine machines/rtx4090x4.yaml --devices 1 --concurrency 32 --context 4096 --engine vllm --experts mxfp4 -o /root/run/ch2/plan1.json) || true
[ -s plan1.vllm.json ] || { echo "NO LAUNCH FILE"; }
run lamport serve plan1.vllm.json --model openai/gpt-oss-20b --dry-run
setsid lamport serve plan1.vllm.json --model openai/gpt-oss-20b > serve.log 2>&1 < /dev/null &
for i in $(seq 1 180); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; sleep 5; done
curl -sf http://127.0.0.1:8000/health >/dev/null || { echo "=== ENGINE NOT HEALTHY, abort"; tail -n 40 serve.log; kill $MON; echo "=== CH2_FAILED $(date -u +%FT%TZ)"; exit 1; }
echo "=== engine healthy $(date -u +%FT%TZ)"; curl -s http://127.0.0.1:8000/v1/models | head -c 600; echo
run python steps_collect.py openai/gpt-oss-20b steps-raw.json
for C in 2 4 6 12 20 24; do
  run lamport bench run --url http://127.0.0.1:8000 --model openai/gpt-oss-20b --concurrency $C --prompt-tokens 512 --output-tokens 256 --requests $((8*C)) --seed $((1000+C)) -o heldout-c$C.json
  run python /root/run/check_run_json.py heldout-c$C.json $C $((1000+C))
done
pkill -INT -f "vllm serv[e]"; sleep 15; pkill -9 -f "vllm serv[e]"
kill $MON
nvidia-smi -q > nvidia-smi-q-after-ch2.txt
sha256sum *.json *.yml *.py serve.log | tee HASHES-ch2.txt
echo "=== CH2_DONE $(date -u +%FT%TZ)"
