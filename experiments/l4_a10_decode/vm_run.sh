#!/usr/bin/env bash
# Run collect.py on a Linux machine that has one NVIDIA L4 and its driver.
#   vm_run.sh setup            download, check and convert; the same files as modal_run.py
#   vm_run.sh smoke            does the engine start on this driver? Shows no timing
#   vm_run.sh measure SHA256   the one run; SHA256 is that of the published PROTOCOL.md
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HOME/l4-work}
LLAMA=https://github.com/ggml-org/llama.cpp
COMMIT=237d04487aef89b40e1b564bda5843308ac71b48 # b13708
HF=https://huggingface.co/Qwen/Qwen3-0.6B-Base/resolve/da87bfb608c14b7cf20ba1ce41287e8de496c0cd
# The model file of the practice runs. The conversion must give the same bytes.
GGUF_SHA256=f263fcc871b353eecbbbe92a79d63716744af731cc9ecc0e5724e5486f9e85b3
IMAGE=l4-exam # python:3.12-slim-trixie, the base image of the practice runs

inside() { # a command in the container, with the card but no network
  sudo docker run --rm --gpus all --network none -v "$KIT":/kit -v "$WORK":/work -w /kit \
    -e LD_LIBRARY_PATH=/work/engine -e PYTHONDONTWRITEBYTECODE=1 $IMAGE "$@"
}

fetch() { # URL FILE [SHA256]
  curl -fsSL --retry 5 -o "$2" "$1"
  [ -z "${3:-}" ] || echo "$3  $2" | sha256sum -c --quiet -
}

setup() {
  mkdir -p "$WORK"/{dl,engine,hf/Qwen3-0.6B-Base}
  cd "$WORK"
  local jobs=()
  (fetch $LLAMA/releases/download/b13708/llama-b13708-bin-ubuntu-cuda-13.5-x64.tar.gz dl/a.tgz \
    db6d1890b4a3007eda7aff7f170c291af766d6e2d9942daba8a959eb77ac9cb0) & jobs+=($!)
  (fetch $LLAMA/releases/download/b13708/cudart-llama-b13708-bin-ubuntu-cuda-13.5-x64.tar.gz dl/b.tgz \
    c329a658e5e9e12df53783723ed4ef14fa837c3c43ee7f96ebba9a67ff5c1c6a) & jobs+=($!)
  (fetch $HF/model.safetensors hf/Qwen3-0.6B-Base/model.safetensors \
    cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba) & jobs+=($!)
  (for f in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json; do
    fetch $HF/$f hf/Qwen3-0.6B-Base/$f
  done) & jobs+=($!)
  (git init -q src && git -C src fetch -q --depth 1 $LLAMA $COMMIT && git -C src checkout -q FETCH_HEAD) & jobs+=($!)
  (container) & jobs+=($!)
  for job in "${jobs[@]}"; do wait "$job"; done
  tar -xzf dl/a.tgz -C engine --strip-components=1
  tar -xzf dl/b.tgz -C engine --strip-components=1
  inside python /work/src/convert_hf_to_gguf.py /work/hf/Qwen3-0.6B-Base --outtype f16 \
    --outfile /work/model.gguf > convert.log 2>&1
  echo "$GGUF_SHA256  model.gguf" | sha256sum -c -
}

# The machine's Ubuntu 22.04 is too old for this llama.cpp build, so everything runs in Docker.
container() {
  if ! command -v docker > /dev/null; then
    sudo apt-get -qq -o DPkg::Lock::Timeout=180 update
    sudo apt-get -qq -o DPkg::Lock::Timeout=180 install -y docker.io
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
  fi
  sudo docker build -q -t $IMAGE - <<'DOCKERFILE'
FROM python:3.12-slim-trixie
RUN apt-get update -qq && apt-get install -y -qq libgomp1 libssl3t64
RUN pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install -q numpy==2.2.6 transformers==4.57.6 safetensors==0.8.0 sentencepiece==0.2.1 \
    protobuf==4.25.9 pyyaml==6.0.5
DOCKERFILE
} > container.log 2>&1

smoke() {
  inside /work/engine/llama-batched-bench --list-devices 2>&1 | grep -F 'NVIDIA L4'
  inside /work/engine/llama-batched-bench -m /work/model.gguf -dev CUDA0 -ngl 99 -fa on \
    -c 512 -npp 32 -npl 1 -ntg 4 > /dev/null 2> "$WORK/smoke.log"
  echo "engine ran"
}

measure() {
  echo "$1  $KIT/PROTOCOL.md" | sha256sum -c --quiet -
  # No package or driver update may start during the run. They come back at the next boot.
  sudo systemctl stop unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer || true
  inside timeout 60m python -B -c "
from pathlib import Path
import collect
from cards import CARDS
collect.run_all(CARDS['l4'], Path('/work/engine/llama-batched-bench'), Path('/work/model.gguf'),
                Path('l4'), host='Google Cloud g2-standard-8, Docker')"
  sudo chown -R "$(id -u):$(id -g)" "$KIT/l4"
}

"$@"
