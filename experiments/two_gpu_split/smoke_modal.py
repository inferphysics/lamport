"""Run smoke.py on Modal. This spends money: two L40S for at most 40 minutes.

uvx modal run experiments/two_gpu_split/smoke_modal.py::fetch   # CPU only: download the model
uvx modal run experiments/two_gpu_split/smoke_modal.py          # two L40S: the test
"""

from __future__ import annotations

import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
MODEL, REVISION = "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"
WHEEL = (
    "https://github.com/inferphysics/lamport/releases/download/v0.5.0/"
    "lamport-0.5.0-cp310-abi3-manylinux_2_28_x86_64.whl"
    "#sha256=1ffb869c25089bbc61209eb1bf0de4508cee68e74a5b9dbf1a4ebeea779b69c5"
)
LOCAL = "/models/Qwen3-4B"

app = modal.App("lamport-two-gpu-smoke")
models = modal.Volume.from_name("lamport-models", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.34.0", f"lamport @ {WHEEL}")
    .env({"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"})
    .add_local_dir(HERE, "/work", ignore=["results", "results/**", "__pycache__"])
)


@app.function(image=image, volumes={"/models": models}, timeout=20 * 60, max_containers=1)
def fetch() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=REVISION, local_dir=LOCAL)
    models.commit()


@app.function(image=image, gpu="L40S:2", cpu=16, memory=32768, volumes={"/models": models},
              timeout=40 * 60, retries=0, max_containers=1)  # fmt: skip
def smoke() -> bytes:
    sys.path.insert(0, "/work")
    from smoke import run

    # On the volume, so a timeout cannot lose finished pairs.
    out = Path("/models/runs", time.strftime("smoke-%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True)
    for name, cmd in {
        "nvidia-smi-q": ["nvidia-smi", "-q"],
        "topology": ["nvidia-smi", "topo", "-m"],
        "packages": [sys.executable, "-m", "pip", "freeze"],
    }.items():
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        (out / f"{name}.txt").write_text(done.stdout + done.stderr)
    print((out / "topology.txt").read_text(), flush=True)
    if not Path(LOCAL, "config.json").exists():
        raise RuntimeError("model missing: run the fetch function first (it needs no GPU)")
    run(LOCAL, Path("/work/launches"), out)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(out, "smoke")
    return buf.getvalue()


@app.local_entrypoint()
def main() -> None:
    data = smoke.remote()
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")
    print((dest / "smoke" / "summary.json").read_text())
