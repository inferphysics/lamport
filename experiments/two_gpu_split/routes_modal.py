"""Run routes.py on Modal: two machines at once, each with two L40S for at most 15 minutes.

uvx modal run experiments/two_gpu_split/routes_modal.py
"""

from __future__ import annotations

import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

ROOT = "/work/experiments/two_gpu_split"
WHEEL = (
    "https://github.com/inferphysics/lamport/releases/download/v0.5.0/"
    "lamport-0.5.0-cp310-abi3-manylinux_2_28_x86_64.whl"
    "#sha256=1ffb869c25089bbc61209eb1bf0de4508cee68e74a5b9dbf1a4ebeea779b69c5"
)
LOCAL = "/models/Qwen3-4B"  # put there by smoke_modal.py::fetch
HERE = Path(__file__).parent

app = modal.App("lamport-two-gpu-routes")
models = modal.Volume.from_name("lamport-models")
image = (  # the study's image
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.34.0", f"lamport @ {WHEEL}", "nixl-cu13==1.5.2", "nixl==1.5.2")
    .env({"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "UCX_NET_DEVICES": "all"})
    .add_local_file(HERE / "study.py", f"{ROOT}/study.py")
    .add_local_file(HERE / "routes.py", f"{ROOT}/routes.py")
    .add_local_file(
        HERE / "../../workloads/azure-conv-2023.yaml",
        "/work/workloads/azure-conv-2023.yaml",
    )
)


@app.function(image=image, timeout=3 * 60, retries=0, volumes={"/models": models})
def preflight() -> str:
    """No GPU: the code imports and the model is there."""
    sys.path.insert(0, ROOT)
    import routes as r

    if not Path(LOCAL, "config.json").exists():
        raise RuntimeError("model missing: run smoke_modal.py::fetch")
    return f"preflight ok: {[len(r.study.requests(*p, seed=1)) for p in r.study.EXTRA_POINTS]}"


@app.function(image=image, gpu="L40S:2", cpu=16, memory=32768, timeout=15 * 60, retries=0,
              volumes={"/models": models}, max_containers=2)  # fmt: skip
def routes(first: str) -> bytes:
    sys.path.insert(0, ROOT)
    import routes as r

    name = f"{first}-first"
    out = Path("/models/runs", time.strftime(f"routes-{name}-%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True)
    for file, cmd in {
        "nvidia-smi-q": ["nvidia-smi", "-q"],
        "packages": [sys.executable, "-m", "pip", "freeze"],
    }.items():
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        (out / f"{file}.txt").write_text(done.stdout + done.stderr)
    try:
        r.run(first, LOCAL, out)
    except Exception as e:  # return the logs of a failed run
        (out / "error.txt").write_text(f"{type(e).__name__}: {e}\n")
        print(f"FAILED {type(e).__name__}: {e}", flush=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(out, f"routes/{name}")
    return buf.getvalue()


@app.local_entrypoint()
def main() -> None:
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    print(preflight.remote(), flush=True)
    for data in routes.map(["tp2", "tp2-direct"]):
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(dest, filter="data")
