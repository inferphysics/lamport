"""The scored pair on two H100: Lamport's plan against the engine default. Spends money.

uvx modal run experiments/two_gpu_split/scored_modal.py              # preflight, then the pairs
uvx modal run experiments/two_gpu_split/scored_modal.py::preflight   # no GPU

On two H100, vLLM's all-reduce is a FlashInfer kernel that is compiled at run time, so the image
needs CUDA's compiler. This one follows vLLM's Dockerfile: CUDA 13.0 with nvcc, then "flashinfer
download-kernels". It also compiles that one kernel while it is built, which needs no GPU, so a
missing tool shows up before anything expensive starts.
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

app = modal.App("lamport-two-gpu-scored")
models = modal.Volume.from_name("lamport-models")
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .pip_install("vllm==0.34.0", f"lamport @ {WHEEL}")
    .run_commands("flashinfer download-kernels")
    .env({"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "CUDA_HOME": "/usr/local/cuda"})
    .run_commands(
        "FLASHINFER_CUDA_ARCH_LIST=9.0a python -c "
        "'from flashinfer.comm import trtllm_mnnvl_ar as m; "
        "m.gen_trtllm_mnnvl_comm_module().build()'",
        'find / -name "*mnnvl*.so" -not -path "/proc/*" | tee /kernel.txt; test -s /kernel.txt',
    )
    .add_local_file(HERE / "scored.py", f"{ROOT}/scored.py")
    .add_local_dir(HERE / "h100", f"{ROOT}/h100")
)


@app.function(image=image, timeout=5 * 60, retries=0, volumes={"/models": models})
def preflight() -> str:
    """No GPU: kernels, launches and model are all there."""
    import importlib.metadata as md
    import shutil

    sys.path.insert(0, ROOT)
    import scored as s

    files = [s.HERE / "plan.vllm.json", s.HERE / "default.vllm.json", Path(LOCAL, "config.json")]
    missing = [str(f) for f in files if not f.exists()]
    versions = {d.metadata["Name"]: d.version for d in md.distributions()
                if d.metadata["Name"] in {"vllm", "lamport", "torch"}
                or d.metadata["Name"].startswith("flashinfer")}  # fmt: skip
    kernels = Path("/kernel.txt").read_text().split()
    missing += [x for x in ("nvcc", "ninja", "g++") if not shutil.which(x)]
    if missing or not kernels:
        raise RuntimeError(f"missing {missing}, all-reduce kernels {kernels}, {versions}")
    return f"preflight ok: {versions}, all-reduce kernels {kernels[:4]}"


@app.function(image=image, gpu="H100!:2", cpu=16, memory=32768, timeout=35 * 60, retries=0,
              volumes={"/models": models}, max_containers=1)  # "!": never H200  # fmt: skip
def scored() -> bytes:
    sys.path.insert(0, ROOT)
    import scored as s

    out = Path("/models/runs", time.strftime("scored-%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True)
    for file, cmd in {
        "nvidia-smi-q": ["nvidia-smi", "-q"],
        "nvidia-smi-topo": ["nvidia-smi", "nvlink", "--status"],
        "packages": [sys.executable, "-m", "pip", "freeze"],
    }.items():
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        (out / f"{file}.txt").write_text(done.stdout + done.stderr)
    try:
        s.run(LOCAL, out)
    except Exception as e:  # return the logs of a failed run
        (out / "error.txt").write_text(f"{type(e).__name__}: {e}\n")
        print(f"FAILED {type(e).__name__}: {e}", flush=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(out, "scored")
    return buf.getvalue()


@app.local_entrypoint()
def main() -> None:
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    print(preflight.remote(), flush=True)
    with tarfile.open(fileobj=io.BytesIO(scored.remote())) as tar:
        tar.extractall(dest, filter="data")
