"""Run study.py on Modal. Each call spends money: two L40S, for at most 10 minutes
(--copies), 15 minutes (--check), 20 minutes (--direct) or 85 minutes (--block).

uvx modal run experiments/two_gpu_split/study_modal.py --copies   # GPU-to-GPU copy speed only
uvx modal run experiments/two_gpu_split/study_modal.py --check    # prefill/decode only, one point
uvx modal run experiments/two_gpu_split/study_modal.py --direct   # TP and P/D with direct copies
uvx modal run experiments/two_gpu_split/study_modal.py --block 0  # one full block (0 to 3)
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

app = modal.App("lamport-two-gpu-study")
models = modal.Volume.from_name("lamport-models")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.34.0", f"lamport @ {WHEEL}", "nixl-cu13==1.5.2", "nixl==1.5.2")
    .env({"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "UCX_NET_DEVICES": "all"})
    .add_local_file(HERE / "study.py", f"{ROOT}/study.py")
    .add_local_file(HERE / "copytest.py", f"{ROOT}/copytest.py")
    .add_local_file(
        HERE / "../../workloads/azure-conv-2023.yaml",
        "/work/workloads/azure-conv-2023.yaml",
    )
)


def _describe(out: Path) -> None:
    for file, cmd in {
        "nvidia-smi-q": ["nvidia-smi", "-q"],
        "nvidia-smi-p2p": ["nvidia-smi", "topo", "-p2p", "r"],
        "packages": [sys.executable, "-m", "pip", "freeze"],
        "cpu": ["lscpu"],
    }.items():
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        (out / f"{file}.txt").write_text(done.stdout + done.stderr)


def _run(block: int, check: bool, direct: bool = False) -> bytes:
    sys.path.insert(0, ROOT)
    import study as s

    name = "direct" if direct else "check" if check else f"block{block}"
    out = Path("/models/runs", time.strftime(f"{name}-%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True)
    _describe(out)
    try:
        if direct:
            s.run_direct_check(LOCAL, out)
        elif check:
            s.run_setup("pd", LOCAL, out, s.POINTS[:1], 2799)
        else:
            s.run_block(block, LOCAL, out)
    except Exception as e:  # the logs are the point of a failed run: return them
        (out / "error.txt").write_text(f"{type(e).__name__}: {e}\n")
        print(f"FAILED {type(e).__name__}: {e}", flush=True)
        for log in sorted(out.glob("*.log")):
            tail = log.read_text("utf-8", "replace").splitlines()[-25:]
            print(f"--- {log.name}", *tail, sep="\n")
    return _pack(out, name)


def _pack(out: Path, name: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(out, name)
    return buf.getvalue()


BOX = {"image": image, "gpu": "L40S:2", "cpu": 16, "memory": 32768, "retries": 0,
       "volumes": {"/models": models}, "max_containers": 1}  # fmt: skip


@app.function(image=image, timeout=5 * 60, retries=0, volumes={"/models": models})
def preflight() -> str:
    """No GPU: everything that can fail before the servers start."""
    sys.path.insert(0, ROOT)
    import importlib.metadata as md

    import study as s

    lengths = [len(s.requests(*point, seed=1)) for point in s.POINTS]
    if not Path(LOCAL, "config.json").exists():
        raise RuntimeError("model missing: run smoke_modal.py::fetch")
    versions = {p: md.version(p) for p in ("vllm", "lamport", "nixl", "torch")}
    nixl = s.nixl_loopback(s.UCX_PARAMS)
    return f"preflight ok: {nixl}, {versions}, requests per point {lengths}"


@app.function(image=image, timeout=3 * 60, retries=0)
def preflight_copy() -> str:
    """No GPU: the copy test's two processes, between ordinary memory."""
    sys.path.insert(0, ROOT)
    import copytest

    name = "host memory to host memory"
    result = copytest.run(Path("/tmp/copy"), [name])[name]
    if not result.get("bytes_correct"):
        raise RuntimeError(f"copy preflight: {result}")
    return f"preflight ok: {result}"


@app.function(timeout=10 * 60, **BOX)
def copy() -> bytes:
    sys.path.insert(0, ROOT)
    import copytest

    out = Path("/models/runs", time.strftime("copy-%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True)
    for file, args in {"topo-read": ["topo", "-p2p", "r"], "nvidia-smi-q": ["-q"]}.items():
        done = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, check=False)
        (out / f"{file}.txt").write_text(done.stdout + done.stderr)
    copytest.run(out)
    return _pack(out, "copy")


@app.function(timeout=15 * 60, **BOX)
def check_pd() -> bytes:
    return _run(0, True)


@app.function(timeout=20 * 60, **BOX)
def direct_check() -> bytes:
    return _run(0, False, direct=True)


@app.function(timeout=85 * 60, **BOX)
def study(block: int) -> bytes:
    return _run(block, False)


@app.local_entrypoint()
def main(
    block: int = -1,
    check: bool = False,
    copies: bool = False,
    direct: bool = False,
) -> None:
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    if copies:
        print(preflight_copy.remote(), flush=True)
        data = copy.remote()
    elif direct or check or block in range(4):
        print(preflight.remote(), flush=True)
        run = direct_check if direct else check_pd if check else None
        data = run.remote() if run else study.remote(block)
    else:
        raise SystemExit("choose --copies, --check, --direct or --block 0..3")
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")
