"""The card check and the practice runs, on Modal. Both commands spend money.

uvx modal==1.7.1 run experiments/l4_a10_decode/modal_run.py --identify l4
uvx modal==1.7.1 run experiments/l4_a10_decode/modal_run.py --practice l4 --round practice4

``--identify`` checks the card, driver and engine for at most 3 minutes and times nothing.
``--practice`` runs at most 12 minutes, on cases that are not in the held-out split.
The held-out run is not made here: see vm_run.sh.
"""

from __future__ import annotations

import io
import subprocess
import tarfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
KIT = "/work/experiments/l4_a10_decode"
BENCH, GGUF = "/engine/llama-batched-bench", "/model.gguf"
LLAMA = "https://github.com/ggml-org/llama.cpp"
COMMIT = "237d04487aef89b40e1b564bda5843308ac71b48"  # b13708
ENGINE = {
    "llama-b13708-bin-ubuntu-cuda-13.5-x64.tar.gz": (
        "db6d1890b4a3007eda7aff7f170c291af766d6e2d9942daba8a959eb77ac9cb0"
    ),
    "cudart-llama-b13708-bin-ubuntu-cuda-13.5-x64.tar.gz": (
        "c329a658e5e9e12df53783723ed4ef14fa837c3c43ee7f96ebba9a67ff5c1c6a"
    ),
}
HF = "https://huggingface.co/Qwen/Qwen3-0.6B-Base/resolve/da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
WEIGHTS = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def fetch(url: str, dest: str, sha256: str | None = None) -> str:
    check = f" && echo '{sha256}  {dest}' | sha256sum -c -" if sha256 else ""
    return f"mkdir -p $(dirname {dest}) && curl -fsSL --retry 5 -o {dest} {url}{check}"


app = modal.App("lamport-single-gpu-decode")
results = modal.Volume.from_name("lamport-decode-runs", create_if_missing=True)
image = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .apt_install("curl", "git", "ca-certificates", "libgomp1", "libssl3t64")
    .run_commands(
        *[
            fetch(f"{LLAMA}/releases/download/b13708/{name}", f"/dl/{name}", sha)
            for name, sha in ENGINE.items()
        ],
        # Both archives go into one folder: the CUDA runtime must sit beside the executable.
        "mkdir /engine && for f in /dl/*.tar.gz; do"
        " tar -xzf $f -C /engine --strip-components=1 || exit 1; done",
        f"test -x {BENCH} && ls /engine/libcudart.so* && rm -r /dl",
    )
    # The converter's packages, at the versions in ../rtx5060ti/downloads.json.
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "numpy==2.2.6",
        "transformers==4.57.6",
        "safetensors==0.8.0",
        "sentencepiece==0.2.1",
        "protobuf==4.25.9",
        "pyyaml==6.0.5",
    )
    .run_commands(
        f"git init -q /src && git -C /src fetch -q --depth 1 {LLAMA} {COMMIT}"
        " && git -C /src checkout -q FETCH_HEAD",
        *[fetch(f"{HF}/{name}", f"/hf/Qwen3-0.6B-Base/{name}") for name in MODEL_FILES],
        fetch(f"{HF}/model.safetensors", "/hf/Qwen3-0.6B-Base/model.safetensors", WEIGHTS),
        "python /src/convert_hf_to_gguf.py /hf/Qwen3-0.6B-Base --outtype f16"
        f" --outfile {GGUF} && rm -r /hf /src && sha256sum {GGUF}",
    )
    .env({"LD_LIBRARY_PATH": "/engine", "PYTHONPATH": KIT, "PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(HERE, KIT, ignore=["l4", "a10", "practice*-*", "**/__pycache__"])
)
BOX = {"image": image, "cpu": 4, "memory": 16384, "retries": 0, "max_containers": 1}
# The timeout is the hard limit on what one call can cost.
IDENTIFY = {"timeout": 3 * 60, **BOX}
PRACTICE = {"timeout": 12 * 60, "volumes": {"/runs": results}, **BOX}


def _identify(key: str) -> dict[str, object]:
    import ctypes as ct

    import collect
    from cards import CARDS

    lib, device, sms = ct.CDLL("libcuda.so.1"), ct.c_int(), ct.c_int()
    if lib.cuInit(0) or lib.cuDeviceGet(ct.byref(device), 0):
        raise RuntimeError("no CUDA device")
    lib.cuDeviceGetAttribute(ct.byref(sms), 16, device)
    listing = subprocess.run([BENCH, "--list-devices"], capture_output=True, text=True, check=False)
    gpu = collect.query_gpu()
    return {
        "expected": CARDS[key]._asdict(),
        "gpu": gpu,
        "sms": sms.value,
        "gate": collect.refusal(gpu) or "pass",
        "engine": (listing.stdout + listing.stderr)[-1500:],
        "model_sha256": collect.sha256_file(Path(GGUF)),
    }


def _practice(key: str, run: str, practice: str) -> bytes:
    import collect
    from cards import CARDS

    out = Path("/runs", run)
    try:
        collect.run_all(CARDS[key], Path(BENCH), Path(GGUF), out, results.commit, practice)
    except Exception as e:  # keep the evidence of a failed run
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.txt").write_text(f"{collect.utc()} {type(e).__name__}: {e}\n")
        print(f"FAILED {type(e).__name__}: {e}", flush=True)
    results.commit()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(out, f"{practice}-{key}")
    return buf.getvalue()


@app.function(gpu="L4", **IDENTIFY)
def identify_l4() -> dict[str, object]:
    return _identify("l4")


@app.function(gpu="A10", **IDENTIFY)
def identify_a10() -> dict[str, object]:
    return _identify("a10")


@app.function(gpu="L4", **PRACTICE)
def practice_l4(run: str, practice: str) -> bytes:
    return _practice("l4", run, practice)


@app.function(gpu="A10", **PRACTICE)
def practice_a10(run: str, practice: str) -> bytes:
    return _practice("a10", run, practice)


@app.local_entrypoint()
def main(identify: str = "", practice: str = "", round: str = "practice") -> None:
    if bool(identify) == bool(practice):
        raise SystemExit("choose --identify CARD or --practice CARD")
    if identify:
        found = {"l4": identify_l4, "a10": identify_a10}[identify].remote()
        for key, value in found.items():
            print(f"{key}: {value}")
        return
    folder = f"{round}-{practice}"
    if (HERE / folder).exists():
        raise SystemExit(f"{folder}/ exists: that run was already made")
    run = time.strftime(f"{folder}-%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run}; a copy stays in the Modal volume lamport-decode-runs", flush=True)
    data = {"l4": practice_l4, "a10": practice_a10}[practice].remote(run, round)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(HERE, filter="data")
    print(f"saved {HERE / folder}")
