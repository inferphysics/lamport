"""One authenticated, offline vLLM process on a single local GPU. Run from a scratch directory."""

import http.client
import os
import re
import secrets
import signal
import socket
import subprocess
import time
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path

from design import MODEL
from lamport import serve

ENGINE = Path("vllm/bin/vllm").absolute()
SENSOR = "/usr/lib/wsl/lib/nvidia-smi"
STATS = (
    "name,driver_version,memory.free,memory.total,utilization.gpu,"
    "temperature.gpu,power.draw,clocks.current.sm"
)
EXTRA = [
    "--host",
    "127.0.0.1",
    "--gpu-memory-utilization",
    "0.32",
    "--disable-log-requests",
    "--disable-uvicorn-access-log",
    "--disable-fastapi-docs",
    "--enable-per-request-metrics",
    "--enable-prompt-tokens-details",
]
DEFAULT = [
    "--tensor-parallel-size",
    "1",
    "--max-model-len",
    "1024",
    "--dtype",
    "bfloat16",
    "--kv-cache-dtype",
    "bfloat16",
]
PLANNED = [*DEFAULT[:2], "--max-num-seqs", "8", *DEFAULT[2:]]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sample():
    txt = subprocess.check_output(
        [SENSOR, "--query-gpu=" + STATS, "--format=csv,noheader,nounits"], text=True, timeout=10
    )
    gpu, dr, free, total, use, temp, power, clock = txt.strip().split(", ")
    check(
        gpu == "NVIDIA GeForce RTX 4090" and dr == "616.92" and int(total) == 24564,
        "different card or driver: review reserves and report changes",
    )
    mem = Path("/proc/meminfo").read_text().splitlines()
    ram = int(next(line.split()[1] for line in mem if line.startswith("MemAvailable:"))) // 1024
    check(int(free) > 5400 and int(temp) < 80 and ram > 1450, "reserve exhausted")
    return {
        "utc": now(),
        "free_mib": int(free),
        "busy_pct": int(use),
        "temp_c": int(temp),
        "watts": float(power),
        "sm_mhz": int(clock),
        "ram_mib": ram,
    }


def quiet():
    pre = []
    for _ in range(3):
        if pre:
            time.sleep(2)
        m = sample()
        if m["free_mib"] < 17700 or m["busy_pct"] > 10 or m["temp_c"] > 57 or m["ram_mib"] < 9100:
            raise SystemExit("Busy host, defer launch")
        pre.append(m)
    return pre


def environment(key):
    copy = (
        "HOME",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "HF_HOME",
        "VLLM_CACHE_ROOT",
        "VLLM_CONFIG_ROOT",
        "TORCHINDUCTOR_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "TRITON_CACHE_DIR",
    )
    base = {k: os.environ[k] for k in copy if k in os.environ}
    base.update(
        PATH=f"{ENGINE.parent}:/usr/lib/wsl/lib:/usr/local/bin:/usr/bin:/bin",
        LD_LIBRARY_PATH="/usr/lib/wsl/lib",
        LC_ALL="C.UTF-8",
        LANG="C.UTF-8",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_API_KEY=key,
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        DO_NOT_TRACK="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        TORCHINDUCTOR_COMPILE_THREADS="2",
        MAX_JOBS="2",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_LOGGING_LEVEL="INFO",
        NO_PROXY="127.0.0.1,localhost",
        TORCH_NUM_THREADS="1",
        GLOO_SOCKET_IFNAME="lo",
        NCCL_SOCKET_IFNAME="lo",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
    )
    return base


def command(launch, port):
    serve.validate(launch)
    check(
        launch["args"] in (DEFAULT, PLANNED)
        and launch["engine"] == "vllm"
        and launch["realisable"]
        and not launch["approximations"]
        and not launch["unrealised"]
        and not launch["env"],
        "unexpected launch",
    )
    (cmd,) = serve.commands(launch, MODEL, EXTRA, port=port, engine_bin=str(ENGINE), base_env={})
    check(cmd.env == {"CUDA_VISIBLE_DEVICES": "0"}, "single GPU only")
    return cmd


def get(port, path, key=None, timeout=5):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Authorization": "Bearer " + key} if key else {}
        conn.request("GET", path, headers=headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def wait_ready(p, port):
    end = time.monotonic() + 540
    while time.monotonic() < end:
        check(p.poll() is None, "server exited during startup")
        if int(time.monotonic()) % 5 == 0:
            sample()
        try:
            if get(port, "/health", timeout=2)[0] == 200:
                check(get(port, "/v1/models")[0] == 401, "expected authentication")
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(1)
    raise TimeoutError("startup")


def stop(p):
    if p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(45)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(12)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
            p.wait(12)


@contextmanager
def server(launch, logfile):
    check(ENGINE.is_file() and Path(MODEL, "model.safetensors").is_file(), "wrong directory")
    audit = {"pre": quiet()}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(32)
    cmd = command(launch, port)
    audit["extra"] = EXTRA
    with logfile.open("xb") as log:
        p = subprocess.Popen(
            cmd.argv,
            env={**environment(key), **cmd.env},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            print(now(), "starting", logfile.name, flush=True)
            wait_ready(p, port)
            audit["ready"] = sample()
            yield port, key, audit
            check(p.poll() is None, "server stopped early")
        finally:
            stop(p)
            for _ in range(16):
                post = sample()
                if post["free_mib"] > audit["pre"][-1]["free_mib"] - 1200:
                    break
                time.sleep(1)
            audit["post"] = post
            audit["returncode"] = p.returncode
            print(now(), "stopped", p.returncode, post["free_mib"], flush=True)
    check(post["free_mib"] > audit["pre"][-1]["free_mib"] - 1200, "check memory after stop")
    raw = logfile.read_bytes()
    found = re.findall(rb"GPU KV cache size: ([0-9,]+) tokens", raw)
    check(len(found) == 1, "KV capacity")
    audit["kv_tokens"] = int(found[0].replace(b",", b""))
