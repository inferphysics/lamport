"""Challenge 1 pre-registered A/B runner for RTX 4060 Laptop (AC power + telemetry gated).

Prepares the local CUDA/Triton runtime layout inside lamport-rtx4060-laptop/,
generates frozen plan.json / plan.vllm.json / baseline.vllm.json, and executes
the pre-registered DP (primary), PD (reversed), and DD (order control) pairs
via `lamport bench ab` once plugged into AC power.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK_ROOT = Path(os.environ.get("LAMPORT_AB_WORK_ROOT", str(HERE)))
VENV_ROOT = Path(os.environ.get("LAMPORT_AB_VENV", str(WORK_ROOT / ".venv-vllm")))
if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from lamport import bench, planner, serve  # noqa: E402

MACHINE = HERE / "machines" / "rtx4060-laptop-1-host.yaml"
MODEL_DIR = Path(
    os.environ.get("LAMPORT_AB_MODEL_DIR", str(WORK_ROOT / "models" / "Qwen3-0.6B-Base"))
)
MODEL_CFG_DIR = REPO / "models" / "qwen3-0.6b-base"
VLLM_PY = VENV_ROOT / "Scripts" / "python.exe"
OUT_DIR = HERE

CONCURRENCY = 28
CONTEXT = 2048
PROMPT_TOKENS = 1920
OUTPUT_TOKENS = 128
REQUESTS = 140  # 5 * C (CLI default)
SEED = 406028
PORT = 23618
EXPECTED_GPU = "NVIDIA GeForce RTX 4060 Laptop GPU"
EXPECTED_DRIVER = "610.88"


def check_ac_power() -> None:
    if sys.platform != "win32":
        return
    ps_cmd = (
        "(Get-CimInstance Win32_Battery | Select-Object -ExpandProperty BatteryStatus) -join ','"
    )
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        text=True,
    ).strip()
    if "1" in {s.strip() for s in out.split(",") if s.strip()}:
        raise RuntimeError(
            "Laptop is discharging on battery. Plug in AC power before running Challenge 1 A/B."
        )


def query_gpu() -> dict[str, str]:
    fields = (
        "name,driver_version,temperature.gpu,power.draw,"
        "clocks.current.graphics,clocks.current.memory,memory.free,utilization.gpu"
    )
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    keys = ["name", "driver", "temp_c", "power_w", "sm_mhz", "mem_mhz", "mem_free_mib", "util_pct"]
    return dict(zip(keys, [p.strip() for p in info.split(",")], strict=True))


def wait_gpu_ready(max_temp: int = 68, max_wait_s: int = 120) -> dict[str, str]:
    deadline = time.monotonic() + max_wait_s
    while True:
        time.sleep(2)
        g = query_gpu()
        if (g["name"], g["driver"]) != (EXPECTED_GPU, EXPECTED_DRIVER):
            raise RuntimeError(f"Unexpected GPU/driver: {g}")
        temp = int(float(g["temp_c"]))
        avail = int(float(g["mem_free_mib"]))
        util = int(float(g["util_pct"]))
        if temp <= max_temp and avail >= 5500 and util <= 30:
            return g
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPU not ready: temp={temp}C free={avail}MiB util={util}%")
        print(
            f"[cooldown] temp={temp}C free={avail}MiB util={util}% ...", file=sys.stderr, flush=True
        )
        time.sleep(4)


def log_telemetry(tag: str, phase: str, g: dict[str, str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "telemetry.csv"
    write_header = not path.exists()
    fields = [
        "utc",
        "tag",
        "phase",
        "temp_c",
        "power_w",
        "sm_mhz",
        "mem_mhz",
        "mem_free_mib",
        "util_pct",
    ]
    with path.open("a", encoding="ascii", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        if write_header:
            w.writeheader()
        w.writerow(
            {
                "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "tag": tag,
                "phase": phase,
                **{k: g[k] for k in fields[3:]},
            }
        )


def freeze_plan() -> tuple[Path, Path]:
    """Generate frozen plan.json, plan.vllm.json, and baseline.vllm.json on CPU."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = planner.plan(
        str(MODEL_CFG_DIR),
        str(MACHINE),
        concurrency=CONCURRENCY,
        context=CONTEXT,
        weight_format="bf16",
        kv_format="bf16",
        mode="engine",
        engines=["vllm"],
        max_model_len=CONTEXT,
    )
    if not res or "vllm" not in res.get("launch", {}):
        raise RuntimeError("No feasible vLLM plan generated")
    plan_launch = res["launch"]["vllm"]
    serve.validate(plan_launch)
    base_launch = bench.baseline_launch(plan_launch)
    serve.validate(base_launch)

    (OUT_DIR / "plan.json").write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    p_path = OUT_DIR / "plan.vllm.json"
    b_path = OUT_DIR / "baseline.vllm.json"
    p_path.write_text(json.dumps(plan_launch, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    b_path.write_text(json.dumps(base_launch, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Froze plan.vllm.json:     {' '.join(plan_launch['args'])}", flush=True)
    print(f"Froze baseline.vllm.json: {' '.join(base_launch['args'])}", flush=True)
    return p_path, b_path


def prepare_windows_cuda_layout(work_root: Path) -> dict[str, str]:
    """Build local CUDA/Triton runtime layout inside work_root (no system CUDA toolkit needed)."""
    sp = VENV_ROOT / "Lib" / "site-packages"
    rt = sp / "triton" / "backends" / "nvidia"
    cuda = work_root / "cuda"
    (cuda / "bin").mkdir(parents=True, exist_ok=True)
    (cuda / "lib" / "x64").mkdir(parents=True, exist_ok=True)
    for src, dst in (
        (sp / "torch" / "lib" / "cudart64_13.dll", cuda / "bin" / "cudart64_13.dll"),
        (rt / "bin" / "ptxas.exe", cuda / "bin" / "ptxas.exe"),
        (rt / "lib" / "x64" / "cuda.lib", cuda / "lib" / "x64" / "cuda.lib"),
    ):
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    inc_dst = cuda / "include"
    if (rt / "include").exists() and not inc_dst.exists():
        shutil.copytree(rt / "include", inc_dst)

    cache_root = work_root / "caches"
    cache_root.mkdir(parents=True, exist_ok=True)
    msvc_root = Path(r"D:\vs\VC\Tools\MSVC\14.50.35717")
    sdk_root = Path(r"C:\Program Files (x86)\Windows Kits\10")
    sdk_ver = "10.0.26100.0"
    msvc_bin = msvc_root / "bin" / "Hostx64" / "x64"
    sdk_bin = sdk_root / "bin" / sdk_ver / "x64"
    cl = str(msvc_bin / "cl.exe") if (msvc_bin / "cl.exe").exists() else shutil.which("cl.exe")
    if not cl:
        raise RuntimeError("cl.exe not found (needed by Triton on Windows).")
    env = dict(os.environ)
    include_dirs = [
        str(msvc_root / "include"),
        str(sdk_root / "Include" / sdk_ver / "ucrt"),
        str(sdk_root / "Include" / sdk_ver / "shared"),
        str(sdk_root / "Include" / sdk_ver / "um"),
        str(sdk_root / "Include" / sdk_ver / "winrt"),
    ]
    lib_dirs = [
        str(msvc_root / "lib" / "x64"),
        str(sdk_root / "Lib" / sdk_ver / "ucrt" / "x64"),
        str(sdk_root / "Lib" / sdk_ver / "um" / "x64"),
    ]
    env.update(
        {
            "CC": cl,
            "CXX": cl,
            "CL": "/utf-8",
            "VSLANG": "1033",
            "INCLUDE": os.pathsep.join(include_dirs),
            "LIB": os.pathsep.join(lib_dirs),
            "CUDA_HOME": str(cuda),
            "CUDA_PATH": str(cuda),
            "CUDA_LIB_PATH": str(cuda / "lib" / "x64"),
            "VIRTUAL_ENV": str(VENV_ROOT),
            "PATH": os.pathsep.join(
                [
                    str(VENV_ROOT / "Scripts"),
                    str(cuda / "bin"),
                    str(msvc_bin),
                    str(sdk_bin),
                    env.get("PATH", ""),
                ]
            ),
            "CUDA_VISIBLE_DEVICES": "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "DO_NOT_TRACK": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_DO_NOT_TRACK": "1",
            "VLLM_HOST_IP": "127.0.0.1",
            "VLLM_LOOPBACK_IP": "127.0.0.1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "NO_PROXY": "127.0.0.1,localhost",
            "VLLM_CACHE_ROOT": str(cache_root / "vllm-cache"),
            "VLLM_CONFIG_ROOT": str(cache_root / "vllm-config"),
            "TRITON_CACHE_DIR": str(cache_root / "triton"),
            "CUDA_CACHE_PATH": str(cache_root / "cu"),
            "FLASHINFER_WORKSPACE_BASE": str(cache_root),
            "FLASHINFER_CACHE_DIR": str(cache_root / "fi"),
            "TORCH_HOME": str(cache_root / "torch-cache"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torch-build"),
            "PYTHONPATH": str(HERE) + os.pathsep + str(REPO / "python"),
        }
    )
    return env


def run_pair(
    tag: str,
    plan_file: Path,
    base_file: Path,
    gpu_mem_util: float,
    env: dict[str, str],
) -> Path:
    out_json = OUT_DIR / f"ab-{tag}.json"
    if out_json.exists():
        raise RuntimeError(f"Refusing to overwrite existing measurement: {out_json}")
    check_ac_power()
    pre = wait_gpu_ready()
    log_telemetry(tag, "pre", pre)

    lamport_py = sys.executable
    cmd = [
        lamport_py,
        "-m",
        "lamport.cli",
        "bench",
        "ab",
        str(plan_file),
        "--baseline",
        str(base_file),
        "--model",
        str(MODEL_DIR),
        "--engine-bin",
        str(VLLM_PY),
        "--port",
        str(PORT),
        "--concurrency",
        str(CONCURRENCY),
        "--requests",
        str(REQUESTS),
        "--prompt-tokens",
        str(PROMPT_TOKENS),
        "--output-tokens",
        str(OUTPUT_TOKENS),
        "--seed",
        str(SEED),
        "--startup-timeout",
        "600",
        "-o",
        str(out_json),
        "--",
        "--host",
        "127.0.0.1",
        "--gpu-memory-utilization",
        f"{gpu_mem_util:.2f}",
        "--enforce-eager",
        "--attention-backend",
        "TRITON_ATTN",
    ]
    print(f"[run_pair:{tag}] launching: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, cwd=str(HERE), check=True)
    post = query_gpu()
    log_telemetry(tag, "post", post)
    return out_json


def run_smoke(plan_file: Path, base_file: Path, gpu_mem_util: float, env: dict[str, str]) -> None:
    """Short pre-scored compatibility probe (C=2, 57->13 tokens, never scored)."""
    check_ac_power()
    wait_gpu_ready()
    smoke_json = OUT_DIR / "_smoke_ab.json"
    smoke_json.unlink(missing_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "lamport.cli",
        "bench",
        "ab",
        str(plan_file),
        "--baseline",
        str(base_file),
        "--model",
        str(MODEL_DIR),
        "--engine-bin",
        str(VLLM_PY),
        "--port",
        str(PORT),
        "--concurrency",
        "2",
        "--requests",
        "4",
        "--prompt-tokens",
        "57",
        "--output-tokens",
        "13",
        "--seed",
        "999",
        "--startup-timeout",
        "600",
        "-o",
        str(smoke_json),
        "--",
        "--host",
        "127.0.0.1",
        "--gpu-memory-utilization",
        f"{gpu_mem_util:.2f}",
        "--enforce-eager",
        "--attention-backend",
        "TRITON_ATTN",
    ]
    print(f"[smoke] launching: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, cwd=str(HERE), check=True)
    doc = json.loads(smoke_json.read_text(encoding="utf-8"))
    print(
        "[smoke] OK! baseline_tok_s=",
        round(doc["baseline"]["summary"]["output_tok_s"], 1),
        "plan_tok_s=",
        round(doc["plan"]["summary"]["output_tok_s"], 1),
        "warnings=",
        doc["comparison"]["warnings"],
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "smoke", "dp", "pd", "dd"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    args = parser.parse_args()

    p_path, b_path = freeze_plan()
    if args.action == "freeze":
        print("Freeze-only complete (CPU only, zero GPU load).")
        return

    env = prepare_windows_cuda_layout(VENV_ROOT / "_runtime")
    if args.action == "smoke":
        run_smoke(p_path, b_path, args.gpu_memory_utilization, env)
    elif args.action == "dp":
        run_pair("dp", p_path, b_path, args.gpu_memory_utilization, env)
    elif args.action == "pd":
        run_pair("pd", b_path, p_path, args.gpu_memory_utilization, env)
    elif args.action == "dd":
        run_pair("dd", b_path, b_path, args.gpu_memory_utilization, env)


if __name__ == "__main__":
    main()
