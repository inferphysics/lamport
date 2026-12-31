"""Local launches and redacted evidence for all three scheduler configurations."""

import ast
import re
import runpy
import subprocess
import sys
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from choices_design import ARRIVALS, CAP, EXTRA, KV_BYTES, LAUNCH, MODEL, port, read, save, utc

MARKS = (
    "MLX device set to: Device(gpu, 0)",
    "Native paged-attention Metal kernels loaded",
    "Paged-attention Metal kernel warm-up complete",
    "Setting kv cache block size to 16 for METAL_ATTN",
    "Using max model len 2048",
    "dtype=torch.bfloat16",
    "enable_prefix_caching=True",
    "chunked prefill enabled (paged attention), max_num_batched_tokens=8192",
    "Shared attention cache: 585 blocks, 1.00 GiB across 28 Metal regions",
)
WARN = ("ulimit", "sampling parameters", "force killing remaining")


def snapshot():
    def number(args, pattern):
        text = subprocess.check_output(args, text=True, timeout=15)
        return int(re.search(pattern, text)[1])

    return {
        "utc": utc(),
        "swapouts": number(["/usr/bin/vm_stat"], r"Swapouts:\s+(\d+)"),
        "pressure_free_pct": number(["/usr/bin/memory_pressure", "-Q"], r"free percentage: (\d+)%"),
    }


def evidence(path):
    """Never copy raw server logs, credentials, paths or host names into the record."""
    log = Path(path).read_text(errors="replace")
    (params,) = re.findall(r"non-default args: (\{.*\})", log)
    args = ast.literal_eval(params)
    assert args["model_tag"] == args["model"] == MODEL and args["host"] == "127.0.0.1"
    assert args["kv_cache_memory_bytes"] == KV_BYTES and args["max_model_len"] == 2048
    assert args["kv_cache_dtype"] == args["dtype"] == "bfloat16"
    warnings = [line for line in log.splitlines() if "WARNING " in line]
    return {
        "model": MODEL,
        "loaded": bool(re.search(r"MLX-LM model loaded in [\d.]+s: Qwen3-0\.6B-Base", log)),
        "requested_cap": args.get("max_num_seqs"),
        "kv_bytes": args["kv_cache_memory_bytes"],
        "checks": [mark for mark in MARKS if mark in log],
        "requests": log.count('"POST /v1/completions HTTP/1.1" 200 OK'),
        "errors": log.count(" ERROR "),
        "warning_counts": {s: sum(s in line for line in warnings) for s in WARN}
        | {"total": len(warnings)},
    }


def validate(proof, arm, expected_calls):
    assert proof["loaded"] and proof["model"] == MODEL and proof["checks"] == list(MARKS)
    assert proof["errors"] == 0 and proof["kv_bytes"] == KV_BYTES
    assert proof["requested_cap"] == (None if arm == "D" else CAP[arm])
    assert proof["requests"] == expected_calls


@contextmanager
def server(launch, log):
    from lamport import bench, serve

    number = port()
    (cmd,) = serve.commands(launch, MODEL, EXTRA, port=number, base_env={})
    url = f"http://127.0.0.1:{number}"
    with Path(log).open("xb") as stream:
        process = bench._start(cmd, stream)
        try:
            bench.wait_ready(url, process, 240)
            yield url
        finally:
            bench._stop([process])


def verify_backend(root, backend):
    base = None
    for arm, path in LAUNCH.items():
        cfg = backend[arm].copy()
        assert cfg.pop("argv") == read(root / path)["args"]
        assert cfg.pop("max_num_seqs") == CAP[arm]
        assert cfg["max_num_batched_tokens"] == 8192
        assert cfg["platform"] == "MetalPlatform" and cfg["prefix_cache"]
        assert cfg["model"] == MODEL and cfg["kv_bytes"] == KV_BYTES and cfg["tp"] == 1
        assert cfg["weight_dtype"] == "torch.bfloat16" and cfg["kv_dtype"] == "bfloat16"
        base = base or cfg
        assert cfg == base


if __name__ == "__main__":
    # #430 parses the exact same engine, model, host and KV budget.
    resolve = runpy.run_path(str(ARRIVALS / "backend.py"))["resolve"]
    names = ("vllm", "vllm-metal", "mlx", "mlx-lm", "torch", "transformers")
    doc = {arm: resolve(path) for arm, path in LAUNCH.items()}
    doc["python"] = sys.version.split()[0]
    doc["packages"] = {p: version(p) for p in names}
    save("backend.json", doc, pretty=True)
    verify_backend(Path.cwd(), doc)
