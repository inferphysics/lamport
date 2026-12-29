"""Process and resource evidence. Never publish full logs or host identifiers."""

import ast
import json
import re
import socket
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread
from time import monotonic

from design import EXTRA, KV, LENGTH, MODEL, C
from lamport import bench, serve

MARKS = (
    "MLX device set to: Device(gpu, 0)",
    "Native paged-attention Metal kernels loaded",
    "Paged-attention Metal kernel warm-up complete",
    "Using max model len 1024",
    "dtype=torch.bfloat16",
    "Setting kv cache block size to 16 for METAL_ATTN",
    "CPU KV cache size: 9,360 tokens",
    "Shared attention cache: 585 blocks, 1.00 GiB across 28 Metal regions",
    "Metal: chunked prefill enabled (paged attention), max_num_batched_tokens=2048",
)
WARNINGS = ("ulimit", "sampling parameters", "force killing remaining")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write(path, doc):
    with Path(path).open("x") as f:
        json.dump(doc, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def evidence(log):
    content = Path(log).read_text(errors="replace")
    lines = content.splitlines()
    args = [
        ast.literal_eval(s.split("non-default args: ", 1)[1])
        for s in lines
        if "non-default args: " in s
    ]
    (opts,) = args
    assert opts["model_tag"] == opts["model"] == MODEL
    assert opts["host"] == "127.0.0.1" and type(opts["port"]) is int
    assert opts["dtype"] == opts["kv_cache_dtype"] == "bfloat16"
    assert opts["kv_cache_memory_bytes"] == KV and opts["max_model_len"] == LENGTH
    assert set(opts) <= {
        "model_tag",
        "model",
        "port",
        "host",
        "dtype",
        "max_model_len",
        "kv_cache_memory_bytes",
        "kv_cache_dtype",
        "max_num_seqs",
    }
    assert opts.get("max_num_seqs") in (C, None)
    return {
        "args": opts,
        "matches": [m for m in MARKS if m in content],
        "loaded": bool(re.search(r"MLX-LM model loaded in [\d.]+s: Qwen3-0\.6B-Base", content)),
        "post_200": content.count('"POST /v1/completions HTTP/1.1" 200 OK'),
        "errors": sum(" ERROR " in s for s in lines),
        "warning_counts": {
            (m or "all"): sum("WARNING " in s and m in s for s in lines) for m in (*WARNINGS, "")
        },
    }


def validate_log(proof, arm, count):
    assert proof["loaded"] and proof["matches"] == list(MARKS)
    assert proof["post_200"] == count and proof["errors"] == 0
    assert proof["args"].get("max_num_seqs") == (C if arm == "P" else None)


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def server(launch, log):
    p = port()
    (cmd,) = serve.commands(launch, MODEL, EXTRA, port=p, base_env={})
    url = f"http://127.0.0.1:{p}"
    with Path(log).open("xb") as stream:
        proc = bench._start(cmd, stream)
        try:
            bench.wait_ready(url, proc, 240)
            yield url, p
        finally:
            bench._stop([proc])


def shell(*args):
    return subprocess.check_output(args, text=True, errors="replace")


def memory():
    swaps = re.search(r"Swapouts:\s+(\d+)", shell("vm_stat"))
    pressure = re.search(r"free percentage: (\d+)%", shell("memory_pressure", "-Q"))
    assert swaps and pressure
    return {
        "swapouts": int(swaps[1]),
        "pressure_free_pct": int(pressure[1]),
        "ac": "AC Power" in shell("pmset", "-g", "batt"),
    }


@contextmanager
def observe(path):
    """Whole-system AGX utilization samples are corroboration, not process attribution."""
    state = {"start": utc(), "before": memory(), "agx": []}
    assert state["before"]["ac"] and state["before"]["pressure_free_pct"] >= 30
    start, stop = monotonic(), Event()

    def sample():
        while not stop.is_set():
            status = shell("ioreg", "-r", "-c", "AGXAccelerator", "-l", "-d", "1")
            found = re.search(r'"Device Utilization %"=(\d+)', status)
            state["agx"].append([round(monotonic() - start, 3), int(found[1]) if found else None])
            stop.wait(2)

    worker = Thread(target=sample)
    worker.start()
    try:
        yield state
    finally:
        stop.set()
        worker.join()
        state.update(stop=utc(), after=memory())
        write(path, state)
    assert state["after"]["ac"] and state["after"]["pressure_free_pct"] >= 30
    assert state["after"]["swapouts"] - state["before"]["swapouts"] < 4096
