"""Check a full JSONL trace against its plan and, if supplied, llama.cpp stderr."""

import argparse
import gzip
import json
import re
from pathlib import Path

from capture import KV, REVISION, digest, parse_plan, require, schedule

MODEL_SHA256 = "d3c55c0a89ef6d71f995f152a930fcb74c9d2291250b8c97d412db5437f4dd2b"


def check_trace(meta, rows, plan, *, kv="bf16"):
    require(meta["kind"] == "metadata" and meta["plan"] == plan, "wrong or missing plan")
    require(meta["library_abi_revision"] == REVISION, "unexpected ABI revision")
    require(meta["timer"] == "perf_counter_ns" and meta["sync_each_step"] is True, "wrong timing")
    require(meta["kv"] == kv and meta["kv_unified"] is False, "wrong KV configuration")
    require(
        meta["flash_attn_requested"] is True and meta["gpu_layers_requested"] == 99,
        "wrong offload settings",
    )
    require(
        meta["gpu"]["name"] == "CUDA0" and meta["gpu"]["description"] == "NVIDIA GeForce RTX 4090",
        "wrong backend or adapter",
    )
    require(meta["model_sha256"] == MODEL_SHA256, "unexpected BF16 model digest")
    info = meta["model_info"]
    expected = {
        "general.architecture": "qwen3",
        "general.file_type": "32",
        "n_layer": 28,
        "n_head_kv": 8,
        "n_embd": 1024,
        "n_params": 596049920,
        "vocab_size": 151936,
        "normal_token_pool_size": 11264,
    }
    require(all(info[k] == v for k, v in expected.items()), "unexpected model")
    require(len(rows) == plan["repeats"] * len(plan["cells"]), "incomplete or excess records")
    for index, (row, cell) in enumerate(zip(rows, schedule(plan), strict=True)):
        b = cell["batch"]
        expect = {
            **cell,
            "steps": plan["steps"],
            "kv_last_pos": cell["context"] + plan["steps"] - 1,
            "checked_logits_rows": b,
            "n_seq_max": b,
            "n_ctx_seq": plan["capacity"],
            "n_ctx": plan["capacity"] * b,
            "n_batch": min(plan["capacity"] * b, 2048),
            "n_ubatch": min(plan["capacity"] * b, 512),
            "n_threads": 2,
            "n_threads_batch": 2,
        }
        require(row["kind"] == "block", f"unexpected row {index}")
        for k, v in expect.items():
            require(type(row[k]) is int and row[k] == v, f"wrong {k} at block {index}")
        require(type(row["elapsed_ns"]) is int and row["elapsed_ns"] > 0, f"bad time {index}")


# This build maps the shared embedding input on the host. Check the precise
# exception; a different tensor placement or an extra fallback is not equivalent.
EMBEDDING = (
    "done_getting_tensors: tensor 'token_embd.weight' (bf16) (and 0 others) "
    "cannot be used with preferred buffer type CUDA_Host, using CPU instead"
)
BAD_EXECUTION = re.compile(
    r"out of (?:device )?memory|fall(?:ing)? ?back to (?:the )?(?:host|cpu)|"
    r"cannot be used with preferred buffer type|using (?:CPU|host) instead|"
    r"disabling flash attention|flash attention (?:disabled|not supported)|"
    r"device (?:lost|fault)|partial load|failed to (?:allocate|decode|compute|initialize|find)",
    re.IGNORECASE,
)


def check_placement(log):
    require(log.count(EMBEDDING) == 1, "expected one host-mapped embedding exception")
    require(not BAD_EXECUTION.search(log.replace(EMBEDDING, "")), "backend failure or fallback")
    devices = re.findall(r"using device (\w+) \(([^)]+)\)", log)
    require(devices == [("CUDA0", "NVIDIA GeForce RTX 4090")], "unexpected GPU selection")
    types = re.findall(r"- type\s+(\w+):\s+(\d+) tensors", log)
    require(sorted(types) == [("bf16", "197"), ("f32", "113")], "wrong weight types")
    layers = re.findall(r"layer\s+(\d+) assigned to device (\w+), is_swa = (\d+)", log)
    require(layers == [(str(i), "CUDA0", "0") for i in range(29)], "incomplete CUDA layer map")
    require(
        re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log) == [("29", "29")],
        "missing or incomplete layer offload",
    )
    buffers = re.findall(r"([\w.-]+)\s+model buffer size\s*=\s*([\d.]+) MiB", log)
    require(
        sorted(buffers) == [("CPU_Mapped", "296.75"), ("CUDA0", "1137.00")], "wrong model placement"
    )


def check_kv_buffer(chunk, row, kv):
    # 28 layers, 8 heads, width 128, two bytes per element for each of K and V.
    half = row["n_ctx"] * 28 * 8 * 128 * 2 / 2**20
    total = f"{2 * half:.2f}"
    buffers = re.findall(r"([\w.-]+)\s+KV buffer size\s*=\s*([\d.]+) MiB", chunk)
    require(buffers == [("CUDA0", total)], f"wrong KV placement or size: {buffers}")
    details = re.findall(
        r"\bsize\s*=\s*([\d.]+) MiB \(\s*(\d+) cells,\s*(\d+) layers,\s*(\d+)/(\d+) seqs\), "
        r"K \((\w+)\):\s*([\d.]+) MiB, V \((\w+)\):\s*([\d.]+) MiB",
        chunk,
    )
    b, capacity = str(row["batch"]), str(row["n_ctx_seq"])
    expected = (total, capacity, "28", b, b, kv, f"{half:.2f}", kv, f"{half:.2f}")
    require(details == [expected], f"wrong KV geometry or element type: {details}")


def check_native(log, rows, kv):
    check_placement(log)
    markers = re.findall(r"(?m)^Beginning (.+)$", log)
    identities = [{k: row[k] for k in ("repeat", "batch", "context")} for row in rows]
    require(markers == [str(cell) for cell in identities], "wrong native block order")
    chunks = re.split(r"(?m)^Beginning \{[^\n]+\}\s*$", log)[1:]
    require(len(chunks) == len(rows), "wrong number of engine contexts")
    for index, (chunk, row) in enumerate(zip(chunks, rows, strict=True)):
        expected = {
            key: str(row[key]) for key in ("n_ctx", "n_ctx_seq", "n_seq_max", "n_batch", "n_ubatch")
        }
        expected.update(
            flash_attn="enabled",
            kv_unified="false",
            causal_attn="1",
            n_outputs_max=str(row["batch"]),
            n_outputs_max_per_seq="1",
        )
        for key, value in expected.items():
            values = re.findall(r"\b" + key + r"\s*=\s*(\S+)", chunk)
            require(values == [value], f"block {index} native {key}: {values}")
        check_kv_buffer(chunk, row, kv)


def read_stderr(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as source:
            return source.read()
    return path.read_text(encoding="utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--stderr", type=Path)
    parser.add_argument("--kv", choices=KV, default="bf16")
    args = parser.parse_args()
    plan = parse_plan(json.loads(args.plan.read_bytes()))
    meta, *rows = [json.loads(line) for line in args.trace.read_bytes().splitlines()]
    check_trace(meta, rows, plan, kv=args.kv)
    require(meta["plan_sha256"] == digest(args.plan), "plan file changed")
    if args.model:
        require(meta["model_sha256"] == digest(args.model), "model file changed")
    if args.stderr:
        check_native(read_stderr(args.stderr), rows, args.kv)
    print(
        json.dumps(
            {
                "blocks": len(rows),
                "trace_sha256": digest(args.trace),
                "checked_model_bytes": bool(args.model),
                "checked_stderr": bool(args.stderr),
            }
        )
    )


if __name__ == "__main__":
    main()
