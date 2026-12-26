"""Run each primary arm once with Lamport's normal CLI, then reverse the order."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from capture import free_port
from design import EXTRA, MODEL, PRIMARY
from evidence import read


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("order", choices=("forward", "reverse"))
    args = parser.parse_args()
    fwd = args.order == "forward"
    dest = Path("ab.json" if fwd else "reverse.json")
    if dest.exists() or list(dest.parent.glob(f"{dest.stem}.*.log")):
        raise FileExistsError(f"keep earlier results for {dest.stem} in a separate directory")
    configs = read(Path("scheduler.json"))
    base, plan = configs["baseline"].copy(), configs["plan"].copy()
    assert base.pop("max_num_seqs") > 12
    assert plan.pop("max_num_seqs") == PRIMARY.clients
    assert base == plan
    assert plan["platform"] == "MetalPlatform"
    assert plan["max_num_batched_tokens"] == 2048
    assert plan["chunked_prefill"] and plan["kv_cache_memory_bytes"] == 2**31
    assert plan["dtype"] == "torch.bfloat16"
    launches = ["plan.vllm.json"] if fwd else ["baseline.vllm.json", "--baseline", "plan.vllm.json"]
    t = PRIMARY
    command = [
        "lamport",
        "bench",
        "ab",
        *launches,
        "--model",
        MODEL,
        "--concurrency",
        str(t.clients),
        "--requests",
        str(t.count),
        "--prompt-tokens",
        str(t.prompt),
        "--output-tokens",
        str(t.output),
        "--seed",
        str(t.seed),
        "--port",
        str(free_port()),
        "--startup-timeout",
        "240",
        "-o",
        str(dest),
        "--",
        *EXTRA,
    ]
    subprocess.run(command, check=True)
    doc = read(dest)
    if doc["comparison"]["warnings"]:
        raise ValueError(doc["comparison"]["warnings"])


if __name__ == "__main__":
    main()
