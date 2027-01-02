"""Repeat one capacity pair from fresh engine starts, without a throughput test."""

from __future__ import annotations

import argparse
import http.client
import re
import threading
import time
from pathlib import Path
from typing import Any

from client import MODEL, PORT, arms, memory
from lamport import bench, serve


def record_metrics(target: Path) -> Any:
    """Save the first successful metrics response during startup for local inspection."""

    def start(cmd: Any, log: Any) -> Any:
        proc = bench._start(cmd, log)

        def observe() -> None:
            while proc.poll() is None:
                con = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
                try:
                    con.request("GET", "/metrics")
                    response = con.getresponse()
                    data = response.read()
                    if response.status == 200:
                        target.write_bytes(data)
                        return
                except (OSError, http.client.HTTPException):
                    pass
                finally:
                    con.close()
                time.sleep(0.4)

        threading.Thread(target=observe, daemon=True).start()
        return proc

    return start


def run(launch: Path, model: str, folder: Path, binary: str, order: str) -> None:
    versions = arms(serve.load(launch))
    first = {"DP": 320201, "PD": 320203}[order]
    folder.mkdir(parents=True, exist_ok=False)
    for index, role in enumerate(order):
        prefix = folder / role
        result = bench.run_arm(
            versions[role],
            model,
            [bench.Request(96, 8)] * 2,
            1,
            log_prefix=prefix,
            extra=["--host", "127.0.0.1", "--gpu-memory-utilization", "0.90"],
            engine_bin=binary,
            port=PORT,
            seed=first + index,
            startup_timeout=740,
            start=record_metrics(folder / f"{role}.metrics"),
        )
        observed = result["records"]
        if len(observed) != 1 or observed[0]["generated"] != 8 or observed[0]["error"]:
            raise ValueError("readiness request failed")
        log = folder / f"{role}.0.log"
        info = memory(log)
        counts = re.findall(r"Extended KV cache to (\d+) blocks", log.read_text())
        if not counts or int(counts[-1]) * 64 != info["kv_tokens"]:
            raise ValueError("missing or inconsistent block count")
        print(order, role, counts[-1], info["kv_tokens"], info["graph_gib"], flush=True)
        time.sleep(4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("order", choices=("DP", "PD"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--engine-bin", default="vllm")
    args = parser.parse_args()
    run(args.launch, args.model, args.folder, args.engine_bin, args.order)
