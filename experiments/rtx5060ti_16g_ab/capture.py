"""Run the pairs of PROTOCOL.md with the stock ``lamport bench ab`` command, in order.

usage: python capture.py OUT_DIR MODEL_DIR VLLM_BIN [PAIR ...]

Each pair is one ``lamport bench ab`` process, which starts one fresh server per arm. While it
runs, a thread reads the server's /metrics twice a second and nvidia-smi every five seconds.
Neither changes the client, the launch or the score. Finished pairs are never overwritten.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 8123
SEED = 50601
REQUESTS = 192  # counted, after 48 warm-ups
COMMON = ["--gpu-memory-utilization", "0.78"]
NOCACHE = [*COMMON, "--no-enable-prefix-caching"]
# name: (first arm, second arm, engine arguments shared by both arms)
PAIRS = {
    "1-dp": ("default", "plan", COMMON),
    "2-pd": ("plan", "default", COMMON),
    "3-dd": ("default", "default", COMMON),
    "4-qf": ("q99", "full", COMMON),
    "5-nc-dp": ("default", "plan", NOCACHE),
    "6-nc-pd": ("plan", "default", NOCACHE),
    "7-fq": ("full", "q99", COMMON),
    "8-pd": ("plan", "default", COMMON),
    "9-dp": ("default", "plan", COMMON),
}
KEEP = re.compile(
    r"^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total"
    r"|prefix_cache_queries_total|prefix_cache_hits_total|prompt_tokens_total"
    r"|generation_tokens_total)\{[^}]*\} (\S+)$", re.M)  # fmt: skip


def smi(query: str) -> list[str]:
    out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout  # fmt: skip
    return [x.strip() for x in out.strip().split(",")]


def wait_idle() -> list[float]:
    """Ten seconds of GPU use under 15% on average, retried for ten minutes."""
    for _ in range(40):
        use = []
        for _ in range(10):
            use.append(float(smi("utilization.gpu")[0]))
            time.sleep(1)
        if sum(use) / len(use) < 15:
            return use
        time.sleep(5)
    raise SystemExit("the GPU is busy with something else; not measuring")


def watch(stop: threading.Event, rows: list[dict[str, float]], gpu: list[list[str]]) -> None:
    k = 0
    while not stop.wait(0.5):
        k += 1
        try:
            url = f"http://127.0.0.1:{PORT}/metrics"
            text = urllib.request.urlopen(url, timeout=2).read().decode()
            rows.append(
                {"t": round(time.time(), 2), **{n: float(v) for n, v in KEEP.findall(text)}}
            )
        except (OSError, ValueError):
            pass
        if k % 10 == 0:
            query = "utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used"
            gpu.append([f"{time.time():.1f}", *smi(query)])


def main() -> None:
    out, model, engine = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[4:] or PAIRS:
        first, second, extra = PAIRS[name]
        if (out / f"{name}.json").exists():
            continue
        idle = wait_idle()
        cmd = ["lamport", "bench", "ab", str(HERE / f"{second}.vllm.json"),
               "--baseline", str(HERE / f"{first}.vllm.json"), "--model", model,
               "--workload", str(HERE / "workload.yaml"), "--requests", str(REQUESTS),
               "--seed", str(SEED), "--port", str(PORT), "--engine-bin", engine,
               "-o", str(out / f"{name}.json"), "--", *extra]  # fmt: skip
        stop, rows, gpu = threading.Event(), [], []  # type: ignore[var-annotated]
        t = threading.Thread(target=watch, args=(stop, rows, gpu))
        start = time.time()
        t.start()
        code = subprocess.run(cmd, check=False).returncode
        stop.set()
        t.join()
        (out / f"{name}.watch.json").write_text(json.dumps(
            {"pair": name, "first": first, "second": second, "extra": extra, "exit": code,
             "start": start, "end": time.time(), "idle_before": idle, "metrics": rows,
             "gpu": gpu}))  # fmt: skip
        if code:
            raise SystemExit(f"{name} stopped with exit code {code}")


if __name__ == "__main__":
    main()
