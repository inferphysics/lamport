"""Collect auxiliary data. The scored pair uses the stock 'lamport bench ab' CLI."""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from design import EXTRA, MODEL, Trial, pair, training
from lamport import bench, serve

TIMERS = (
    "request_queue_time",
    "request_prefill_time",
    "request_decode_time",
    "time_to_first_token",
    "e2e_request_latency",
)
COUNTERS = ("num_preemptions", "prefix_cache_hits", "prompt_tokens", "generation_tokens")


def scrape(port: int) -> dict[str, float]:
    """Read cumulative server counters only between batches of measured requests."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"metrics unavailable ({response.status})")
        page = response.read().decode()
    finally:
        conn.close()
    keys = {f"{s}_seconds_{stat}" for s in TIMERS for stat in ("sum", "count")}
    keys.update(f"{key}_total" for key in COUNTERS)
    out: dict[str, float] = {}
    for row in page.splitlines():
        if row.startswith("vllm:"):
            name = row.split("{", 1)[0].split()[0].removeprefix("vllm:")
            if name in keys:
                out[name] = out.get(name, 0.0) + float(row.rsplit(" ", 1)[-1])
    if missing := keys.difference(out):
        raise RuntimeError(f"missing server counters {sorted(missing)}")
    return out


def observe(port: int, t: Trial) -> dict[str, Any]:
    before = scrape(port)
    reqs = [bench.Request(t.prompt, t.output)] * (t.count + t.clients)
    result = bench.measure([f"http://127.0.0.1:{port}"], MODEL, reqs, t.clients, seed=t.seed)
    s = result["summary"]
    if s["errors"] or s["ended_short"] or s["requests"] != t.count:
        # Post-run diagnostic, added after two failures in pair 8. Never log text.
        for i, r in enumerate(result["records"]):
            if r["error"] is not None:
                reason = "no tokens returned" if r["error"] == "no tokens returned" else "other"
                print(t.label, "timed index", i, reason, "generated", r["generated"], flush=True)
        raise RuntimeError(s)
    for _ in range(30):
        after = scrape(port)
        delta = {k: after[k] - v for k, v in before.items()}
        if all(delta[f"{k}_seconds_count"] == len(reqs) for k in TIMERS):
            break
        time.sleep(0.2)
    else:
        raise RuntimeError(f"incomplete server metrics {delta}")
    return {
        "trial": t._asdict(),
        "server": delta,
        "times": [
            [r[k] for k in ("start_s", "first_s", "end_s", "generated")] for r in result["records"]
        ],
    }


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def running(launch: dict[str, Any], log: Path) -> Iterator[int]:
    port = free_port()
    (cmd,) = serve.commands(launch, MODEL, EXTRA, port=port, base_env={})
    with log.open("xb") as stream:
        proc = bench._start(cmd, stream)
        try:
            bench.wait_ready(f"http://127.0.0.1:{port}", proc, 240.0)
            yield port
        finally:
            bench._stop([proc])


def capture(key: str, launch: dict[str, Any], trials: list[Trial]) -> None:
    log = Path(f"{key}.log")
    start = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with running(launch, log) as port:
        data = []
        for t in trials:
            record = observe(port, t)
            data.append(record)
            print(key, t.label, len(record["times"]), "ok", flush=True)
    lines = log.read_text(encoding="utf-8", errors="replace")
    markers = [
        "MLX device set to: Device(gpu, 0)",
        "MLX-LM model loaded",
        "Paged-attention Metal kernel warm-up complete",
        "max_num_batched_tokens=2048",
        "kv-cache-memory-bytes=2147483648",
    ]
    if missing := [m for m in markers if m not in lines]:
        raise RuntimeError(f"check engine log for {missing}")
    doc = {"start_utc": start, "args": launch["args"], "observed": markers, "data": data}
    with Path(f"{key}.json").open("x", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "pair"])
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    i = args.index
    if args.mode == "train":
        if i not in range(3):
            parser.error("training index must be 0, 1 or 2")
        capture(f"train-{i}", bench.baseline_launch(serve.load("dry.vllm.json")), training(i))
    else:
        if i not in range(8):
            parser.error("pair index must be in 0..7")
        arms, trials = pair(i)
        for arm in arms:
            capture(f"block-{i}-{arm}", serve.load(f"{arm}.vllm.json"), trials)


if __name__ == "__main__":
    main()
