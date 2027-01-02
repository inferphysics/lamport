"""Replay one predeclared comparison. All server logs stay in the output folder."""

from __future__ import annotations

import argparse
import http.client
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

from lamport import bench, serve

CONCURRENCY = 16
OUTPUT = 64
REQUESTS = 96
MODEL = "Qwen/Qwen3-4B"
PORT = 8231
MATRIX = {
    320301: ("DP", 5760),
    320302: ("PD", 5760),
    320303: ("PD", 5760),
    320304: ("DP", 5760),
    320305: ("DD", 5760),
    320311: ("DP", 512),
    320312: ("PD", 512),
    320321: ("DP", 5760),
    320322: ("PD", 5760),
    320401: ("PD", 5760),
    320402: ("DP", 5760),
}
COUNTERS = {
    "num_requests_running",
    "num_requests_waiting",
    "kv_cache_usage_perc",
    "num_preemptions_total",
    "prefix_cache_hits_total",
    "prefix_cache_queries_total",
    "generation_tokens_total",
    "prompt_tokens_total",
    "request_queue_time_seconds_sum",
    "request_prefill_time_seconds_sum",
    "request_decode_time_seconds_sum",
    "request_success_total",
    "num_requests_waiting_by_reason",
    "request_prefill_kv_computed_tokens_sum",
    "request_prefill_kv_computed_tokens_count",
    "request_prompt_tokens_count",
    "request_generation_tokens_count",
    "request_queue_time_seconds_count",
}


def arms(plan: dict[str, Any]) -> dict[str, Any]:
    """Fail if the intervention extends to any other engine parameter."""
    serve.validate(plan)
    default = bench.baseline_launch(plan)
    expected = [
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "8192",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
    ]
    if (
        plan["engine"] != "vllm"
        or plan["replicas"] != 1
        or plan["devices_per_replica"] != 1
        or plan["env"] != {}
        or not plan["realisable"]
        or default["args"] != expected
        or plan["args"] != [*expected[:2], "--max-num-seqs", "16", *expected[2:]]
    ):
        raise ValueError("unexpected plan or baseline")
    return {"P": plan, "D": default}


def launch_info(launch: dict[str, Any]) -> dict[str, Any]:
    return {k: launch[k] for k in ("args", "env", "replicas")}


def validate(doc: dict[str, Any], plan: dict[str, Any], seed: int) -> None:
    """Check order, all counted requests, recomputed summaries and comparison."""
    order, prompt = MATRIX[seed]
    candidates = arms(plan)
    expected_extra = ["--host", "127.0.0.1", "--gpu-memory-utilization", "0.90"]
    if seed in (320321, 320322):
        expected_extra += ["--num-gpu-blocks-override", "1384"]
    if doc["extra"] != expected_extra:
        raise ValueError("different engine options")
    if doc["order"] != order or doc["comparison"]["warnings"]:
        raise ValueError("wrong ordering or a comparison warning")
    for name, symbol in (("baseline", "D"), ("plan", "D" if order == "DD" else "P")):
        arm = doc[name]
        if (
            arm["schema"] != "bench-result-v1"
            or arm["seed"] != seed
            or arm["model"] != MODEL
            or arm["concurrency"] != CONCURRENCY
            or arm["warmup"] != CONCURRENCY
            or arm["launch"] != launch_info(candidates[symbol])
            or len(arm["records"]) != REQUESTS - CONCURRENCY
        ):
            raise ValueError(f"{name} has an incomplete or different workload")
        records = [bench.Record(**r) for r in arm["records"]]
        for r in records:
            if (
                not r.ok
                or r.prompt_tokens != prompt
                or r.generated != OUTPUT
                or r.output_tokens != OUTPUT
                or r.first_s is None
                or r.end_s is None
                or not (0 <= r.start_s <= r.first_s < r.end_s < math.inf)
            ):
                raise ValueError(f"{name} has an invalid request")
        if len({(r.start_s, r.first_s, r.end_s) for r in records}) != len(records):
            raise ValueError("duplicate request interval")
        events = [(r.start_s, 1) for r in records] + [(r.end_s, -1) for r in records]
        active = peak = 0
        for _, change in sorted(events):
            active += change
            peak = max(peak, active)
        if peak != CONCURRENCY:
            raise ValueError("recorded request overlap does not match the offered concurrency")
        if bench.summarise(records) != arm["summary"]:
            raise ValueError(f"{name} summary does not match its observations")
    if doc["baseline"]["records"] == doc["plan"]["records"]:
        raise ValueError("duplicate arm")
    if bench.compare(doc["baseline"], doc["plan"]) != doc["comparison"]:
        raise ValueError("comparison does not match observations")
    json.dumps(doc, allow_nan=False)


def sample(stop: threading.Event, output: Path) -> None:
    """Read aggregate counters over loopback. No request content or model paths."""
    start = time.monotonic()
    with output.open("x", encoding="utf-8") as stream:
        while not stop.is_set():
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1.0)
            try:
                conn.request("GET", "/metrics")
                response = conn.getresponse()
                body = response.read()
                if response.status == 200:
                    row = {"s": round(time.monotonic() - start, 5), "clock_ns": time.monotonic_ns()}
                    for line in body.decode().splitlines():
                        if not line.startswith("vllm:"):
                            continue
                        metric = line[5:].split("{", 1)[0]
                        if metric in COUNTERS:
                            row[metric] = row.get(metric, 0.0) + float(line.rsplit(" ", 1)[1])
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
            except (OSError, http.client.HTTPException):
                # The sampler starts before the engine and outlives shutdown.
                pass
            finally:
                conn.close()
            stop.wait(0.5)


def memory(log: Path) -> dict[str, Any]:
    text = log.read_text(encoding="utf-8", errors="replace")
    caps = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", text)
    blocks = re.findall(r"Extended KV cache to (\d+) blocks", text)
    captures = re.findall(r"Graph capturing finished in .*?took ([\d.]+) GiB", text)
    backends = re.findall(r"Using (\w+) attention backend", text)
    if not caps or not captures or set(backends) != {"FLASH_ATTN"}:
        raise ValueError("incomplete engine evidence or a changed backend")
    capacity = int(caps[-1].replace(",", ""))
    if capacity % 64 or (blocks and int(blocks[-1]) * 64 != capacity):
        raise ValueError("unknown block size")
    return {"kv_tokens": capacity, "graph_gib": float(captures[-1]), "backend": "FLASH_ATTN"}


def execute(plan: dict[str, Any], model: str, binary: str, out: Path, seed: int) -> None:
    order, prompt = MATRIX[seed]
    launches = arms(plan)
    matched = seed in (320321, 320322)
    extra = ["--host", "127.0.0.1", "--gpu-memory-utilization", "0.90"]
    if matched:
        extra.extend(["--num-gpu-blocks-override", "1384"])
    req, _ = bench.requests_from(REQUESTS, seed, prompt_tokens=prompt, output_tokens=OUTPUT)
    out.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {"order": order, "extra": extra}
    for i, side in enumerate(order):
        name = "baseline" if (i == 0 if order == "DD" else side == "D") else "plan"
        launch = launches[side]
        # Bind the recorded call before starting either process. Omit local model paths.
        prepared = serve.commands(launch, model, extra, port=PORT, engine_bin=binary, base_env={})
        if len(prepared) != 1 or prepared[0].argv[:3] != [binary, "serve", model]:
            raise ValueError("unexpected backend command")
        (out / f"{name}.command").write_text(
            json.dumps(prepared[0].argv[3:]) + "\n", encoding="utf-8"
        )
        print("BEGIN", i, name, launch["args"], extra, flush=True)
        stop = threading.Event()
        counters = out / f"{name}.jsonl"
        observer = threading.Thread(target=sample, args=(stop, counters))
        observer.start()
        # The original client runs from start to finish without per-request hooks.
        # Keep its entire interval, including prompt generation and all warm-up work.
        instrumented = []
        original = bench.measure

        def with_clock(*args, **kwargs):
            start_ns = time.monotonic_ns()
            result = original(*args, **kwargs)  # noqa: B023 - synchronous, restored below
            instrumented.append([start_ns, time.monotonic_ns()])  # noqa: B023 - same synchronous call
            return result

        bench.measure = with_clock
        try:
            arm = bench.run_arm(
                launch,
                model,
                req,
                CONCURRENCY,
                log_prefix=out / name,
                port=PORT,
                extra=extra,
                seed=seed,
                engine_bin=binary,
                startup_timeout=540,
            )
        finally:
            bench.measure = original
            stop.set()
            observer.join()
        if len(instrumented) != 1:
            raise ValueError("unexpected number of client invocations")
        (out / f"{name}.clock").write_text(json.dumps(instrumented[0]) + "\n", encoding="utf-8")
        arm["launch"] = launch_info(launch)
        # Public artifacts use the model ID and omit the local deployment URL.
        arm["model"] = MODEL
        del arm["urls"]
        result[name] = arm
        record = memory(out / f"{name}.0.log")
        if matched and record["kv_tokens"] != 1384 * 64:
            raise ValueError("block-count control was not applied")
        if not counters.is_file() or counters.stat().st_size == 0:
            raise ValueError("missing server counters")
        result[f"{name}_engine"] = record
        print("COMPLETE", name, record, len(arm["records"]), flush=True)
        time.sleep(4)
    result["comparison"] = bench.compare(result["baseline"], result["plan"])
    validate(result, plan, seed)
    with (out / "pair.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print("VALID", seed, order, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=tuple(MATRIX), required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--engine-bin", default="vllm")
    cfg = parser.parse_args()
    execute(serve.load(cfg.plan), cfg.model, cfg.engine_bin, cfg.out, cfg.seed)
