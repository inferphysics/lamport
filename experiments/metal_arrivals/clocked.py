"""Fixed-clock diagnostic only. Each HTTP request runs to completion on a fresh socket."""

import http.client
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

from design import CLOCK, MODEL, OUTPUT, PROMPT, C, digest, offsets, prompts
from lamport import bench

HOST = "127.0.0.1"
DURATIONS = (
    "request_queue_time",
    "request_prefill_time",
    "request_decode_time",
    "time_to_first_token",
    "e2e_request_latency",
)
COUNTERS = {
    "prompt_tokens_total",
    "generation_tokens_total",
    "prefix_cache_hits_total",
    "num_preemptions_total",
    "request_success_total",
}
COUNTERS.update(f"{key}_seconds_{kind}" for key in DURATIONS for kind in ("count", "sum"))


def parse_metrics(text):
    out = {}
    for row in text.splitlines():
        if not row.startswith("vllm:"):
            continue
        tag, value = row.rsplit(" ", 1)
        name = tag.removeprefix("vllm:").partition("{")[0]
        if name not in COUNTERS or f'model_name="{MODEL}"' not in tag:
            continue
        if name == "request_success_total" and 'finished_reason="length"' not in tag:
            continue
        assert name not in out and math.isfinite(float(value))
        out[name] = float(value)
    assert set(out) == COUNTERS
    return out


def snapshot(port, expected):
    for _ in range(20):
        conn = http.client.HTTPConnection(HOST, port, timeout=10)
        try:
            conn.request("GET", "/metrics")
            response = conn.getresponse()
            assert response.status == 200
            data = parse_metrics(response.read().decode())
        finally:
            conn.close()
        if data["request_success_total"] == expected:
            return data
        time.sleep(0.15)
    raise RuntimeError(f"counter did not reach {expected}")


def payload(ids):
    # Exact request fields used in lamport.bench._one. Materialize before the clock.
    return json.dumps(
        {
            "model": MODEL,
            "prompt": ids,
            "max_tokens": OUTPUT,
            "min_tokens": OUTPUT,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()


def request(port, body, zero, offset):
    def micros():
        return (time.perf_counter_ns() - zero) // 1000

    conn = http.client.HTTPConnection(HOST, port, timeout=90)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    try:
        while (left := offset - micros()) > 0:
            time.sleep(max(0.00005, left * 0.8e-6))
        start = micros()
        conn.request("POST", "/v1/completions", body, headers)
        sent = micros()
        response = conn.getresponse()
        if response.status != 200:
            return {"error": f"HTTP {response.status}", "start": start}
        first, usage, reason, done = None, {}, None, False
        for line in response:
            if not line.startswith(b"data:"):
                continue
            chunk = line[5:].strip()
            if chunk == b"[DONE]":
                done = True
                break
            event = json.loads(chunk)
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                if first is None and choice.get("text"):
                    first = micros()
                reason = choice.get("finish_reason") or reason
        end = micros()
        return [
            start,
            sent,
            first,
            end,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            reason,
            done,
        ]
    except (OSError, ValueError, http.client.HTTPException) as error:
        return {"error": type(error).__name__}
    finally:
        conn.close()


def measure(url, port, seed, pattern):
    ids = prompts(seed, C + CLOCK)
    assert len({tuple(row[:16]) for row in ids}) == C + CLOCK
    warm = bench.measure(
        [url], MODEL, [bench.Request(PROMPT, OUTPUT)] * C, C, warmup=0, seed=seed, timeout=90
    )
    assert warm["summary"]["errors"] == warm["summary"]["ended_short"] == 0
    before = snapshot(port, C)
    bodies = [payload(row) for row in ids[C:]]
    with ThreadPoolExecutor(max_workers=32) as pool:
        zero = time.perf_counter_ns() + 500_000_000
        jobs = [
            pool.submit(request, port, body, zero, t)
            for body, t in zip(bodies, offsets(pattern), strict=True)
        ]
        rows = [job.result() for job in jobs]
    out = {
        "seed": seed,
        "pattern": pattern,
        "prompt_sha256": digest(ids),
        "warm": warm["records"],
        "before": before,
        "rows": rows,
    }
    try:
        out["after"] = snapshot(port, C + CLOCK)
    except (RuntimeError, OSError, AssertionError, http.client.HTTPException) as error:
        out["counter_error"] = type(error).__name__
    return out
