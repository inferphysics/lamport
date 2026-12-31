"""Secondary experiment only. No part of this client is on Lamport's scored path."""

import hashlib
import http.client
import json
import re
import secrets
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from choice_engine import evidence, server, snapshot, validate, verify_backend
from choice_fit import verify_launches
from choices_design import (
    LAUNCH,
    MODEL,
    ORDERS,
    OUTPUT,
    PROMPT,
    SHAMS,
    prompts,
    read,
    save,
    schedule,
    stage_model,
)
from lamport import serve


def fingerprint(ids):
    # Public token identifiers only. The text of synthetic model outputs isn't needed.
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()[:24]


def completion_body(ids, seed, n, salt):
    return json.dumps(
        {
            "model": MODEL,
            "prompt": ids,
            "temperature": 0.8,
            "seed": seed,
            "n": n,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": OUTPUT,
            "min_tokens": OUTPUT,
            "ignore_eos": True,
            "return_token_ids": True,
            "cache_salt": salt,
        }
    ).encode()


def consume(lines, n, elapsed):
    """Check each child of a multiplexed response, including the terminal SSE event."""
    ids = [[] for _ in range(n)]
    first, last = [None] * n, [None] * n
    usage = None
    for line in lines:
        if not line.strip() or line.startswith(b":"):
            continue
        stamp = elapsed()
        assert line.startswith(b"data: ")
        data = line[6:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        for choice in chunk["choices"]:
            index = choice["index"]
            assert 0 <= index < n and last[index] is None
            if tokens := choice.get("token_ids"):
                if first[index] is None:
                    first[index] = stamp
                ids[index].extend(tokens)
            if choice.get("finish_reason") is not None:
                assert choice["finish_reason"] == "length"
                last[index] = stamp
        if chunk.get("usage") is not None:
            assert usage is None
            usage = chunk["usage"]
    else:
        raise ValueError("Stream closed without [DONE]")
    assert usage and usage["prompt_tokens"] == PROMPT
    assert usage["completion_tokens"] == n * OUTPUT
    assert usage["total_tokens"] == PROMPT + n * OUTPUT
    choices = []
    for start, end, tokens in zip(first, last, ids, strict=True):
        assert len(tokens) == OUTPUT and start is not None and end is not None and start <= end
        choices.append([start, end, len(tokens), fingerprint(tokens)])
    return stamp, usage["prompt_tokens"], usage["completion_tokens"], choices


def wave(url, batch):
    """Connect before the common barrier. The per-call time origin is the wave's release."""
    salt = secrets.token_urlsafe(32)
    addr = urlsplit(url)
    origin = None

    def release():
        nonlocal origin
        origin = time.perf_counter_ns()

    gate = threading.Barrier(len(batch), action=release, timeout=15)

    def elapsed():
        return (time.perf_counter_ns() - origin) // 1000

    def issue(entry):
        group, offset, ids, seed, n = entry
        body = completion_body(ids, seed, n, salt)
        conn = http.client.HTTPConnection(addr.hostname, addr.port, timeout=90)
        try:
            conn.connect()
            gate.wait()
            begin = elapsed()
            conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
            sent = elapsed()
            stream = conn.getresponse()
            if stream.status != 200:
                raise RuntimeError(f"HTTP status {stream.status}")
            done, p, out, children = consume(stream, n, elapsed)
            return [group, offset, seed, fingerprint(ids), begin, sent, done, p, out, children]
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=len(batch)) as pool:
        return list(pool.map(issue, batch))


COUNTERS = {
    "prompt": "prompt_tokens_total",
    "output": "generation_tokens_total",
    "finished": "request_success_total",
    "queued": "request_queue_time_seconds_count",
    "wait_s": "request_queue_time_seconds_sum",
    "hits": "prefix_cache_hits_total",
    "queries": "prefix_cache_queries_total",
    "preempted": "num_preemptions_total",
}


def parse_metrics(doc):
    out = {}
    for key, name in COUNTERS.items():
        matches = re.findall(r"^vllm:" + name + r"\{([^}]+)\}\s+(\S+)", doc, re.MULTILINE)
        if key == "finished":
            matches = [it for it in matches if 'finished_reason="length"' in it[0]]
        (row,) = matches
        assert 'engine="0"' in row[0] and f'model_name="{MODEL}"' in row[0]
        out[key] = float(row[1])
    return out


def counters(url, total):
    # The engine publishes its cumulative samples asynchronously. Never poll mid-wave.
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        with urllib.request.urlopen(url + "/metrics", timeout=8) as reply:
            totals = parse_metrics(reply.read().decode())
        assert totals["finished"] <= total
        if totals["finished"] == totals["queued"] == total and totals["output"] == total * OUTPUT:
            return totals
        time.sleep(0.1)
    raise TimeoutError(f"Incomplete counter snapshot at {total} children: {totals}")


def where(block, label):
    return Path(f"waves/{block:02d}-{label}.json")


def check_metrics(prev, now, children):
    diff = {k: now[k] - prev[k] for k in COUNTERS}
    assert all(value >= 0 for value in diff.values())
    assert diff["finished"] == diff["queued"] == children
    assert diff["prompt"] == PROMPT * children
    assert diff["output"] == OUTPUT * children
    assert diff["hits"] <= diff["queries"] <= children * PROMPT
    return diff


def collect(block, label):
    arm = "D" if block in SHAMS else label
    out = where(block, label)
    log = out.with_suffix(".log")
    if out.exists() or log.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"block": block, "label": label, "arm": arm, "before": snapshot(), "waves": []}
    if data["before"]["pressure_free_pct"] < 30:
        raise RuntimeError("Wait for more free memory before launching")
    print(f"Block {block}, nominal {label}, launch {arm}", flush=True)
    total, calls = 0, 0
    with server(serve.load(LAUNCH[arm]), log) as url:
        prev = data["initial"] = counters(url, 0)
        for rep, shape in schedule(block):
            batch = list(prompts(block, rep, shape))
            rows = wave(url, batch)
            children = sum(x[-1] for x in batch)
            total += children
            calls += len(batch)
            now = counters(url, total)
            check_metrics(prev, now, children)
            data["waves"].append({"rep": rep, "shape": shape, "calls": rows, "counters": now})
            prev = now
    data.update(after=snapshot(), server=evidence(log))
    save(out, data)
    validate(data["server"], arm, calls)


if __name__ == "__main__":
    start, stop = map(int, sys.argv[1:3])
    assert 0 <= start < stop <= len(ORDERS)
    stage_model(Path.cwd())
    verify_launches(Path.cwd())
    verify_backend(Path.cwd(), read("backend.json"))
    for number in range(start, stop):
        for nominal in ORDERS[number]:
            collect(number, nominal)
