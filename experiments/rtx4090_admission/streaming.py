"""Release one request on observed progress. Save times and counts only, never prompt text."""

import http.client
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from closed_loop import audit_counters, counters
from design import MODEL
from lamport import bench
from server import check, now

METRICS = ("queue_time_ms", "time_to_first_token_ms", "generation_time_ms", "mean_itl_ms")


def body(prompt, n):
    return json.dumps(
        dict(
            model=MODEL,
            prompt=prompt,
            max_tokens=n,
            min_tokens=n,
            temperature=0.0,
            ignore_eos=True,
            stream=True,
            return_token_ids=True,
            stream_options={"include_usage": True},
        )
    )


def events(response, clock, gate):
    """Times in microseconds from a common monotonic origin.

    A gap is the time since the preceding ID-bearing message, or the time of
    the first such message for element 0. Multiplicities other than 1 are sparse.
    """
    gaps = []
    multi = []
    previous = 0
    delivered = 0
    text = None
    usage = None
    metrics = None
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        msg = json.loads(data)
        tick = clock()
        if msg.get("usage"):
            usage = msg["usage"]
            metrics = msg.get("metrics")
        for choice in msg["choices"]:
            if choice.get("text") and text is None:
                text = tick
            count = len(choice.get("token_ids") or [])
            if count:
                if count != 1:
                    multi.append([len(gaps), count])
                gaps.append(tick - previous)
                previous = tick
                delivered += count
                gate(delivered, tick)
    else:
        raise ValueError("stream interrupted")
    end = clock()
    check(usage and delivered == usage["completion_tokens"] and text is not None, "stream usage")
    check(metrics and all(metrics.get(k) is not None for k in METRICS), "server timing")
    return {
        "text": text,
        "end": end,
        "gaps": gaps,
        "multi": multi,
        "prompt": usage["prompt_tokens"],
        "generated": delivered,
        "cached": usage["prompt_tokens_details"]["cached_tokens"],
        "server_ms": [metrics[k] for k in METRICS],
    }


class Gate:
    """The last qualifying client releases a waiting thread once."""

    def __init__(self, cell):
        self.cell = cell
        self.crossed = {}
        self.lock = threading.Lock()
        self.ready = threading.Event()

    def observe(self, i, delivered, tick):
        if delivered >= self.cell.trigger:
            with self.lock:
                self.crossed.setdefault(i, tick)
                if len(self.crossed) == self.cell.n:
                    self.ready.set()


def probe(port, key, cell, arrival, pair, seed):
    before = counters(port, key)
    outputs = cell.outputs(pair) + ([16] if arrival else [])
    lengths = [128] * cell.n + ([64] if arrival else [])
    rng = random.Random(seed)
    payloads = [
        body([rng.randrange(*bench.TOKEN_IDS) for _ in range(p)], o)
        for p, o in zip(lengths, outputs, strict=True)
    ]
    headers = {
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    barrier = threading.Barrier(len(outputs), timeout=20)
    gate = Gate(cell)
    start = now()
    origin = time.perf_counter_ns()

    def clock():
        return (time.perf_counter_ns() - origin) // 1000

    def client(i):
        long = i < cell.n
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        crossed = False

        def record(count, tick):
            nonlocal crossed
            if long and not crossed and count >= cell.trigger:
                gate.observe(i, count, tick)
                crossed = True

        try:
            barrier.wait()
            if not long:
                check(gate.ready.wait(timeout=60), "trigger timeout")
            sent = clock()
            conn.request("POST", "/v1/completions", body=payloads[i], headers=headers)
            response = conn.getresponse()
            check(response.status == 200, "completion status")
            row = events(response, clock, record)
            check(row["generated"] == outputs[i] and row["prompt"] == lengths[i], "token counts")
            return {"sent": sent, **row}
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=len(outputs)) as pool:
        rows = list(pool.map(client, range(len(outputs))))
    check(gate.ready.is_set(), "no trigger")
    audit = audit_counters(port, key, before, len(outputs), sum(lengths), sum(outputs))
    return {
        "cell": cell.label,
        "arrival": arrival,
        "seed": seed,
        "start": start,
        "trigger_us": max(gate.crossed.values()),
        "streams": rows,
        "audit": audit,
    }
