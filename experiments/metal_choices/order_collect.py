"""Matched singleton requests, pacing on the writer and one reader per stream."""

import http.client
import secrets
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from choice_engine import evidence, server, snapshot, validate, verify_backend
from choice_fit import verify_launches
from choice_waves import check_metrics, completion_body, consume, counters, fingerprint
from choices_design import LAUNCH, read, save, stage_model
from lamport import serve
from order_design import LAUNCHES, SPACING_US, requests, schedule, where


def wave(url, batch):
    addr = urlsplit(url)
    assert addr.hostname == "127.0.0.1" and len(batch) == 16
    conns = [http.client.HTTPConnection(addr.hostname, addr.port, timeout=120) for _ in batch]
    # Distinct salts prevent the choice order from determining prefix cache hits.
    payloads = [
        completion_body(ids, seed, 1, secrets.token_urlsafe(32)) for _, _, ids, seed in batch
    ]
    release = [threading.Event() for _ in batch]
    gate = threading.Barrier(17, timeout=30)
    times = []
    origin = 0

    def elapsed():
        return (time.perf_counter_ns() - origin) // 1000

    def reader(i):
        gate.wait()
        if not release[i].wait(30):
            raise TimeoutError("missed dispatch")
        if i >= len(times):
            return None
        stream = conns[i].getresponse()
        if stream.status != 200:
            raise RuntimeError(f"HTTP {stream.status}")
        done, n_in, n_out, children = consume(stream, 1, elapsed)
        first, last, count, digest = children[0]
        assert count == n_out
        group, choice, ids, seed = batch[i]
        return [
            group,
            choice,
            seed,
            fingerprint(ids),
            *times[i],
            first,
            last,
            done,
            n_in,
            n_out,
            digest,
        ]

    try:
        for conn in conns:
            conn.connect()
        with ThreadPoolExecutor(max_workers=16) as pool:
            results = [pool.submit(reader, i) for i in range(16)]
            gate.wait()
            origin = time.perf_counter_ns()
            try:
                for i, conn in enumerate(conns):
                    gap = i * SPACING_US - elapsed()
                    if gap > 0:
                        time.sleep(gap / 1e6)
                    begin = elapsed()
                    conn.request(
                        "POST", "/v1/completions", payloads[i], {"Content-Type": "application/json"}
                    )
                    times.append((begin, elapsed()))
                    release[i].set()
            finally:
                for event in release:
                    event.set()
            return [result.result() for result in results]
    finally:
        for conn in conns:
            conn.close()


def collect(block, arm, *, path=where, plan=schedule, inputs=requests):
    out = path(block, arm)
    log = out.with_suffix(".log")
    if out.exists() or log.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True)
    data = {"block": block, "arm": arm, "before": snapshot(), "waves": []}
    if data["before"]["pressure_free_pct"] < 30:
        raise RuntimeError("Insufficient available memory")
    print(f"Order block {block}, server {arm}", flush=True)
    total = 0
    with server(serve.load(LAUNCH[arm]), log) as url:
        prev = data["initial"] = counters(url, 0)
        for rep, method in plan(block):
            rows = wave(url, inputs(block, rep, method))
            total += len(rows)
            now = counters(url, total)
            check_metrics(prev, now, 16)
            data["waves"].append({"rep": rep, "method": method, "calls": rows, "counters": now})
            prev = now
    data.update(after=snapshot(), server=evidence(log))
    save(out, data)
    validate(data["server"], arm, total)


if __name__ == "__main__":
    start, stop = map(int, sys.argv[1:3])
    assert 1 <= start < stop <= len(LAUNCHES) + 1
    stage_model(Path.cwd())
    verify_launches(Path.cwd())
    verify_backend(Path.cwd(), read("backend.json"))
    for block in range(start, stop):
        for arm in LAUNCHES[block - 1]:
            collect(block, arm)
