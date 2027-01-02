"""Use Lamport for timed closed-loop measurements. Audit all requests, including warm-up."""

import hashlib
import json
import re
import time
from pathlib import Path

from design import CONTEXT, MODEL, training
from lamport import bench, serve
from server import check, get, now, sample, server

HERE = Path(__file__).resolve().parent
COUNTERS = (
    "generation_tokens",
    "prompt_tokens",
    "num_preemptions",
    "prefix_cache_hits",
    "request_success",
)


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def verify_files():
    for line in (HERE / "checkpoint.sha256").read_text().splitlines():
        expected, filename = line.split("  ")
        check(Path(filename).parent == Path(MODEL), "checkpoint directory")
        actual = hashlib.sha256()
        with Path(filename).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                actual.update(chunk)
        check(actual.hexdigest() == expected, "checkpoint digest")


def counters(port, key):
    status, raw = get(port, "/metrics", key)
    check(status == 200, "metrics endpoint")
    result = {}
    for name in COUNTERS:
        pattern = r"^vllm:" + name + r"_total(?:\{[^\n]*?\})? (\S+)"
        values = re.findall(pattern, raw.decode(), flags=re.M)
        check(values, f"missing {name}")
        result[name] = sum(float(x) for x in values)
    return result


def audit_counters(port, key, before, count, prompt, output):
    """Allow the logger a moment to export the final scheduler update."""
    for _ in range(30):
        after = counters(port, key)
        delta = {k: after[k] - v for k, v in before.items()}
        if delta["request_success"] >= count and delta["generation_tokens"] >= output:
            break
        time.sleep(0.1)
    check(
        delta["request_success"] == count and delta["generation_tokens"] == output,
        "incomplete engine counts",
    )
    # Prefix reuse or recomputation may change processed prompt tokens.
    return {"delta": delta, "input_offered": prompt, "after": sample()}


def measure(port, key, launch, p, o, c, n, seed):
    before = counters(port, key)
    requests, _ = bench.requests_from(
        n, seed, prompt_tokens=p, output_tokens=o, max_model_len=CONTEXT
    )
    started = now()
    result = bench.measure(
        [f"http://127.0.0.1:{port}"], MODEL, requests, c, api_key=key, seed=seed, timeout=120
    )
    finished = now()
    check(len(result["records"]) == n - c and result["warmup"] == c, "measured request count")
    check(
        all(r["error"] is None and r["generated"] == o for r in result["records"]),
        "closed-loop response",
    )
    result["launch"] = {k: launch[k] for k in ("args", "env", "replicas")}
    audit = audit_counters(port, key, before, n, n * p, n * o)
    return {"start": started, "finish": finished, "bench": result, "audit": audit}


def train(output):
    verify_files()
    launch = bench.baseline_launch(serve.load(HERE / "uncalibrated.vllm.json"))
    output.mkdir(mode=0o700)
    with server(launch, output / "training.log") as (port, key, audit):
        for i, shape in enumerate(training()):
            row = measure(port, key, launch, *shape)
            write(output / f"train-{i}.json", row)
            print(now(), "training", i + 1, flush=True)
    write(output / "training-host.json", audit)


if __name__ == "__main__":
    train(Path("training"))
