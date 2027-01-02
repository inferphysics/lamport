"""The full study: four ways to use two GPUs, at eight load points, one box per block.

Each setup is started once per block and measured at every point. Setups follow a Williams
square, so over four blocks each runs once in every position and once after every other setup.
Requests go through ``lamport.bench.measure``. For prefill/decode only the per-request call is
replaced: it asks the prefill server first, then streams from the decode server, as vLLM's
``toy_proxy_server.py`` does, without putting a proxy process in the path.
"""

from __future__ import annotations

import dataclasses
import functools
import http.client
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from lamport import bench, serve

WORKLOAD = Path(__file__).parents[2] / "workloads" / "azure-conv-2023.yaml"
POINTS = (  # prompt tokens (0: lengths drawn from WORKLOAD), output tokens, users
    (1024, 256, 32), (1024, 256, 64), (1024, 256, 96), (1024, 256, 128),
    (64, 256, 128), (256, 256, 128), (2048, 256, 128), (0, 0, 128),
)  # fmt: skip
ALL_POINTS = POINTS  # seeds are numbered by position here
SLOTS = 128
MAIN = ("tp2", "dp2", "pd-direct", "pp2")
ORDERS = (
    ("tp2", "dp2", "pd-direct", "pp2"),
    ("dp2", "pp2", "tp2", "pd-direct"),
    ("pp2", "pd-direct", "dp2", "tp2"),
    ("pd-direct", "tp2", "pp2", "dp2"),
)
# Around the four main setups: what direct copies change, then TP2 once more as a control.
EXTRA = ("tp2-direct", "pd")
EXTRA_POINTS = ((1024, 256, 32), (1024, 256, 128), (2048, 256, 128))
CONTROL, CONTROL_POINTS = "tp2-again", ((1024, 256, 128),)
KEEP = ("request_queue_time", "request_prefill_time", "request_decode_time", "iteration_tokens",
        "num_preemptions", "prompt_tokens", "generation_tokens", "kv_fetch",
        "nixl", "external_prefix_cache")  # fmt: skip


def launch(replicas: int, devices: int, slots: int, *extra: str, **fields: Any) -> dict[str, Any]:
    args = [*extra, "--max-num-seqs", str(slots), "--dtype", "bfloat16"]
    doc = {"schema": "engine-launch-v1", "engine": "vllm", "args": args, "env": {},
           "replicas": replicas, "devices_per_replica": devices, "realisable": True,
           "approximations": [], "unrealised": [], **fields}  # fmt: skip
    serve.validate(doc)
    return doc


def _role(role: str, kv_role: str, gpu: int, port: int, channel: int) -> dict[str, Any]:
    config = json.dumps({"kv_connector": "NixlConnector", "kv_role": kv_role})
    return launch(1, 1, SLOTS, "--kv-transfer-config", config, role=role, first_device=gpu,
                  port=port, env={"VLLM_NIXL_SIDE_CHANNEL_PORT": str(channel)})  # fmt: skip


SETUPS: dict[str, list[dict[str, Any]]] = {
    "tp2": [launch(1, 2, SLOTS, "--tensor-parallel-size", "2")],
    "dp2": [launch(2, 1, SLOTS // 2)],
    "pp2": [launch(1, 2, SLOTS, "--pipeline-parallel-size", "2")],
    "pd": [_role("prefill", "kv_producer", 0, 8000, 5600),
           _role("decode", "kv_consumer", 1, 8100, 5700)],
}  # fmt: skip


# NIXL asks UCX for peer-failure detection, which shared memory and CUDA IPC do not offer. Modal's
# sandbox shows no network interface to fall back on, so the agent cannot start. vLLM documents
# this setting (docs/features/nixl_connector_usage.md, "UCX backend parameters"). Lamport's launch
# file allows only the connector and the role, so it is added after Lamport has built the command.
UCX_PARAMS = {"ucx_error_handling_mode": "none"}


# "<setup>-direct" is the same launch with direct GPU-to-GPU copies switched on. By default, on two
# L40S, NCCL goes through host memory (it carries the all-reduces above vLLM's 8 MiB limit) and so
# does NIXL, because UCX reads directly only when it finds NVLink. copytest.py measures both.
DIRECT_ENV = {"tp2": {"NCCL_P2P_LEVEL": "SYS"}, "pd": {"UCX_CUDA_IPC_ENABLE_GET_ZCOPY": "on"}}
LOG_ENV = {"NCCL_DEBUG": "INFO", "UCX_PROTO_INFO": "y"}  # the route each one chose, in the log


def with_ucx_params(argv: list[str]) -> list[str]:
    out = list(argv)
    if "--kv-transfer-config" in out:
        i = out.index("--kv-transfer-config") + 1
        extra = {"kv_connector_extra_config": {"ucx_backend_params": UCX_PARAMS}}
        out[i] = json.dumps({**json.loads(out[i]), **extra})
    return out


def nixl_loopback(params: dict[str, str]) -> str:
    """Two NIXL agents in this process, one 4 KiB read between them. Needs no GPU."""
    import ctypes

    from nixl._api import nixl_agent, nixl_agent_config

    size = 4096
    agents = [nixl_agent(name, nixl_agent_config(backends=[])) for name in ("P", "D")]
    buffers = [ctypes.create_string_buffer(b"k" * size, size), ctypes.create_string_buffer(size)]
    at = [ctypes.addressof(b) for b in buffers]
    for agent, addr in zip(agents, at, strict=True):
        agent.create_backend("UCX", dict(params))
        agent.register_memory([(addr, size, 0, "")], "DRAM")
    d = agents[1]
    peer = d.add_remote_agent(agents[0].get_agent_metadata())
    local, remote = (d.get_xfer_descs([(addr, size, 0)], "DRAM") for addr in (at[1], at[0]))
    handle = d.initialize_xfer(
        "READ", local, remote, peer.decode() if isinstance(peer, bytes) else peer
    )
    state, deadline = d.transfer(handle), time.monotonic() + 10
    while state == "PROC" and time.monotonic() < deadline:
        state = d.check_xfer_state(handle)
    if state != "DONE" or buffers[1].raw != buffers[0].raw:
        raise RuntimeError(f"NIXL loopback ended in state {state}")
    return "NIXL loopback ok"


def _post(url: str, body: dict[str, Any], timeout: float) -> http.client.HTTPResponse:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{url}/v1/completions", data, {"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=timeout)  # type: ignore[no-any-return]


def pd_one(
    prefill: str, url: str, model: str, req: bench.Request, prompt: list[int], *,
    t0: float, timeout: float, api_key: str | None,
) -> bench.Record:  # fmt: skip
    """``bench._one`` for a prefill server and a decode server (``url``)."""
    del api_key
    rec = bench.Record(req.prompt_tokens, req.output_tokens, time.perf_counter() - t0)
    body = {"model": model, "prompt": prompt, "ignore_eos": True, "temperature": 0.0}
    ask = {"do_remote_decode": True, "do_remote_prefill": False, "remote_engine_id": None,
           "remote_block_ids": None, "remote_host": None, "remote_port": None}  # fmt: skip
    try:
        with _post(prefill, {**body, "max_tokens": 1, "kv_transfer_params": ask}, timeout) as r:
            params = json.load(r).get("kv_transfer_params")
        if not params:
            rec.error = "the prefill server returned no kv_transfer_params"
            return rec
        stream = {**body, "max_tokens": req.output_tokens, "min_tokens": req.output_tokens,
                  "stream": True, "stream_options": {"include_usage": True},
                  "kv_transfer_params": params}  # fmt: skip
        with _post(url, stream, timeout) as r:
            for raw in r:
                line = raw.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                event = json.loads(line[5:])
                if event.get("usage"):
                    rec.generated = int(event["usage"]["completion_tokens"])
                choices = event.get("choices") or []
                if choices and choices[0].get("text") and rec.first_s is None:
                    rec.first_s = time.perf_counter() - t0
        rec.end_s = time.perf_counter() - t0
        if rec.first_s is None:
            rec.error = "no tokens returned"
    except (OSError, http.client.HTTPException, ValueError) as e:
        rec.error = f"{type(e).__name__}: {e}"
    return rec


def counters(urls: list[str]) -> dict[str, float]:
    """vLLM's own totals, summed over servers that play the same part."""
    out: dict[str, float] = {}
    for i, url in enumerate(urls):
        with urllib.request.urlopen(f"{url}/metrics", timeout=30) as r:
            for line in r.read().decode().splitlines():
                name, _, value = line.rpartition(" ")
                total = "_bucket" not in name and "_created" not in name
                if total and name.startswith("vllm:") and any(k in name for k in KEEP):
                    out[f"{i} {name}"] = float(value)
    return out


def point_seed(block_seed: int, point: tuple[int, int, int]) -> int:
    """New prompts at every point. With one seed per block, a server had already seen most of the
    prompts of the previous point, and vLLM's prefix cache skipped reading them."""
    return 100 * block_seed + ALL_POINTS.index(point)


def reused_share(engine: dict[str, float]) -> float:
    """The part of all prompt tokens that came from a server's own prefix cache."""
    total = sum(v for k, v in engine.items() if "prompt_tokens_by_source_total" in k)
    hits = sum(v for k, v in engine.items()
               if "prompt_tokens_by_source_total" in k and "local_cache_hit" in k)  # fmt: skip
    return hits / total if total else 0.0


def moved_bytes(engine: dict[str, float]) -> float:
    return sum(v for k, v in engine.items() if "nixl_bytes_transferred_sum" in k)


def requests(prompt: int, output: int, users: int, seed: int) -> list[bench.Request]:
    n = users + max(4 * users, 256)  # the first ``users`` fill the batch and are not counted
    if prompt:
        return bench.requests_from(n, seed, prompt_tokens=prompt, output_tokens=output)[0]
    return bench.requests_from(n, seed, workload=WORKLOAD, max_model_len=8192)[0]


def run_setup(
    name: str, model: str, out: Path, points: tuple[tuple[int, int, int], ...], seed: int,
    engine: str | None = None,
) -> list[dict[str, Any]]:  # fmt: skip
    base = name.split("-", maxsplit=1)[0]
    env = {**LOG_ENV, **(DIRECT_ENV[base] if name.endswith("-direct") else {})}
    cmds = [
        c
        for doc in SETUPS[base]
        for c in serve.commands(doc, model, engine_bin=engine, base_env={})
    ]
    urls = [f"http://127.0.0.1:{c.argv[c.argv.index('--port') + 1]}" for c in cmds]
    targets = urls[1:] if base == "pd" else urls
    procs, logs, rows, stock = [], [], [], bench._one
    try:
        for i, c in enumerate(cmds):
            logs.append((out / f"{name}.{i}.log").open("wb"))
            cmd = dataclasses.replace(c, argv=with_ucx_params(c.argv), env={**c.env, **env})
            procs.append(bench._start(cmd, logs[-1]))
        for u, p in zip(urls, procs, strict=True):
            bench.wait_ready(u, p, 600)
        if base == "pd":
            bench._one = functools.partial(pd_one, urls[0])
        # Not recorded: compiles kernels and fills allocators at the largest batch.
        bench.measure(targets, model, bench.requests_from(2 * SLOTS, seed + 1, prompt_tokens=512,
                      output_tokens=32)[0], SLOTS, seed=seed + 1)  # fmt: skip
        for prompt, output, users in points:
            at = point_seed(seed, (prompt, output, users))
            reqs = requests(prompt, output, users, at)
            before = counters(urls)
            res = bench.measure(targets, model, reqs, users, seed=at)
            after = counters(urls)
            res["ended_unix"] = time.time()
            res["engine"] = {k: after[k] - before.get(k, 0.0) for k in after}
            if reused_share(res["engine"]) > 0.01:
                raise bench.BenchError(f"{name}: prompts came from the prefix cache")
            if base == "pd" and not moved_bytes(res["engine"]):
                raise bench.BenchError("prefill/decode ran, but NIXL reports no KV bytes moved")
            path = out / f"{name}-p{prompt}-o{output}-c{users}.json"
            path.write_text(json.dumps(bench.finite(res)) + "\n", "utf-8")
            rows.append({"setup": name, "prompt": prompt, "output": output, "users": users,
                         **res["summary"]})  # fmt: skip
            print(json.dumps(bench.finite(rows[-1])), flush=True)
    finally:
        bench._one = stock
        bench._stop(procs)
        for f in logs:
            f.close()
    return rows


def schedule(block: int) -> list[tuple[str, tuple[tuple[int, int, int], ...]]]:
    """Each setup and its points, in running order. Points start at a different one per block."""
    main = [(name, POINTS[2 * block :] + POINTS[: 2 * block]) for name in ORDERS[block]]
    extra = [(name, EXTRA_POINTS) for name in EXTRA]
    first = extra[::-1] if block % 2 else []
    return [*first, *main, *([] if first else extra), (CONTROL, CONTROL_POINTS)]


def run_block(block: int, model: str, out: Path, engine: str | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for name, points in schedule(block):
        rows += run_setup(name, model, out, points, 2801 + block, engine)
        (out / "rows.json").write_text(json.dumps(bench.finite(rows), indent=1) + "\n", "utf-8")


def run_direct_check(model: str, out: Path, engine: str | None = None) -> None:
    """What the slower default route costs: TP with each NCCL route, then direct prefill/decode."""
    out.mkdir(parents=True, exist_ok=True)
    low, high = POINTS[0], POINTS[3]
    errors = []
    for name, points in (("tp2", (high,)), ("tp2-direct", (high,)), ("pd-direct", (low, high))):
        try:
            run_setup(name, model, out, points, 2811, engine)
        except (bench.BenchError, OSError) as e:  # the other setups still count
            errors.append(f"{name}: {e}")
            print(f"FAILED {errors[-1]}", flush=True)
    if errors:
        raise bench.BenchError("; ".join(errors))


if __name__ == "__main__":
    run_block(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), *sys.argv[4:5])
