"""Run one complete block on Metal. See PROTOCOL.md for order and endpoints."""

import argparse
import platform
import re
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
from growth_design import (
    BLOCKS,
    GRID,
    STEPS,
    STRIDE,
    WARM,
    fingerprint,
    inputs,
    live,
    order,
    save,
    utc,
    verify_weights,
)
from mlx.utils import tree_flatten
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.utils import load_model


def status():
    def output(*cmd):
        return subprocess.check_output(cmd, text=True, timeout=20)

    pct = re.search(r"free percentage:\s*(\d+)%", output("/usr/bin/memory_pressure", "-Q"))
    swap = dict(re.findall(r"^(Swapins|Swapouts):\s*(\d+)\.", output("/usr/bin/vm_stat"), re.M))
    assert pct and len(swap) == 2
    return {"free_pct": int(pct[1]), **{k: int(v) for k, v in swap.items()}}


def capacity(cache, batch, offset):
    assert len(cache) == 28
    size = cache[0].keys.shape[2]
    for item in cache:
        assert type(item) is KVCache and item.offset == offset and item.step == STRIDE
        for data in (item.keys, item.values):
            assert data.shape == (batch, 8, size, 128) and data.dtype == mx.bfloat16
    return size


def reserve(cache):
    # Only in R. Same axis and right-side zeros as KVCache.update_and_fetch.
    buffers = []
    for item in cache:
        for name in ("keys", "values"):
            data = getattr(item, name)
            extra = mx.zeros((*data.shape[:2], STRIDE, data.shape[3]), dtype=data.dtype)
            larger = mx.concatenate([data, extra], axis=2)
            setattr(item, name, larger)
            buffers.append(larger)
    mx.eval(*buffers)


def greedy(logits):
    token = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
    mx.eval(token)
    return token


def prepare(model, rows, n):
    cache = make_prompt_cache(model)
    # Project just the final prefill position with Qwen3's tied vocabulary head.
    hidden = model.model(mx.array(rows, dtype=mx.int32), cache=cache)
    token = greedy(model.model.embed_tokens.as_linear(hidden[:, -1:, :]))
    del hidden
    for _ in range(n):
        token = greedy(model(token, cache=cache))
    return token, cache


def measure(model, block, batch, t, arm):
    rows = inputs(block, batch, t, arm)
    offset = live(t, arm)
    token, cache = prepare(model, rows, WARM)
    initial = capacity(cache, batch, offset)
    assert initial == t
    if arm == "R":
        reserve(cache)
    before = capacity(cache, batch, offset)
    assert before == t + STRIDE * (arm == "R")
    ns = []
    selected = [token]
    for _ in range(STEPS):
        start = perf_counter_ns()
        token = greedy(model(token, cache=cache))
        end = perf_counter_ns()
        ns.append(end - start)
        selected.append(token)
    after = capacity(cache, batch, offset + STEPS)
    assert after == t + STRIDE * (arm != "W") and min(ns) > 0
    assert all(a.shape == (batch, 1) for a in selected)
    return {
        "batch": batch,
        "boundary": t,
        "arm": arm,
        "live": offset,
        "capacity": [initial, before, after],
        "prompt_sha256": fingerprint(rows),
        "tokens_sha256": fingerprint([a.tolist() for a in selected]),
        "ns": ns,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=GRID)
    p.add_argument("block", type=int, choices=range(BLOCKS))
    p.add_argument("--weights", required=True, type=Path)
    args = p.parse_args()
    target = Path(args.split) / f"block-{args.block:02d}.json"
    if target.exists() or not __debug__:
        raise RuntimeError("Need a new block and assertions enabled.")
    before = status()
    if before["free_pct"] < 30:
        raise SystemExit(70)
    assert mx.metal.is_available() and mx.default_device() == mx.gpu
    assert mx.__version__ == "0.32.5"
    host = {
        "gpu": mx.device_info(mx.gpu)["device_name"],
        "python": platform.python_version(),
        "os": platform.mac_ver()[0],
        **{k: version(k) for k in ("mlx", "mlx-metal", "mlx-lm", "transformers", "numpy")},
    }
    assert host["gpu"] == "Apple M5 Ultra" and host["mlx-lm"] == "0.32.3.dev12+g4cfc64784"
    start = utc()
    weights = verify_weights(args.weights)
    # Limit cached free MLX allocations to 2 GiB. Active buffers remain separate.
    mx.set_cache_limit(2 << 30)
    model, config = load_model(args.weights, lazy=False, strict=True, trust_remote_code=False)
    model.eval()
    assert config["tie_word_embeddings"] and config["model_type"] == "qwen3"
    assert {a.dtype for _, a in tree_flatten(model.parameters())} == {mx.bfloat16}
    prepare(model, [list(range(500, 628))], 16)
    timing_start = utc()
    rows = [measure(model, args.block, *cell) for cell in order(args.split, args.block)]
    end = utc()
    save(
        target,
        {
            "split": args.split,
            "block": args.block,
            "host": host,
            "model_sha256": weights,
            "start": start,
            "measuring": timing_start,
            "end": end,
            "pre": before,
            "post": status(),
            "peak_bytes": mx.get_peak_memory(),
            "cells": rows,
        },
    )


if __name__ == "__main__":
    main()
