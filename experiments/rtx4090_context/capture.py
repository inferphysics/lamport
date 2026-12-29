#!/usr/bin/env python3
"""Measure synchronized multi-sequence decode in the pinned llama.cpp CUDA image.

    python3 capture.py --model MODEL.gguf --plan plan.json > blocks.jsonl 2> native.log

The C ABI is revision-specific. Use only the matching linux/amd64 image.
One process loads the model once, one new context per measurement.
"""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

REVISION = "0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9"
KV = {"bf16": 30, "f16": 1}
I32, U, F, B = ct.c_int32, ct.c_uint32, ct.c_float, ct.c_bool
P, S, Z = ct.c_void_p, ct.c_char_p, ct.c_size_t
PI = ct.POINTER(I32)


def fields(t, names):
    return [(name, t) for name in names.split()]


# include/llama.h. P is also used for callbacks and other opaque pointers.
class ModelParams(ct.Structure):
    _fields_ = (
        fields(P, "devices tensor_buft_overrides")
        + fields(I32, "n_gpu_layers split_mode load_mode lazy_mode main_gpu")
        + fields(P, "tensor_split progress_callback progress_callback_user_data kv_overrides")
        + fields(B, "vocab_only check_tensors use_extra_bufts no_host no_alloc load_mtp")
    )


class ContextParams(ct.Structure):
    _fields_ = (
        fields(U, "n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq")
        + fields(
            I32,
            "n_threads n_threads_batch ctx_type rope_scaling_type "
            "pooling_type attention_type flash_attn_type",
        )
        + fields(
            F,
            "rope_freq_base rope_freq_scale yarn_ext_factor "
            "yarn_attn_factor yarn_beta_fast yarn_beta_slow",
        )
        + fields(U, "yarn_orig_ctx")
        + fields(P, "cb_eval cb_eval_user_data")
        + fields(I32, "type_k type_v")
        + fields(Z, "moe_cache_size")
        + fields(F, "moe_cache_cpu_share")
        + fields(P, "abort_callback abort_callback_data")
        + fields(B, "embeddings offload_kqv no_perf op_offload swa_full kv_unified")
        + fields(P, "samplers")
        + fields(Z, "n_samplers")
        + fields(P, "ctx_other")
    )


class Batch(ct.Structure):
    _fields_ = [
        ("n_tokens", I32),
        ("token", PI),
        ("embd", ct.POINTER(F)),
        ("pos", PI),
        ("n_seq_id", PI),
        ("seq_id", ct.POINTER(PI)),
        ("logits", ct.POINTER(ct.c_int8)),
    ]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def library(directory, name):
    for suffix in (".so", ".so.1", ".so.0"):
        path = directory / ("lib" + name + suffix)
        if path.is_file():
            return ct.CDLL(str(path.resolve()), mode=ct.RTLD_GLOBAL)
    raise FileNotFoundError(f"lib{name}.so missing in {directory}")


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result


def libraries(directory):
    require(sys.platform == "linux" and platform.machine() == "x86_64", "requires linux/amd64")
    require(
        tuple(map(ct.sizeof, (P, ModelParams, ContextParams, Batch))) == (8, 80, 176, 56),
        "unsupported ctypes ABI",
    )
    # The pinned server image keeps its versioned shared objects adjacent in /app.
    base = library(directory, "ggml-base")
    g = library(directory, "ggml")
    g.base_library = base
    bind(g, "ggml_backend_load_all_from_path", None, S)
    bind(g, "ggml_backend_dev_count", Z)
    bind(g, "ggml_backend_dev_get", P, Z)
    bind(g, "ggml_backend_dev_type", I32, P)
    bind(g, "ggml_backend_dev_name", S, P)
    bind(g, "ggml_backend_dev_description", S, P)
    bind(g, "ggml_backend_dev_memory", None, P, ct.POINTER(Z), ct.POINTER(Z))
    g.ggml_backend_load_all_from_path(os.fsencode(directory.resolve()))
    a = library(directory, "llama")
    bind(a, "llama_backend_init", None)
    bind(a, "llama_backend_free", None)
    bind(a, "llama_supports_gpu_offload", B)
    bind(a, "llama_print_system_info", S)
    bind(a, "llama_model_default_params", ModelParams)
    bind(a, "llama_context_default_params", ContextParams)
    bind(a, "llama_model_load_from_file", P, S, ModelParams)
    bind(a, "llama_model_free", None, P)
    bind(a, "llama_model_get_vocab", P, P)
    bind(a, "llama_vocab_n_tokens", I32, P)
    bind(a, "llama_vocab_get_attr", I32, P, I32)
    bind(a, "llama_model_desc", I32, P, P, Z)
    bind(a, "llama_model_meta_val_str", I32, P, S, P, Z)
    for name in ("n_ctx_train", "n_layer", "n_head_kv", "n_embd"):
        bind(a, "llama_model_" + name, I32, P)
    for name in ("n_params", "size"):
        bind(a, "llama_model_" + name, ct.c_uint64, P)
    bind(a, "llama_init_from_model", P, P, ContextParams)
    bind(a, "llama_free", None, P)
    for name in ("n_ctx", "n_ctx_seq", "n_batch", "n_ubatch", "n_seq_max"):
        bind(a, "llama_" + name, U, P)
    bind(a, "llama_n_threads", I32, P)
    bind(a, "llama_n_threads_batch", I32, P)
    bind(a, "llama_get_memory", P, P)
    bind(a, "llama_memory_clear", None, P, B)
    bind(a, "llama_memory_seq_pos_min", I32, P, I32)
    bind(a, "llama_memory_seq_pos_max", I32, P, I32)
    bind(a, "llama_decode", I32, P, Batch)
    bind(a, "llama_synchronize", None, P)
    bind(a, "llama_get_logits_ith", ct.POINTER(F), P, I32)
    return g, a


def cuda_device(g):
    devices = [g.ggml_backend_dev_get(i) for i in range(g.ggml_backend_dev_count())]
    gpu = [d for d in devices if g.ggml_backend_dev_type(d) == 1]
    require(len(gpu) == 1, f"expected one GPU, got {len(gpu)}")
    d = gpu[0]
    name = g.ggml_backend_dev_name(d).decode()
    description = g.ggml_backend_dev_description(d).decode()
    require(name == "CUDA0" and "4090" in description, f"unexpected GPU: {name} {description}")
    free, total = Z(), Z()
    g.ggml_backend_dev_memory(d, ct.byref(free), ct.byref(total))
    return d, {
        "name": name,
        "description": description,
        "free_bytes": free.value,
        "total_bytes": total.value,
    }


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_plan(plan):
    require(isinstance(plan, dict), "plan must be an object")
    cells = plan.get("cells")
    require(isinstance(cells, list) and cells, "cells must be a nonempty array")
    settings = {"steps": 64, "repeats": 5, "warmup": 8, "seed": 42}
    for key, default in settings.items():
        x = plan.get(key, default)
        require(type(x) is int and x >= (1 if key in ("steps", "repeats") else 0), f"invalid {key}")
        settings[key] = x
    keys = []
    for cell in cells:
        require(isinstance(cell, dict), "invalid cell")
        b, c = cell.get("batch"), cell.get("context")
        require(type(b) is int and 1 <= b <= 512, "invalid batch")
        require(type(c) is int and c >= 0, "invalid context")
        require((b, c) not in keys, "duplicate cell")
        keys.append((b, c))
    needed = max(settings["warmup"], max(c for b, c in keys) + settings["steps"])
    capacity = plan.get("capacity", (needed + 255) // 256 * 256)
    require(
        type(capacity) is int and needed <= capacity <= 2**32 // 512 - 1 and capacity % 256 == 0,
        "capacity must be a multiple of 256 covering each prompt and all steps",
    )
    return dict(cells=[{"batch": b, "context": c} for b, c in keys], capacity=capacity, **settings)


def schedule(plan):
    rng = random.Random(plan["seed"])
    for repeat in range(plan["repeats"]):
        order = plan["cells"].copy()
        rng.shuffle(order)
        for cell in order:
            yield dict(repeat=repeat, **cell)


def make_batch(batch, start, span, rng, pool, *, logits):
    """Sequence-major, one owner per token. ctypes holds the arrays through sync."""
    n = batch * span
    owners = [ct.pointer(I32(i)) for i in range(batch)]
    rows = (PI * n)(*(p for p in owners for _ in range(span)))
    tokens = (I32 * n)(*rng.choices(pool, k=n))
    positions = (I32 * n)(*(list(range(start, start + span)) * batch))
    counts = (I32 * n)(*([1] * n))
    outputs = (ct.c_int8 * n)(*(([0] * (span - 1) + [int(logits)]) * batch))
    return Batch(n, tokens, None, positions, counts, rows, outputs)


def check_kv(a, mem, batch, length):
    expected = (0 if length else -1, length - 1)
    for i in range(batch):
        actual = (a.llama_memory_seq_pos_min(mem, i), a.llama_memory_seq_pos_max(mem, i))
        require(actual == expected, f"seq {i} KV range {actual}, expected {expected}")


def measure(a, ctx, plan, cell, pool):
    b, c = cell["batch"], cell["context"]
    seed = f"{plan['seed']}/{cell['repeat']}/{b}/{c}"
    rng = random.Random(seed)
    mem = a.llama_get_memory(ctx)
    require(mem, "missing KV memory")
    decode, sync = a.llama_decode, a.llama_synchronize
    for i in range(plan["warmup"]):
        data = make_batch(b, i, 1, rng, pool, logits=True)
        rc = decode(ctx, data)
        require(rc == 0, f"warmup {i}: llama_decode returned {rc}")
        sync(ctx)
    if plan["warmup"]:
        check_kv(a, mem, b, plan["warmup"])
        a.llama_memory_clear(mem, True)
    check_kv(a, mem, b, 0)
    span = min(a.llama_n_ubatch(ctx), a.llama_n_batch(ctx)) // b
    require(span >= 1, "configured microbatch is too small")
    for start in range(0, c, span):
        width = min(span, c - start)
        data = make_batch(b, start, width, rng, pool, logits=start + width == c)
        rc = decode(ctx, data)
        require(rc == 0, f"prefill {start}: llama_decode returned {rc}")
        sync(ctx)
    check_kv(a, mem, b, c)
    inputs = [make_batch(b, c + i, 1, rng, pool, logits=True) for i in range(plan["steps"])]
    sync(ctx)
    start_ns = time.perf_counter_ns()
    for data in inputs:
        rc = decode(ctx, data)
        if rc != 0:
            raise RuntimeError(f"decode pos {data.pos[0]}: llama_decode returned {rc}")
        sync(ctx)
    elapsed_ns = time.perf_counter_ns() - start_ns
    require(elapsed_ns > 0, "nonpositive elapsed time")
    check_kv(a, mem, b, c + len(inputs))
    for i in range(b):
        logits = a.llama_get_logits_ith(ctx, i)
        require(
            logits and math.isfinite(logits[pool[0]]) and math.isfinite(logits[pool[-1]]),
            f"missing or nonfinite final logits for seq {i}",
        )
    return dict(
        kind="block",
        **cell,
        steps=len(inputs),
        elapsed_ns=elapsed_ns,
        kv_last_pos=c + len(inputs) - 1,
        checked_logits_rows=b,
    )


def run_block(a, model, plan, cell, pool, *, kv):
    b, capacity = cell["batch"], plan["capacity"]
    p = a.llama_context_default_params()
    require(
        (p.n_ctx, p.n_batch, p.n_ubatch, p.n_seq_max, p.type_k, p.type_v)
        == (512, 2048, 512, 1, 1, 1),
        "unexpected context defaults, verify pinned image",
    )
    p.n_ctx, p.n_seq_max = capacity * b, b
    p.n_threads = p.n_threads_batch = 2
    p.n_outputs_max, p.n_outputs_max_per_seq = b, 1
    p.flash_attn_type = 1
    p.type_k = p.type_v = KV[kv]
    p.offload_kqv, p.kv_unified, p.no_perf = True, False, True
    ctx = a.llama_init_from_model(model, p)
    require(ctx, "context initialization failed")
    try:
        actual = {
            k: getattr(a, "llama_" + k)(ctx)
            for k in (
                "n_ctx",
                "n_ctx_seq",
                "n_seq_max",
                "n_batch",
                "n_ubatch",
                "n_threads",
                "n_threads_batch",
            )
        }
        require(
            (actual["n_ctx"], actual["n_ctx_seq"], actual["n_seq_max"])
            == (capacity * b, capacity, b),
            f"unexpected context geometry: {actual}",
        )
        return dict(**measure(a, ctx, plan, cell, pool), **actual)
    finally:
        a.llama_free(ctx)


def inspect_model(a, model):
    meta = {}
    buf = ct.create_string_buffer(512)
    for name in ("general.architecture", "general.name", "general.file_type"):
        size = a.llama_model_meta_val_str(model, name.encode(), buf, len(buf))
        require(0 <= size < len(buf), f"cannot read {name}")
        meta[name] = buf.value.decode()
    require(
        meta["general.architecture"] == "qwen3" and meta["general.file_type"] == "32",
        f"expected BF16 Qwen3: {meta}",
    )
    require(0 < a.llama_model_desc(model, buf, len(buf)) < len(buf), "missing model description")
    meta["description"] = buf.value.decode()
    for name in ("n_ctx_train", "n_layer", "n_head_kv", "n_embd", "n_params", "size"):
        meta[name] = getattr(a, "llama_model_" + name)(model)
    vocab = a.llama_model_get_vocab(model)
    require(vocab, "missing vocabulary")
    meta["vocab_size"] = a.llama_vocab_n_tokens(vocab)
    pool = [
        t
        for t in range(1024, min(meta["vocab_size"], 12288))
        if a.llama_vocab_get_attr(vocab, t) & 4
    ]
    require(len(pool) >= 1024, "not enough normal vocabulary tokens")
    meta["normal_token_pool_size"] = len(pool)
    return meta, pool


def emit(row):
    print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


def capture(args):
    plan = parse_plan(json.loads(args.plan.read_bytes()))
    model_hash = digest(args.model)
    g, a = libraries(args.lib_dir)
    a.llama_backend_init()
    try:
        require(a.llama_supports_gpu_offload(), "GPU offload unavailable")
        dev, gpu = cuda_device(g)
        devices = (P * 2)(dev, None)
        p = a.llama_model_default_params()
        require(p.n_gpu_layers == -1 and p.split_mode == 1, "unexpected model defaults")
        p.devices = ct.cast(devices, P)
        p.n_gpu_layers, p.split_mode, p.main_gpu = 99, 0, 0
        model = a.llama_model_load_from_file(os.fsencode(args.model), p)
        require(model, "model load failed")
        try:
            info, pool = inspect_model(a, model)
            require(plan["capacity"] <= info["n_ctx_train"], "capacity exceeds trained context")
            emit(
                {
                    "kind": "metadata",
                    "plan": plan,
                    "plan_sha256": digest(args.plan),
                    "model": args.model.name,
                    "model_sha256": model_hash,
                    "model_info": info,
                    "gpu": gpu,
                    "kv": args.kv,
                    "gpu_layers_requested": 99,
                    "flash_attn_requested": True,
                    "kv_unified": False,
                    "threads": 2,
                    "timer": "perf_counter_ns",
                    "sync_each_step": True,
                    "python": platform.python_version(),
                    "library_abi_revision": REVISION,
                    "system_info": a.llama_print_system_info().decode(),
                }
            )
            for cell in schedule(plan):
                print(f"Beginning {cell}", file=sys.stderr, flush=True)
                emit(run_block(a, model, plan, cell, pool, kv=args.kv))
        finally:
            a.llama_model_free(model)
    finally:
        a.llama_backend_free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--kv", choices=KV, default="bf16")
    parser.add_argument("--lib-dir", type=Path, default=Path("/app"))
    args = parser.parse_args()
    # Keep native progress output out of JSONL even if a backend writes to stdout.
    output = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = os.fdopen(output, "w", encoding="utf-8")
    capture(args)


if __name__ == "__main__":
    main()
