"""How fast can one GPU read the other's memory on this machine, and by which route?

Two processes, as in prefill/decode: one holds the data, the other reads it with NIXL. Each
read is one 1,024-token Qwen3-4B prompt: 144 MiB in 576 separate pieces, as vLLM sends it. No
model and no server. Every variant gets its own pair of processes, one pair at a time.
"""

from __future__ import annotations

import ctypes
import json
import multiprocessing as mp
import os
import statistics
import sys
import time
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

PIECES, PIECE = 576, 256 * 1024
COPIES = 4  # reads in flight at once in the burst
# UCX does not read another GPU's memory directly unless it finds NVLink ("cuda-ipc get zcopy
# disabled as no nvlinks detected"); without it, data goes through shared host memory. The L40S
# has no NVLink. This turns direct reads on (uct/cuda/cuda_ipc/cuda_ipc_iface.c).
DIRECT = {"UCX_CUDA_IPC_ENABLE_GET_ZCOPY": "on"}

# name: (device, each process sees only its own GPU, environment)
VARIANTS: dict[str, tuple[str, bool, dict[str, str]]] = {
    "default": ("cuda", True, {}),
    "direct reads on": ("cuda", True, DIRECT),
    "direct reads on, both GPUs visible": ("cuda", False, DIRECT),
    "default again": ("cuda", True, {}),
    "host memory to host memory": ("cpu", True, {}),
}


class IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


def pattern(device: str, copies: int) -> tuple[Any, int]:
    """``copies`` buffers of known bytes, and their address. Pieces are every other 256 KiB."""
    shape = (copies, 2 * PIECES, PIECE)
    size = copies * 2 * PIECES * PIECE
    if device == "cpu":
        import numpy as np

        a = np.resize(np.arange(251, dtype=np.uint8), size).reshape(shape)
        return a, a.ctypes.data
    import torch

    row = torch.arange(251, dtype=torch.uint8, device=device)
    t = row.repeat(size // 251 + 1)[:size].clone().reshape(shape)
    return t, t.data_ptr()


def descs(base: int, gpu: int, copy: int, whole: bool) -> list[tuple[int, int, int]]:
    start = base + copy * 2 * PIECES * PIECE
    if whole:
        return [(start, PIECES * PIECE, gpu)]
    return [(start + 2 * i * PIECE, PIECE, gpu) for i in range(PIECES)]


def side(role: str, device: str, gpu: int, pipe: Connection, log: str) -> None:
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    try:
        _side(role, device, gpu, pipe)
    except Exception as e:
        pipe.send({"error": f"{type(e).__name__}: {e}"[:300]})


def _side(role: str, device: str, gpu: int, pipe: Connection) -> None:
    from nixl._api import nixl_agent, nixl_agent_config

    kind, where = ("DRAM", "cpu") if device == "cpu" else ("VRAM", f"cuda:{gpu}")
    if device != "cpu":
        import torch

        torch.cuda.set_device(gpu)
    mem, base = pattern(where, COPIES)
    agent = nixl_agent(role, nixl_agent_config(backends=[]))
    agent.create_backend("UCX", {"num_threads": "4", "ucx_error_handling_mode": "none"})
    agent.register_memory([(base, COPIES * 2 * PIECES * PIECE, gpu, "")], kind)
    cuda = None if device == "cpu" else ctypes.CDLL("libcuda.so.1")
    handle = IpcHandle()
    if role == "holder":
        got = cuda.cuIpcGetMemHandle(ctypes.byref(handle), ctypes.c_uint64(base)) if cuda else None
        pipe.send({"meta": agent.get_agent_metadata(), "base": base, "gpu": gpu, "ipc_get": got,
                   "ipc": bytes(handle)})  # fmt: skip
        pipe.recv()
        return

    other = pipe.recv()
    if "error" in other:
        pipe.send(other)
        return
    out: dict[str, Any] = {"cuda_ipc_get": other["ipc_get"]}  # 0 is success
    if cuda:
        address, handle = ctypes.c_uint64(), IpcHandle.from_buffer_copy(other["ipc"])
        out["cuda_ipc_open"] = cuda.cuIpcOpenMemHandle_v2(ctypes.byref(address), handle, 0)
        if out["cuda_ipc_open"] == 0:
            cuda.cuIpcCloseMemHandle(address)
    peer = agent.add_remote_agent(other["meta"])
    peer = peer.decode() if isinstance(peer, bytes) else peer

    def read(copies: int, whole: bool) -> tuple[float, float]:
        """Seconds to start the reads, and to finish them."""
        handles = [
            agent.initialize_xfer(
                "READ",
                agent.get_xfer_descs(descs(base, gpu, c, whole), kind),
                agent.get_xfer_descs(descs(other["base"], other["gpu"], c, whole), kind),
                peer,
            )
            for c in range(copies)
        ]
        t0 = time.perf_counter()
        states = [agent.transfer(h) for h in handles]
        posted = time.perf_counter() - t0
        while "PROC" in states:
            if time.perf_counter() - t0 > 15:
                raise TimeoutError("a read took more than 15 s")
            time.sleep(0.0002)
            states = [agent.check_xfer_state(h) for h in handles]
        total = time.perf_counter() - t0
        if set(states) != {"DONE"}:
            raise RuntimeError(f"read ended in {states}")
        for h in handles:
            agent.release_xfer_handle(h)
        return posted, total

    expected = mem[:, ::2].copy() if device == "cpu" else mem[:, ::2].clone()
    mem[:] = 255
    read(COPIES, whole=False)
    if device != "cpu":
        torch.cuda.synchronize()
    out["bytes_correct"] = bool((mem[:, ::2] == expected).all())
    size = PIECES * PIECE
    for name, copies, whole in (("pieces", 1, False), ("whole", 1, True), ("burst", COPIES, False)):
        reps = [read(copies, whole) for _ in range(13)][3:]
        total = statistics.median(t for _, t in reps)
        out[name] = {"start_ms": round(1e3 * statistics.median(p for p, _ in reps), 2),
                     "total_ms": round(1e3 * total, 2),
                     "gb_per_s": round(copies * size / total / 1e9, 2)}  # fmt: skip
    pipe.send(out)


def pair(name: str, out: Path, limit: float = 60) -> dict[str, Any]:
    device, own, env = VARIANTS[name]
    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe()
    c, d = ctx.Pipe()
    saved = dict(os.environ)
    procs = []
    try:
        for i, (role, pipe) in enumerate((("holder", a), ("reader", c))):
            os.environ.update({"UCX_PROTO_INFO": "y", **env})
            if own:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(i)
            log = str(out / f"{name.replace(' ', '-').replace(',', '')}.{role}.log")
            gpu = 0 if own or device == "cpu" else i
            procs.append(ctx.Process(target=side, args=(role, device, gpu, pipe, log)))
            procs[-1].start()
        if not b.poll(limit):
            return {"error": f"the holder was not ready in {limit:.0f} s"}
        d.send(b.recv())
        if not d.poll(limit):
            return {"error": f"no result in {limit:.0f} s"}
        result: dict[str, Any] = d.recv()
        b.send("done")
        return result
    except (EOFError, OSError) as e:
        return {"error": f"a process died: {type(e).__name__}"}
    finally:
        os.environ.clear()
        os.environ.update(saved)
        for p in procs:
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join()


def plain_copies(pipe: Connection) -> None:
    """PyTorch in one process: what the hardware does without NIXL."""
    try:
        import torch

        n = 1 << 30
        a = torch.ones(n, dtype=torch.uint8, device="cuda:0")
        b = torch.empty(n, dtype=torch.uint8, device="cuda:1")
        host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        out: dict[str, Any] = {"peer_access": torch.cuda.can_device_access_peer(0, 1)}
        for name, dst, src in (("gpu0_to_gpu1", b, a), ("gpu0_to_host", host, a),
                               ("host_to_gpu1", b, host)):  # fmt: skip
            times = []
            for _ in range(6):
                t0 = time.perf_counter()
                dst.copy_(src)
                torch.cuda.synchronize(0)
                torch.cuda.synchronize(1)
                times.append(time.perf_counter() - t0)
            out[f"{name}_gb_per_s"] = round(n / statistics.median(times[1:]) / 1e9, 2)
        pipe.send(out)
    except Exception as e:
        pipe.send({"error": f"{type(e).__name__}: {e}"[:300]})


# Tensor parallelism adds up one [tokens, 2560] BF16 array per all-reduce. vLLM uses its own
# direct method up to a size limit and NCCL above it: 128 tokens is a decode step, 2,048 and
# 8,192 are prompt batches.
NCCL = {
    "NCCL default": {},
    "NCCL direct forced": {"NCCL_P2P_LEVEL": "SYS"},
    "NCCL direct off": {"NCCL_P2P_DISABLE": "1"},
}


def all_reduce(rank: int, backend: str, store: str, pipe: Connection) -> None:
    try:
        import torch
        import torch.distributed as dist

        device = "cpu"
        if backend == "nccl":
            torch.cuda.set_device(rank)
            device = f"cuda:{rank}"
        dist.init_process_group(backend, init_method=f"file://{store}", rank=rank, world_size=2)
        out: dict[str, Any] = {}
        for tokens in (128, 2048, 8192):
            x = torch.ones(tokens, 2560, dtype=torch.bfloat16, device=device)
            times = []
            for _ in range(40):
                x.fill_(1)
                if backend == "nccl":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                dist.all_reduce(x)
                if backend == "nccl":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            if not bool((x == 2).all()):
                raise RuntimeError("all-reduce returned a wrong sum")
            s = statistics.median(times[10:])
            out[f"{tokens}_tokens"] = {"ms": round(1e3 * s, 3),
                                       "gb_per_s": round(x.numel() * 2 / s / 1e9, 2)}  # fmt: skip
        pipe.send(out)
        dist.destroy_process_group()
    except Exception as e:
        pipe.send({"error": f"{type(e).__name__}: {e}"[:300]})


def nccl(name: str, out: Path, backend: str = "nccl", limit: float = 60) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    ours, theirs = ctx.Pipe()
    stem = str((out / name.replace(" ", "-")).resolve())
    saved = dict(os.environ)
    log = {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_FILE": f"{stem}.%p.log"}
    os.environ.update({**log, **NCCL[name]})
    procs = [ctx.Process(target=all_reduce, args=(r, backend, f"{stem}.store", theirs))
             for r in range(2)]  # fmt: skip
    try:
        for p in procs:
            p.start()
        result: dict[str, Any] = {"error": f"no result in {limit:.0f} s"}
        if ours.poll(limit):
            result = ours.recv()
        text = "".join(
            f.read_text("utf-8", "replace") for f in out.glob(f"{Path(stem).name}.*.log")
        )
        result["routes"] = sorted({w for w in ("via P2P", "via SHM", "via NET") if w in text})
        return result
    finally:
        os.environ.clear()
        os.environ.update(saved)
        for p in procs:
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join()


def run(out: Path, names: list[str] | None = None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    if names is None:
        ctx = mp.get_context("spawn")
        ours, theirs = ctx.Pipe()
        p = ctx.Process(target=plain_copies, args=(theirs,))
        p.start()
        results["PyTorch, one process"] = ours.recv() if ours.poll(60) else {"error": "60 s limit"}
        p.join(5)
        if p.is_alive():
            p.kill()
        for name in NCCL:
            results[name] = nccl(name, out)
        print(json.dumps(results), flush=True)
    for name in names or VARIANTS:
        results[name] = pair(name, out)
        print(json.dumps({name: results[name]}), flush=True)
        (out / "copy.json").write_text(json.dumps(results, indent=1) + "\n", "utf-8")
    return results


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:] or None)
