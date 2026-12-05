"""Q3-GPU cluster simulator (``docs/headroom-test.md`` §13).

N instances, each a continuous-batching engine (chunked prefill, decode batch cap) stepped by the
Rust cost model. Two-tier prefix cache per instance, keyed by 512-token block hashes:

- GPU tier: LRU (vLLM v1's prefix cache), sized to the KV capacity left by running requests.
  Blocks evicted from it are offloaded to the CPU tier.
- CPU tier: ARC (baseline) or GDSF (Lamport) over host DRAM. A CPU hit is restored over PCIe
  (``bytes / pcie_bw``) before the request's prefill starts.

Arms differ only in routing, admission and the CPU-tier policy (§13 table).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
from collections import deque
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from kvcache import ARCCache, LRUCache
from lamport.policies.gdsf import GDSFCache
from lamport.reference.costmodel import Plan, State

BLOCK = 512
Arm = Literal["baseline", "lamport", "lamport-prefix"]


@dataclass
class Req:
    rid: int
    arrival: float
    prompt: int
    output: int
    blocks: list[Hashable]
    prefilled: int = 0
    generated: int = 0
    ready: float = 0.0  # prefill may start (after any CPU restore)
    first_token: float | None = None
    finish: float | None = None
    rejected: bool = False
    gpu_hit_blocks: int = 0
    cpu_hit_blocks: int = 0


def load_trace(path: Path, limit: int) -> list[Req]:
    """Mooncake JSONL (with hash_ids) or Azure CSV (no prefix data: unique blocks)."""
    reqs: list[Req] = []
    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= limit:
                    break
                d = json.loads(line)
                reqs.append(
                    Req(
                        i,
                        d["timestamp"] / 1e3,
                        d["input_length"],
                        max(1, d["output_length"]),
                        list(d["hash_ids"]),
                    )
                )
    else:
        import csv
        from datetime import datetime

        with open(path, encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f)):
                if i >= limit:
                    break
                p = int(row["ContextTokens"])
                ts = datetime.fromisoformat(row["TIMESTAMP"][:26]).timestamp()
                blocks = [("u", i, j) for j in range(-(-p // BLOCK))]
                reqs.append(Req(i, ts, p, max(1, int(row["GeneratedTokens"])), blocks))
    t0 = min(r.arrival for r in reqs)
    for r in reqs:
        r.arrival -= t0
    return reqs


@dataclass
class Instance:
    idx: int
    total_blocks: int
    gpu: LRUCache
    cpu: Any
    clock: float = 0.0
    queue: deque[Req] = field(default_factory=deque)  # admitted, waiting for prefill
    running: list[Req] = field(default_factory=list)
    running_blocks: int = 0

    def outstanding(self) -> int:
        return len(self.queue) + len(self.running)

    def busy(self) -> bool:
        return bool(self.queue or self.running)


@dataclass
class Setup:
    """Per-instance physics, derived once from the model and machine."""

    cycle: Callable[[State], float]  # step time for a state
    kv_bytes_per_token: float
    gpu_kv_blocks: int
    cpu_kv_blocks: int
    pcie_bytes_per_s: float
    saving: Callable[[int], float]  # GDSF saving per hit at a block position, seconds
    unloaded_ttft: Callable[[int], float]  # prefill time of a prompt alone, seconds
    tpot_target: float = 0.050
    ttft_slowdown: float = 3.0  # §13.1: TTFT <= 3 x unloaded TTFT + 0.5 s
    ttft_floor: float = 0.5
    max_batch: int = 256
    prefill_budget: int = 2048


def _rendezvous(key: Hashable, n: int) -> list[int]:
    """Instances ordered by rendezvous (highest-random-weight) hash of ``key``."""

    def w(i: int) -> int:
        return int.from_bytes(hashlib.blake2b(f"{key}|{i}".encode(), digest_size=8).digest(), "big")

    return sorted(range(n), key=w, reverse=True)


def simulate(
    trace: list[Req],
    n: int,
    setup: Setup,
    arm: Arm,
    seed: int = 0,
    cpu: Literal["arc", "gdsf"] | None = None,
) -> dict[str, Any]:
    """``cpu`` overrides the arm's CPU-tier policy (diagnostics only; ``None`` keeps the
    pre-registered pairing: GDSF for the Lamport arms, ARC for the baseline)."""
    rng = random.Random(seed)
    reqs = [dataclasses.replace(r, blocks=list(r.blocks)) for r in trace]
    lam = arm in ("lamport", "lamport-prefix")
    use_gdsf = lam if cpu is None else cpu == "gdsf"
    cpu_policy = (lambda c: GDSFCache(c, setup.saving)) if use_gdsf else ARCCache
    insts = [
        Instance(
            i, setup.gpu_kv_blocks, LRUCache(setup.gpu_kv_blocks), cpu_policy(setup.cpu_kv_blocks)
        )
        for i in range(n)
    ]
    pending = deque(sorted(reqs, key=lambda r: r.arrival))
    block_bytes = BLOCK * setup.kv_bytes_per_token
    restored_bytes = 0.0
    position: dict[Hashable, int] = {}  # block -> prefix position (first seen), for GDSF
    for r in reqs:
        for j, b in enumerate(r.blocks):
            position.setdefault(b, j)

    def blocks_of(tokens: int) -> int:
        return -(-tokens // BLOCK)

    def predicted_tpot(inst: Instance, extra: Req | None) -> float:
        ctx = [r.prompt + r.generated for r in inst.running]
        if extra is not None:
            ctx.append(extra.prompt)
        if not ctx:
            return 0.0
        return setup.cycle(State(contexts=np.array(ctx, dtype=np.float64)))

    def cached_prefix(inst: Instance, r: Req) -> int:
        n_hit = 0
        for b in r.blocks:
            if b in inst.gpu or b in inst.cpu:
                n_hit += 1
            else:
                break
        return n_hit

    def route(r: Req) -> Instance | None:
        if arm == "baseline":
            return min(insts, key=lambda x: (x.outstanding(), x.idx))
        if arm == "lamport-prefix":
            # Exploratory (not pre-registered): longest cached prefix among instances within the
            # load bound, ties by load; then the SLO filter.
            avg = sum(x.outstanding() for x in insts) / n
            bound = 1.25 * avg + 1
            ranked = sorted(
                insts,
                key=lambda x: (x.outstanding() > bound, -cached_prefix(x, r), x.outstanding()),
            )
            for x in ranked:
                if predicted_tpot(x, r) <= setup.tpot_target:
                    return x
            return None
        avg = sum(x.outstanding() for x in insts) / n
        order = _rendezvous(r.blocks[0] if r.blocks else r.rid, n)
        cands = [insts[order[0]], insts[rng.randrange(n)]]
        bound = (1.25 * avg) + 1
        cands.sort(
            key=lambda x: (x.outstanding() > bound, x is not insts[order[0]], x.outstanding())
        )
        for x in cands + sorted(insts, key=lambda x: x.outstanding()):
            if predicted_tpot(x, r) <= setup.tpot_target:
                return x
        return None  # SLO filter: no instance has headroom

    def offload(inst: Instance, keys: list[Hashable]) -> None:
        for k in keys:
            inst.cpu.insert(k, position.get(k, 0))

    def admit(inst: Instance, r: Req, now: float) -> None:
        nonlocal restored_bytes
        gpu = cpu = 0
        for b in r.blocks:
            if inst.gpu.hit(b):
                gpu += 1
            elif b in inst.cpu:
                inst.cpu.hit(b)
                cpu += 1
            else:
                break
        cached = min((gpu + cpu) * BLOCK, max(r.prompt - 1, 0))
        r.gpu_hit_blocks, r.cpu_hit_blocks = gpu, cpu
        r.prefilled = cached
        restore = cpu * block_bytes / setup.pcie_bytes_per_s
        restored_bytes += cpu * block_bytes
        r.ready = now + restore
        inst.queue.append(r)
        inst.running_blocks += blocks_of(r.prompt + r.output)
        shrink(inst)

    def shrink(inst: Instance) -> None:
        cap = max(inst.total_blocks - inst.running_blocks, 0)
        inst.gpu.capacity = cap
        evicted = []
        while len(inst.gpu) > cap:
            evicted.append(inst.gpu._d.popitem(last=False)[0])
        offload(inst, evicted)

    def fits(inst: Instance, r: Req) -> bool:
        return (
            inst.running_blocks + blocks_of(r.prompt + r.output) <= inst.total_blocks
            and inst.outstanding() < setup.max_batch
        )

    waiting: list[deque[Req]] = [deque() for _ in range(n)]  # routed, not yet admitted (FIFO)

    def step(inst: Instance) -> None:
        now = inst.clock
        while waiting[inst.idx] and fits(inst, waiting[inst.idx][0]):
            admit(inst, waiting[inst.idx].popleft(), now)
        head = next((r for r in inst.queue if r.ready <= now), None)
        chunk = 0
        if head is not None:
            chunk = min(setup.prefill_budget, head.prompt - head.prefilled)
        ctx = [float(r.prompt + r.generated) for r in inst.running]
        if not ctx and chunk == 0:
            # Only restores in flight: jump to the earliest ready time.
            inst.clock = min((r.ready for r in inst.queue), default=now)
            return
        state = State(
            contexts=np.array(ctx or [1.0]),
            prefill_tokens=chunk,
            prefill_context=head.prefilled if head else 0,
        )
        dt = setup.cycle(state)
        t = now + dt
        inst.clock = t
        for r in list(inst.running):
            r.generated += 1
            if r.generated >= r.output:
                r.finish = t
                inst.running.remove(r)
                inst.running_blocks -= blocks_of(r.prompt + r.output)
        if head is not None:
            head.prefilled += chunk
            if head.prefilled >= head.prompt:
                inst.queue.remove(head)
                head.first_token = t
                head.generated = 1
                evicted: list[Hashable] = []
                for j, b in enumerate(head.blocks):
                    evicted += inst.gpu.insert(b, j)
                    inst.cpu.remove(b)  # now on GPU
                offload(inst, evicted)
                if head.generated >= head.output:
                    head.finish = t
                    inst.running_blocks -= blocks_of(head.prompt + head.output)
                else:
                    inst.running.append(head)
        shrink(inst)

    while pending or any(x.busy() or waiting[x.idx] for x in insts):
        busy = [x for x in insts if x.busy() or waiting[x.idx]]
        t_next = pending[0].arrival if pending else float("inf")
        x = min(busy, key=lambda i: i.clock) if busy else None
        if x is None or t_next <= x.clock:
            r = pending.popleft()
            for i in insts:
                if not (i.busy() or waiting[i.idx]):
                    i.clock = max(i.clock, r.arrival)
            target = route(r)
            if target is None:
                r.rejected = True
                continue
            waiting[target.idx].append(r)
            continue
        step(x)

    done = [r for r in reqs if r.finish is not None and r.first_token is not None]
    makespan = max((r.finish for r in done), default=0.0) or 1.0
    tpot = {r.rid: (r.finish - r.first_token) / max(r.output - 1, 1) for r in done}  # type: ignore[operator]
    ttft = {r.rid: r.first_token - r.arrival for r in done}  # type: ignore[operator]

    def ttft_ok(r: Req) -> bool:
        slo = setup.ttft_slowdown * setup.unloaded_ttft(r.prompt) + setup.ttft_floor
        return ttft[r.rid] <= slo

    good = [r for r in done if tpot[r.rid] <= setup.tpot_target and ttft_ok(r)]
    tp = np.array(list(tpot.values())) if tpot else np.zeros(1)
    tt = np.array(list(ttft.values())) if ttft else np.zeros(1)
    hit_g = sum(r.gpu_hit_blocks for r in reqs)
    hit_c = sum(r.cpu_hit_blocks for r in reqs)
    total_blocks = sum(len(r.blocks) for r in reqs) or 1
    return {
        "completed": len(done),
        "rejected": sum(r.rejected for r in reqs),
        "goodput_tok_s": sum(r.output for r in good) / makespan,
        "attainment": len(good) / len(reqs),
        "tpot_attainment": sum(tpot[r.rid] <= setup.tpot_target for r in done) / len(reqs),
        "ttft_attainment": sum(ttft_ok(r) for r in done) / len(reqs),
        "tpot_p50_ms": float(np.percentile(tp, 50) * 1e3),
        "tpot_p99_ms": float(np.percentile(tp, 99) * 1e3),
        "ttft_p50_s": float(np.percentile(tt, 50)),
        "ttft_p99_s": float(np.percentile(tt, 99)),
        "gpu_hit_rate": hit_g / total_blocks,
        "cpu_hit_rate": hit_c / total_blocks,
        "restored_gb": restored_bytes / 1e9,
        "makespan_s": makespan,
    }


def plan_for(cm: Any) -> Plan:
    """vLLM-realisable plan for one H100: everything in HBM (engine mode)."""
    fast = cm.mv.tier_order[0]
    return Plan(default_placement={fast: 1.0}, placement={"kv": {fast: 1.0}})
