"""The outer solve over a deployment graph (decision 0018, step 6).

A graph has machine **pools** (a count of one machine type), **units** that each serve every
request (prefill, decode, an encoder, a drafter), each unit's **configurations** on each pool
(devices per instance and the requests/s one instance serves), **edges** (bytes one unit sends
another per request) and **links** (a pool-to-pool capacity in bytes/s, shared by every edge
crossing it). The solve picks integer machine counts per configuration:

- the highest rate, then the fewest devices, then the lowest cost; or
- with ``target_requests_per_s``, the lowest cost serving that rate, then the fewest devices.

A configuration can **pin** an edge's traffic to one configuration of the receiving unit
(``"to": [{"edge": e, "config": k}]``), when its rate was worked out for that receiver: a
prefill instance's hand-off depends on the decode instance's size and pool. A pin may carry
its own ``bytes_per_request`` (the hand-off's size in the sender's KV format).

A configuration can also run other units in the same instances (``"colocated": [u, ...]``):
it serves whole requests, colocated prefill and decode say, and the traffic between those units
stays inside it.

Ties go to pool, unit and configuration order, and the answer is the same on every solver
path. Graphs with more than ``exact_pools`` pools (default 5), or pinning traffic to more than
``exact_targets`` configurations (default 6), solve exactly only the pools or targets their LP
relaxation uses most; the solution names them in ``pools_limited_to`` and
``targets_limited_to``.

The solve itself is in Rust (``lamport_core::graph``); this module builds graphs and reads
solutions.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from lamport import _core

if TYPE_CHECKING:
    from lamport.disagg import HeteroSizer

# Rates within this relative band are equal when choosing between graphs (the LP's rate
# carries the solver's rounding).
RATE_TIE = 1e-9


def solve(
    graph: dict[str, Any],
    *,
    target_requests_per_s: float | None = None,
    exact_pools: int | None = None,
    exact_targets: int | None = None,
) -> dict[str, Any] | None:
    """Solve ``graph`` (``pools``, ``units``, ``configs``, ``edges``, ``links``, keyed as in
    ``lamport_core::graph::Graph``). Returns the solution (``requests_per_s``, ``devices``,
    ``cost``, ``chosen``, ``flows``, ``pools_limited_to``, ``targets_limited_to``), or None if
    no deployment serves it."""
    out = _core.solve_graph(json.dumps(graph), target_requests_per_s, exact_pools, exact_targets)
    return None if out is None else json.loads(out)


def pair_graph(hs: HeteroSizer, p: int, d: int) -> dict[str, Any] | None:
    """``HeteroSizer``'s pairing as a graph: one prefill machine and one decode machine, prefill
    instances of ``p`` devices and decode instances of ``d``, the KV crossing the link. Each
    (``p``, ``d``) pair is its own graph, since the prefill rate depends on the decode size.
    None if either pool has no layout that meets the targets."""
    dec = hs.decode.decode_pool(d)
    pre = hs.prefill.prefill_pool(p, d) if dec is not None else None
    if dec is None or pre is None:
        return None
    return {
        "pools": [
            {"machines": 1, "devices_per_machine": hs.prefill.n},
            {"machines": 1, "devices_per_machine": hs.decode.n},
        ],
        "units": 2,
        "configs": [
            {"unit": 0, "pool": 0, "devices": p, "rate": pre.rate},
            {"unit": 1, "pool": 1, "devices": d, "rate": dec.rate},
        ],
        "edges": [{"from": 0, "to": 1, "bytes_per_request": hs.kv_bytes_per_request()}],
        "links": [{"from_pool": 0, "to_pool": 1, "capacity_bytes_per_s": hs.link_capacity_for()}],
    }


def hetero_graph(hs: HeteroSizer) -> dict[str, Any] | None:
    """``HeteroSizer``'s pairing as one graph: a decode configuration per decode size, and a
    prefill configuration per (prefill size, decode size) pair, pinned to that decode size's
    configuration. None if no pair meets the targets."""
    configs: list[dict[str, Any]] = []
    decode: dict[int, int] = {}
    for d in hs.decode.sizes():
        if (dec := hs.decode.decode_pool(d)) is not None:
            decode[d] = len(configs)
            configs.append({"unit": 1, "pool": 1, "devices": d, "rate": dec.rate})
    for p in hs.prefill.sizes():
        for d, k in decode.items():
            if (pre := hs.prefill.prefill_pool(p, d)) is not None:
                configs.append({"unit": 0, "pool": 0, "devices": p, "rate": pre.rate,
                                "to": [{"edge": 0, "config": k}]})  # fmt: skip
    if not any(c["unit"] == 0 for c in configs):
        return None
    return {
        "pools": [
            {"machines": 1, "devices_per_machine": hs.prefill.n},
            {"machines": 1, "devices_per_machine": hs.decode.n},
        ],
        "units": 2,
        "configs": configs,
        "edges": [{"from": 0, "to": 1, "bytes_per_request": hs.kv_bytes_per_request()}],
        "links": [{"from_pool": 0, "to_pool": 1, "capacity_bytes_per_s": hs.link_capacity_for()}],
    }


def best_pair(hs: HeteroSizer) -> dict[str, Any] | None:
    """The best paired layout by the outer solve, chosen as ``HeteroSizer.run`` chooses: the
    most requests/s, then the fewest devices in use, then the first pair in size order.

    The solve takes whole machines; instances in use are the ones its rate needs, as
    ``HeteroSizer.paired`` counts them. Returns ``{"prefill_devices", "decode_devices",
    "requests_per_s", "instances", "devices_used", "link_bound"}``."""
    best: dict[str, Any] | None = None
    for p in hs.prefill.sizes():
        for d in hs.decode.sizes():
            g = pair_graph(hs, p, d)
            sol = None if g is None else solve(g)
            if g is None or sol is None or sol["requests_per_s"] <= 0:
                continue
            rate = sol["requests_per_s"]
            inst, pools_rate = {}, math.inf
            for role, c in zip(("prefill", "decode"), g["configs"], strict=True):
                most = g["pools"][c["pool"]]["devices_per_machine"] // c["devices"]
                inst[role] = min(most, math.ceil(rate / c["rate"] * (1 - 1e-12)))
                pools_rate = min(pools_rate, most * c["rate"])
            got = {
                "prefill_devices": p,
                "decode_devices": d,
                "requests_per_s": rate,
                "instances": inst,
                "devices_used": inst["prefill"] * p + inst["decode"] * d,
                "link_bound": rate < pools_rate * (1 - RATE_TIE),
            }
            if best is None or _better(got, best):
                best = got
    return best


def _better(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ra, rb = float(a["requests_per_s"]), float(b["requests_per_s"])
    if abs(ra - rb) > RATE_TIE * max(ra, rb):
        return ra > rb
    return int(a["devices_used"]) < int(b["devices_used"])
