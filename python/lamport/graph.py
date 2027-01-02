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
solutions. ``GraphSizer`` builds one from a graph file (``pd --deployment-graph``): machine
pools, the links between them, and what each pool may run.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from lamport import _core, disagg, machine, public, robust, simulate, sizing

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


def _at_load(hs: disagg.HeteroSizer, d: int, lay: disagg.Layout,
             sizes: Sequence[int]) -> tuple[dict[str, Any], list[dict[str, Any]]]:  # fmt: skip
    """A decode configuration of ``d`` devices at ``lay``'s load per decode instance and over
    the link, and a prefill configuration per prefill size in ``sizes`` rated at it (#319);
    the prefill configurations still need their ``to``."""
    total = lay.requests_per_s
    per = total / lay.instances["decode"]
    load = (None if hs.link_capacity is None
            else min(1.0, total * hs.kv_bytes_per_request() / hs.link_capacity))  # fmt: skip
    dec = {"unit": 1, "pool": 1, "devices": d, "rate": per}
    pre = []
    for p in sizes:
        r = hs.prefill_rate(p, d, per, total)
        if r is not None and r > 0:
            c: dict[str, Any] = {"unit": 0, "pool": 0, "devices": p, "rate": r}
            if load is not None:
                c["link_load"] = load
            pre.append(c)
    return dec, pre


def _two_pools(hs: disagg.HeteroSizer, configs: list[dict[str, Any]]) -> dict[str, Any]:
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


def pair_graph(hs: disagg.HeteroSizer, p: int, d: int) -> dict[str, Any] | None:
    """``HeteroSizer``'s pairing as a graph: one prefill machine and one decode machine, prefill
    instances of ``p`` devices and decode instances of ``d``, the KV crossing the link, both
    rated at the pairing's loads (#319). None if the pair has no layout that meets the
    targets."""
    lay = hs.paired(p, d)
    if lay is None or lay.requests_per_s <= 0:
        return None
    dec, pre = _at_load(hs, d, lay, [p])
    if not pre:
        return None
    return _two_pools(hs, [{**pre[0], "to": [{"edge": 0, "config": 1}]}, dec])


def hetero_graph(hs: disagg.HeteroSizer) -> dict[str, Any] | None:
    """``HeteroSizer``'s pairing as one graph: per decode size, a decode configuration at the
    load of its best pairing, and a prefill configuration per prefill size rated at that load
    and pinned to it (#319). None if no pair meets the targets."""
    configs: list[dict[str, Any]] = []
    sizes = hs.prefill.sizes()
    for d in hs.decode.sizes():
        lays = [x for p in sizes if (x := hs.paired(p, d)) is not None and x.requests_per_s > 0]
        if not lays:
            continue
        best = max(lays, key=lambda x: (x.requests_per_s, -x.devices_used))
        dec, pre = _at_load(hs, d, best, sizes)
        k = len(configs)
        configs.append(dec)
        configs += [{**c, "to": [{"edge": 0, "config": k}]} for c in pre]
    if not any(c["unit"] == 0 for c in configs):
        return None
    return _two_pools(hs, configs)


def best_pair(hs: disagg.HeteroSizer) -> dict[str, Any] | None:
    """The best paired layout by the outer solve, chosen as ``HeteroSizer.run`` chooses: the
    most requests/s, then the fewest devices in use, then the first pair in size order.

    The solve takes whole machines; instances in use are the ones its rate needs at each
    configuration's load. Returns ``{"prefill_devices", "decode_devices", "requests_per_s",
    "instances", "devices_used", "link_bound"}``; ``link_bound`` compares with the pools'
    own rates, as ``HeteroSizer.paired`` does."""
    best: dict[str, Any] | None = None
    for p in hs.prefill.sizes():
        for d in hs.decode.sizes():
            g = pair_graph(hs, p, d)
            sol = None if g is None else solve(g)
            if g is None or sol is None or sol["requests_per_s"] <= 0:
                continue
            rate = sol["requests_per_s"]
            inst = {}
            for role, c in zip(("prefill", "decode"), g["configs"], strict=True):
                most = g["pools"][c["pool"]]["devices_per_machine"] // c["devices"]
                inst[role] = min(most, math.ceil(rate / c["rate"] * (1 - 1e-12)))
            pre, dec = hs.prefill.prefill_pool(p, d), hs.decode.decode_pool(d)
            assert pre is not None and dec is not None
            pools_rate = min(hs.prefill.n // p * pre.rate, hs.decode.n // d * dec.rate)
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


# --- Graph files (``pd --deployment-graph``) ------------------------------------------------

SCHEMA = "deployment-graph-v1"
# What a pool may run: prefill or decode instances (handing off over links), colocated
# instances, or prefill and decode inside one machine (``pd``'s two layouts on one machine).
KINDS = ("prefill", "decode", "colocated", "disaggregated")
_FORMATS = {"weights": "weight_format", "kv": "kv_format", "experts": "expert_format",
            "state": "state_format"}  # fmt: skip


@dataclass(frozen=True)
class PoolSpec:
    """A graph file's pool: up to ``count`` machines of one file."""

    id: str
    machine: Path
    count: int
    serves: tuple[str, ...]
    prices: Path | None = None
    calibration: str | None = None
    calibration_note: str | None = None  # a public calibration's measured accuracy
    formats: Mapping[str, str] | None = None  # overrides of the command's formats
    limited: bool = True  # ``count`` is what can be had (a record's ``available``)
    engines: tuple[str, ...] = ()  # engines its machines run (launch settings in records)
    prefix_cache_tier: str | None = None  # a lower tier extending the prefix cache (#337)


@dataclass(frozen=True)
class LinkSpec:
    """A graph file's link between two pools (or a pool's machines): the whole link's bytes/s
    in each direction, each device's share during a hand-off, and the connector. Without
    ``bytes_per_s`` the link is the machines' own lanes, ``device_bytes_per_s`` per device: it
    carries that times the devices on the smaller side of the machines in use."""

    between: tuple[str, str]
    bytes_per_s: float | None
    device_bytes_per_s: float
    latency_s: float
    handoff: disagg.Handoff


def _fields(
    obj: Any, where: str, required: tuple[str, ...], optional: tuple[str, ...]
) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"{where}: expected a mapping")
    if missing := [k for k in required if k not in obj]:
        raise ValueError(f"{where}: missing {', '.join(missing)}")
    if extra := sorted(set(obj) - set(required) - set(optional)):
        raise ValueError(f"{where}: unknown field {', '.join(extra)}")
    return obj


def _quantity(v: Any, where: str) -> float:
    x = _core.parse_quantity("bytes_per_s", str(v))
    if not (math.isfinite(x) and x > 0):
        raise ValueError(f"{where} must be a positive bandwidth")
    return x


def _number(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not (math.isfinite(v) and v >= 0):
        raise ValueError(f"{where} must be a number >= 0")
    return float(v)


ENGINES = ("vllm", "sglang")  # engines Lamport writes launch settings for


def _pool_spec(i: int, raw: Any, base: Path) -> PoolSpec:
    where = f"pools[{i}]"
    raw = _fields(raw, where, ("id", "machine", "count"),
                  ("serves", "prices", "calibration", "formats", "engines",
                   "prefix_cache_tier"))  # fmt: skip
    pid, count = raw["id"], raw["count"]
    if not isinstance(pid, str) or not pid:
        raise ValueError(f"{where}.id must be a name")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"{where}.count must be a whole number of machines >= 1")
    serves = raw.get("serves", list(KINDS))
    if not (isinstance(serves, list) and serves and set(serves) <= set(KINDS)
            and len(set(serves)) == len(serves)):  # fmt: skip
        raise ValueError(f"{where}.serves must list some of {', '.join(KINDS)}, each once")
    path = Path(os.path.normpath(base / str(raw["machine"])))
    if not path.is_file():
        raise ValueError(f"{where}.machine: no file {path}")
    prices = (
        None if raw.get("prices") is None else Path(os.path.normpath(base / str(raw["prices"])))
    )
    if prices is not None and not prices.is_file():
        raise ValueError(f"{where}.prices: no file {prices}")
    cal, note = raw.get("calibration"), None
    if cal is not None:
        if public.is_public(str(cal)):
            r = public.resolve(str(cal), machine.load(path).data["name"])
            cal, note = str(r.path), r.describe()
        else:
            cal = os.path.normpath(base / str(cal))
    formats = _fields(raw.get("formats", {}), f"{where}.formats", (), tuple(_FORMATS))
    engines = raw.get("engines", [])
    if not (isinstance(engines, list) and set(engines) <= set(ENGINES)
            and len(set(engines)) == len(engines)):  # fmt: skip
        raise ValueError(f"{where}.engines must list some of {', '.join(ENGINES)}, each once")
    tier = raw.get("prefix_cache_tier")
    if tier is not None and (not isinstance(tier, str) or not tier):
        raise ValueError(f"{where}.prefix_cache_tier must name a tier of the pool's machine")
    return PoolSpec(pid, path, count, tuple(k for k in KINDS if k in serves), prices, cal,
                    note, {_FORMATS[k]: str(v) for k, v in formats.items()},
                    engines=tuple(engines), prefix_cache_tier=tier)  # fmt: skip


def _link_spec(i: int, raw: Any, ids: list[str]) -> LinkSpec:
    where = f"links[{i}]"
    optional = ("bytes_per_s", "latency_us", "overhead_us", "relayout", "layerwise")
    raw = _fields(raw, where, ("between", "device_bytes_per_s"), optional)
    between = raw["between"]
    if not (isinstance(between, list) and len(between) == 2 and set(between) <= set(ids)):
        raise ValueError(f"{where}.between must name two pools (or one twice)")
    for flag in ("relayout", "layerwise"):
        if not isinstance(raw.get(flag, False), bool):
            raise ValueError(f"{where}.{flag} must be true or false")
    handoff = disagg.Handoff(_number(raw.get("overhead_us", 0.0), f"{where}.overhead_us") * 1e-6,
                             raw.get("relayout", False), raw.get("layerwise", False))  # fmt: skip
    return LinkSpec((between[0], between[1]),
                    None if raw.get("bytes_per_s") is None
                    else _quantity(raw["bytes_per_s"], f"{where}.bytes_per_s"),
                    _quantity(raw["device_bytes_per_s"], f"{where}.device_bytes_per_s"),
                    _number(raw.get("latency_us", 10.0), f"{where}.latency_us") * 1e-6,
                    handoff)  # fmt: skip


def load(path: str | Path) -> tuple[list[PoolSpec], list[LinkSpec]]:
    """A ``deployment-graph-v1`` file's pools and links. Paths in it are relative to the file;
    ``calibration`` may also be ``public[:engine]``."""
    path = Path(path)
    raw = _fields(yaml.safe_load(path.read_text(encoding="utf-8")), str(path),
                  ("schema", "pools"), ("links",))  # fmt: skip
    if raw["schema"] != SCHEMA:
        raise ValueError(f"{path}: schema must be {SCHEMA}")
    if not isinstance(raw["pools"], list) or not raw["pools"]:
        raise ValueError(f"{path}: pools must list at least one pool")
    pools = [_pool_spec(i, p, path.parent) for i, p in enumerate(raw["pools"])]
    ids = [p.id for p in pools]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: pool ids must differ")
    links = [_link_spec(i, x, ids) for i, x in enumerate(raw.get("links") or [])]
    pairs = [frozenset(x.between) for x in links]
    if len(set(pairs)) != len(pairs):
        raise ValueError(f"{path}: one link per pair of pools")
    return pools, links


@dataclass(frozen=True)
class Option:
    """One configuration of the graph: what it runs, on which pool, and its instance."""

    kind: str  # prefill | decode | colocated | disaggregated
    pool: str
    devices: int
    rate: float
    detail: Any  # disagg.Pool, or disagg.Layout for a machine's own layout
    to: int | None = None  # prefill: the decode configuration it hands off to
    kv_bytes_per_request: float | None = None  # prefill: bytes per hand-off
    link_load: float | None = None  # prefill: the most of a given link's capacity its rate allows


# Re-solves at the machine counts a solution uses, at most (#319).
REFINE = 8


class GraphSizer:
    """Prefill, decode, colocated and in-machine layouts on every pool of a graph file, sized
    once per pool (each pool's ``Sizer``), and the outer solve over them.

    A prefill instance's rate depends on where its KV goes, so there is one prefill
    configuration per (prefill size, decode configuration) reached over a link, pinned to it,
    with that sender's KV bytes. Colocated instances, and prefill and decode inside one machine
    (that machine's best such layout), serve whole requests. Within one pool, prefill and
    decode on different machines need a link from the pool to itself.

    The link queues (#317, #319): a hand-off waits for the sending instance's lanes, the
    receiving instance's lanes and a given link capacity, so a pair's rates depend on how many
    instances share the load. Decode configurations therefore come per link at a load: for
    each pair of pools and decode size, ``HeteroSizer.paired`` at given machine counts fixes
    the load on each decode instance and over the link, and every prefill size is rated at
    those (``HeteroSizer.prefill_rate``), its configuration holding the link to that load.
    The first loads are at every machine of both pools; each solve then adds the loads at the
    machine counts it used, and re-solves until it adds none (at most ``REFINE`` times). A pair
    of pools whose solution uses every machine is exact on the first solve."""

    def __init__(self, path: str | Path, model: str | Path, workload: str | Path, *,
                 formats: dict[str, Any] | None = None, workers: int | None = None,
                 engines: tuple[str, ...] = (), **kwargs: Any) -> None:  # fmt: skip
        """``formats``: the command's; a pool's ``formats`` override them. ``workers``: plan
        searches run at once while sizing (default: the CPU count; 1 runs them in turn).
        ``engines``: launch settings in records for every pool without its own ``engines``.
        ``kwargs`` are ``Sizer``'s (targets, chunk, budget, max_model_len, speculative)."""
        self.path = Path(path)
        self.engines = tuple(engines)
        self.workers = workers or os.cpu_count() or 1
        self.pools, self.links = load(path)
        base = formats or {"weight_format": "bf16", "kv_format": "bf16"}
        if "prefix_cache_tier" in kwargs:
            raise ValueError("a deployment graph names its cache tiers per pool "
                             "(prefix_cache_tier in the graph file)")  # fmt: skip
        self.sizers = {
            p.id: disagg.Sizer(model, p.machine, workload, calibration=p.calibration,
                               formats={**base, **(p.formats or {})},
                               prefix_cache_tier=p.prefix_cache_tier, **kwargs)
            for p in self.pools
        }  # fmt: skip
        self._options: list[Option] | None = None
        self.fixed_costs: tuple[dict[str, float], str] | None = None
        self.pair_up()

    @classmethod
    def from_hetero(cls, hs: disagg.HeteroSizer, *, counts: Mapping[str, int],
                    prices: Mapping[str, str | Path] | None = None,
                    limited: Mapping[str, bool] | None = None) -> GraphSizer:  # fmt: skip
        """``HeteroSizer``'s two machines as a graph, on its own sizers: pool ``prefill`` (up to
        ``counts["prefill"]`` machines) runs prefill, or whole requests as that machine alone
        does; pool ``decode`` runs decode or whole requests. The KV crosses ``hs``'s link: its
        capacity if given, else its per-device rate on each machine in use. ``limited`` says
        which counts are availability limits (written to records)."""
        self = cls.__new__(cls)
        self.path = Path("<pd --decode-machine>")
        lim = limited or {}
        self.pools = [
            PoolSpec("prefill", Path(hs.prefill.machine_path), counts["prefill"],
                     ("prefill", "colocated", "disaggregated"),
                     None if prices is None else Path(prices["prefill"]),
                     hs.prefill.calibration, limited=lim.get("prefill", True)),
            PoolSpec("decode", Path(hs.decode.machine_path), counts["decode"],
                     ("decode", "colocated", "disaggregated"),
                     None if prices is None else Path(prices["decode"]),
                     hs.decode.calibration, limited=lim.get("decode", True)),
        ]  # fmt: skip
        self.links = [LinkSpec(("prefill", "decode"), hs.link_capacity, hs.link[1], hs.link[0],
                               hs.handoff)]  # fmt: skip
        self.sizers = {"prefill": hs.prefill_alone, "decode": hs.decode}
        self.workers = os.cpu_count() or 1
        self.engines = ()
        self._options = None
        self.fixed_costs = None
        self.pairs = {("prefill", "decode"): hs}
        return self

    def pair_up(self) -> None:
        """Pair the pools each link joins, prefill to decode, from ``sizers`` (again after
        replacing any of them)."""
        serves = {p.id: p.serves for p in self.pools}
        self.pairs: dict[tuple[str, str], disagg.HeteroSizer] = {}
        for x in self.links:
            for a, b in dict.fromkeys([x.between, x.between[::-1]]):
                if "prefill" in serves[a] and "decode" in serves[b]:
                    self.pairs[(a, b)] = disagg.HeteroSizer.from_sizers(
                        self.sizers[a], self.sizers[b], link=(x.latency_s, x.device_bytes_per_s),
                        link_capacity=None if x.bytes_per_s is None else self.capacity(x),
                        handoff=x.handoff)  # fmt: skip
        self._options = None

    def options(self) -> list[Option]:
        """Every configuration: per pool its colocated and in-machine layouts, then per link
        and load a decode configuration and the prefill configurations pinned to it. Seeding
        only appends, so a solution's indices stay valid."""
        if self._options is not None:
            return self._options
        self._search()
        self._options = [o for p in self.pools for o in self._own(p)]
        self._loads: set[tuple[str, str, int, int, int]] = set()
        self._decode_at: dict[tuple[str, int, float], int] = {}
        self._totals: dict[tuple[str, str], list[float]] = {x: [] for x in self.pairs}
        self._seed_every_machine()
        return self._options

    def _seed_every_machine(self) -> bool:
        """Loads at every machine of both pools of each pair (half each for a pool paired with
        itself), and at every machine of all the pools that hand off to the decode pool (a
        decode configuration is shared by every link into its pool); True if any is new."""
        counts = {p.id: p.count for p in self.pools}
        new = False
        for a, b in self.pairs:
            m = (counts[a], counts[b]) if a != b else (max(1, counts[a] // 2),) * 2
            new |= self._seed(a, b, m)
            into = sum(counts[x] for x, y in self.pairs if y == b and x != b)
            if a != b and into > m[0]:
                new |= self._seed(a, b, (into, m[1]))
        return new

    def _seed(self, a: str, b: str, machines: tuple[int, int],
              sizes: Sequence[int] | None = None) -> bool:  # fmt: skip
        """Loads for pair ``(a, b)`` at ``machines`` (prefill, decode copies): per decode size
        (``sizes``, default every one), the best paired layout there gives a load per decode
        instance, for a decode configuration on ``b`` capped at it (shared by every link into
        ``b``), and, if the link has a given capacity, a load on it. True if any configuration
        is new."""
        hs, sa, sb = self.pairs[(a, b)], self.sizers[a], self.sizers[b]
        new = False
        for d in sizes if sizes is not None else sb.sizes():
            if (a, b, *machines, d) in self._loads:
                continue
            self._loads.add((a, b, *machines, d))
            best: disagg.Layout | None = None
            for p in sa.sizes():
                lay = hs.paired(p, d, machines)
                if lay is not None and (best is None or (lay.requests_per_s, -lay.devices_used)
                                        > (best.requests_per_s, -best.devices_used)):  # fmt: skip
                    best = lay
            if best is None or best.requests_per_s <= 0:
                continue
            total = best.requests_per_s
            per = total / best.instances["decode"]
            if hs.link_capacity is not None and total not in self._totals[(a, b)]:
                self._totals[(a, b)].append(total)
                new = True
                for k in [k for (q, _, _), k in self._decode_at.items() if q == b]:
                    self._prefill_to(a, b, k, total)
            if (b, d, per) not in self._decode_at:
                dec = sb.decode_pool(d)
                assert dec is not None  # paired found a layout with it
                opts = self.options()
                k = len(opts)
                self._decode_at[(b, d, per)] = k
                opts.append(Option("decode", b, d, per, dec))
                new = True
                for x, y in self.pairs:
                    if y == b:
                        totals: list[float | None] = [*self._totals[(x, y)]] or [None]
                        for t in totals:
                            self._prefill_to(x, y, k, t)
        return new

    def _prefill_to(self, a: str, b: str, k: int, total: float | None) -> None:
        """Pair ``(a, b)``'s prefill configurations pinned to decode configuration ``k``, each
        size rated at ``k``'s load and ``total`` over the link (None: no given capacity)."""
        opts, hs = self.options(), self.pairs[(a, b)]
        t, bytes_ = opts[k], hs.kv_bytes_per_request()
        # Without a given capacity the link has no shared queue: any total rates alike.
        over = total if total is not None else t.rate
        load = None if total is None else min(1.0, total * bytes_ / (hs.link_capacity or 1.0))
        for p in self.sizers[a].sizes():
            r = hs.prefill_rate(p, t.devices, t.rate, over)
            pre = hs.prefill.prefill_pool(p, t.devices)
            if r is not None and r > 0 and pre is not None:
                opts.append(Option("prefill", a, p, r, pre, k, bytes_, link_load=load))

    def _refine(self, sol: dict[str, Any]) -> bool:
        """Add the loads at the machine counts ``sol`` runs: per decode pool and size, its
        decode machines and the prefill machines handing off to them, seeded over each link
        into it. True if any configuration is new."""
        opts = self.options()
        used: dict[tuple[str, int], list[int]] = {}
        senders: dict[tuple[str, int], set[str]] = {}
        for ch in sol["chosen"]:
            o = opts[ch["config"]]
            t = opts[o.to] if o.kind == "prefill" and o.to is not None else o
            if t.kind != "decode":
                continue
            got = used.setdefault((t.pool, t.devices), [0, 0])
            got[0 if o.kind == "prefill" else 1] += ch["machines"]
            if o.kind == "prefill":
                senders.setdefault((t.pool, t.devices), set()).add(o.pool)
        new = False
        for (b, d), (m_a, m_b) in sorted(used.items()):
            for a in sorted(senders.get((b, d), ())):
                if m_a > 0 and m_b > 0:
                    new |= self._seed(a, b, (m_a, m_b), sizes=[d])
        return new

    def _search(self) -> None:
        """Run every plan search the configurations need, ``workers`` at a time, into each
        pool's ``Sizer`` caches. The searches are independent and release the GIL; the
        configurations are then read from the caches in order, so the answer doesn't depend on
        ``workers``."""
        senders = {a for a, _ in self.pairs}
        jobs: list[Any] = []
        for p in self.pools:
            s = self.sizers[p.id]
            if {"decode", "colocated", "disaggregated"} & set(p.serves):
                jobs += [(s.decode_plan, d, b) for d in s.sizes() for b in s.batches()]
            if p.id in senders or "disaggregated" in p.serves:
                jobs += [(s.prefill_plan, d) for d in s.sizes()]
        if self.workers <= 1:
            for f, *args in jobs:
                f(*args)
            return
        with ThreadPoolExecutor(self.workers) as ex:
            for fut in [ex.submit(f, *args) for f, *args in jobs]:
                fut.result()

    def _own(self, p: PoolSpec) -> list[Option]:
        """A pool's configurations that need no link: colocated, and its machine's best
        in-machine layout. (Decode configurations come per link, ``_seed``.)"""
        s, out = self.sizers[p.id], []
        for d in s.sizes() if "colocated" in p.serves else []:
            if (lay := s.colocated(d)) is not None:
                out.append(Option("colocated", p.id, d, lay.pools["colocated"].rate, lay))
        if "disaggregated" in p.serves:
            _, dis = s.layouts()
            if best := max(dis, key=lambda x: x.requests_per_s, default=None):
                out.append(Option("disaggregated", p.id, s.n, best.requests_per_s, best))
        return out

    def graph(self, costs: Mapping[str, float] | None = None) -> dict[str, Any]:
        """The outer solve's input; ``costs`` per pool id (one machine's cost)."""
        idx = {p.id: i for i, p in enumerate(self.pools)}
        configs: list[dict[str, Any]] = []
        for o in self.options():
            c: dict[str, Any] = {
                "unit": 1 if o.kind == "decode" else 0,
                "pool": idx[o.pool],
                "devices": o.devices,
                "rate": o.rate,
            }
            if o.kind in ("colocated", "disaggregated"):
                c["colocated"] = [1]
            if o.to is not None:
                c["to"] = [{"edge": 0, "config": o.to, "bytes_per_request": o.kv_bytes_per_request}]
            if o.link_load is not None:
                c["link_load"] = o.link_load
            configs.append(c)
        links = []
        for x in self.links:
            for a, b in dict.fromkeys([x.between, x.between[::-1]]):
                link = {"from_pool": idx[a], "to_pool": idx[b],
                        "capacity_bytes_per_s": self.capacity(x)}  # fmt: skip
                if x.bytes_per_s is None:
                    link["lane_bytes_per_s"] = x.device_bytes_per_s
                links.append(link)
        sent = [o.kv_bytes_per_request or 0.0 for o in self.options()]
        return {
            "pools": [
                {
                    "machines": p.count,
                    "devices_per_machine": self.sizers[p.id].n,
                    "machine_cost": None if costs is None else costs[p.id],
                }
                for p in self.pools
            ],
            "units": 2,
            "configs": configs,
            "edges": [{"from": 0, "to": 1, "bytes_per_request": max(sent, default=0.0)}],
            "links": links,
        }

    def capacity(self, x: LinkSpec, chosen: list[dict[str, Any]] | None = None,
                 way: tuple[str, str] | None = None) -> float:  # fmt: skip
        """Link ``x``'s bytes/s from ``way[0]`` to ``way[1]``: as given, or for the machines'
        own lanes, the rate per device times the devices on the smaller side: the machines
        prefilling for the far pool's decode, and the decode machines they hand off to, in
        a solution's ``chosen`` (as the solve counts them); without one, every machine of
        the two pools."""
        if x.bytes_per_s is not None:
            return x.bytes_per_s
        a, b = way or x.between
        if chosen is None:
            ends = (next(p.count for p in self.pools if p.id == a),
                    next(p.count for p in self.pools if p.id == b))  # fmt: skip
        else:
            opts, send, recv = self.options(), 0, 0
            senders = [c for c in chosen if opts[c["config"]].kind == "prefill"
                       and opts[c["config"]].pool == a and opts[c["config"]].to is not None
                       and opts[opts[c["config"]].to or 0].pool == b]  # fmt: skip
            to = {opts[c["config"]].to for c in senders}
            send = sum(c["machines"] for c in senders)
            recv = sum(c["machines"] for c in chosen if c["config"] in to)
            ends = (send, recv)
        return x.device_bytes_per_s * min(ends[0] * self.sizers[a].n, ends[1] * self.sizers[b].n)

    def costs(self) -> tuple[dict[str, float], str]:
        """One machine's cost per pool, from its price file (or ``fixed_costs``), and the
        currency."""
        if self.fixed_costs is not None:
            return self.fixed_costs
        books = {}
        for p in self.pools:
            if p.prices is None:
                raise ValueError(f"--target-rps needs prices on every pool; {p.id} has none")
            books[p.id] = sizing.load_prices(p.prices)
        currencies = {b.currency for b in books.values()}
        if len(currencies) > 1:
            raise ValueError(f"the pools' prices are in different currencies "
                             f"({', '.join(sorted(currencies))})")  # fmt: skip
        costs = {k: sizing.machine_cost(self.sizers[k].m, b) for k, b in books.items()}
        return costs, currencies.pop()

    def solve(self, target_requests_per_s: float | None = None, *,
              exact: bool = False) -> dict[str, Any] | None:  # fmt: skip
        """The highest rate (or with a target, the lowest cost serving it) over the graph, as
        ``read`` describes it; None if no deployment serves it. ``exact`` lifts the limits on
        pools and pinned targets solved exactly (slower)."""
        got = self._solve(target_requests_per_s, exact)
        if got is None:
            return None
        sol, _, currency = got
        out = self.read(sol)
        if currency is not None:
            out["currency"] = currency
        return out

    def _solve(self, target: float | None, exact: bool,
               drop: Callable[[Option], bool] | None = None,
               ) -> tuple[dict[str, Any], dict[str, float] | None, str | None] | None:  # fmt: skip
        """The outer solve's raw solution, with the costs and currency it was priced at.
        ``drop``: configurations to leave out (and the prefill configurations handing off to
        them); the solution still indexes every configuration."""
        costs, currency = self.costs() if target is not None else (None, None)
        limit = 1 << 30 if exact else None
        self.options()
        self._seed_every_machine()  # the pools' counts may have changed since the last solve
        for _ in range(REFINE):
            sol = self._solve_once(costs, target, limit, drop)
            if sol is None or not self._refine(sol):
                break
        return None if sol is None else (sol, costs, currency)

    def _solve_once(self, costs: Mapping[str, float] | None, target: float | None,
                    limit: int | None, drop: Callable[[Option], bool] | None,
                    ) -> dict[str, Any] | None:  # fmt: skip
        """One outer solve over the current configurations, without ``drop``'s (#322); the
        solution indexes every configuration."""
        g = self.graph(costs)
        keep = self._kept(drop) if drop is not None else None
        if keep is not None:
            new = {k: i for i, k in enumerate(keep)}
            configs = []
            for k in keep:
                c = dict(g["configs"][k])
                if "to" in c:
                    c["to"] = [{**t, "config": new[t["config"]]} for t in c["to"]]
                configs.append(c)
            g = {**g, "configs": configs}
        sol = solve(g, target_requests_per_s=target, exact_pools=limit,
                    exact_targets=limit)  # fmt: skip
        if sol is not None and keep is not None:
            sol["chosen"] = [{**c, "config": keep[c["config"]]} for c in sol["chosen"]]
            if sol["targets_limited_to"] is not None:
                sol["targets_limited_to"] = [keep[k] for k in sol["targets_limited_to"]]
        return sol

    def _kept(self, drop: Callable[[Option], bool]) -> list[int]:
        """Configurations left after ``drop``, with any prefill handing off to a dropped one."""
        opts = self.options()
        out = {k for k, o in enumerate(opts) if not drop(o)}
        out = {k for k in out if opts[k].to is None or opts[k].to in out}
        return sorted(out)

    def deployment(self, target_requests_per_s: float | None = None, *,
                   exact: bool = False) -> dict[str, Any] | None:  # fmt: skip
        """The ``deployment-v2`` record (kind ``graph``) of ``solve``'s answer: a pool per graph
        pool in use (its machines in use, the file's count as ``available``), a role per
        configuration chosen (two for prefill and decode inside one machine), each filling
        whole machines in configuration order, and a KV link from each prefill role to the
        decode role it hands off to. Links over one graph link share it as a ``fabric``.
        Roles on pools with engines (``engines_for``) carry launch settings, one launch per
        machine (#321); other roles are plan-only. None if no deployment serves the target."""
        got = self._solve(target_requests_per_s, exact)
        if got is None:
            return None
        sol, costs, currency = got
        return _Record(self, costs, currency).build(sol)

    def engines_for(self, pool: str) -> tuple[str, ...]:
        """Engines a pool's machines run: its own, else the command's."""
        spec = next(p for p in self.pools if p.id == pool)
        return spec.engines or self.engines

    def raw(self, target_requests_per_s: float | None = None, *, exact: bool = False,
            drop: Callable[[Option], bool] | None = None) -> dict[str, Any] | None:  # fmt: skip
        """The outer solve's raw solution (``instances``' input), or None. ``drop``:
        configurations to leave out, as in a re-solve without a link (#322)."""
        got = self._solve(target_requests_per_s, exact, drop)
        return None if got is None else got[0]

    def hand_off(self, o: Option) -> tuple[str, str] | None:
        """The pools a prefill configuration's KV crosses between, or None (no link)."""
        return None if o.to is None else (o.pool, self.options()[o.to].pool)

    def instances(self, sol: dict[str, Any],
                  rate: float | None = None) -> list[simulate.Instance]:  # fmt: skip
        """A raw solution's simulator instances (decision 0018, step 7): every instance it
        runs, each on its own pool's cost model. A prefill instance hands its KV to its
        configuration's decode instances over a queued link (its pool pair's per-device
        rate at each end, and the graph link's ``bytes_per_s`` as a fabric shared by every
        prefill configuration crossing it that way); prefill and decode inside one machine
        hand off within that machine, by delay, as ``pd --simulate`` does. Routing picks the
        instance that would drain its outstanding work soonest at its rated speed."""
        opts = self.options()
        if not hasattr(self, "_steps"):
            self._steps: dict[str, simulate.StepTime] = {}
        for p in self.pools:
            self._steps.setdefault(p.id, simulate.cached(self.sizers[p.id].cm.step_time))
        fabrics: dict[tuple[str, str], simulate.Fabric] = {}
        for x in self.links:
            if x.bytes_per_s is not None:
                for way in dict.fromkeys([x.between, x.between[::-1]]):
                    fabrics[way] = simulate.Fabric(x.bytes_per_s)
        scale = 1.0
        if rate is not None:
            base = sol.get("requests_per_s")
            if base is None:
                base = sum(
                    (
                        ch["machines"]
                        if opts[ch["config"]].kind == "disaggregated"
                        else ch["instances"]
                    )
                    * opts[ch["config"]].rate
                    for ch in sol["chosen"]
                    if opts[ch["config"]].kind != "decode"
                )
            scale = rate / base if base > 0 else 1.0
        decode: dict[int, list[simulate.Instance]] = {}
        out: list[simulate.Instance] = []
        for ch in sol["chosen"]:  # configuration order: decode targets before prefill
            k, o = ch["config"], opts[ch["config"]]
            s, step = self.sizers[o.pool], self._steps[o.pool]
            pm, om = s.len.prompt_mean, s.len.output_mean
            if o.kind == "decode":
                assert o.detail.batch is not None
                plan = json.dumps(_plan(s.decode_plan(o.devices, o.detail.batch)))
                decode[k] = [simulate.Instance("decode", plan, o.detail.batch, 0, step_time=step,
                                               devices=o.devices, speed=o.rate * om)
                             for _ in range(ch["instances"])]  # fmt: skip
                out += decode[k]
            elif o.kind == "colocated":
                pl = o.detail.pools["colocated"]
                assert pl.batch is not None
                plan = json.dumps(_plan(s.decode_plan(pl.devices, pl.batch)))
                key = ("colocated", pl.devices, pl.batch)
                fn, rs = s.prefix_fn(key, o.rate * scale), s.restore_fn(key, o.rate * scale)
                out += [simulate.Instance("colocated", plan, pl.batch, s.budget, step_time=step,
                                          devices=o.devices, speed=o.rate * (pm + om), prefix=fn,
                                          restore=rs)
                        for _ in range(ch["instances"])]  # fmt: skip
            elif o.kind == "disaggregated":
                out += self._in_machine(o, ch["machines"], step, scale)
            else:
                assert o.to is not None
                t = opts[o.to]
                out += [simulate.Instance("prefill", json.dumps(_plan(s.prefill_plan(o.devices))),
                                          1, s.chunk, step_time=step, devices=o.devices,
                                          link=self._sim_link(o, t, fabrics.get((o.pool, t.pool))),
                                          targets=decode[o.to], speed=o.rate * pm,
                                          prefix=s.prefix_fn(("prefill", o.devices, 0),
                                                             o.rate * scale),
                                          restore=s.restore_fn(("prefill", o.devices, 0),
                                                               o.rate * scale))
                        for _ in range(ch["instances"])]  # fmt: skip
        return out

    def _in_machine(self, o: Option, machines: int, step: simulate.StepTime,
                    scale: float = 1.0) -> list[simulate.Instance]:  # fmt: skip
        """Each machine's own prefill and decode instances; prefill hands off within it."""
        s, lay = self.sizers[o.pool], o.detail
        pre, dec = lay.pools["prefill"], lay.pools["decode"]
        assert dec.batch is not None
        pp = json.dumps(_plan(s.prefill_plan(pre.devices)))
        dp = json.dumps(_plan(s.decode_plan(dec.devices, dec.batch)))
        out: list[simulate.Instance] = []
        per = lay.requests_per_s / lay.instances["prefill"] * scale  # req/s per prefill instance
        for _ in range(machines):
            ds = [simulate.Instance("decode", dp, dec.batch, 0, step_time=step,
                                    devices=dec.devices, speed=dec.rate * s.len.output_mean)
                  for _ in range(lay.instances["decode"])]  # fmt: skip
            out += [simulate.Instance("prefill", pp, 1, s.chunk, step_time=step,
                                      devices=pre.devices, targets=ds,
                                      transfer_s=functools.partial(s.transfer_s, p=pre.devices,
                                                                   d=dec.devices),
                                      speed=pre.rate * s.len.prompt_mean,
                                      prefix=s.prefix_fn(("prefill", pre.devices, 0), per),
                                      restore=s.restore_fn(("prefill", pre.devices, 0), per))
                    for _ in range(lay.instances["prefill"])]  # fmt: skip
            out += ds
        return out

    def _sim_link(self, o: Option, t: Option, fabric: simulate.Fabric | None) -> simulate.Link:
        """Prefill configuration ``o``'s queued link to decode configuration ``t``."""
        hs = self.pairs[(o.pool, t.pool)]
        s = hs.prefill
        plan = _plan(s.prefill_plan(o.devices))
        pre_s: dict[int, float] = {}

        def wire(prompt: int) -> simulate.Wire:
            if not s.handoff.layerwise:
                return s.wire(prompt, o.devices, t.devices)
            key = -(-prompt // 128) * 128
            if key not in pre_s:
                pre_s[key] = disagg.prefill_time(s.cm, plan, key, s.chunk, images=s.images)[0]
            return s.wire(prompt, o.devices, t.devices, pre_s[key])

        return simulate.Link(s._link_bytes_per_s(), wire, fabric)

    def read(self, sol: dict[str, Any]) -> dict[str, Any]:
        """A solution in the graph file's terms: per pool, its machines in use and what runs on
        them; per link, the KV it carries; which pools and links are full."""
        opts = self.options()
        idx = {p.id: i for i, p in enumerate(self.pools)}
        runs = []
        used = dict.fromkeys(idx, 0)
        for ch in sol["chosen"]:
            o = opts[ch["config"]]
            used[o.pool] += ch["machines"]
            r: dict[str, Any] = {
                "pool": o.pool,
                "kind": o.kind,
                "devices_per_instance": o.devices,
                "instances": ch["instances"],
                "machines": ch["machines"],
                "requests_per_s_each": o.rate,
            }
            if o.kind == "disaggregated":
                lay = o.detail
                r["layout"] = {"instances": dict(lay.instances),
                               "devices": {k: v.devices for k, v in lay.pools.items()}}  # fmt: skip
                r["tpot_s"] = lay.pools["decode"].tpot_s
            else:
                pool = o.detail.pools["colocated"] if o.kind == "colocated" else o.detail
                r["split"], r["detail"] = pool.split, pool.detail
                r["tpot_s"] = pool.tpot_s  # None for prefill
            if o.to is not None:
                r["hands_off_to"] = {"pool": opts[o.to].pool, "devices": opts[o.to].devices}
            runs.append(r)
        bytes_from = {o.pool: o.kv_bytes_per_request for o in opts if o.kind == "prefill"}
        carried: dict[tuple[str, str], float] = {}
        for f in sol["flows"]:
            a, b = self.pools[f["from_pool"]].id, self.pools[f["to_pool"]].id
            carried[(a, b)] = f["requests_per_s"] * (bytes_from.get(a) or 0.0)
        links = []
        for x in self.links:
            for a, b in dict.fromkeys([x.between, x.between[::-1]]):
                got, cap = carried.get((a, b), 0.0), self.capacity(x, sol["chosen"], (a, b))
                links.append({"from": a, "to": b, "bytes_per_s": got,
                              "capacity_bytes_per_s": cap,
                              "full": got > 0 and got >= cap * (1 - 1e-6)})  # fmt: skip
        pools = [{"id": p.id, "machine": str(p.machine), "machines_used": used[p.id],
                  "machines": p.count, "full": used[p.id] >= p.count,
                  "calibrated": p.calibration is not None}
                 for p in self.pools]  # fmt: skip
        return {
            "requests_per_s": sol["requests_per_s"],
            "devices": sol["devices"],
            "cost": sol["cost"],
            "runs": runs,
            "pools": pools,
            "links": links,
            "pools_limited_to": None if sol["pools_limited_to"] is None
            else [self.pools[i].id for i in sol["pools_limited_to"]],
            "targets_limited_to": None if sol["targets_limited_to"] is None
            else [_label(opts[k]) for k in sol["targets_limited_to"]],
        }  # fmt: skip


def _plan(got: tuple[dict[str, Any], dict[str, Any]] | None) -> dict[str, Any]:
    assert got is not None
    return got[1]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _label(o: Option) -> str:
    return f"{o.kind} on {o.pool}, {_plural(o.devices, 'device')}"


def _solution_lines(sol: dict[str, Any], currency: str | None = None) -> list[str]:
    head = f"{sol['requests_per_s']:.2f} req/s on {sol['devices']} devices"
    if currency is not None:
        head += f", cost {sol['cost']:.6g} {currency}"
    lines = [head]
    width = max((len(r["pool"]) for r in sol["runs"]), default=0)
    for r in sol["runs"]:
        what = {"prefill": "prefill", "decode": "decode", "colocated": "colocated",
                "disaggregated": "prefill and decode in each machine"}[r["kind"]]  # fmt: skip
        head = f"  {r['pool']:<{width}}  {_plural(r['machines'], 'machine')}:"
        line = (f"{head} {what}, {r['instances']} x {r['devices_per_instance']}-device "
                f"{'instance' if r['instances'] == 1 else 'instances'}, "
                f"{r['requests_per_s_each']:.3g} req/s each")  # fmt: skip
        if r["kind"] == "disaggregated":
            n, d = r["layout"]["instances"], r["layout"]["devices"]
            line = (f"{head} {what} ({n['prefill']} x {d['prefill']}-device prefill, "
                    f"{n['decode']} x {d['decode']}-device decode), "
                    f"{r['requests_per_s_each']:.3g} req/s per machine")  # fmt: skip
        if to := r.get("hands_off_to"):
            line += f", KV to {to['pool']} decode ({_plural(to['devices'], 'device')})"
        lines.append(line)
    for x in sol["links"]:
        if x["bytes_per_s"] > 0:
            lines.append(f"  link {x['from']} -> {x['to']}: {x['bytes_per_s'] / 1e9:.3g} of "
                         f"{x['capacity_bytes_per_s'] / 1e9:.3g} GB/s"
                         + (" (full)" if x["full"] else ""))  # fmt: skip
    full = [p["id"] for p in sol["pools"] if p["full"]]
    if full:
        lines.append(f"  every machine in use: {', '.join(full)}")
    for key, what in (("pools_limited_to", "pools"), ("targets_limited_to", "decode targets")):
        if sol.get(key):
            lines.append(f"  solved exactly over {len(sol[key])} {what} the relaxation uses "
                         f"most (in the JSON output); --exact searches them all")  # fmt: skip
    return lines


def simulate_solution(gs: GraphSizer, sol: dict[str, Any], *, requests: int = 1500, seed: int = 0,
                      iterations: int = 7) -> dict[str, Any]:  # fmt: skip
    """Check a raw solution by simulation, as ``pd --simulate`` checks one machine's layout
    (#321): every instance it runs, each on its own pool's cost model, prefill handing off over
    the queued links (``GraphSizer.instances``). Its metrics at the solve's rate, and the
    highest simulated rate (bisection up to twice that) at which mean TTFT and mean TPOT meet
    the targets and the queue stays stable."""
    s = next(iter(gs.sizers.values()))
    step = simulate.cached(s.cm.step_time)

    def run(rate: float) -> simulate.SimResult:
        reqs = simulate.arrivals(str(s.workload), rate, requests, seed=seed,
                                 max_model_len=s.max_model_len, images=s.images)  # fmt: skip
        return simulate.simulate(step, gs.instances(sol, rate), reqs, ttft_target_s=s.ttft,
                                 tpot_target_s=s.tpot)  # fmt: skip

    def ok(r: simulate.SimResult) -> bool:
        # A rejected request (too long for an instance's KV) is an infinite TTFT: the mean fails.
        return r.stable and not r.rejected and r.ttft["mean"] <= s.ttft and (
            s.tpot is None or r.tpot["mean"] <= s.tpot)  # fmt: skip

    analytic = sol["requests_per_s"]
    at = run(analytic)
    lo, hi = 0.0, 2.0 * analytic
    for _ in range(iterations):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(run(mid)) else (lo, mid)
    return {"analytic_requests_per_s": analytic, "simulated_requests_per_s": lo,
            "ratio": lo / analytic if analytic > 0 else None,
            "at_analytic_rate": asdict(at), "requests": requests, "seed": seed,
            "links": "queued: per-device lanes, the graph link as a fabric"}  # fmt: skip


def report(r: dict[str, Any]) -> str:
    """Plain-text summary of ``pd --deployment-graph``."""
    out = [f"deployment graph {r['graph']}: {len(r['pools'])} pools, {len(r['links'])} links"]
    cal = [p["id"] for p in r["pools"] if not p["calibrated"]]
    if cal:
        out.append(f"uncalibrated pools: {', '.join(cal)} (add calibration: to them)")
    if r["highest"] is None:
        out.append("highest rate: no deployment meets the targets")
    else:
        first, *rest = _solution_lines(r["highest"])
        out += [f"highest rate: {first}", *rest]
    for row in r.get("rows", []):
        sol = row["solution"]
        if sol is None:
            out.append(f"at {row['requests_per_s']:g} req/s: no deployment serves it")
        else:
            first, *rest = _solution_lines(sol, r.get("currency"))
            out += [f"cheapest at {row['requests_per_s']:g} req/s: {first}", *rest]
    if (rb := r.get("robust")) is not None:
        out += robust.report_lines(rb["highest"], _solution_lines)
        for row in rb.get("rows", []):
            out.append(f"at {row['requests_per_s']:g} req/s:")
            out += robust.report_lines(row, lambda sol: _solution_lines(sol, r.get("currency")))
    if (sim := r.get("simulation")) is not None:
        at = sim["at_analytic_rate"]
        out.append(f"simulated ({sim['requests']} requests, KV links queued): "
                   f"{sim['simulated_requests_per_s']:.2f} req/s meets the mean targets "
                   f"({sim['ratio']:.2f}x the solve's {sim['analytic_requests_per_s']:.2f}); at "
                   f"the solve's rate mean TTFT {at['ttft']['mean'] * 1e3:.0f} ms, mean TPOT "
                   f"{at['tpot']['mean'] * 1e3:.1f} ms")  # fmt: skip
    return "\n".join(out)


def run(gs: GraphSizer, rates: list[float] | None = None, *, exact: bool = False,
        robust_pick: tuple[robust.Scenarios, Callable[[float], GraphSizer]] | None = None,
        ) -> dict[str, Any]:  # fmt: skip
    """``pd --deployment-graph``'s result: the highest rate, and the cheapest deployment at each
    of ``rates`` (needs prices on every pool). ``robust_pick``: the scenarios and a builder of
    this graph's sizer at a TPOT target; adds a ``robust`` block per solve (``robust.solve``),
    whose ``sizers`` the caller pops (they are not JSON)."""
    s = next(iter(gs.sizers.values()))
    out: dict[str, Any] = {
        "schema": "pd-graph-v1",
        "graph": str(gs.path),
        "targets": {"ttft_s": s.ttft, "tpot_s": s.tpot},
        "lengths": {"prompt_mean": s.len.prompt_mean, "output_mean": s.len.output_mean},
        "pools": [
            {
                "id": p.id,
                "machine": str(p.machine),
                "count": p.count,
                "serves": list(p.serves),
                "calibrated": p.calibration is not None,
            }
            for p in gs.pools
        ],
        "links": [
            {
                "between": list(x.between),
                "bytes_per_s": x.bytes_per_s,
                "device_bytes_per_s": x.device_bytes_per_s,
                "latency_s": x.latency_s,
                "overhead_s": x.handoff.overhead_s,
                "relayout": x.handoff.relayout,
                "layerwise": x.handoff.layerwise,
            }
            for x in gs.links
        ],
        "assumptions": {
            "queueing": "M/G/1 per prefill instance",
            "machines": "not shared between configurations",
            "same_pool_handoff": "needs a link from the pool to itself",
            **s.prefix_assumptions(),
        },
        "highest": gs.solve(exact=exact),
    }
    if rates:
        if any(not (math.isfinite(x) and x > 0) for x in rates):
            raise ValueError("target rates must be > 0")
        rows = []
        for rate in rates:
            sol = gs.solve(rate, exact=exact)
            if sol is not None:
                out["currency"] = sol.pop("currency")
            rows.append({"requests_per_s": rate, "solution": sol})
        out["rows"] = rows
    if robust_pick is not None:
        if s.tpot is None:
            raise ValueError(
                "--robust-pick needs a TPOT target (--tpot-target-ms or the workload's)"
            )
        sc, make = robust_pick
        out["robust"] = {"highest": robust.solve(make, s.tpot, None, sc, (gs, out["highest"]),
                                                 exact=exact)}  # fmt: skip
        if rates:
            out["robust"]["rows"] = [
                robust.solve(make, s.tpot, row["requests_per_s"], sc, (gs, row["solution"]),
                             exact=exact)
                for row in out["rows"]
            ]  # fmt: skip
    return out


class _Record:
    """Builds ``GraphSizer.deployment``'s record from a raw solution."""

    def __init__(self, gs: GraphSizer, costs: Mapping[str, float] | None,
                 currency: str | None) -> None:  # fmt: skip
        self.gs, self.costs, self.currency = gs, costs, currency
        self.opts = gs.options()
        self.roles: list[dict[str, Any]] = []
        self.links: list[dict[str, Any]] = []
        self.names: dict[int, str] = {}  # configuration -> its role (decode targets)
        self.used = {p.id: 0 for p in gs.pools}
        self.chosen: list[dict[str, Any]] = []  # the solution's configurations in use

    def _role(self, name: str, kind: str, pool: str, pl: disagg.Pool, *, instances: int,
              machine: int, per_machine: int, first: int, machines: int = 1) -> None:  # fmt: skip
        """A role on ``machines`` machines from ``machine``. With engines (#321), each machine
        runs one launch of ``per_machine`` instances, so a role on several machines fills
        them: more instances than the solve needs, never fewer."""
        s = self.gs.sizers[pool]
        engines = self.gs.engines_for(pool)
        if engines and machines > 1:
            instances = machines * per_machine
        if kind == "prefill":
            ir = disagg._ir(s.prefill_plan(pl.devices))
        else:
            assert pl.batch is not None
            ir = disagg._ir(s.decode_plan(pl.devices, pl.batch))
        role: dict[str, Any] = {
            "name": name, "kind": kind, "machine_path": str(s.machine_path), "pool": pool,
            "machine": machine, "instances": instances, "devices_per_instance": pl.devices,
            "per_machine": per_machine, "first_device": first,
            "requests_per_s_per_instance": pl.rate, "plan": ir,
        }  # fmt: skip
        if pl.batch is not None:
            role["batch"] = pl.batch
        if kind in ("prefill", "colocated"):
            role["prefill_tokens_per_s"] = s.prefill_tokens_per_s(pl.devices)
        if engines:
            if kind == "prefill":
                state = s.chunk_state()
            else:
                assert pl.batch is not None
                state = s.batch_state(pl.batch)
            opts: dict[str, Any] = {"instances": per_machine if machines > 1 else instances,
                                    "first_device": first}  # fmt: skip
            if kind != "colocated":
                opts.update(role=kind, port=disagg.PORTS[kind])
            if kind == "prefill":
                opts["prefill_chunk"] = s.chunk
            role["launch"] = s._launch(state, pl.devices, opts, engines=engines)
        self.roles.append(role)

    def _add(self, k: int, ch: dict[str, Any]) -> None:
        o, gs = self.opts[k], self.gs
        n = gs.sizers[o.pool].n
        first = self.used[o.pool]
        self.used[o.pool] += ch["machines"]
        if o.kind == "disaggregated":
            lay, s = o.detail, gs.sizers[o.pool]
            n_p, n_d = lay.instances["prefill"], lay.instances["decode"]
            pre, dec = lay.pools["prefill"], lay.pools["decode"]
            a, b = f"prefill-{o.pool}-in-machine", f"decode-{o.pool}-in-machine"
            k_m = ch["machines"]
            self._role(a, "prefill", o.pool, pre, instances=n_p * k_m, machine=first,
                       per_machine=n_p, first=0, machines=k_m)  # fmt: skip
            self._role(b, "decode", o.pool, dec, instances=n_d * k_m, machine=first,
                       per_machine=n_d, first=n_p * pre.devices, machines=k_m)  # fmt: skip
            self.links.append({"id": f"kv-{a}", "from": a, "to": b, "carries": "kv",
                               "bytes_per_s": s._link_bytes_per_s(), "latency_s": 0.0,
                               "source": "machine_topology"})  # fmt: skip
            return
        pl = o.detail.pools["colocated"] if o.kind == "colocated" else o.detail
        if o.kind in ("prefill", "decode"):  # its rate with the link's queue (#319)
            pl = dataclasses.replace(pl, rate=o.rate)
        name = f"{o.kind}-{o.pool}-{o.devices}"
        if o.to is not None:
            t = self.opts[o.to]
            name += f"-to-{t.pool}-{t.devices}"
        if name in self.names.values():  # one size at two loads (#319)
            name += f"-{k}"
        self.names[k] = name
        self._role(name, o.kind, o.pool, pl, instances=ch["instances"], machine=first,
                   per_machine=n // o.devices, first=0, machines=ch["machines"])  # fmt: skip
        if o.to is not None:
            self._link(name, o, self.opts[o.to])

    def _link(self, name: str, o: Option, t: Option) -> None:
        assert o.to is not None
        hs = self.gs.pairs[(o.pool, t.pool)]
        x = next(x for x in self.gs.links if set(x.between) == {o.pool, t.pool})
        link: dict[str, Any] = {
            "id": f"kv-{name}", "from": name, "to": self.names[o.to], "carries": "kv",
            "bytes_per_s": x.device_bytes_per_s, "latency_s": x.latency_s, "source": "given",
            "capacity_bytes_per_s": self.gs.capacity(x, self.chosen, (o.pool, t.pool)),
            "fabric": f"{o.pool}->{t.pool}",
            "overhead_s": x.handoff.overhead_s, "relayout": x.handoff.relayout,
            "layerwise": x.handoff.layerwise,
        }  # fmt: skip
        if hs.kv_conversion is not None:
            link["kv_conversion"] = {"from": hs.kv_conversion["from"],
                                     "to": hs.kv_conversion["to"]}  # fmt: skip
        self.links.append(link)

    def build(self, sol: dict[str, Any]) -> dict[str, Any]:
        gs = self.gs
        self.chosen = sol["chosen"]
        for ch in sol["chosen"]:  # configuration order: decode targets before prefill
            self._add(ch["config"], ch)
        pools = []
        for p in gs.pools:
            if self.used[p.id] == 0:
                continue
            pool: dict[str, Any] = {"id": p.id, "machine_path": str(p.machine),
                                    "machine_sha256": disagg._machine_sha(gs.sizers[p.id]),
                                    "count": self.used[p.id]}  # fmt: skip
            if p.limited:
                pool["available"] = p.count
            if self.costs is not None:
                pool.update(prices=str(p.prices), machine_cost=self.costs[p.id],
                            currency=self.currency)  # fmt: skip
            pools.append(pool)
        counts = {disagg._machine_sha(gs.sizers[p["id"]]): gs.sizers[p["id"]].n for p in pools}
        full = {f"{x['from']}->{x['to']}" for x in gs.read(sol)["links"] if x["full"]}
        binding = next((x["id"] for x in self.links if x.get("fabric") in full), None)
        first = gs.sizers[gs.pools[0].id]
        rec = disagg._record("graph", first, self.roles, links=self.links,
                             rate=sol["requests_per_s"], device_counts=counts, pools=pools,
                             binding_link=binding)  # fmt: skip
        if self.costs is None:
            return rec
        total = sum(p["count"] * p["machine_cost"] for p in pools)
        rec["cost"] = {"currency": self.currency, "total": total}
        if sol["requests_per_s"] > 0:
            rec["cost"]["per_request_per_s"] = total / sol["requests_per_s"]
        out: dict[str, Any] = json.loads(_core.validate_deployment(json.dumps(rec),
                                                                   json.dumps(counts)))  # fmt: skip
        return out
