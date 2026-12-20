"""Several models sharing one machine: sizing the mix as a whole.

A machine whose device keeps only the *active* model in its hot tier (``device.multi_model``;
SN40L: HBM, with every model stored in DDR) serves one model at a time. Switching to a model
copies its weights from the store tier into the hot tier, then the machine serves what is
queued for it before moving on (``polling.py``). So the models do not each get the machine:
at a total rate ``R`` with request shares ``p_i``, model ``i`` keeps the machine busy
``rho_i = p_i R / mu_i`` of the time (``mu_i`` being the rate it sustains within the targets,
from its own plan), the switches take time out of every cycle, and a request waits for the
server to come to its model. That wait comes out of the model's TTFT target.

``size_mix`` finds the largest ``R`` at which every model that runs still meets its targets.

How each model is sized: on a copy of the machine in which the store tier may hold neither
weights nor KV (the vendor rule is "KV cache always in HBM"), so each model's plan keeps
everything in the hot tier, as it does while active. Its footprint is read from that plan,
not assumed to be an even share of the devices.

Conservative choices, all stated in the output: the machine is treated as busy for as long as
a model needs at the rate it sustains *within its targets* (which is below its capacity);
waits use the upper bound of ``polling.py``; the store tier must hold every model's
per-device weights at once.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lamport import _core, disagg, machine, planner, polling

FIXED_POINT_ITERATIONS = 60


@dataclass
class ModelResult:
    """One model of the mix, sized for its share of the machine."""

    model: str
    share: float  # of the requests the machine serves (those of models that don't run are gone)
    requested_share: float
    runs: bool
    reason: str = ""
    kind: str = ""  # the layout it runs with: colocated | disaggregated
    instances: dict[str, int] = field(default_factory=dict)
    alone_rate: float = 0.0  # requests/s within the targets with the machine to itself
    sustained_rate: float = 0.0  # what its pools sustain once the wait for the server is paid
    weight_bytes_per_device: float = 0.0  # in the hot tier, from its plan
    switch_in_s: float = 0.0  # store -> hot copy, plus reconfiguration
    rho: float = 0.0  # share of the machine's time at the sized rate
    server_wait_s: float = 0.0  # bound on waiting for the server beyond its own queue
    ttft_s: float | None = None  # mean TTFT at the sized rate, that wait included
    tpot_s: float | None = None
    meets_targets: bool = False


@dataclass
class MixResult:
    """The mix at its largest sustainable total rate."""

    machine: str
    machine_path: str  # the machine file given, not the temporary hot-tier copy
    machine_sha256: str
    requests_per_s: float
    cycle_s: float
    rho: float
    switch_s: float
    targets: dict[str, float | None]
    models: list[ModelResult]
    reconfig_note: str
    store_used_bytes: float
    store_bytes: float
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = "mix-sizing-v1"
        return d


def parse_mix(items: Sequence[str]) -> list[tuple[str, float]]:
    """``PATH=SHARE`` items to ``(path, normalised share)``. Raises ``ValueError``."""
    out: list[tuple[str, float]] = []
    for it in items:
        path, sep, share = it.rpartition("=")
        if not sep or not path:
            raise ValueError(f"--mix wants MODEL=SHARE, got {it!r}")
        try:
            s = float(share)
        except ValueError:
            raise ValueError(f"--mix share is not a number: {it!r}") from None
        if not (s > 0 and math.isfinite(s)):
            raise ValueError(f"--mix share must be a positive number: {it!r}")
        out.append((path, s))
    if len({str(Path(planner._config_path(p)).resolve()) for p, _ in out}) != len(out):
        raise ValueError("--mix names a model twice")
    total = sum(s for _, s in out)
    return [(p, s / total) for p, s in out]


def same_model(a: str | Path, b: str | Path) -> bool:
    """Whether two ``--model`` style paths name the same config."""
    return Path(planner._config_path(a)).resolve() == Path(planner._config_path(b)).resolve()


def multi_model(machine_path: str | Path) -> dict[str, Any]:
    """The machine's ``device.multi_model`` rule, or ``ValueError`` if it has none."""
    mm = machine.load(machine_path).data["device"].get("multi_model")
    if mm is None:
        raise ValueError(
            f"{machine_path} has no device.multi_model: nothing says how the machine holds "
            "several models, so a mix cannot be sized on it"
        )
    return dict(mm)


@contextlib.contextmanager
def hot_machine(machine_path: str | Path) -> Iterator[str]:
    """A copy of the machine whose store tier may hold neither weights nor KV, so each plan
    keeps everything in the hot tier, as it would while its model is active. Yields the path
    of the copy, which lives in a temporary directory removed on exit (also on an error); it
    is named after the machine, as machine files must be."""
    doc = copy.deepcopy(machine.load(machine_path).data)
    mm = doc["device"]["multi_model"]
    for t in doc["device"]["tiers"]:
        if t["name"] == mm["store_tier"]:
            t["uses"] = ["scratch"]
    with tempfile.TemporaryDirectory(prefix="lamport-hot-") as tmp:
        path = Path(tmp) / f"{doc['name']}.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        yield str(path)


def _tier_bw(dev: dict[str, Any], tier: dict[str, Any]) -> float:
    path = next(p for p in dev["paths"] if p["id"] == tier["path"])
    bw = float(path["read_bytes_per_s"])
    own = tier.get("read_bytes_per_s")
    return min(bw, float(own)) if own else bw


def _reconfig(doc: dict[str, Any], override_s: float | None) -> tuple[float, str]:
    dev = doc["device"]
    if override_s is not None:
        return override_s, f"{override_s * 1e3:g} ms from --reconfig-ms (assumed, not measured)"
    if dev.get("reconfig_ns") is not None:
        return float(dev["reconfig_ns"]) * 1e-9, "from the machine file (device.reconfig_ns)"
    return 0.0, "not set (device.reconfig_ns missing: reconfiguration costed as free)"


def hot_bytes(cm: Any, plan: dict[str, Any] | str, hot_tier: str) -> float:
    """Weights a plan keeps in the hot tier per device (the fullest device), from the cost
    model's capacity use with a single token of context in flight."""
    text = plan if isinstance(plan, str) else json.dumps(plan)
    out = json.loads(cm.step(text, json.dumps({"contexts": [1.0]}), False))
    return float(out["capacity_used"].get(hot_tier, 0.0))


def _pools(sz: disagg.Sizer, lay: disagg.Layout) -> list[tuple[str, disagg.Pool]]:
    return list(lay.pools.items())


def _layout_hot_bytes(sz: disagg.Sizer, lay: disagg.Layout, hot_tier: str) -> float:
    """The fullest device across the layout's roles (prefill and decode pools hold their own
    copies of the weights, on different devices at once)."""
    worst = 0.0
    for role, pool in _pools(sz, lay):
        if role == "prefill":
            got = sz.prefill_plan(pool.devices)
        else:
            assert pool.batch is not None
            got = sz.decode_plan(pool.devices, pool.batch)
        assert got is not None
        worst = max(worst, hot_bytes(sz.cm, got[1], hot_tier))
    return worst


def _best(sz: disagg.Sizer) -> disagg.Layout | None:
    colo, dis = sz.layouts()
    return max([*colo, *dis], key=lambda x: x.requests_per_s, default=None)


def _pool_latency(lay: disagg.Layout) -> tuple[float | None, float | None]:
    """Mean TTFT and TPOT of a layout's pools (prefill or colocated, and decode)."""
    ttft = next((p.ttft_s for p in lay.pools.values() if p.ttft_s is not None), None)
    tpot = next((p.tpot_s for p in lay.pools.values() if p.tpot_s is not None), None)
    return ttft, tpot


def _state_at(
    live: list[ModelResult], sizers: dict[str, disagg.Sizer], rate: float, switch_s: float
) -> tuple[bool, list[float], list[float], list[disagg.Layout | None]]:
    """The fixed point of waiting and layout at total rate ``rate``: each model's wait for the
    server shrinks the rate its pools sustain within the targets, which raises its share of
    the machine's time, which lengthens the waits. Returns (converged and below full
    utilisation, rho_i, waits, layouts)."""
    k = len(live)
    wait = [0.0] * k
    lays: list[disagg.Layout | None] = [None] * k
    rho = [0.0] * k
    for _ in range(FIXED_POINT_ITERATIONS):
        for i, r in enumerate(live):
            sizers[r.model].ttft_charge = wait[i]
            lays[i] = _best(sizers[r.model])
            if lays[i] is None:
                return False, rho, wait, lays
        mu = [lay.requests_per_s for lay in lays if lay is not None]
        rho = [r.share * rate / mu[i] for i, r in enumerate(live)]
        if sum(rho) >= 1.0:
            return False, rho, wait, lays
        b = [1.0 / m for m in mu]
        new = [polling.server_wait_bound_s(i, rho, b, switch_s) for i in range(k)]
        if max(abs(a - c) for a, c in zip(new, wait, strict=True)) < 1e-6:
            return True, rho, new, lays
        wait = new
    return False, rho, wait, lays


def _admit(
    mix: Sequence[tuple[str, float]],
    machine_path: str | Path,
    workload: str | Path,
    mm: dict[str, Any],
    *,
    hot_path: str,
    reconfig: float,
    ttft_target_s: float | None,
    tpot_target_s: float | None,
    sizer_kwargs: dict[str, Any] | None,
) -> tuple[list[ModelResult], dict[str, disagg.Sizer], float, float]:
    """Size each model alone on the hot tier and decide which fit: returns the results, the
    sizers of those that run, and the store tier's use and capacity (bytes per device)."""
    doc = machine.load(machine_path).data
    dev = doc["device"]
    tiers = {t["name"]: t for t in dev["tiers"]}
    hot, store = tiers[mm["hot_tier"]], tiers[mm["store_tier"]]
    load_bw = min(_tier_bw(dev, hot), _tier_bw(dev, store))
    results: list[ModelResult] = []
    sizers: dict[str, disagg.Sizer] = {}
    used, cap = 0.0, float(store["capacity_bytes"])
    for path, share in mix:
        r = ModelResult(path, share, share, runs=False)
        results.append(r)
        sz = disagg.Sizer(path, hot_path, workload, ttft_target_s=ttft_target_s,
                          tpot_target_s=tpot_target_s, **(sizer_kwargs or {}))  # fmt: skip
        sz.machine_path = Path(machine_path)  # anything recorded names the machine given
        lay = _best(sz)
        if lay is None:
            r.reason = ("no layout meets the targets with the machine to itself, weights and "
                        f"KV in {hot['name']}")  # fmt: skip
            continue
        wb = _layout_hot_bytes(sz, lay, mm["hot_tier"])
        if used + wb > cap:
            r.reason = f"{store['name']} cannot hold its weights beside the other models"
            continue
        used += wb
        sizers[path] = sz
        r.runs, r.kind, r.instances = True, lay.kind, dict(lay.instances)
        r.alone_rate, r.weight_bytes_per_device = lay.requests_per_s, wb
        r.switch_in_s = wb / load_bw + reconfig
    return results, sizers, used, cap


def _largest_rate(
    live: list[ModelResult], sizers: dict[str, disagg.Sizer], switch_s: float
) -> float:
    """The largest total rate at which the fixed point exists (bisection)."""
    lo, hi = 0.0, min(r.alone_rate / r.share for r in live)
    if len(live) == 1:
        return hi
    for _ in range(40):
        mid = (lo + hi) / 2
        ok, *_ = _state_at(live, sizers, mid, switch_s)
        lo, hi = (mid, hi) if ok else (lo, mid)
    return lo


def _fill(
    live: list[ModelResult],
    rate: float,
    sizers: dict[str, disagg.Sizer],
    switch_s: float,
    targets: dict[str, float | None],
) -> tuple[bool, float]:
    """Record each model's utilisation, wait, TTFT and TPOT at ``rate``. Returns whether the
    fixed point exists and the machine's total utilisation."""
    ok, rho, wait, lays = _state_at(live, sizers, rate, switch_s)
    tol = 1e-6  # the pools are sized to land on the target, so allow rounding
    for i, r in enumerate(live):
        r.rho, r.server_wait_s = rho[i], wait[i]
        lay = lays[i]
        if lay is None:
            continue
        r.sustained_rate = lay.requests_per_s
        ttft, tpot = _pool_latency(lay)
        r.ttft_s = None if ttft is None else ttft + wait[i]
        r.tpot_s = tpot
        t_ttft, t_tpot = targets["ttft_s"], targets["tpot_s"]
        ttft_ok = t_ttft is None or r.ttft_s is None or r.ttft_s <= t_ttft + tol
        tpot_ok = t_tpot is None or tpot is None or tpot <= t_tpot + tol
        r.meets_targets = ttft_ok and tpot_ok
    return ok, sum(rho)


def size_mix(
    mix: Sequence[tuple[str, float]],
    machine_path: str | Path,
    workload: str | Path,
    *,
    ttft_target_s: float | None,
    tpot_target_s: float | None,
    sizer_kwargs: dict[str, Any] | None = None,
    reconfig_s: float | None = None,
    focus: str | None = None,
) -> MixResult:
    """Size ``mix`` (model path, share) on one machine with ``device.multi_model``. ``focus``,
    if given, must be in the mix and must run on the machine."""
    mm = multi_model(machine_path)
    doc = machine.load(machine_path).data
    if focus is not None and focus not in {p for p, _ in mix}:
        raise ValueError("--model must be one of the --mix models")
    reconfig, note = _reconfig(doc, reconfig_s)
    with hot_machine(machine_path) as hot_path:
        results, sizers, used, cap = _admit(
            mix, machine_path, workload, mm, hot_path=hot_path, reconfig=reconfig,
            ttft_target_s=ttft_target_s, tpot_target_s=tpot_target_s, sizer_kwargs=sizer_kwargs,
        )  # fmt: skip
        live = [r for r in results if r.runs]
        notes = [f"{r.model} does not run on this machine: {r.reason}"
                 for r in results if not r.runs]  # fmt: skip
        if focus is not None and not any(r.model == focus for r in live):
            bad = next(r for r in results if r.model == focus)
            raise ValueError(f"{focus} does not run on {doc['name']}: {bad.reason}")
        if not live:
            raise ValueError(f"no model of the mix runs on {doc['name']}")
        total = sum(r.share for r in live)
        for r in live:
            r.share /= total
        first = next(iter(sizers.values()))
        targets = {"ttft_s": first.ttft, "tpot_s": first.tpot}
        switch_s = sum(r.switch_in_s for r in live) if len(live) > 1 else 0.0
        rate = _largest_rate(live, sizers, switch_s)
        ok, rho = _fill(live, rate, sizers, switch_s, targets)
    cyc = polling.cycle_s(switch_s, rho) if ok else 0.0
    return MixResult(
        machine=doc["name"], machine_path=str(machine_path),
        machine_sha256=machine.load(machine_path).sha256, requests_per_s=rate, cycle_s=cyc,
        rho=rho, switch_s=switch_s, targets=targets, models=results, reconfig_note=note,
        store_used_bytes=used, store_bytes=cap, notes=notes,
    )  # fmt: skip


def report(r: MixResult) -> str:
    """Plain-text summary. The targets are shown as given."""
    t = r.targets
    lines = [
        f"multi-model sizing on {r.machine}: one model active at a time, weights and KV in the "
        f"hot tier while active; reconfiguration {r.reconfig_note}",
        f"targets (as given): TTFT {0 if t['ttft_s'] is None else t['ttft_s'] * 1e3:.0f} ms, "
        f"TPOT {'none' if t['tpot_s'] is None else format(t['tpot_s'] * 1e3, '.0f') + ' ms'}",
    ]
    for m in r.models:
        if not m.runs:
            lines.append(f"  {m.model}: {m.requested_share:.0%} of requests, DOES NOT RUN: "
                         f"{m.reason}")  # fmt: skip
            continue
        inst = ", ".join(f"{n} {k}" for k, n in m.instances.items())
        ttft = "-" if m.ttft_s is None else f"{m.ttft_s * 1e3:.0f} ms"
        tpot = "-" if m.tpot_s is None else f"{m.tpot_s * 1e3:.1f} ms"
        lines.append(
            f"  {m.model}: {m.share:.0%} of requests; {m.kind} ({inst}), "
            f"{m.weight_bytes_per_device / 2**30:.1f} GiB/device, switch-in "
            f"{m.switch_in_s * 1e3:.0f} ms; its pools sustain {m.sustained_rate:.2f} req/s "
            f"({m.alone_rate:.2f} with the machine to itself) after waiting <= "
            f"{m.server_wait_s * 1e3:.0f} ms for the server, so it needs {m.rho:.0%} of the "
            f"machine; TTFT {ttft}, TPOT {tpot}"
            + ("" if m.meets_targets else "  (MISSES ITS TARGETS)")
        )
    lines.append(
        f"  the mix sustains {r.requests_per_s:.2f} req/s in total; machine busy "
        f"{r.rho:.0%}, cycle {r.cycle_s:.2f} s with {r.switch_s * 1e3:.0f} ms of switching; "
        f"store tier {r.store_used_bytes / 2**30:.1f} of {r.store_bytes / 2**30:.0f} GiB/device"
    )
    lines += [f"  note: {n}" for n in r.notes]
    return "\n".join(lines)


@dataclass
class PlanMixModel:
    """One model of a mix, planned on the machine's hot tier for a fixed load."""

    model: str
    share: float
    runs: bool
    reason: str = ""
    weight_bytes_per_device: float = 0.0
    switch_in_s: float = 0.0
    tpot_s: float | None = None
    ttft_unloaded_s: float | None = None
    ttft_cold_s: float | None = None  # unloaded TTFT plus the switch into this model


def plan_mix(
    mix: Sequence[tuple[str, float]],
    machine_path: str | Path,
    plan_kwargs: dict[str, Any],
    *,
    reconfig_s: float | None = None,
    focus: str | None = None,
) -> tuple[list[PlanMixModel], str]:
    """What a plan can say about a mix: each model planned (for the same load) with its weights
    and KV in the hot tier, its footprint, the time to switch it in, and its TTFT when the
    machine has to switch to it first. It does not size the mix: the machine's time is shared,
    which only ``lamport pd --mix`` accounts for."""
    mm = multi_model(machine_path)
    doc = machine.load(machine_path).data
    dev = doc["device"]
    tiers = {t["name"]: t for t in dev["tiers"]}
    hot, store = tiers[mm["hot_tier"]], tiers[mm["store_tier"]]
    if focus is not None and focus not in {p for p, _ in mix}:
        raise ValueError("--model must be one of the --mix models")
    reconfig, note = _reconfig(doc, reconfig_s)
    load_bw = min(_tier_bw(dev, hot), _tier_bw(dev, store))
    out: list[PlanMixModel] = []
    with hot_machine(machine_path) as hot_path:
        for path, share in mix:
            row = PlanMixModel(path, share, runs=False)
            out.append(row)
            res = planner.plan(path, hot_path, **plan_kwargs)
            if res is None:
                row.reason = f"no plan fits with weights and KV in {hot['name']}"
                continue
            cm = _core.CostModel(str(planner._config_path(path)), hot_path, "{}", None)
            wb = hot_bytes(cm, res["plan"], mm["hot_tier"])
            row.runs, row.weight_bytes_per_device = True, wb
            row.switch_in_s = wb / load_bw + reconfig
            row.tpot_s = float(res["ir"]["prediction"]["tpot_s"])
            a = res["ir"].get("analysis") or {}
            if "ttft_unloaded_s" in a:
                row.ttft_unloaded_s = float(a["ttft_unloaded_s"])
                row.ttft_cold_s = row.ttft_unloaded_s + row.switch_in_s
    bad = next((r for r in out if focus is not None and r.model == focus and not r.runs), None)
    if bad is not None:
        raise ValueError(f"{focus} does not run on {doc['name']}: {bad.reason}")
    return out, note


def plan_mix_report(rows: Sequence[PlanMixModel], note: str, machine_name: str) -> str:
    lines = [f"multi-model plan on {machine_name} (one model active at a time; reconfiguration "
             f"{note}):"]  # fmt: skip
    for r in rows:
        if not r.runs:
            lines.append(f"  {r.model}: {r.share:.0%} of requests, DOES NOT RUN: {r.reason}")
            continue
        cold = "-" if r.ttft_cold_s is None else f"{r.ttft_cold_s:.3f} s"
        lines.append(
            f"  {r.model}: {r.share:.0%} of requests, {r.weight_bytes_per_device / 2**30:.1f} "
            f"GiB/device, switch-in {r.switch_in_s * 1e3:.0f} ms, TPOT "
            f"{(r.tpot_s or 0) * 1e3:.1f} ms, TTFT {cold} if the machine must switch to it first"
        )
    lines.append("  this is each model's plan, not a sizing of the mix: the models share the "
                 "machine's time (use lamport pd --mix)")  # fmt: skip
    return "\n".join(lines)
