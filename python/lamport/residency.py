"""Multi-model residency: several models sharing one machine's memory tiers.

Switching to a model that is not resident in the fast tier costs ``load_bytes / bw +
reconfig_ns`` (``docs/design/cost-model.md`` s2). This module places the models in tiers
(honouring the machine's ``device.multi_model`` rule), derives the switch rate from a request
mix, says which models the machine can run at all, and gives the switch time a request to the
sized model pays, as a mean and as a P99.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lamport import _core, machine, planner

BYTES = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "fp32": 4.0}


@dataclass(frozen=True)
class Entry:
    """One model of the mix, placed."""

    name: str
    share: float
    weight_bytes_per_device: float
    tier: str = ""
    switch_s: float = 0.0
    fits: bool = True
    reason: str = ""


@dataclass
class Residency:
    """Placement, switch rate and switch time for a mix on one machine."""

    machine: str
    policy: str
    entries: list[Entry]
    switch_rate: float
    mean_switch_s: float
    max_switch_s: float
    reconfig_note: str
    focus: str | None = None
    focus_mean_s: float = 0.0
    focus_p99_s: float = 0.0
    notes: list[str] = field(default_factory=list)

    def entry(self, name: str) -> Entry | None:
        return next((e for e in self.entries if e.name == name), None)

    def to_json(self) -> dict[str, Any]:
        return {
            "machine": self.machine,
            "policy": self.policy,
            "reconfig": self.reconfig_note,
            "switch_probability": self.switch_rate,
            "mean_ttft_added_s": self.mean_switch_s,
            "worst_ttft_added_s": self.max_switch_s,
            "focus_model": self.focus,
            "focus_mean_ttft_added_s": self.focus_mean_s,
            "focus_p99_ttft_added_s": self.focus_p99_s,
            "models": [
                {
                    "model": e.name,
                    "share": e.share,
                    "tier": e.tier,
                    "runs_on_machine": e.fits,
                    "reason": e.reason,
                    "weight_bytes_per_device": e.weight_bytes_per_device,
                    "switch_s": e.switch_s,
                }
                for e in self.entries
            ],
            "notes": self.notes,
        }


def parse_mix(items: list[str]) -> list[tuple[str, float]]:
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
        if not s > 0:
            raise ValueError(f"--mix share must be > 0: {it!r}")
        out.append((path, s))
    if len({p for p, _ in out}) != len(out):
        raise ValueError("--mix names a model twice")
    total = sum(s for _, s in out)
    return [(p, s / total) for p, s in out]


def same_model(a: str | Path, b: str | Path) -> bool:
    """Whether two ``--model`` style paths name the same config."""
    return Path(planner._config_path(a)).resolve() == Path(planner._config_path(b)).resolve()


def weight_bytes_per_device(
    model: str | Path, n_devices: int, weight_format: str = "bf16"
) -> float:
    """Weights per device if the model is sharded over all ``n_devices``."""
    _, summary = _core.model_spec(str(planner._config_path(model)))
    params = float(json.loads(summary)["total_params"])
    return params * BYTES.get(weight_format, 2.0) / n_devices


def switch_probability(shares: list[float]) -> float:
    """Chance consecutive requests (independent draws from the mix) target different models."""
    return 1.0 - sum(s * s for s in shares)


def focus_tail(share: float, switch_s: float, quantile: float = 0.99) -> tuple[float, float]:
    """Mean and quantile of the switch time a request *to one model* pays. With independent
    arrivals it follows another model with probability ``1 - share`` and then pays
    ``switch_s``, else nothing: the quantile is ``switch_s`` when that probability exceeds
    ``1 - quantile``, else 0."""
    miss = 1.0 - share
    return miss * switch_s, (switch_s if miss > 1.0 - quantile else 0.0)


def _tier_bw(dev: dict[str, Any], tier: dict[str, Any]) -> float:
    """Read bandwidth of a tier: its path's, or its own cap if lower."""
    path = next(p for p in dev["paths"] if p["id"] == tier["path"])
    bw = float(path["read_bytes_per_s"])
    own = tier.get("read_bytes_per_s")
    return min(bw, float(own)) if own else bw


def _reconfig(dev: dict[str, Any], override_s: float | None) -> tuple[float, str]:
    if override_s is not None:
        return override_s, f"{override_s * 1e3:g} ms from --reconfig-ms (assumed, not measured)"
    if dev.get("reconfig_ns") is not None:
        return float(dev["reconfig_ns"]) * 1e-9, "from the machine file (device.reconfig_ns)"
    return 0.0, "not set (device.reconfig_ns missing: reconfiguration costed as free)"


def _place_active_only(
    dev: dict[str, Any], mm: dict[str, Any], wb: dict[str, float], kv_reserve: float
) -> dict[str, tuple[str, float, bool, str]]:
    """The device keeps the active model's weights in the hot tier and every model in the
    store tier: a switch copies the next model store -> hot. A model fits if it fits the hot
    tier alone (less the KV reserve); all of them must fit the store tier together."""
    tiers = {t["name"]: t for t in dev["tiers"]}
    hot, store = tiers[mm["hot_tier"]], tiers[mm["store_tier"]]
    hot_cap = float(hot["capacity_bytes"]) * (1 - kv_reserve)
    store_cap = float(store["capacity_bytes"]) * (1 - kv_reserve)
    load_bw = min(_tier_bw(dev, hot), _tier_bw(dev, store))
    out: dict[str, tuple[str, float, bool, str]] = {}
    store_used = 0.0
    for name, b in sorted(wb.items(), key=lambda kv: kv[1]):
        if b > hot_cap:
            why = (f"{b / 2**30:.1f} GiB/device exceeds the usable {hot_cap / 2**30:.1f} GiB "
                   f"of {hot['name']}")  # fmt: skip
            out[name] = (store["name"], 0.0, False, why)
        elif store_used + b > store_cap:
            out[name] = (store["name"], 0.0, False, f"{store['name']} is full")
        else:
            store_used += b
            out[name] = (store["name"], b / load_bw, True, "")
    return out


def _place_shared(
    dev: dict[str, Any], wb: dict[str, float], share: dict[str, float], kv_reserve: float
) -> dict[str, tuple[str, float, bool, str]]:
    """Models stay resident in the fastest weight tier with room (most requests per byte
    first), else the next; a model in the last tier is copied up to run, at that tier's read
    bandwidth."""
    tiers = [t for t in dev["tiers"] if "weights" in t.get("uses", [])]
    if not tiers:
        raise ValueError("machine has no tier that holds weights")
    free = {t["name"]: float(t["capacity_bytes"]) * (1 - kv_reserve) for t in tiers}
    store = tiers[-1]
    out: dict[str, tuple[str, float, bool, str]] = {}
    for name in sorted(wb, key=lambda n: share[n] / wb[n], reverse=True):
        b = wb[name]
        home = next((t for t in tiers[:-1] if free[t["name"]] >= b), None)
        if home is None:
            if free[store["name"]] < b:
                out[name] = (store["name"], 0.0, False, f"{store['name']} is full")
                continue
            home = store
        free[home["name"]] -= b
        load = 0.0 if home is not store else b / min(_tier_bw(dev, store), _tier_bw(dev, tiers[0]))
        out[name] = (home["name"], load, True, "")
    return out


def place(
    mix: list[tuple[str, float]],
    machine_path: str | Path,
    weight_format: str = "bf16",
    kv_reserve: float = 0.25,
    *,
    reconfig_s: float | None = None,
    focus: str | None = None,
) -> Residency:
    """Place ``mix`` on a machine. ``reconfig_s`` overrides the machine file's
    ``device.reconfig_ns`` (an assumption, reported as one); ``focus`` names the mix entry the
    plan is for, whose requests' switch time is returned as a mean and a P99."""
    if not 0 <= kv_reserve < 1:
        raise ValueError("--kv-reserve must be in [0, 1)")
    m = machine.load(machine_path).data
    n = int(m["device_count"])
    dev = m["device"]
    names = [p for p, _ in mix]
    if focus is not None and focus not in names:
        raise ValueError("the sized model (--model) must be one of the --mix models")
    share = dict(mix)
    wb = {p: weight_bytes_per_device(p, n, weight_format) for p in names}
    if m["cost_kind"] == "dataflow":
        reconfig, note = _reconfig(dev, reconfig_s)
    else:  # only dataflow machines reconfigure between graphs
        reconfig, note = 0.0, f"not applicable ({m['cost_kind']} machine)"
    mm = dev.get("multi_model")
    policy = "active_only" if mm else "shared"
    placed = (_place_active_only(dev, mm, wb, kv_reserve) if mm
              else _place_shared(dev, wb, share, kv_reserve))  # fmt: skip
    entries = [
        Entry(p, share[p], wb[p], placed[p][0], placed[p][1] + reconfig if placed[p][2] else 0.0,
              placed[p][2], placed[p][3])
        for p in names
    ]  # fmt: skip
    # Requests for a model the machine can't hold go elsewhere: the rest share it.
    run = [e for e in entries if e.fits]
    total = sum(e.share for e in run)
    notes = [f"{e.name} does not run on this machine: {e.reason}" for e in entries if not e.fits]
    sw = switch_probability([e.share / total for e in run]) if total else 0.0
    mean = sum(e.share / total * (1 - e.share / total) * e.switch_s for e in run) if total else 0.0
    fe = next((e for e in run if e.name == focus), None)
    if focus is not None and fe is None:
        raise ValueError(f"{focus} does not run on {m['name']}: "
                         f"{next(e.reason for e in entries if e.name == focus)}")  # fmt: skip
    f_mean, f_p99 = focus_tail(fe.share / total, fe.switch_s) if fe else (0.0, 0.0)
    worst = max((e.switch_s for e in run), default=0.0) if len(run) > 1 else 0.0
    return Residency(m["name"], policy, entries, sw, mean, worst, note, focus, f_mean, f_p99,
                     notes)  # fmt: skip


def report(r: Residency) -> str:
    lines = [
        f"multi-model residency on {r.machine} ({r.policy}; reconfiguration {r.reconfig_note}):"
    ]
    for e in r.entries:
        gib = e.weight_bytes_per_device / 2**30
        if e.fits:
            lines.append(
                f"  {e.name}: {e.share:.0%} of requests, {gib:.2f} GiB/device in {e.tier}, "
                f"switch-in {e.switch_s * 1e3:.1f} ms"
            )
        else:
            lines.append(f"  {e.name}: {e.share:.0%} of requests, DOES NOT RUN: {e.reason}")
    lines.append(
        f"  P(switch) {r.switch_rate:.2f}, mean TTFT added over all requests "
        f"{r.mean_switch_s * 1e3:.1f} ms, worst {r.max_switch_s * 1e3:.1f} ms"
    )
    if r.focus is not None:
        lines.append(
            f"  for requests to {r.focus}: mean +{r.focus_mean_s * 1e3:.1f} ms, "
            f"P99 +{r.focus_p99_s * 1e3:.1f} ms"
        )
    lines += [f"  note: {n}" for n in r.notes]
    return "\n".join(lines)
