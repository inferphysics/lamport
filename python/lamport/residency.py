"""Multi-model residency: several models sharing one machine's memory tiers.

Switching to a model that is not resident in the fastest weight tier costs
``load_bytes / bw + reconfig_ns`` (``docs/design/cost-model.md`` s2). This module places the
models in tiers, derives the switch rate from a request mix, and charges the switch time to TTFT.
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
    """One model of the mix."""

    name: str
    share: float
    weight_bytes_per_device: float
    tier: str = ""
    switch_s: float = 0.0


@dataclass
class Residency:
    """Placement, switch rate and switch time for a mix on one machine."""

    machine: str
    entries: list[Entry]
    switch_rate: float
    mean_switch_s: float
    max_switch_s: float
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "machine": self.machine,
            "switch_probability": self.switch_rate,
            "mean_ttft_added_s": self.mean_switch_s,
            "worst_ttft_added_s": self.max_switch_s,
            "models": [
                {
                    "model": e.name,
                    "share": e.share,
                    "tier": e.tier,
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
        s = float(share)
        if s <= 0:
            raise ValueError(f"--mix share must be > 0: {it!r}")
        out.append((path, s))
    total = sum(s for _, s in out)
    return [(p, s / total) for p, s in out]


def weight_bytes_per_device(
    model: str | Path, n_devices: int, weight_format: str = "bf16"
) -> float:
    _, summary = _core.model_spec(str(planner._config_path(model)))
    params = float(json.loads(summary)["total_params"])
    return params * BYTES.get(weight_format, 2.0) / n_devices


def switch_probability(shares: list[float]) -> float:
    """Chance consecutive requests (independent draws from the mix) target different models."""
    return 1.0 - sum(s * s for s in shares)


def place(
    mix: list[tuple[str, float]],
    machine_path: str | Path,
    weight_format: str = "bf16",
    kv_reserve: float = 0.25,
) -> Residency:
    """Greedy placement: models by share per byte go to the fastest weight tier with room
    (``kv_reserve`` of each tier is kept for KV), else the next, ending in the slowest."""
    m = machine.load(machine_path).data
    n = int(m["device_count"])
    dev = m["device"]
    paths = {p["id"]: float(p["read_bytes_per_s"]) for p in dev["paths"]}
    tiers = [t for t in dev["tiers"] if "weights" in t.get("uses", [])]
    if not tiers:
        raise ValueError("machine has no tier that holds weights")
    # tiers in file order are fastest first; the last one is the backing store
    free = {t["name"]: float(t["capacity_bytes"]) * (1 - kv_reserve) for t in tiers}
    store = tiers[-1]
    reconfig = float(dev.get("reconfig_ns") or 0.0) * 1e-9
    notes: list[str] = []
    if dev.get("reconfig_ns") is None:
        notes.append("device.reconfig_ns missing: reconfiguration is costed as free")
    wb = {p: weight_bytes_per_device(p, n, weight_format) for p, _ in mix}
    order = sorted(mix, key=lambda x: x[1] / wb[x[0]], reverse=True)
    entries: list[Entry] = []
    for path, share in order:
        b = wb[path]
        home = store
        for t in tiers[:-1]:
            if free[t["name"]] >= b:
                home = t
                break
        free[home["name"]] -= b
        resident_fast = home is not store
        load = 0.0 if resident_fast else b / min(paths[store["path"]], paths[tiers[0]["path"]])
        entries.append(Entry(str(path), share, b, home["name"], load + reconfig))
    if free[store["name"]] < 0:
        notes.append(f"weights exceed tier {store['name']}: the mix does not fit")
    p_sw = switch_probability([e.share for e in entries])
    # a request is a switch into model j with probability p_j * (1 - p_j)
    mean = sum(e.share * (1 - e.share) * e.switch_s for e in entries)
    return Residency(m["name"], entries, p_sw, mean, max(e.switch_s for e in entries), notes)


def report(r: Residency) -> str:
    lines = [f"multi-model residency on {r.machine}:"]
    for e in r.entries:
        gib = e.weight_bytes_per_device / 2**30
        lines.append(
            f"  {e.name}: {e.share:.0%} of requests, {gib:.2f} GiB/device in {e.tier}, "
            f"switch-in {e.switch_s * 1e3:.1f} ms"
        )
    lines.append(
        f"  P(switch) {r.switch_rate:.2f}, mean TTFT added {r.mean_switch_s * 1e3:.1f} ms, "
        f"worst {r.max_switch_s * 1e3:.1f} ms"
    )
    lines += [f"  note: {n}" for n in r.notes]
    return "\n".join(lines)
