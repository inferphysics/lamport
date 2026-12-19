"""Energy per token: requests/s per kW and joules per output token for a layout (#232).

A machine file's ``power`` block gives each device's idle and full-rate watts and the host's
watts. A layout's draw on one machine is:

- **prefill instances:** idle + (full - idle) * load, where the load is the instance's busy
  fraction, ``λ / (n · rate)`` (an M/G/1 server is busy that share of the time);
- **decode and colocated instances:** full-rate watts. They step continuously while any request
  is in flight, and a decode step reads the weights whatever the batch. Measured decode draw is
  often below the board limit, so this is an upper bound and requests/s per kW a lower bound;
- **devices no instance uses:** idle watts; and the **host**, whenever the machine is on.

Joules per output token divide the whole draw, prefill included, by the output tokens served.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

# Roles whose instances are busy only while serving a prompt; the others step continuously.
_LOAD_FOLLOWING = {"prefill"}


def power(machine: dict[str, Any]) -> dict[str, Any] | None:
    """The machine file's ``power`` block, or None when it has none."""
    p = machine.get("power")
    return None if p is None else dict(p)


def role_loads(lay: Any, roles: Iterable[str] | None = None) -> list[tuple[str, int, int, float]]:
    """``(role, instances, devices each, load)`` for the layout's roles (all, or ``roles``)."""
    out = []
    for role, n in lay.instances.items():
        if roles is not None and role not in roles:
            continue
        pool = lay.pools[role]
        cap = n * pool.rate
        load = min(1.0, lay.requests_per_s / cap) if cap > 0 else 0.0
        out.append((role, n, pool.devices, load))
    return out


def machine_watts(
    pw: dict[str, Any], device_count: int, loads: Iterable[tuple[str, int, int, float]]
) -> float:
    """Watts one machine draws running these instances."""
    idle, full = float(pw["device_idle_w"]), float(pw["device_max_w"])
    used, watts = 0, float(pw.get("host_w", 0.0))
    for role, n, devices, load in loads:
        busy = load if role in _LOAD_FOLLOWING else 1.0
        watts += n * devices * (idle + (full - idle) * busy)
        used += n * devices
    if used > device_count:
        raise ValueError(f"the layout uses {used} devices; the machine has {device_count}")
    return watts + (device_count - used) * idle


def figures(
    watts: float, requests_per_s: float, output_mean: float, confidence: Iterable[str]
) -> dict[str, Any]:
    """Requests/s per kW and joules per output token at ``watts``."""
    tokens = requests_per_s * output_mean
    return {
        "watts": watts,
        "requests_per_s_per_kw": requests_per_s / (watts / 1e3) if watts > 0 else None,
        "joules_per_output_token": watts / tokens if tokens > 0 else None,
        "power_confidence": _weakest(confidence),
    }


def layout_energy(machine: dict[str, Any], lay: Any, output_mean: float) -> dict[str, Any] | None:
    """Energy figures for a layout on one machine, or None without power figures."""
    pw = power(machine)
    if pw is None or lay is None:
        return None
    w = machine_watts(pw, int(machine["device_count"]), role_loads(lay))
    return figures(w, lay.requests_per_s, output_mean, [pw["source"]["confidence"]])


def plan_energy(
    machine: dict[str, Any], devices: int, tokens_per_s: float
) -> dict[str, Any] | None:
    """Tokens/s per kW and joules per output token of one plan (``lamport plan``) on
    ``devices`` devices, stepping continuously at ``tokens_per_s``; None without power."""
    pw = power(machine)
    if pw is None:
        return None
    w = machine_watts(pw, int(machine["device_count"]), [("decode", 1, devices, 1.0)])
    return {
        "watts": w,
        "tokens_per_s_per_kw": tokens_per_s / (w / 1e3),
        "joules_per_output_token": w / tokens_per_s if tokens_per_s > 0 else None,
        "power_confidence": pw["source"]["confidence"],
    }


# Weakest first, as in the machine report's ``weakest_confidence``.
_ORDER = ["assumed", "vendor_claim", "paper", "vendor_doc", "measured"]


def _weakest(confidence: Iterable[str]) -> str:
    return min(confidence, key=_ORDER.index)


def line(e: dict[str, Any] | None) -> str:
    """One report line for :func:`figures`, or an empty string."""
    if e is None or e["requests_per_s_per_kw"] is None:
        return ""
    return (f"  energy: {e['requests_per_s_per_kw']:.2f} req/s per kW, "
            f"{e['joules_per_output_token']:.2f} J per output token at "
            f"{e['watts'] / 1e3:.2f} kW (power figures: {e['power_confidence']})")  # fmt: skip
