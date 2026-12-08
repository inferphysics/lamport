"""Pre-silicon sizing: how the best plan changes as one machine parameter varies.

Each value runs the full planner (Rust split search + exact placement) on a what-if copy of the
machine. Parameters are named by path:

- ``tier.<name>.capacity_bytes``, ``tier.<name>.read_bytes_per_s`` (the tier's path bandwidth)
- ``level.<name>.bytes_per_s``, ``level.<name>.hop_ns``
- ``peak.<format>`` (FLOPS), ``efficiency.<decode|prefill|attention>``

Values use the machine-file unit rules (``"256MB"``, ``"2TB/s"``, plain numbers). A varied machine
is hypothetical, so its ``vendor_totals`` are dropped.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lamport import _core, machine

_DIMS = {"capacity_bytes": "bytes", "read_bytes_per_s": "bytes_per_s",
         "bytes_per_s": "bytes_per_s", "hop_ns": "ns"}  # fmt: skip


@dataclass(frozen=True)
class SizingRow:
    """Best plan at one parameter value."""

    value: float
    feasible: bool
    tpot_s: float | None
    throughput_tok_s: float | None
    split: dict[str, Any] | None
    bottlenecks: dict[str, int]


def parse_value(param: str, text: str) -> float:
    """A parameter value with exact unit rules (numbers for peaks and efficiencies)."""
    field = param.rsplit(".", 1)[-1]
    dim = _DIMS.get(field)
    if dim is None:
        return float(text)
    return _core.parse_quantity(dim, text)


def vary(m: dict[str, Any], param: str, value: float) -> dict[str, Any]:
    """A what-if copy of a normalized machine with one parameter set."""
    out = copy.deepcopy(m)
    out.pop("vendor_totals", None)
    kind, _, rest = param.partition(".")
    if kind == "tier":
        name, field = rest.rsplit(".", 1)
        tier = next((t for t in out["device"]["tiers"] if t["name"] == name), None)
        if tier is None:
            raise ValueError(f"unknown tier {name!r}")
        if field == "capacity_bytes":
            tier["capacity_bytes"] = value
        elif field == "read_bytes_per_s":
            path = next(p for p in out["device"]["paths"] if p["id"] == tier["path"])
            path["read_bytes_per_s"] = value
            tier.pop("read_bytes_per_s", None)
        else:
            raise ValueError(f"unsupported tier field {field!r}")
    elif kind == "level":
        name, field = rest.rsplit(".", 1)
        level = next((lv for lv in out["topology"] if lv["level"] == name), None)
        if level is None or field not in ("bytes_per_s", "hop_ns"):
            raise ValueError(f"unknown level parameter {param!r}")
        level[field] = value
    elif kind == "peak":
        out["device"]["compute"]["peak_flops_per_s"][rest] = value
    elif kind == "efficiency":
        if rest not in ("decode", "prefill", "attention"):
            raise ValueError(f"unknown efficiency kind {rest!r}")
        out["device"]["compute"]["efficiency"][rest] = value
    else:
        raise ValueError(f"unknown parameter {param!r}")
    return out


def size(
    model: str | Path,
    machine_path: str | Path,
    param: str,
    values: Sequence[float],
    *,
    concurrency: int,
    context: float,
    weight_format: str = "bf16",
    kv_format: str = "bf16",
    compute_format: str | None = None,
    expert_format: str | None = None,
    state_format: str | None = None,
    lora: Mapping[str, int] | None = None,
    groups: Sequence[int] = (1,),
    mode: str = "hal",
) -> list[SizingRow]:
    """Best plan for each value of ``param``."""
    base_machine = machine.load(machine_path).data
    config = Path(model) / "config.json" if Path(model).is_dir() else Path(model)
    base: dict[str, object] = {"weight_format": weight_format, "kv_format": kv_format,
                               "compute_format": compute_format}  # fmt: skip
    if expert_format is not None:
        base["expert_format"] = expert_format
    if state_format is not None:
        base["state_format"] = state_format
    if lora is not None:
        base["lora"] = dict(lora)
    plan = json.dumps(base)
    state = json.dumps({"contexts": [float(context)] * concurrency})
    rows = []
    for v in values:
        m = vary(base_machine, param, v)
        cm = _core.CostModel.from_machine_json(str(config), json.dumps(m))
        r = json.loads(cm.search(plan, state, int(m["device_count"]), list(groups), mode))
        best = r["best"]
        if best is None:
            rows.append(SizingRow(v, False, None, None, None, {}))
            continue
        step, p = best["step"], best["plan"]
        bn: dict[str, int] = {}
        for lc in step["layers"]:
            bn[lc["bottleneck"]] = bn.get(lc["bottleneck"], 0) + 1
        split = {k: p[k] for k in ("tp", "dp", "pp", "expert_parallel", "groups_in_flight")}
        rows.append(SizingRow(v, True, step["tpot"], step["throughput"], split, bn))
    return rows
