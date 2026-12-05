"""Plan: search splits and placement in the Rust core; return the plan IR (``plan-v1``) and,
optionally, the vendor-neutral export (``plan-export-v1``)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from lamport import _core, machine

Mode = Literal["hal", "engine"]


def _config_path(model: str | Path) -> Path:
    p = Path(model)
    return p / "config.json" if p.is_dir() else p


def plan(
    model: str | Path,
    machine_path: str | Path,
    *,
    concurrency: int,
    context: float,
    devices: int | None = None,
    weight_format: str = "bf16",
    kv_format: str = "bf16",
    compute_format: str | None = None,
    groups: Sequence[int] = (1,),
    mode: Mode = "hal",
    tpot_target_s: float | None = None,
    export: bool = False,
    calibration: str | Path | None = None,
    engines: Sequence[str] = (),
    max_model_len: int | None = None,
    usd_per_device_hour: float | None = None,
) -> dict[str, Any] | None:
    """Best plan for ``concurrency`` requests at ``context`` tokens; ``None`` if nothing fits.

    Returns ``{"ir": plan-v1, "export": plan-export-v1 | None, "search": statistics}``.
    ``calibration`` is a ``<name>.calib.yaml`` from ``lamport calibrate fit``; its hash is
    recorded in the plan's provenance.
    """
    m = machine.load(machine_path)
    n = devices or int(m.data["device_count"])
    cm = _core.CostModel(
        str(_config_path(model)),
        str(machine_path),
        "{}",
        None if calibration is None else str(calibration),
    )
    base = {"weight_format": weight_format, "kv_format": kv_format,
            "compute_format": compute_format}  # fmt: skip
    state = {"contexts": [float(context)] * concurrency}
    out = cm.plan(
        json.dumps(base),
        json.dumps(state),
        n,
        list(groups),
        mode,
        tpot_target_s,
        export,
        list(engines),
        max_model_len,
        usd_per_device_hour,
    )
    if out is None:
        return None
    result: dict[str, Any] = json.loads(out)
    return result
