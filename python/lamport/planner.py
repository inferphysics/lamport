"""Plan: search splits and placement in the Rust core; return the plan IR (``plan-v1``) and,
optionally, the vendor-neutral export (``plan-export-v1``)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from lamport import _core, machine
from lamport.speculative import Speculative

Mode = Literal["hal", "engine"]


def _config_path(model: str | Path) -> Path:
    p = Path(model)
    return p / "config.json" if p.is_dir() else p


def _include_engine_groups(
    result: dict[str, Any] | None, include: bool
) -> dict[str, Any] | None:
    if result is not None and not include:
        result.pop("engine_groups", None)
    return result


def plan(
    model: str | Path,
    machine_path: str | Path,
    *,
    concurrency: int | None = None,
    context: float | None = None,
    workload: str | Path | None = None,
    devices: int | None = None,
    weight_format: str = "bf16",
    kv_format: str = "bf16",
    compute_format: str | None = None,
    expert_format: str | None = None,
    state_format: str | None = None,
    lora: Mapping[str, int] | None = None,
    groups: Sequence[int] = (1,),
    mode: Mode = "hal",
    tpot_target_s: float | None = None,
    export: bool = False,
    calibration: str | Path | None = None,
    engines: Sequence[str] = (),
    max_model_len: int | None = None,
    usd_per_device_hour: float | None = None,
    redundant_per_rank: Sequence[int] = (0,),
    uneven_stages: bool = True,
    simulate_requests: int = 0,
    kv_probability: float | None = None,
    exact_stages: bool = False,
    knobs: Sequence[str] = (),
    speculative: Speculative | None = None,
    include_engine_groups: bool = False,
) -> dict[str, Any] | None:
    """Best plan for ``concurrency`` requests at ``context`` tokens, or for a ``workload-v1``
    file (steady-state batch contexts, expert skew, TPOT target); ``None`` if nothing fits.
    An explicit ``tpot_target_s`` overrides the workload's.

    Returns ``{"ir": plan-v1, "export": plan-export-v1 | None, "search": statistics,
    "plan": the cost-model plan}``.
    ``calibration`` is a ``<name>.calib.yaml`` from ``lamport calibrate fit``; its hash is
    recorded in the plan's provenance.

    ``exact_stages`` searches every division of the layers among pipeline stages, exactly and
    jointly with placement (``SplitSpace::stages``), instead of even stages rebalanced by a
    heuristic: seconds on dense models, minutes on large MoE models.

    ``kv_probability`` (with a workload) sizes KV capacity so the KV of a batch of
    independent requests drawn from the workload fits on a step with that probability, instead
    of fitting the steady-state batch, whose total is the mean (``cost-model.md``).

    ``speculative`` plans speculative decoding: its draft length and acceptance go into the
    state, and its draft model (else the MTP layers) is costed and placed on the last stage.
    """
    m = machine.load(machine_path)
    n = devices or int(m.data["device_count"])
    cm = _core.CostModel(
        str(_config_path(model)),
        str(machine_path),
        "{}",
        None if calibration is None else str(calibration),
        None if speculative is None or speculative.draft_model is None
        else str(speculative.draft_model),
    )  # fmt: skip
    base: dict[str, Any] = {"weight_format": weight_format, "kv_format": kv_format,
            "compute_format": compute_format}  # fmt: skip
    if expert_format is not None:
        base["expert_format"] = expert_format
    if state_format is not None:
        base["state_format"] = state_format
    if lora is not None:
        base["lora"] = dict(lora)
    workload_sha256 = None
    images = 0.0
    if workload is not None:
        if concurrency is not None or context is not None:
            raise ValueError("give a workload file or concurrency and context, not both")
        ws = json.loads(cm.workload_state(str(workload), kv_probability))
        state = ws["state"]
        workload_sha256 = ws["sha256"]
        images = float(ws.get("images_per_request", 0.0))
        if tpot_target_s is None:
            tpot_target_s = ws["tpot_target_s"]
    elif kv_probability is not None:
        raise ValueError("a KV probability needs a workload file (its context distribution)")
    elif concurrency is None or context is None:
        raise ValueError("give a workload file, or both concurrency and context")
    else:
        state = {"contexts": [float(context)] * concurrency}
    if speculative is not None:
        state = speculative.apply(state)
    result = search_state(
        cm, base, state, n,
        groups=groups, mode=mode, tpot_target_s=tpot_target_s, export=export,
        engines=engines, max_model_len=max_model_len,
        usd_per_device_hour=usd_per_device_hour, workload_sha256=workload_sha256,
        redundant_per_rank=redundant_per_rank, uneven_stages=uneven_stages,
        images_per_request=images, exact_stages=exact_stages, knobs=knobs,
    )  # fmt: skip
    if result is not None and workload is not None and simulate_requests > 0:
        from lamport import simulate  # noqa: PLC0415

        try:
            result["load"] = simulate.under_load(
                cm.step_time, result["plan"], str(workload),
                concurrency=len(state["contexts"]),
                tpot_s=float(result["ir"]["prediction"]["tpot_s"]),
                requests=simulate_requests, max_model_len=max_model_len,
                images_per_request=images,
            )  # fmt: skip
        except ValueError as e:
            result["load"] = {"error": str(e)}
    return _include_engine_groups(result, include_engine_groups)


def search_state(
    cm: Any,
    base: dict[str, Any],
    state: dict[str, Any],
    n: int,
    *,
    groups: Sequence[int] = (1,),
    mode: Mode = "engine",
    tpot_target_s: float | None = None,
    export: bool = False,
    engines: Sequence[str] = (),
    max_model_len: int | None = None,
    usd_per_device_hour: float | None = None,
    workload_sha256: str | None = None,
    redundant_per_rank: Sequence[int] = (0,),
    uneven_stages: bool = True,
    launch_options: dict[str, Any] | None = None,
    images_per_request: float = 0.0,
    exact_stages: bool = False,
    knobs: Sequence[str] = (),
) -> dict[str, Any] | None:
    """The best plan on ``n`` devices for an explicit cost-model ``state`` (e.g. a prefill
    chunk); ``cm`` is a ``_core.CostModel``. Same result shape as :func:`plan`, plus ``plan``
    (the cost-model plan, for further ``cm.step`` calls)."""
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
        workload_sha256,
        list(redundant_per_rank),
        uneven_stages,
        None if launch_options is None else json.dumps(launch_options),
        images_per_request,
        exact_stages,
        list(knobs),
    )
    if out is None:
        return None
    result: dict[str, Any] = json.loads(out)
    return result
