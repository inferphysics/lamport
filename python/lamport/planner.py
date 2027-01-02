"""Plan: search splits and placement in the Rust core; return the plan IR (``plan-v1``) and,
optionally, the vendor-neutral export (``plan-export-v1``)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from lamport import _core, machine
from lamport.speculative import Speculative

if TYPE_CHECKING:
    from lamport.simulate import ReplacementTiming

Mode = Literal["hal", "engine"]
RankBy = Literal["tpot", "serving"]


def _config_path(model: str | Path) -> Path:
    p = Path(model)
    return p / "config.json" if p.is_dir() else p


def _include_engine_groups(result: dict[str, Any] | None, include: bool) -> dict[str, Any] | None:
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
    replacement: ReplacementTiming | None = None,
    kv_probability: float | None = None,
    exact_stages: bool = False,
    knobs: Sequence[str] = (),
    speculative: Speculative | None = None,
    include_engine_groups: bool = False,
    rank_by: RankBy = "tpot",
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

    ``rank_by="serving"`` (with a workload) ranks splits by time per token with prompt reading
    counted (``cost-model.md`` §12), not by one decode step. The result then has a ``serving``
    record; the plan's prediction is still the decode step.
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
    ws: dict[str, Any] = {}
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
    kw: dict[str, Any] = dict(
        groups=groups, mode=mode, tpot_target_s=tpot_target_s, export=export,
        engines=engines, max_model_len=max_model_len,
        usd_per_device_hour=usd_per_device_hour, workload_sha256=workload_sha256,
        redundant_per_rank=redundant_per_rank, uneven_stages=uneven_stages,
        images_per_request=images, exact_stages=exact_stages, knobs=knobs,
        serving_lengths=_serving_lengths(ws) if rank_by == "serving" else None,
    )  # fmt: skip
    result = _resident_or_offload(
        search_state(cm, base, state, n, **kw),
        lambda b: search_state(cm, base, _subset(state, b), n, **kw),
        len(state["contexts"]), tpot_target_s,
    )  # fmt: skip
    if result is not None and workload is not None and simulate_requests > 0:
        from lamport import simulate  # noqa: PLC0415

        try:
            result["load"] = simulate.under_load(
                cm.step_time, result["plan"], str(workload),
                concurrency=len(state["contexts"]),
                tpot_s=float(result["ir"]["prediction"]["tpot_s"]),
                requests=simulate_requests, max_model_len=max_model_len,
                images_per_request=images, replacement=replacement,
            )  # fmt: skip
        except ValueError as e:
            result["load"] = {"error": str(e)}
    return _include_engine_groups(result, include_engine_groups)


def _serving_lengths(ws: Mapping[str, Any]) -> tuple[int, float]:
    """Mean prompt and output length of a workload (``CostModel.workload_state``), to count
    prompt reading with."""
    if not ws:
        raise ValueError("ranking by serving needs a workload file (its prompt and output lengths)")
    if ws["prefix_cache"]:
        raise ValueError("ranking by serving doesn't model a prefix cache yet: it would charge "
                         "reading for cached tokens")  # fmt: skip
    return max(round(ws["mean_prompt_tokens"]), 1), float(ws["mean_output_tokens"])


def _offloaded(result: dict[str, Any]) -> float:
    """Weight bytes per device the plan's engine launch offloads to host memory (#376)."""
    return float(result["ir"]["analysis"].get("offloaded_weight_bytes", 0.0))


def _subset(state: dict[str, Any], b: int) -> dict[str, Any]:
    """``b`` of the state's contexts, evenly spread (every ``C/b``-th), as a decode pool's
    batch states are."""
    ctx = state["contexts"]
    step = len(ctx) / b
    return {**state, "contexts": [ctx[int(i * step + step / 2)] for i in range(b)]}


def _resident_or_offload(
    offload: dict[str, Any] | None,
    at: Callable[[int], dict[str, Any] | None],
    clients: int,
    tpot_target_s: float | None,
) -> dict[str, Any] | None:
    """The better of the offload plan for all ``clients`` and the resident plan for the most
    requests that fit with nothing offloaded, the rest waiting for a slot (#376).

    The engine admits as many requests as the resident plan has slots (``--max-num-seqs``) and
    queues the rest, so the closed-loop rate is the batch over its TPOT either way: compared
    as goodput with a TPOT target (throughput if it meets the target, else 0), else as
    throughput. The largest resident batch is found by bisection: a smaller batch needs less
    KV, so one that fits implies every smaller one does. The chosen result carries an
    ``admission`` record of both. A plan that offloads nothing (or a single client, or no
    plan) is returned as it is."""
    if offload is None or clients < 2 or _offloaded(offload) == 0:
        return offload
    lo, hi, best = 1, clients - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        r = at(mid)
        if r is not None and _offloaded(r) == 0:
            best, lo = (mid, r), mid + 1
        else:
            hi = mid - 1

    def rate(r: dict[str, Any]) -> float:
        p = r["ir"]["prediction"]
        tp = float(r.get("serving", p)["throughput_tok_s"])
        return tp if tpot_target_s is None or float(p["tpot_s"]) <= tpot_target_s else 0.0

    def summary(r: dict[str, Any], slots: int) -> dict[str, Any]:
        p = r["ir"]["prediction"]
        return {"slots": slots, "tpot_s": float(p["tpot_s"]),
                "throughput_tok_s": float(p["throughput_tok_s"]),
                "offloaded_weight_bytes": _offloaded(r)}  # fmt: skip

    admission: dict[str, Any] = {
        "clients": clients,
        "offload": summary(offload, clients),
        "resident": None,
        "chosen": "offload",
        "compared_on": "goodput" if tpot_target_s else "throughput",
    }
    if best is None:
        return {**offload, "admission": admission}
    b, resident = best
    admission["resident"] = summary(resident, b)
    if rate(resident) > rate(offload):
        admission["chosen"] = "resident"
        return {**resident, "admission": admission}
    return {**offload, "admission": admission}


def tpot_floor(
    cm: Any,
    base: dict[str, Any],
    state: dict[str, Any],
    n: int,
    *,
    groups: Sequence[int] = (1,),
    engines: Sequence[str] = (),
    redundant_per_rank: Sequence[int] = (0,),
    uneven_stages: bool = True,
    exact_stages: bool = False,
    knobs: Sequence[str] = (),
    mode: Mode = "engine",
    limit: float | None = None,
    eval_states: Sequence[dict[str, Any]] | None = None,
) -> float | None:
    """A lower bound on the TPOT of every plan :func:`search_state` can return for ``state`` on
    ``n`` devices (same split-space arguments), from the bounds its search prunes by, without
    any placement; None if no split is valid (#365).

    With ``limit``, a split whose cheap bound is below it also takes the capacity-aware LP
    relaxation of its placement in ``mode``: still a lower bound, and far tighter when weights
    spill to a slow tier, so a caller comparing the floor with ``limit`` can rule out more.

    With ``eval_states``, the candidate splits are still those of ``state``, but each is bounded
    at every one of ``eval_states`` and keeps the least: a bound on any of those splits' TPOT at
    any of those states (a colocated instance runs its batch plan at fewer decodes)."""
    out: float | None = cm.tpot_floor(json.dumps(base), json.dumps(state), n, list(groups),
                                      list(engines), list(redundant_per_rank), uneven_stages,
                                      exact_stages, list(knobs), mode, limit,
                                      None if eval_states is None
                                      else json.dumps(list(eval_states)))  # fmt: skip
    return out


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
    serving_lengths: tuple[int, float] | None = None,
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
        serving_lengths,
    )
    if out is None:
        return None
    result: dict[str, Any] = json.loads(out)
    return result
