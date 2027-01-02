"""The ``lamport`` command line."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from lamport import (
    __version__,
    _core,
    afd,
    bench,
    burst,
    detect,
    disagg,
    energy,
    graph,
    machine,
    measure,
    model,
    orchestrators,
    planner,
    pricemap,
    public,
    report,
    residency,
    robust,
    serve,
    silicon,
    sizing,
    speculative,
    tail,
    vendor,
)
from lamport.hal.api import HalError
from lamport.simulate import ReplacementTiming, replacement_summary


def _check(args: argparse.Namespace) -> int:
    status = 0
    for path in args.files:
        try:
            result = machine.check(path)
        except (OSError, ValueError) as e:
            print(f"{path}: {e}", file=sys.stderr)
            status = 1
            continue
        verdict = "ok" if result.ok else "FAILED"
        conf = result.weakest_confidence or "none"
        print(f"{path}: {verdict} (sha256 {result.machine.sha256[:12]}, weakest source: {conf})")
        for issue in result.issues:
            print(f"  {issue}")
        if not result.ok:
            status = 1
    return status


def _replacement_timing(path: str) -> ReplacementTiming:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["itl_s"] = tuple((c, t) for c, t in data["itl_s"])
        return ReplacementTiming(**data)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as e:
        raise argparse.ArgumentTypeError(f"invalid replacement timing: {e}") from e


def _add_replacement_timing(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--replacement-timing",
        type=_replacement_timing,
        metavar="FILE",
        help="closed-loop median TTFT/ITL measurements for this deployment (JSON); "
        "calibrate only simulated colocated prompt times",
    )


def _plan(args: argparse.Namespace) -> int:
    try:
        if args.replacement_timing and (
            not args.workload
            or args.sim_requests <= 0
            or args.mix
            or len(set(args.engine or [])) > 1
        ):
            raise ValueError("--replacement-timing needs a simulated workload and one engine")
        if len(set(args.engine or [])) > 1 and (
            args.calibration == "public" or args.engine_calibration
        ):
            return _plan_engine_comparison(args)
        return _plan_checked(args)
    except ValueError as e:
        print(f"lamport plan: {e}", file=sys.stderr)
        return 2


def _print_load(load: dict[str, Any] | None) -> None:
    if not load:
        return
    if "prompt_scale" in load:
        print(replacement_summary(load))
    if "error" in load:
        print(f"TTFT under load: not simulated ({load['error']})")
    elif load["ttft_s"] is None:
        print("under load (simulated): the plan doesn't keep up with any arrival rate tried")
    else:
        t = load["ttft_s"]
        print(
            f"under load (simulated, Poisson): keeps up to {load['max_rate']:.2f} req/s "
            f"(decode alone: {load['decode_only_rate']:.2f}); at {load['load']:.0%} of that, "
            f"TTFT p50 {t['p50'] * 1e3:.0f} ms, p99 {t['p99'] * 1e3:.0f} ms, "
            f"TPOT {load['tpot_s']['mean'] * 1e3:.1f} ms"
        )


def _export_frameworks(args: argparse.Namespace, ir: Mapping[str, Any]) -> int:
    targets = [(f, p) for f, p in (("jax-shardy", args.export_shardy),
                                   ("torch-dtensor", args.export_dtensor)) if p]  # fmt: skip
    if not targets:
        return 0
    from lamport import frameworks  # noqa: PLC0415 - only these flags need it

    spec = model.from_hf_config(planner._config_path(args.model)).spec
    doc_m = machine.load(args.machine).data
    for framework, path in targets:
        try:
            doc = frameworks.export(ir, spec, doc_m, framework)
        except frameworks.ExportError as e:
            print(f"lamport plan: no {framework} export: {e}", file=sys.stderr)
            return 1
        _write_json(path, doc)
        print(f"wrote {path} ({framework}; {len(doc['notes'])} notes)")
    return 0


def _print_plan_energy(
    args: argparse.Namespace, split: Mapping[str, Any], pred: Mapping[str, Any]
) -> None:
    devices = int(split["tp"]) * int(split["dp"]) * int(split["pp"])
    e = energy.plan_energy(machine.load(args.machine).data, devices, pred["throughput_tok_s"])
    if e is None or e["joules_per_output_token"] is None:
        return
    print(f"energy: {e['tokens_per_s_per_kw']:.0f} tok/s per kW, "
          f"{e['joules_per_output_token']:.3f} J per output token at {e['watts'] / 1e3:.2f} kW "
          f"(devices at full rate, the rest idle; power figures: "
          f"{e['power_confidence']})")  # fmt: skip


def _print_kv_room(a: Mapping[str, Any], ir: Mapping[str, Any]) -> None:
    room = a.get("kv_room")
    if not room:
        return
    lora = ir.get("lora")
    slots = (f", LoRA {lora['adapters']} x rank {lora['rank']} {room['lora_bytes'] / 2**30:.2f}"
             if lora else "")  # fmt: skip
    gib = {k: room[k] / 2**30 for k in ("weights_bytes", "kv_room_bytes", "limit_bytes")}
    print(f"memory per device ({room['tier']}, stage {room['stage']}): weights "
          f"{gib['weights_bytes']:.2f}{slots}, room for KV {gib['kv_room_bytes']:.2f} of "
          f"{gib['limit_bytes']:.2f} GiB")  # fmt: skip


def _add_lora(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--max-loras",
        type=int,
        metavar="N",
        help="LoRA adapter slots to keep loaded (with --max-lora-rank)",
    )
    p.add_argument("--max-lora-rank", type=int, metavar="R", help="maximum LoRA rank")


def _lora(args: argparse.Namespace) -> dict[str, int] | None:
    if (args.max_loras is None) != (args.max_lora_rank is None):
        raise ValueError("give --max-loras and --max-lora-rank together")
    if args.max_loras is None:
        return None
    return {"adapters": args.max_loras, "rank": args.max_lora_rank}


def _mix_args(args: argparse.Namespace) -> tuple[list[tuple[str, float]], str | None] | None:
    """``--mix``: the parsed mix and which entry is ``--model``; None without ``--mix``."""
    if not args.mix:
        return None
    mix = residency.parse_mix(args.mix)
    focus = next((p for p, _ in mix if residency.same_model(p, args.model)), None)
    if focus is None:
        raise ValueError("--model must be one of the --mix models")
    return mix, focus


def _reconfig_s(args: argparse.Namespace) -> float | None:
    return None if args.reconfig_ms is None else args.reconfig_ms / 1e3


def _plan_mix(args: argparse.Namespace) -> None:
    """``plan --mix``: each model of the mix planned on the machine's hot tier, with its
    switch-in time. A plan sizes one model; the shared machine is sized by ``pd --mix``."""
    got = _mix_args(args)
    if got is None:
        return
    mix, focus = got
    kw = dict(concurrency=args.concurrency, context=args.context, workload=args.workload,
              weight_format=args.weights, kv_format=args.kv, mode="hal")  # fmt: skip
    rows, note = residency.plan_mix(mix, args.machine, kw, reconfig_s=_reconfig_s(args),
                                    focus=focus)  # fmt: skip
    print(residency.plan_mix_report(rows, note, machine.load(args.machine).data["name"]))
    path = Path(args.output).with_suffix(".mix.json")
    m = machine.load(args.machine)
    _write_json(str(path), {"machine": {"path": str(args.machine), "sha256": m.sha256},
                            "models": [r.__dict__ for r in rows], "reconfig": note})  # fmt: skip
    print(f"wrote {path}")


def _plan_options(
    args: argparse.Namespace,
    *,
    calibration: str | None = None,
    engines: Sequence[str] | None = None,
    include_engine_groups: bool = False,
    spec: speculative.Speculative | None = None,
) -> dict[str, Any]:
    return {
        "concurrency": args.concurrency,
        "context": args.context,
        "workload": args.workload,
        "devices": args.devices,
        "weight_format": args.weights,
        "expert_format": args.experts,
        "state_format": args.state,
        "lora": _lora(args),
        "kv_format": args.kv,
        "compute_format": args.compute,
        "groups": [int(g) for g in args.groups.split(",")],
        "mode": args.mode or ("engine" if (engines or args.engine) else "hal"),
        "tpot_target_s": args.tpot_target_ms / 1e3 if args.tpot_target_ms else None,
        "export": args.export is not None,
        "calibration": args.calibration if calibration is None else calibration,
        "engines": list(dict.fromkeys(args.engine or [])) if engines is None else list(engines),
        "max_model_len": args.max_model_len,
        "usd_per_device_hour": args.usd_per_device_hour,
        "redundant_per_rank": [int(r) for r in args.redundant_experts_per_rank.split(",")],
        "uneven_stages": not args.even_stages,
        "simulate_requests": args.sim_requests,
        "kv_probability": args.kv_probability,
        "exact_stages": args.exact_stages,
        "knobs": args.knob or (),
        "include_engine_groups": include_engine_groups,
        "speculative": spec,
    }


def _engine_calibrations(args: argparse.Namespace) -> dict[str, str]:
    engines = list(dict.fromkeys(args.engine or []))
    mappings: dict[str, str] = {}
    for spec in args.engine_calibration or []:
        engine, sep, path = spec.partition("=")
        if not sep or engine not in engines or not path:
            raise ValueError(
                f"--engine-calibration must be ENGINE=FILE for a requested engine: {spec!r}"
            )
        if engine in mappings:
            raise ValueError(f"give --engine-calibration {engine}=FILE only once")
        mappings[engine] = path

    if args.calibration and args.engine_calibration:
        raise ValueError("use --calibration or --engine-calibration, not both")
    if args.calibration:
        if args.calibration != "public":
            raise ValueError(
                "multi-engine plans need per-engine calibrations; use --calibration public "
                "or --engine-calibration ENGINE=FILE"
            )
        name = machine.load(args.machine).data["name"]
        for engine in engines:
            try:
                resolved = public.resolve("public", name, engine)
            except ValueError:
                continue
            mappings[engine] = str(resolved.path)
            print(resolved.describe())
    return mappings


def _engine_comparison_analysis(
    winner: Mapping[str, Any], other: Mapping[str, Any], winner_engine: str, other_engine: str
) -> list[dict[str, Any]]:
    winner_ir, other_ir = winner["plan"], other["plan"]
    winner_split, other_split = winner_ir["split"], other_ir["split"]
    winner_breakdown = winner_ir["analysis"]["breakdown"]
    other_breakdown = other_ir["analysis"]["breakdown"]
    return [
        {
            "term": "sharding_group",
            "detail": (
                f"{winner_engine} selects tp={winner_split['tp']}, dp={winner_split['dp']}, "
                f"pp={winner_split['pp']}, ep={winner_split['expert_parallel']} with profile "
                f"groups {winner['engine_groups']}; {other_engine} selects "
                f"tp={other_split['tp']}, dp={other_split['dp']}, "
                f"pp={other_split['pp']}, ep={other_split['expert_parallel']} with profile "
                f"groups {other['engine_groups']}."
            ),
        },
        {
            "term": "per_step_overhead",
            "detail": (
                f"critical-stage host overhead is {winner_breakdown['host_s'] * 1e3:.3f} ms "
                f"for {winner_engine} vs {other_breakdown['host_s'] * 1e3:.3f} ms for "
                f"{other_engine}; layer overhead is "
                f"{winner_breakdown['overhead_s'] * 1e3:.3f} ms vs "
                f"{other_breakdown['overhead_s'] * 1e3:.3f} ms."
            ),
        },
        {
            "term": "bandwidth_fit",
            "detail": (
                f"critical-stage memory-bound time is "
                f"{winner_breakdown['memory_bound_s'] * 1e3:.3f} ms for {winner_engine} vs "
                f"{other_breakdown['memory_bound_s'] * 1e3:.3f} ms for {other_engine}."
            ),
        },
    ]


def _unplanned_engine(engine: str, status: str, reason: str) -> dict[str, Any]:
    return {
        "engine": engine,
        "status": status,
        "reason": reason,
        "plan": None,
        "launch": None,
        "search": None,
        "ties": None,
        "export": None,
        "load": None,
        "engine_groups": None,
    }


def _engine_groups(result: Mapping[str, Any], engine: str) -> dict[str, int]:
    groups = result["engine_groups"]
    if isinstance(groups, dict):
        selected = groups.get(engine)
        if isinstance(selected, dict):
            return dict(selected)
        return dict(groups)
    if isinstance(groups, list):
        for entry in groups:
            if isinstance(entry, list) and len(entry) == 2:
                name, selected = entry
                if name == engine and isinstance(selected, dict):
                    return dict(selected)
        if len(groups) == 1 and isinstance(groups[0], list) and len(groups[0]) == 2:
            selected = groups[0][1]
            if isinstance(selected, dict):
                return dict(selected)
    return {}


def _engine_plan_entry(
    args: argparse.Namespace,
    engine: str,
    calibration: str | None,
    machine_name: str,
    spec: speculative.Speculative | None,
) -> dict[str, Any]:
    if calibration is None:
        detail = (
            f"No public calibration for {machine_name} on {engine}."
            if args.calibration == "public"
            else f"No calibration was supplied for {engine}."
        )
        return _unplanned_engine(
            engine, "no_calibration", detail + " This engine is excluded from comparison."
        )
    result = planner.plan(
        args.model,
        args.machine,
        **_plan_options(args, calibration=calibration, engines=[engine],
                        include_engine_groups=True, spec=spec),
    )  # fmt: skip
    if result is None:
        return _unplanned_engine(
            engine, "no_feasible_plan", "No feasible plan for this engine and calibrated machine."
        )
    return {
        "engine": engine,
        "status": "planned",
        "reason": None,
        "plan": result["ir"],
        "launch": result["launch"][engine],
        "search": result["search"],
        "ties": result["ties"],
        "export": result["export"],
        "load": result.get("load"),
        "engine_groups": _engine_groups(result, engine),
    }


def _compare_engine_entries(
    entries: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    planned = [entry for entry in entries if entry["status"] == "planned"]
    planned.sort(key=lambda entry: entry["plan"]["prediction"]["tpot_s"])
    tie_band = float(planned[0]["ties"]["band"]) if planned else 0.10
    comparison: dict[str, Any] = {
        "basis": "predicted_tpot",
        "tie_band": tie_band,
        "status": "insufficient_calibrated_engines",
        "winner": None,
        "tied_engines": [],
        "analysis": [],
    }
    if len(planned) < 2:
        return comparison, planned
    best_tpot = planned[0]["plan"]["prediction"]["tpot_s"]
    tied = [
        entry
        for entry in planned
        if entry["plan"]["prediction"]["tpot_s"] <= best_tpot * (1.0 + tie_band)
    ]
    if len(tied) > 1:
        comparison.update(status="tie", tied_engines=[entry["engine"] for entry in tied])
    else:
        comparison.update(
            status="winner",
            winner=planned[0]["engine"],
            analysis=_engine_comparison_analysis(
                planned[0], planned[1], planned[0]["engine"], planned[1]["engine"]
            ),
        )
    return comparison, planned


def _write_engine_outputs(args: argparse.Namespace, planned: Sequence[dict[str, Any]]) -> int:
    for entry in planned:
        engine, ir, launch = entry["engine"], entry["plan"], entry["launch"]
        if args.export:
            path = Path(args.export)
            export_path = path.with_name(f"{path.stem}.{engine}.export{path.suffix}")
            _write_json(str(export_path), entry["export"])
            print(f"wrote {export_path}")
        out = Path(args.output)
        launch_path = out.with_name(f"{out.stem}.{engine}.json")
        _write_json(str(launch_path), launch)
        status = "realisable" if launch["realisable"] else "NOT realisable"
        print(
            f"{engine} ({status}; verified against {launch['verified_against']}), "
            f"{launch['replicas']} x {launch['devices_per_replica']} devices"
        )
        print(f"wrote {launch_path}")
        framework_args = argparse.Namespace(**vars(args))
        for field in ("export_shardy", "export_dtensor"):
            path = getattr(framework_args, field)
            if path:
                target = Path(path)
                setattr(
                    framework_args,
                    field,
                    str(target.with_name(f"{target.stem}.{engine}{target.suffix}")),
                )
        code = _export_frameworks(framework_args, ir)
        if code:
            return code
    return 0


def _print_engine_comparison(comparison: Mapping[str, Any]) -> None:
    tie_band = comparison["tie_band"]
    if comparison["status"] == "winner":
        print(
            f"overall pick: {comparison['winner']} "
            f"(other calibrated engines are outside the {tie_band:.0%} tie band)"
        )
        for item in comparison["analysis"]:
            print(f"  {item['term']}: {item['detail']}")
    elif comparison["status"] == "tie":
        print(
            f"overall: tie between {', '.join(comparison['tied_engines'])} "
            f"(within the {tie_band:.0%} tie band)"
        )
    else:
        print("overall: no cross-engine pick; fewer than two calibrated feasible plans")


def _plan_engine_comparison(args: argparse.Namespace) -> int:
    if args.mix:
        raise ValueError("--mix cannot be combined with a multi-engine comparison")
    if args.mode == "hal":
        raise ValueError(
            "multi-engine comparison uses engine mode; omit --mode or pass --mode engine"
        )
    if args.calibration and args.calibration.startswith("public:"):
        raise ValueError(
            "multi-engine comparison uses --calibration public to resolve each engine's "
            "calibration; use --engine-calibration for explicit files"
        )
    engines = list(dict.fromkeys(args.engine))
    spec = speculative.from_args(args)
    _print_speculative(spec, args)
    calibrations = _engine_calibrations(args)
    machine_name = machine.load(args.machine).data["name"]
    entries = [
        _engine_plan_entry(args, engine, calibrations.get(engine), machine_name, spec)
        for engine in engines
    ]
    for entry in entries:
        if entry["status"] != "planned":
            print(f"{entry['engine']}: {entry['reason']}")
        else:
            prediction = entry["plan"]["prediction"]
            print(
                f"{entry['engine']}: tp={entry['plan']['split']['tp']} "
                f"dp={entry['plan']['split']['dp']} pp={entry['plan']['split']['pp']} "
                f"ep={entry['plan']['split']['expert_parallel']} "
                f"groups={entry['plan']['split']['groups_in_flight']}; "
                f"{prediction['tpot_s'] * 1e3:.3f} ms/token (calibrated)"
            )
    comparison, planned = _compare_engine_entries(entries)
    _write_json(
        args.output,
        {
            "schema": "plan-comparison-v1",
            "comparison": comparison,
            "engines": entries,
        },
    )
    code = _write_engine_outputs(args, planned)
    if code:
        return code
    _print_engine_comparison(comparison)
    print(f"wrote {args.output}")
    return 0


def _print_speculative(spec: speculative.Speculative | None, args: argparse.Namespace) -> None:
    if spec is not None:
        print(spec.describe())
        if getattr(args, "engine", None):
            print("  note: engine launch settings don't include speculative decoding yet")


def _print_admission(adm: dict[str, Any] | None) -> None:
    """The resident-or-offload choice (#376), when the plan for every client offloads weights."""
    if adm is None:
        return
    off, res, c = adm["offload"], adm["resident"], adm["clients"]
    off_txt = (f"offloading {off['offloaded_weight_bytes'] / 2**30:.2f} GiB to admit all {c}: "
               f"{off['throughput_tok_s']:.0f} tok/s at "
               f"{off['tpot_s'] * 1e3:.1f} ms/token")  # fmt: skip
    if res is None:
        print(f"admission: no batch fits without offload; {off_txt}")
        return
    res_txt = (f"resident with {res['slots']} slots, {c - res['slots']} clients queue for one: "
               f"{res['throughput_tok_s']:.0f} tok/s at "
               f"{res['tpot_s'] * 1e3:.1f} ms/token")  # fmt: skip
    first, second = (res_txt, off_txt) if adm["chosen"] == "resident" else (off_txt, res_txt)
    print(f"admission ({adm['compared_on']}): chose {first}; rather than {second}")


def _plan_checked(args: argparse.Namespace) -> int:
    spec = speculative.from_args(args)
    if args.engine_calibration:
        raise ValueError("--engine-calibration requires at least two --engine options")
    result = planner.plan(
        args.model,
        args.machine,
        **_plan_options(args, spec=spec),
        replacement=args.replacement_timing,
    )
    if result is None:
        print("no feasible plan: the model and KV do not fit this machine", file=sys.stderr)
        return 1
    _print_speculative(spec, args)
    ir = result["ir"]
    split, pred, prov = ir["split"], ir["prediction"], ir["provenance"]
    print(
        f"split: tp={split['tp']} dp={split['dp']} pp={split['pp']} "
        f"ep={split['expert_parallel']} groups={split['groups_in_flight']}"
        + (
            f" redundant_experts={split['redundant_experts']}"
            if split.get("redundant_experts")
            else ""
        )
    )
    print(
        f"predicted: {pred['tpot_s'] * 1e3:.3f} ms/token, {pred['throughput_tok_s']:.0f} tok/s, "
        f"{prov['bound']['gap']:.2f}x its split's lower bound "
        + (
            f"(calibrated model, {str(prov['calibration'])[:12]})"
            if prov.get("calibration") not in (None, "", "uncalibrated")
            else "(uncalibrated model)"
        )
    )
    if (g := prov["bound"].get("placement_mip_gap")) is not None:
        print(f"placement not proven optimal: its solver stopped at the node limit within "
              f"{100 * g:.2g}% of the best placement (#416)")  # fmt: skip
    _print_admission(result.get("admission"))
    a = ir["analysis"]
    b = a["breakdown"]
    parts = {
        "memory": b["memory_bound_s"], "compute": b["compute_bound_s"], "sync": b["sync_s"],
        "cold experts": b["cold_expert_s"], "overhead": b["overhead_s"], "head": b["head_s"],
        "vision encoder": b.get("encoder_s", 0.0), "draft": b.get("draft_s", 0.0),
        "host": b["host_s"],
    }  # fmt: skip
    total = sum(parts.values()) or 1.0
    print(
        f"stage {b['critical_stage']} time: "
        + ", ".join(f"{k} {v / total:.0%}" for k, v in parts.items() if v > 0)
        + "; layers limited by "
        + ", ".join(f"{k} {n}" for k, n in sorted(b["bottlenecks"].items()))
    )
    images = f", {a['ttft_images']:g} images" if a.get("ttft_images") else ""
    line = (f"unloaded TTFT ({a['ttft_prompt_tokens']}-token prompt{images}): "
            f"{a['ttft_unloaded_s']:.3f} s")  # fmt: skip
    if "goodput_tok_s" in a:
        line += f"; goodput at target {a['goodput_tok_s']:.0f} tok/s"
    if "usd_per_mtok" in a:
        line += f"; ${a['usd_per_mtok']:.3f} per million tokens"
    print(line)
    _print_plan_energy(args, split, pred)
    _print_kv_room(a, ir)
    _print_load(result.get("load"))
    for sb in a["streaming"]:
        print(
            f"streaming from {sb['path']} at {a['streaming_at_tpot_s'] * 1e3:.2f} ms/token: "
            f"{sb['overlap_bytes'] / 1e6:.1f} MB/step overlapped, "
            f"{sb['serial_bytes'] / 1e6:.1f} MB/step serial"
        )
    s = result["search"]
    print(f"search: {s['candidates']} splits, {s['placed']} placed, {s['pruned']} pruned")
    ties = result["ties"]
    if ties["plans"]:
        print(f"ties (within the {ties['band']:.0%} paired-error band, count as no difference):")
        for t in ties["plans"]:
            print(
                f"  tp={t['tp']} dp={t['dp']} pp={t['pp']} ep={t['expert_parallel']} "
                f"groups={t['groups_in_flight']}: {t['tpot_s'] / pred['tpot_s']:.3f}x"
            )
    Path(args.output).write_text(json.dumps(ir, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")
    _plan_mix(args)
    if args.export:
        Path(args.export).write_text(json.dumps(result["export"], indent=2), encoding="utf-8")
        print(f"wrote {args.export}")
    return _write_single_engine_outputs(args, ir, result)


def _write_single_engine_outputs(
    args: argparse.Namespace, ir: dict[str, Any], result: dict[str, Any]
) -> int:
    code = _export_frameworks(args, ir)
    if code:
        return code
    for name, launch in result["launch"].items():
        out = Path(args.output)
        path = out.with_name(f"{out.stem}.{name}.json")
        path.write_text(json.dumps(launch, indent=2), encoding="utf-8")
        env = " ".join(f"{k}={v}" for k, v in launch["env"].items())
        cmd = (
            f"vllm serve {args.model}"
            if name == "vllm"
            else f"python -m sglang.launch_server --model-path {args.model}"
        )
        status = "realisable" if launch["realisable"] else "NOT realisable"
        print(
            f"{name} ({status}; verified against {launch['verified_against']}), "
            f"{launch['replicas']} x {launch['devices_per_replica']} devices:"
        )
        print(f"  {(env + ' ') if env else ''}{cmd} {' '.join(launch['args'])}")
        for a in launch["approximations"]:
            print(f"  ~ {a}")
        for u in launch["unrealised"]:
            print(f"  ! {u}")
        print(f"wrote {path}")
    return 0


def _fit_prefill(args: argparse.Namespace, root: Path, base: dict[str, Any],
                 pts: list[public.Point], f: public.Fit) -> public.Fit:  # fmt: skip
    """Stage 2 of ``calibrate public --prefill``: prefill efficiency and serving overhead from
    low-concurrency TTFT, decode held at the stage-1 fit ``f``."""
    fx = {e.name: e.value for e in f.estimates}
    sp = public.space(base, public.PREFILL_PARAMS, fx, engine=args.engine)
    pr = public.Predictor(root, base, sp)
    ttft = []
    for p in pts:
        if p.machine == args.machine and p.engine == args.engine and public.prefill_point(p):
            try:
                pr.predict(p, sp.start)
            except ValueError:
                continue
            ttft.append(p)
    if not ttft:
        limit = public.TTFT_MAX_CONCURRENCY
        raise SystemExit(f"calibrate public: --prefill needs TTFT points at concurrency <= "
                         f"{limit} for this machine and engine")  # fmt: skip
    return public.fit_points(
        root, args.machine, ttft, public.PREFILL_PARAMS, fixed=fx, engine=args.engine
    )


def _print_public_fit(
    args: argparse.Namespace,
    f: public.Fit,
    *,
    dropped: int,
    loso: list[public.HeldOut] | None,
    f2: public.Fit | None,
    out: str,
) -> None:
    err = f.errors()
    unc = [u / p.value - 1 for u, p in zip(f.uncalibrated, f.points, strict=True)]
    print(
        f"{args.machine} on {args.engine}: {len(f.points)} points from {f.sources} sources "
        f"({dropped} that don't fit in memory left out)"
    )
    for e in f.estimates:
        flag = "" if e.identified else "  (barely moved by the data: prior dominates)"
        print(f"  {e.name:8s} {e.value:.4g}  95% [{e.lo:.4g}, {e.hi:.4g}]  was {e.start:.4g}{flag}")
    med = sorted(abs(x) for x in err)[len(err) // 2]
    med_u = sorted(abs(x) for x in unc)[len(unc) // 2]
    print(f"  median |error|: {med:.1%} fitted, {med_u:.1%} uncalibrated (in sample)")
    if loso is not None:
        h = sorted(abs(x.error) for x in loso)
        print(f"  median |error| on held-out sources: {h[len(h) // 2]:.1%}")
    if f2 is not None:
        print(f"  prefill stage: {len(f2.points)} TTFT points, decode held at the fit above")
        for e in f2.estimates:
            print(f"  {e.name:8s} {e.value:.4g}  95% [{e.lo:.4g}, {e.hi:.4g}]  was {e.start:.4g}")
        print("  (t0, the serving overhead per request, is reported, not written)")
    print(f"wrote {out}")


def _calibrate_public_list(args: argparse.Namespace) -> int:
    if args.path:
        raise SystemExit("calibrate public --list: takes no corpus paths")
    if args.machine or args.engine or args.output or args.prefill or args.held_out or args.json:
        raise SystemExit("calibrate public --list: cannot be combined with fitting options")
    directory = None if args.root is None else Path(args.root) / public.PUBLIC_DIR
    try:
        entries = public.shipped(directory)
    except ValueError as e:
        raise SystemExit(f"calibrate public: {e}") from e
    print(public.format_shipped(entries))
    return 0


def _calibrate_public(args: argparse.Namespace) -> int:
    if args.list:
        return _calibrate_public_list(args)
    if not args.path:
        raise SystemExit("calibrate public: give at least one corpus path (or --list)")
    if not args.machine:
        raise SystemExit("calibrate public: --machine is required")
    args.engine = args.engine or "vllm"
    root = Path(args.root or ".")
    pts = [p for path in args.path for p in public.load_corpus(path)]
    names = tuple(n.strip() for n in args.params.split(",") if n.strip())
    sel = [p for p in pts if p.machine == args.machine and p.engine == args.engine
           and p.metric in ("tpot", "itl", "e2e")]  # fmt: skip
    base = machine.load(root / "machines" / f"{args.machine}.yaml").data
    sp = public.space(base, names, engine=args.engine)
    pr = public.Predictor(root, base, sp)
    usable = []
    for p in sel:
        try:
            pr.predict(p, sp.start)
        except ValueError:
            continue
        usable.append(p)
    if not usable:
        raise SystemExit(f"calibrate public: no usable {args.engine} points for {args.machine}")
    f = public.fit_points(root, args.machine, usable, names, engine=args.engine)
    dropped = len(sel) - len(usable)
    loso = (
        public.leave_one_source_out(root, args.machine, usable, names, engine=args.engine)
        if args.held_out
        else None
    )
    f2 = _fit_prefill(args, root, base, pts, f) if args.prefill else None
    doc = public.to_calibration(f, base, f2)
    out = args.output or f"{args.machine}.{args.engine}.calib.yaml"
    public.write_calibration(doc, out)
    if args.json:
        summary = public.fit_report(
            f,
            engine=args.engine,
            dropped_infeasible=dropped,
            held_out=loso,
            prefill=f2,
            output=out,
            data_sha256=doc["data_sha256"],
        )
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        _print_public_fit(args, f, dropped=dropped, loso=loso, f2=f2, out=out)
    return 0


def _import_tt(
    args: argparse.Namespace, root: Path, mfile: Path, mapping: dict[str, str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """``--from tt-inference-server``: one model_performance_reference.json, its hardware key
    (``--device``, else the one whose Lamport machine is ``--machine``) and optional specs."""
    from lamport import importers  # noqa: PLC0415

    if len(args.path) != 1:
        raise SystemExit("calibrate import: give one model_performance_reference.json")
    device = args.device or next(
        (k for k, v in importers.TT_DEVICES.items() if v == args.machine), None
    )
    if device is None:
        raise SystemExit(f"calibrate import: name the file's hardware key for {args.machine} "
                         "with --device")  # fmt: skip
    devices = int(machine.load(mfile).data["device_count"])
    return importers.tt_inference_server(
        args.path[0], machine=args.machine, device=device, devices=devices,
        models=root / "models", spec=args.spec, model_map=mapping,
        weight_format=args.weights, kv_format=args.kv, source_url=args.source_url or "",
    )  # fmt: skip


def _calibrate_import(args: argparse.Namespace) -> int:
    from lamport import importers  # noqa: PLC0415

    if args.source not in ("furiosa-perf", "tt-inference-server"):
        raise SystemExit("calibrate import: --from furiosa-perf or tt-inference-server")
    if not args.path or not args.machine:
        raise SystemExit("calibrate import: give the results and --machine")
    root = Path(args.root or ".")
    mfile = root / "machines" / f"{args.machine}.yaml"
    if not mfile.is_file():
        raise SystemExit(f"calibrate import: no machines/{args.machine}.yaml")
    mapping = {}
    for item in args.model_map or []:
        hf, sep, name = item.partition("=")
        if not sep:
            raise SystemExit(f"calibrate import: --model-map takes HF_ID=DIR, not {item!r}")
        mapping[hf] = name
    try:
        if args.source == "furiosa-perf":
            rows, skipped = importers.furiosa_perf(
                args.path, machine=args.machine, models=root / "models", model_map=mapping,
                weight_format=args.weights, kv_format=args.kv, source_url=args.source_url or "",
            )  # fmt: skip
        else:
            rows, skipped = _import_tt(args, root, mfile, mapping)
    except ValueError as e:
        raise SystemExit(f"calibrate import: {e}") from e
    for line in skipped:
        print(f"skipped {line}", file=sys.stderr)
    if not rows:
        raise SystemExit("calibrate import: no valid fixed-length points found")
    header = (
        f"# Imported from {args.source} by 'lamport calibrate import'; {len(rows)} rows.\n"
        "# TPOT is fitted; TTFT only by --prefill; throughput validates.\n"
    )
    text = header + json.dumps({"points": rows}, indent=1) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        n = sum(r["metric"] == "tpot" for r in rows)
        print(f"wrote {args.output}: {n} points ({len(rows)} rows), {len(skipped)} skipped")
        print(f"next: lamport calibrate public {args.output} --machine {args.machine} "
              f"--engine {rows[0]['engine']}")  # fmt: skip
    else:
        print(text, end="")
    return 0


def _add_public_report_args(cal: argparse.ArgumentParser) -> None:
    cal.add_argument("--held-out", action="store_true",
                     help="public: also report leave-one-source-out error")  # fmt: skip
    cal.add_argument(
        "--json",
        action="store_true",
        help="public: print fit estimates, 95%% intervals and errors as JSON on stdout",
    )


def _add_pooled_args(cal: argparse.ArgumentParser) -> None:
    cal.add_argument("--claim-tok-s", type=float, default=None,
                     help="pooled: a vendor headline, tokens/s per user, as a lower bound on "
                     "the best predicted speed (with --model, --isl, --osl)")  # fmt: skip
    cal.add_argument("--model", default=None, help="pooled: the claim's model (under models/)")
    cal.add_argument("--isl", type=int, default=None, help="pooled: the claim's prompt tokens")
    cal.add_argument("--osl", type=int, default=None, help="pooled: the claim's output tokens")


def _add_import_args(cal: argparse.ArgumentParser) -> None:
    cal.add_argument("--root", default=None, help="public: repository root (machines/, models/)")
    cal.add_argument("--from", dest="source", default="furiosa-perf",
                     help="import: results format (furiosa-perf, tt-inference-server)")  # fmt: skip
    cal.add_argument("--device", default=None,
                     help="import, tt-inference-server: hardware key, e.g. p300x2")  # fmt: skip
    cal.add_argument("--spec", default=None,
                     help="import, tt-inference-server: release_model_spec.json, for each run's "
                     "data-parallel layout")  # fmt: skip
    cal.add_argument("--model-map", action="append", metavar="HF_ID=DIR",
                     help="import: models/ directory for a Hugging Face model ID")  # fmt: skip
    cal.add_argument("--weights", default=None,
                     help="import: weight format (default: from the model name for "
                     "furiosa-perf, BF16 for tt-inference-server)")  # fmt: skip
    cal.add_argument("--kv", default="bf16", help="import: KV-cache format (not in the records)")
    cal.add_argument("--source-url", default=None, help="import: where the results are published")


def _calibrate_pooled(args: argparse.Namespace) -> int:
    """``calibrate pooled --machine M``: a calibration for a GPU without public runs, pooled from
    the shipped public calibrations of other machines (decision 0023)."""
    from lamport import pooled  # noqa: PLC0415

    if args.path or args.list or args.json or args.held_out or args.prefill:
        raise SystemExit("calibrate pooled: takes --machine and the --claim-* options only")
    if not args.machine:
        raise SystemExit("calibrate pooled: --machine is required")
    if (args.engine or "vllm") != "vllm":
        raise SystemExit("calibrate pooled: only vLLM calibrations are pooled (tested on vLLM)")
    claim_args = (args.model, args.isl, args.osl)
    if args.claim_tok_s is None and any(a is not None for a in claim_args):
        raise SystemExit("calibrate pooled: --model, --isl and --osl go with --claim-tok-s")
    if args.claim_tok_s is not None and any(a is None for a in claim_args):
        raise SystemExit("calibrate pooled: --claim-tok-s needs --model, --isl and --osl")
    root = Path(args.root or ".")
    base = machine.load(root / "machines" / f"{args.machine}.yaml").data
    claim = None
    if args.claim_tok_s is not None:
        claim = pooled.Claim(args.claim_tok_s, args.model, args.isl, args.osl,
                             args.weights or "bf16", args.kv)  # fmt: skip
    try:
        sources = pooled.pool(root, exclude=[base["name"]])
        got = pooled.build(root, base, sources, claim)
    except ValueError as e:
        raise SystemExit(f"calibrate pooled: {e}") from e
    doc = pooled.document(base, got, sources, claim)
    out = args.output or f"{args.machine}.pooled.calib.yaml"
    public.write_calibration(doc, out)
    for i, n in enumerate(got.names):
        who = got.pooled_from[n]
        what = f"from {', '.join(who)}" if who else "no machine fits it: left at the default"
        print(f"{n}: x{math.exp(got.z[i]):.3g} of the default ({what})")
    if got.claim_best_tok_s is not None and claim is not None:
        b0, b1 = got.claim_best_tok_s
        moved = "raised to meet it" if b1 > b0 * (1 + 1e-6) else "already meets it"
        print(f"claim {claim.tok_s:g} tok/s per user: best predicted {b0:.1f} -> {b1:.1f} "
              f"({moved})")  # fmt: skip
    print(
        f"wrote {out}: pooled, not fitted to {base['name']}; median TPOT error 8-25% on "
        "held-out GPUs; its lo/hi are the spread across machines, not an interval"
    )
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    if args.action == "public":
        return _calibrate_public(args)
    if args.action == "pooled":
        return _calibrate_pooled(args)
    if args.json:
        raise SystemExit(f"calibrate {args.action}: --json is only for 'calibrate public'")
    if args.action == "import":
        return _calibrate_import(args)
    if args.list:
        raise SystemExit(f"calibrate {args.action}: --list is only for 'calibrate public'")
    if len(args.path) != 1:
        raise SystemExit(f"calibrate {args.action}: give one path")
    args.path = args.path[0]
    if args.action == "kit":
        text = _core.calibrate_kit(args.path)
    else:
        text = _core.calibrate_fit(args.path)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(text, end="")
    return 0


def _size(args: argparse.Namespace) -> int:
    try:
        return _size_checked(args)
    except ValueError as e:
        print(f"lamport size: {e}", file=sys.stderr)
        return 2


def _size_checked(args: argparse.Namespace) -> int:
    spec = speculative.from_args(args)
    if spec is not None:
        print(spec.describe())
    if (args.tpot_target_ms is not None or args.prices is not None or args.ttft_target_ms
            or args.frontier or args.confidence is not None):  # fmt: skip
        return _size_inverse(args)
    if len(args.vary) != 1:
        raise ValueError(
            "give one --vary to sweep, or --tpot-target-ms and --prices to search several"
        )
    param, _, raw = args.vary[0].partition("=")
    values = [sizing.parse_value(param, v) for v in raw.split(",")]
    rows = sizing.size(
        args.model,
        args.machine,
        param,
        values,
        concurrency=args.concurrency,
        context=args.context,
        weight_format=args.weights,
        expert_format=args.experts,
        state_format=args.state,
        lora=_lora(args),
        kv_format=args.kv,
        compute_format=args.compute,
        groups=[int(g) for g in args.groups.split(",")],
        mode=args.mode,
        calibration=args.calibration,
        speculative=spec,
    )
    print(f"{param:>32s}  {'ms/token':>9s}  {'tok/s':>9s}  split            bottleneck")
    for text, r in zip(raw.split(","), rows, strict=True):
        if not r.feasible or r.split is None or r.tpot_s is None:
            print(f"{text:>32s}  {'does not fit':>20s}")
            continue
        s = r.split
        split = f"tp{s['tp']} dp{s['dp']} pp{s['pp']}" + (" ep" if s["expert_parallel"] else "")
        top = max(r.bottlenecks, key=lambda k: r.bottlenecks[k])
        print(
            f"{text:>32s}  {r.tpot_s * 1e3:9.3f}  {r.throughput_tok_s or 0:9.0f}  "
            f"{split:<15s}  {top}"
        )
    if args.output:
        data = [r.__dict__ for r in rows]
        Path(args.output).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"wrote {args.output}")
    return 0


def _parse_grid(varies: list[str]) -> tuple[dict[str, list[float]], dict[str, dict[float, str]]]:
    """``PARAM=V1,V2`` options as grid values and their labels as typed."""
    grid: dict[str, list[float]] = {}
    labels: dict[str, dict[float, str]] = {}
    for v in varies:
        param, _, raw = v.partition("=")
        if param in grid:
            raise ValueError(f"{param} is varied twice")
        texts = [t.strip() for t in raw.split(",") if t.strip()]
        grid[param] = [sizing.parse_value(param, t) for t in texts]
        labels[param] = dict(zip(grid[param], texts, strict=True))
    return grid, labels


def _silicon_line(book: sizing.Book, base: dict[str, Any] | None, params: list[str],
                  values: tuple[float, ...]) -> str | None:  # fmt: skip
    """The silicon model's breakdown of one machine, per device."""
    if not isinstance(book, silicon.SiliconBook) or base is None:
        return None
    m = base
    for p, v in zip(params, values, strict=True):
        m = sizing.vary(m, p, v)
    b = book.breakdown(m)
    energy = f", energy {b['energy']:,.0f}" if b["energy"] else ""
    die = (
        f"{b['chiplets']:.0f} chiplets of {b['chiplet_area_mm2']:.0f} mm2"
        if b["chiplets"] > 1
        else f"die {b['area_mm2']:.0f} mm2"
    )
    return (f"  per device: {die} at {b['yield']:.0%} yield = "
            f"{b['die']:,.0f}, memory {b['memory']:,.0f}, package {b['package']:,.0f}"
            f"{energy}; {b['power_w']:.0f} W")  # fmt: skip


def _print_inverse(r: sizing.InverseResult, labels: dict[str, dict[float, str]],
                   prices_path: str, book: sizing.Book | None = None,
                   base: dict[str, Any] | None = None) -> None:  # fmt: skip
    print(
        f"cheapest machine on a grid of {r.grid_size} ({r.evaluated} planned"
        f"{f', {r.cut} ruled out by their TPOT floor' if r.cut else ''}), "
        f"cost in {r.currency} from {prices_path}:"
    )
    broke = [p for p in r.points if p.excluded]
    if broke:
        print(f"{len(broke)} planned machines break a design rule and can't be an answer "
              f"(e.g. {broke[0].excluded})")  # fmt: skip
    if r.calibration_sha256 is not None:
        print(f"calibrated model (calibration sha256 {r.calibration_sha256[:12]}; prices on "
              "nominal figures)")  # fmt: skip
    if r.ttft_target_s is not None:
        print(f"every plan also meets unloaded TTFT <= {r.ttft_target_s * 1e3:.1f} ms "
              f"for a {r.prompt_tokens}-token prompt")  # fmt: skip

    def ms(t: float | None) -> str:
        none = "no plan fits" if r.ttft_target_s is None else "no plan meets the TTFT target"
        return none if t is None else f"TPOT {t * 1e3:.3f} ms"

    for c in r.results:
        b = c.best
        if b is None:
            print(f"TPOT <= {c.tpot_target_s * 1e3:.3f} ms: no machine on the grid meets it")
            continue
        print(f"TPOT <= {c.tpot_target_s * 1e3:.3f} ms: cost {b.cost:,.2f}")
        chosen = ", ".join(
            f"{p} {labels[p][v]}" + (" (grid floor)" if p in c.at_floor else "")
            for p, v in zip(r.params, b.values, strict=True)
        )
        print(f"  machine: {chosen}")
        line = None if book is None else _silicon_line(book, base, r.params, b.values)
        if line:
            print(line)
        if b.split is not None:
            s = b.split
            split = f"tp{s['tp']} dp{s['dp']} pp{s['pp']}" + (" ep" if s["expert_parallel"] else "")
            ttft = "" if b.ttft_s is None else f", TTFT {b.ttft_s * 1e3:.1f} ms"
            print(f"  plan: {split}, {ms(b.tpot_s)}{ttft}, bottleneck {b.bottleneck}")
        binds = [f"{st.param} (at {labels[st.param][st.value]}: {ms(st.tpot_s)}, "
                 f"saves {-st.cost_delta:,.2f})" for st in c.steps if st.binding]  # fmt: skip
        print(
            "  binding: " + ("; ".join(binds) if binds else "none (every parameter at its floor)")
        )
        ups = [f"{st.param} {labels[st.param][st.value]}: {ms(st.tpot_s)} for "
               f"+{st.cost_delta:,.2f}" for st in c.steps if st.direction == "up"]  # fmt: skip
        if ups:
            print("  one step up: " + "; ".join(ups))


def _size_kw(args: argparse.Namespace) -> dict[str, Any]:
    """Keyword arguments shared by every inverse search."""
    return dict(
        concurrency=args.concurrency,
        context=args.context,
        weight_format=args.weights,
        expert_format=args.experts,
        state_format=args.state,
        lora=_lora(args),
        kv_format=args.kv,
        compute_format=args.compute,
        groups=[int(g) for g in args.groups.split(",")],
        mode=args.mode,
        ttft_target_s=None if args.ttft_target_ms is None else args.ttft_target_ms / 1e3,
        prompt_tokens=args.prompt,
        workers=args.jobs,
        speculative=speculative.from_args(args),
    )


def _write_sizing(path: str, data: dict[str, Any], prices: sizing.Book) -> None:
    out = data | {"prices_sha256": prices.sha256}
    Path(path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}")


def _check_size_flags(args: argparse.Namespace) -> None:
    """Refuse inverse-sizing flag combinations that don't mean anything."""
    if args.prices is None:
        raise ValueError("give --tpot-target-ms and --prices together (or --frontier with "
                         "--prices)")  # fmt: skip
    if args.bracket and args.calibration is None:
        raise ValueError("--bracket needs --calibration")
    if args.confidence is not None and args.calibration is None:
        raise ValueError("--confidence needs --calibration")
    if args.confidence is not None and args.bracket:
        raise ValueError("give --confidence or --bracket, not both")
    if args.frontier and (args.tpot_target_ms is not None or args.confidence is not None):
        raise ValueError("--frontier takes no --tpot-target-ms or --confidence")
    if not args.frontier and args.tpot_target_ms is None:
        raise ValueError("give --tpot-target-ms and --prices together")
    if args.floors and args.frontier:
        raise ValueError("--floors goes with --tpot-target-ms, not --frontier")
    if args.which_to_measure and args.confidence is None:
        raise ValueError("--which-to-measure needs --confidence (and --calibration)")


def _size_inverse(args: argparse.Namespace) -> int:
    """``lamport size --tpot-target-ms T --prices FILE --vary ...``: the cheapest machine (or,
    with ``--frontier``, every Pareto-optimal one)."""
    _check_size_flags(args)
    if args.frontier:
        return _size_frontier(args)
    if args.confidence is not None:
        return _size_confidence(args)
    grid, labels = _parse_grid(args.vary)
    targets = [float(t) / 1e3 for t in args.tpot_target_ms.split(",")]
    prices = sizing.load_prices(args.prices)
    kw = _size_kw(args) | {"calibration": args.calibration}
    r = sizing.cheapest(args.model, args.machine, grid, prices, targets, **kw)
    bracket = {}
    if args.bracket:
        for bound in ("pessimistic", "optimistic"):
            bracket[bound] = sizing.cheapest(args.model, args.machine, grid, prices, targets,
                                             calibration_bound=bound, **kw)  # fmt: skip
    _print_inverse(r, labels, args.prices, prices, machine.load(args.machine).data)
    if bracket:
        _print_bracket(r, bracket, labels)
    fl = []
    if args.floors:
        answers = {c.tpot_target_s: c.best.values for c in r.results if c.best is not None}
        fl = sizing.floors(args.model, args.machine, grid, prices, targets, machines=answers,
                           calibration=args.calibration, **_size_kw(args))  # fmt: skip
        _print_floors(fl)
    for w in r.warnings:
        print(f"  ! {w}", file=sys.stderr)
    if args.output:
        out = dataclasses.asdict(r)
        if bracket:
            out["bracket"] = {k: dataclasses.asdict(v) for k, v in bracket.items()}
        if fl:
            out["floors"] = [dataclasses.asdict(f) for f in fl]
        _write_sizing(args.output, out, prices)
    return 0


def _floor_text(f: sizing.Floor) -> str:
    v = report.format_value
    head = f.param if f.own is None else f"{f.param} {v(f.param, f.own)}"
    if f.above is None and f.meets is None:
        return f"{head}: target missed even at the largest value"
    if f.above is None:
        return f"{head}: no floor (met at {v(f.param, f.meets or 0)}, the least searched)"
    if f.own is not None and f.meets is not None and f.meets >= f.own * (1 - 1e-12):
        return f"{head}: no slack"
    return f"{head}: needs more than {v(f.param, f.above)} ({v(f.param, f.meets or 0)} suffices)"


def _print_floors(fl: list[sizing.FloorResult]) -> None:
    """Necessary floors per target, and the chosen machine's slack when there is one."""
    conf = fl[0].confidence if fl else None
    sure = "" if conf is None else f", with confidence >= {conf:g}"
    print("necessary floors (every other parameter at its grid maximum; any machine within the "
          f"grid's ranges, on or off the grid, needs more than this{sure}):")  # fmt: skip
    for r in fl:
        print(f"  TPOT <= {r.tpot_target_s * 1e3:.3f} ms: "
              + "; ".join(_floor_text(f) for f in r.floors))  # fmt: skip
        if r.slack:
            print("    slack at the cheapest machine (the rest of it held fixed): "
                  + "; ".join(_floor_text(f) for f in r.slack))  # fmt: skip
        for w in r.warnings:
            print(f"  ! {w}", file=sys.stderr)


def _machine_text(r: sizing.InverseResult | sizing.FrontierResult, p: sizing.Point,
                  labels: dict[str, dict[float, str]]) -> str:  # fmt: skip
    return ", ".join(f"{k} {labels[k][v]}" for k, v in zip(r.params, p.values, strict=True))


def _split_text(p: sizing.Point) -> str:
    s = p.split
    if s is None:
        return "-"
    return f"tp{s['tp']} dp{s['dp']} pp{s['pp']}" + (" ep" if s["expert_parallel"] else "")


def _size_confidence(args: argparse.Namespace) -> int:
    """``--confidence P``: the cheapest machine meeting each target at the joint confidence
    bound of the calibration's fitted values, next to the one on its estimates."""
    grid, labels = _parse_grid(args.vary)
    targets = [float(t) / 1e3 for t in args.tpot_target_ms.split(",")]
    prices = sizing.load_prices(args.prices)
    r = sizing.cheapest_with_confidence(args.model, args.machine, grid, prices, targets,
                                        calibration=args.calibration,
                                        confidence=args.confidence, **_size_kw(args))  # fmt: skip
    b = r.bound
    print(f"cheapest machine meeting each target with confidence >= {b.confidence:g} over the "
          f"calibration's fitted values (sha256 {r.estimate.calibration_sha256 or '':.12s}), "
          f"cost in {r.estimate.currency} from {args.prices}:")  # fmt: skip
    print(f"  {len(b.covered)} fitted values, each at its one-sided {b.per_value_level:.4%} "
          "bound (Bonferroni); this covers the fitted values, not error in the model's "
          "form")  # fmt: skip
    if b.assumed_exact:
        print("  assumed exact (no interval): " + ", ".join(b.assumed_exact))
    for a in r.answers:
        head = f"TPOT <= {a.tpot_target_s * 1e3:.3f} ms:"
        if a.robust is None:
            est = "" if a.estimate is None else f" (estimate: cost {a.estimate.cost:,.2f})"
            print(f"{head} no machine on the grid meets it at this confidence{est}")
            if a.lower is None:
                print(f"  certificate: no machine on the grid meets it even with every fitted "
                      f"value at its fast end (confidence >= {b.confidence:g})")  # fmt: skip
            continue
        rb = a.robust
        premium = ""
        if a.estimate is not None and a.premium is not None:
            premium = f", {a.premium:+.1%} over the estimate's {a.estimate.cost:,.2f}"
        print(f"{head} cost {rb.cost:,.2f} at this confidence{premium}")
        print(f"  machine: {_machine_text(r.robust, rb, labels)}")
        print(f"  plan: {_split_text(rb)}, TPOT {(rb.tpot_s or 0) * 1e3:.3f} ms at the bound, "
              f"bottleneck {rb.bottleneck}")  # fmt: skip
        if a.estimate is not None:
            at = a.estimate_at_bound_s
            ok = at is not None and at <= a.tpot_target_s
            tail = "no plan" if at is None else f"TPOT {at * 1e3:.3f} ms"
            print(f"  estimate's machine [{_machine_text(r.estimate, a.estimate, labels)}] at "
                  f"the bound: {tail}, " + ("meets it" if ok else "misses it"))  # fmt: skip
        _print_certificate(a, r, labels)
    fl = []
    if args.floors:
        fl = sizing.floors(args.model, args.machine, grid, prices, targets,
                           calibration=args.calibration, confidence=args.confidence,
                           **_size_kw(args))  # fmt: skip
        _print_floors(fl)
    mr = None
    if args.which_to_measure:
        mr = measure.which_to_measure(args.model, args.machine, grid, prices, targets,
                                      calibration=args.calibration, confidence=args.confidence,
                                      extra_runs=args.extra_runs, **_size_kw(args))  # fmt: skip
        _print_measure(mr)
    for w in r.warnings:
        print(f"  ! {w}", file=sys.stderr)
    if args.output:
        out = dataclasses.asdict(r)
        if fl:
            out["floors"] = [dataclasses.asdict(f) for f in fl]
        if mr is not None:
            out["which_to_measure"] = dataclasses.asdict(mr)
        _write_sizing(args.output, out, prices)
    return 0


def _print_measure(mr: measure.MeasureResult) -> None:
    """Fitted values ranked by what more runs of each would save at the confidence level."""
    print(f"which measurement to take next ({mr.extra_runs} more runs of one fitted value, "
          "same spread; the estimate itself may move):")  # fmt: skip
    base = mr.baseline.outcomes

    def cert(outs: list[measure.Outcome]) -> int:
        return sum(o.certified for o in outs)

    for o in mr.options:
        parts = []
        for a, b in zip(base, o.outcomes, strict=True):
            if a.cost is not None and b.cost is not None and b.cost < a.cost:
                parts.append(f"TPOT <= {a.tpot_target_s * 1e3:.3f} ms: cost {a.cost:,.2f} -> "
                             f"{b.cost:,.2f}")  # fmt: skip
            elif a.cost is None and b.cost is not None:
                parts.append(f"TPOT <= {a.tpot_target_s * 1e3:.3f} ms: becomes reachable "
                             f"({b.cost:,.2f})")  # fmt: skip
        gain = "" if not o.certified_gained else f"; certifies {o.certified_gained} more"
        what = "; ".join(parts) if parts else "no cost change"
        print(f"  {o.label} (n {o.n_now} -> {o.n_now + mr.extra_runs}): saves "
              f"{o.saving:,.2f} {mr.currency}{gain} ({what})")  # fmt: skip
    if mr.assumed_exact:
        print("  assumed exact now (no interval): " + ", ".join(mr.assumed_exact)
              + "; measuring them makes the statement unconditional, not cheaper")  # fmt: skip
    print(f"  certified now: {cert(base)} of {len(base)} targets")


def _print_certificate(a: sizing.ConfidentAnswer, r: sizing.ConfidentResult,
                       labels: dict[str, dict[float, str]]) -> None:  # fmt: skip
    """Whether a cheaper machine could meet the target within the fitted values' uncertainty."""
    if a.robust is None:
        return
    if a.certified:
        print(f"  certificate: with confidence >= {r.joint:g}, this is the cheapest machine on "
              "the grid that meets the target (every cheaper one misses it even with every "
              "fitted value at its fast end)")  # fmt: skip
    elif a.lower is not None and r.lower is not None:
        low = _machine_text(r.lower, a.lower, labels)
        print(f"  not certified: with confidence >= {r.bound.confidence:g}, the cheapest machine "
              f"meeting the target costs at least {a.lower.cost:,.2f} [{low}]; measure more to "
              "tell which")  # fmt: skip


def _ms_or_none(t: float | None) -> str:
    return "no plan" if t is None else f"{t * 1e3:.3f}"


def _size_frontier(args: argparse.Namespace) -> int:
    """``--frontier``: every Pareto-optimal machine on the grid, cheapest first."""
    grid, labels = _parse_grid(args.vary)
    prices = sizing.load_prices(args.prices)
    r = sizing.frontier(args.model, args.machine, grid, prices, calibration=args.calibration,
                        bracket=args.bracket, **_size_kw(args))  # fmt: skip
    planned = (f"{r.evaluated} plans over the estimate and both interval ends" if r.bracket
               else f"{r.evaluated} planned")  # fmt: skip
    if r.cut:
        planned += f", {r.cut} ruled out by their TPOT floor"
    print(f"exact cost/TPOT frontier on a grid of {r.grid_size} ({planned}), cost in "
          f"{r.currency} from {args.prices}; no other machine on the grid is as cheap and as "
          "fast as any point:")  # fmt: skip
    if r.calibration_sha256 is not None:
        print(f"calibrated model (calibration sha256 {r.calibration_sha256[:12]})")
    if r.ttft_target_s is not None:
        print(f"every plan also meets unloaded TTFT <= {r.ttft_target_s * 1e3:.1f} ms "
              f"for a {r.prompt_tokens}-token prompt")  # fmt: skip
    if not r.points:
        print("  no machine on the grid has a plan")
    for fp in r.points:
        p = fp.point
        per = "" if fp.per_ms is None else f", +{fp.per_ms:,.2f} per ms saved"
        print(f"  cost {p.cost:,.2f}: TPOT {(p.tpot_s or 0) * 1e3:.3f} ms{per}")
        print(f"    machine: {_machine_text(r, p, labels)}; plan {_split_text(p)}, "
              f"bottleneck {p.bottleneck}")  # fmt: skip
        if r.bracket:
            verdict = "robust"
            if fp.fragile:
                verdict = "fragile: dominated at the " + " and ".join(fp.fragile) + " end"
            print(f"    TPOT {_ms_or_none(fp.pessimistic_tpot_s)} to "
                  f"{_ms_or_none(fp.optimistic_tpot_s)} ms across the calibration's intervals; "
                  f"{verdict}")  # fmt: skip
    for w in r.warnings:
        print(f"  ! {w}", file=sys.stderr)
    if args.output:
        _write_sizing(args.output, dataclasses.asdict(r), prices)
    return 0


def _print_bracket(r: sizing.InverseResult, bracket: dict[str, sizing.InverseResult],
                   labels: dict[str, dict[float, str]]) -> None:  # fmt: skip
    """Per target: the answer at the calibration's estimate and at both ends of its intervals."""
    print("calibration bracket (every fitted value at the slow or fast end of its 95% interval):")

    def show(c: sizing.Cheapest) -> str:
        if c.best is None:
            return "none on the grid"
        return ", ".join(labels[p][v] for p, v in zip(r.params, c.best.values, strict=True))

    for i, c in enumerate(r.results):
        lo, hi = bracket["pessimistic"].results[i], bracket["optimistic"].results[i]
        same = {show(lo), show(c), show(hi)}
        verdict = "holds" if len(same) == 1 else "depends on the calibration"
        print(f"  TPOT <= {c.tpot_target_s * 1e3:.3f} ms: pessimistic [{show(lo)}], "
              f"estimate [{show(c)}], optimistic [{show(hi)}]: {verdict}")  # fmt: skip


def _report(args: argparse.Namespace) -> int:
    try:
        text = report.build(args.plan, sizing_path=args.sizing, calibration_path=args.calibration,
                            machine_path=args.machine, title=args.title)  # fmt: skip
    except (ValueError, OSError, KeyError) as e:
        print(f"lamport report: {e}", file=sys.stderr)
        return 2
    Path(args.output).write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


def _vendor_init(args: argparse.Namespace) -> int:
    try:
        written = vendor.init(args.directory, args.name, args.template)
    except ValueError as e:
        print(f"lamport vendor init: {e}", file=sys.stderr)
        return 2
    root = Path(args.directory).resolve()
    print(f"private workspace {root} ({len(written)} files written):")
    for f in written:
        print(f"  {f.relative_to(root)}")
    print("keep it out of the public Lamport repository; see README.md in the workspace")
    return 0


# Arguments that name files a command reads, and files it writes (leak warnings).
_INPUT_ARGS = (
    "machine",
    "deployment_graph",
    "prices",
    "decode_prices",
    "calibration",
    "ffn_calibration",
    "decode_calibration",
    "decode_machine",
    "path",
    "model",
    "workload",
    "plan",
    "sizing",
)
_OUTPUT_ARGS = ("output", "export", "export_shardy", "export_dtensor", "deployment")


def _resolve_public(args: argparse.Namespace) -> None:
    """``--calibration public[:engine]``: the shipped public calibration for this machine, with
    its measured accuracy printed."""
    if getattr(args, "machine", None):
        name = machine.load(args.machine).data["name"]
    elif getattr(args, "plan", None):
        ir = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        name = ir["provenance"]["machine"]
    else:
        raise SystemExit("--calibration public needs a machine")
    engines = getattr(args, "engine", None) or []
    try:
        r = public.resolve(args.calibration, name, engines[0] if engines else None)
    except ValueError as e:
        raise SystemExit(f"lamport: {e}") from e
    args.calibration = str(r.path)
    print(r.describe())


def _resolve_role_calibrations(args: argparse.Namespace) -> None:
    """``public[:engine]`` for the second machine of ``afd --ffn-machine`` and
    ``pd --decode-machine``."""
    roles = (
        ("ffn_calibration", "ffn_machine", "FFN machine"),
        ("decode_calibration", "decode_machine", "decode machine"),
    )
    for cal, mach, label in roles:
        if not public.is_public(getattr(args, cal, None)):
            continue
        if not getattr(args, mach, None):
            flag = mach.replace("_", "-")
            raise SystemExit(f"lamport: --{cal.replace('_', '-')} needs --{flag}")
        r = public.resolve(getattr(args, cal), machine.load(getattr(args, mach)).data["name"])
        setattr(args, cal, str(r.path))
        print(f"{label}: " + r.describe())


def _warn_leaks(args: argparse.Namespace) -> None:
    if args.command == "vendor":
        return
    inputs: list[Any] = []
    for a in _INPUT_ARGS:
        v = getattr(args, a, None)
        inputs += v if isinstance(v, list) else [v]
    inputs += list(getattr(args, "files", None) or [])
    outputs = [getattr(args, a, None) for a in _OUTPUT_ARGS]
    for w in vendor.leak_warnings(inputs, outputs):
        print(f"lamport: warning: {w}", file=sys.stderr)


def _schema(args: argparse.Namespace) -> int:
    if args.name is not None and not args.draft:
        print("lamport schema: --name goes with --draft", file=sys.stderr)
        return 2
    if args.draft:
        from lamport import machine_draft  # noqa: PLC0415 - only --draft needs it

        try:
            print(machine_draft.draft(args.name), end="")
        except ValueError as e:
            print(f"lamport schema: {e}", file=sys.stderr)
            return 2
        return 0
    print(json.dumps(machine.schema(), indent=2))
    return 0


def _serve(args: argparse.Namespace) -> int:
    try:
        launch = serve.load(args.launch)
        if not launch["realisable"] and not args.force:
            for u in launch["unrealised"]:
                print(f"  ! {u}", file=sys.stderr)
            print(
                "lamport serve: the engine can't run this plan as planned (--force to run anyway)",
                file=sys.stderr,
            )
            return 2
        cmds = serve.commands(
            launch,
            args.model,
            args.extra,
            replica=args.replica,
            port=args.port,
            engine_bin=args.engine_bin,
            allow_override=args.allow_override,
        )
        for a in launch["approximations"]:
            print(f"  ~ {a}", file=sys.stderr)
        if args.dry_run or len(cmds) > 1:
            for c in cmds:
                print(serve.describe(c))
            if len(cmds) > 1 and not args.dry_run:
                print(
                    f"lamport serve: the plan has {len(cmds)} replicas; start each with "
                    "--replica N (commands above)",
                    file=sys.stderr,
                )
                return 2
            return 0
        return serve.run(cmds[0])
    except serve.LaunchError as e:
        print(f"lamport serve: {e}", file=sys.stderr)
        return 2


def _detect(args: argparse.Namespace) -> int:
    try:
        if args.from_files:
            gpus_out = Path(args.from_files[0]).read_text(encoding="utf-8")
            topo = Path(args.from_files[1]).read_text(encoding="utf-8")
            kw = {"name": args.name, "host_memory_bytes": args.host_memory_bytes, "gpu": args.gpu}
            if gpus_out.lstrip()[:1] in ("[", "{"):  # amd-smi JSON
                doc = detect.machine_amd(gpus_out, topo, **kw)
            else:
                doc = detect.machine(detect.parse_gpus(gpus_out), topo, **kw)
        else:
            doc = detect.detect(args.name, gpu=args.gpu)
    except (detect.DetectError, OSError) as e:
        print(f"lamport detect: {e}", file=sys.stderr)
        return 2
    text = detect.to_yaml(doc)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        r = machine.check(args.output)
        print(f"wrote {args.output}: {r}")
        return 0 if r.ok else 1
    print(text, end="")
    return 0


def _bench_requests(
    args: argparse.Namespace, max_model_len: int | None
) -> tuple[list[bench.Request], dict[str, Any], int]:
    _, info = bench.requests_from(
        0, args.seed, workload=args.workload, prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens, max_model_len=max_model_len,
    )  # fmt: skip
    concurrency = args.concurrency or info.get("concurrency")
    if not concurrency:
        raise bench.BenchError("give --concurrency (or a workload file)")
    n = args.requests or max(100, 5 * concurrency)
    reqs, _ = bench.requests_from(
        n + concurrency, args.seed, workload=args.workload, prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens, max_model_len=max_model_len,
    )  # fmt: skip
    return reqs, info, concurrency


def _role_map(items: list[str] | None, flag: str) -> dict[str, str]:
    """``ROLE=VALUE`` items (``prefill``, ``decode``; ``frontend`` and ``sidecar`` images)."""
    out = {}
    for item in items or []:
        role, sep, value = item.partition("=")
        if not sep or role not in ("prefill", "decode", "frontend", "sidecar") or not value:
            raise ValueError(f"{flag} {item!r}: give ROLE=VALUE with ROLE prefill or decode")
        out[role] = value
    return out


def _export(args: argparse.Namespace) -> int:
    try:
        text = Path(args.deployment).read_text(encoding="utf-8")
        raw = json.loads(text)
        counts = {r["plan"]["provenance"]["machine_sha256"]: 2**31 for r in raw.get("roles", [])}
        rec = json.loads(_core.validate_deployment(text, json.dumps(counts)))
        selectors: dict[str, dict[str, str]] = {}
        for role, kv in _role_map(args.node_selector, "--node-selector").items():
            key, sep, value = kv.partition("=")
            if not sep:
                raise ValueError(f"--node-selector {role}={kv}: give ROLE=KEY=VALUE")
            selectors.setdefault(role, {})[key] = value
        opts = orchestrators.Options(
            model=args.model, name=args.name, images=_role_map(args.image, "--image"),
            node_selectors=selectors,
            gpu_resources=_role_map(args.gpu_resource, "--gpu-resource"),
        )  # fmt: skip
        if args.to == "dynamo":
            doc, notes = orchestrators.dynamo(rec, opts)
            files = {Path(args.output): (doc, orchestrators.DYNAMO)}
        else:
            docs, notes = orchestrators.llm_d(rec, opts)
            out = Path(args.output)
            out.mkdir(parents=True, exist_ok=True)
            files = {out / n: (d, orchestrators.LLM_D) for n, d in docs.items()}
    except (OSError, ValueError, KeyError) as e:
        print(f"lamport export: {e}", file=sys.stderr)
        return 2
    for path, (doc, target) in files.items():
        path.write_text(orchestrators.dump(doc, orchestrators.header(rec, target, notes)),
                        encoding="utf-8")  # fmt: skip
        print(f"wrote {path}")
    for n in notes:
        print(f"note: {n}")
    return 0


def _add_export_parser(sub: Any) -> None:
    p = sub.add_parser(
        "export",
        help="write an orchestrator's files for a prefill/decode deployment record "
        "(NVIDIA Dynamo, llm-d)",
    )
    p.add_argument("deployment", help="deployment-v2 (or v1) record from 'lamport pd --deployment'")
    p.add_argument("--to", required=True, choices=["dynamo", "llm-d"], help="orchestrator")
    p.add_argument(
        "--model",
        required=True,
        help="model id the workers serve (Hugging Face id or a path in the image)",
    )
    p.add_argument(
        "-o",
        "--output",
        required=True,
        help="dynamo: the DynamoGraphDeployment file; llm-d: a directory",
    )
    p.add_argument("--name", default="lamport-pd", help="resource name (default lamport-pd)")
    p.add_argument(
        "--image",
        action="append",
        metavar="ROLE=IMAGE",
        help="container image per role: prefill, decode, frontend (Dynamo), "
        "sidecar (llm-d's routing sidecar); placeholders otherwise",
    )
    p.add_argument(
        "--node-selector",
        action="append",
        metavar="ROLE=KEY=VALUE",
        help="pin a role to nodes with this label, e.g. "
        "decode=nvidia.com/gpu.product=NVIDIA-H200 (repeatable)",
    )
    p.add_argument(
        "--gpu-resource",
        action="append",
        metavar="ROLE=NAME",
        help="accelerator resource per role (default nvidia.com/gpu; e.g. amd.com/gpu)",
    )
    p.set_defaults(func=_export)  # fmt: skip


def _write_json(path: str, doc: Any) -> None:
    Path(path).write_text(json.dumps(bench.finite(doc), indent=2) + "\n", encoding="utf-8")


def _bench(args: argparse.Namespace) -> int:
    try:
        return _bench_checked(args)
    except (bench.BenchError, serve.LaunchError, ValueError, OSError) as e:
        print(f"lamport bench: {e}", file=sys.stderr)
        return 2


def _bench_checked(args: argparse.Namespace) -> int:
    if args.action == "compare":
        base, plan = (json.loads(Path(p).read_text(encoding="utf-8")) for p in args.results)
        cmp = bench.compare(base, plan, seed=args.seed)
        print(bench.report(cmp))
        if args.output:
            _write_json(args.output, cmp)
        return 0
    if args.action == "run":
        reqs, info, conc = _bench_requests(args, args.max_model_len)
        result = bench.measure(args.url, args.model, reqs, conc, seed=args.seed,
                               api_key=args.api_key)  # fmt: skip
        result["requests_from"] = info
        s = result["summary"]
        tpot_ms, ttft_ms = s["tpot_s"]["mean"] * 1e3, s["ttft_s"]["p50"] * 1e3
        print(f"{s['requests']} requests ({s['errors']} failed) in {s['duration_s']:.1f} s: "
              f"{s['output_tok_s']:,.0f} output tok/s, mean TPOT {tpot_ms:.1f} ms, "
              f"median TTFT {ttft_ms:.0f} ms")  # fmt: skip
        _write_json(args.output, result)
        print(f"wrote {args.output}")
        return 0
    launch = serve.load(args.launch)
    if not launch["realisable"]:
        raise bench.BenchError("the engine can't run this plan as planned (see 'lamport serve')")
    baseline = serve.load(args.baseline) if args.baseline else None
    a = launch["args"]
    limit = next((int(a[i + 1]) for i, f in enumerate(a)
                  if f in ("--max-model-len", "--context-length")), None)  # fmt: skip
    reqs, info, conc = _bench_requests(args, limit)
    out = Path(args.output)
    result = bench.ab(
        launch, args.model, reqs, conc, out_prefix=out.with_suffix(""), baseline=baseline,
        extra=args.extra, port=args.port, engine_bin=args.engine_bin, seed=args.seed,
        startup_timeout=args.startup_timeout,
    )  # fmt: skip
    result["requests_from"] = info
    print(bench.report(result["comparison"]))
    _write_json(args.output, result)
    print(f"wrote {args.output}")
    return 0


def _add_bench_parser(sub: Any) -> None:
    p = sub.add_parser(
        "bench",
        help="measure on your hardware: 'ab LAUNCH' (plan vs engine defaults), "
        "'run' (one endpoint), 'compare BASE PLAN'",
    )
    p.add_argument("action", choices=["ab", "run", "compare"])
    p.add_argument("paths", nargs="*", help="ab: the launch file; compare: two result files")
    p.add_argument("--model", help="model name/path (as served)")
    p.add_argument("--url", action="append", help="run: endpoint, one per replica (repeatable)")
    p.add_argument("--api-key", help="run: bearer token for the endpoint")
    p.add_argument("--workload", help="workload-v1 file to draw requests from")
    p.add_argument("--prompt-tokens", type=int, help="fixed prompt length (no workload)")
    p.add_argument("--output-tokens", type=int, help="fixed output length (no workload)")
    p.add_argument("--concurrency", type=int, help="clients (default: the workload's)")
    p.add_argument("--requests", type=int, help="measured requests (default: 5x concurrency)")
    p.add_argument("--max-model-len", type=int, help="run: redraw requests longer than this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline", help="ab: baseline launch file (default: TP over all devices)")
    p.add_argument("--engine-bin", help="ab: engine executable")
    p.add_argument("--port", type=int, help="ab: port of replica 0")
    p.add_argument("--startup-timeout", type=float, default=1800.0, help="ab: seconds")
    p.add_argument("-o", "--output", help="write the result JSON here")
    p.set_defaults(func=_bench_dispatch, extra=[])


def _bench_dispatch(args: argparse.Namespace) -> int:
    need = {"ab": 1, "compare": 2, "run": 0}[args.action]
    if len(args.paths) != need:
        print(f"lamport bench {args.action}: expected {need} path(s)", file=sys.stderr)
        return 2
    if args.action == "ab":
        args.launch = args.paths[0]
    if args.action == "compare":
        args.results = args.paths
    if args.action != "compare" and not args.model:
        print("lamport bench: --model is required", file=sys.stderr)
        return 2
    if args.action == "run" and not args.url:
        print("lamport bench run: give --url", file=sys.stderr)
        return 2
    if args.action != "compare" and not args.output:
        args.output = f"bench-{args.action}.json"
    return _bench(args)


def _calibration_note(path: str | None, prefix: str = "") -> str | None:
    """Print whether the model is calibrated; the calibration's hash, if it is."""
    if path is None:
        print(f"{prefix}uncalibrated model (add --calibration public, or a calibrate-fit file)")
        return None
    _, sha = _core.load_calibration(str(path))
    print(f"{prefix}calibrated model (calibration sha256 {sha[:12]})")
    return str(sha)


def _tail_options(args: argparse.Namespace) -> dict[str, Any]:
    return {"confidence": args.confidence, "replications": args.replications,
            "requests": args.requests, "warmup": args.warmup, "iterations": args.iterations,
            "candidates": args.candidates, "cv": args.cv, "seed": args.seed,
            "trace": None if args.trace is None else tail.load_trace(args.trace)}  # fmt: skip


def _pd_tail(args: argparse.Namespace, sizer: disagg.Sizer) -> dict[str, Any]:
    if args.simulate:
        raise ValueError("--tail simulates already; drop --simulate")
    return tail.TailPlanner(sizer, **_tail_options(args)).run()


def _pd_mean(args: argparse.Namespace, sizer: disagg.Sizer) -> dict[str, Any]:
    if args.trace is not None:
        raise ValueError("--trace goes with --tail")
    return sizer.run(replacement=args.replacement_timing)


def _write_record(path: str | None, record: dict[str, Any] | None) -> None:
    if path is not None and record is not None:
        _write_json(path, record)
        print(f"wrote {path} (deployment-v2)")


def _pd_record(sizer: disagg.Sizer, result: dict[str, Any]) -> dict[str, Any]:
    """The deployment record of the layout the verdict picks."""
    kind = "disaggregated" if result["verdict"] == "disaggregate" else "colocated"
    lay = sizer.best.get(kind)
    if lay is None:
        raise ValueError(f"no deployment record: {result['verdict']}")
    return disagg.deployment(sizer, lay)


def _pd_mix(args: argparse.Namespace, hs: disagg.HeteroSizer) -> dict[str, Any]:
    """``--target-rps``: the cheapest count of each machine for each rate."""
    if not (args.prices and args.decode_prices):
        raise ValueError("--target-rps needs --prices (prefill machine) and --decode-prices")
    books = sizing.load_prices(args.prices), sizing.load_prices(args.decode_prices)
    if books[0].currency != books[1].currency:
        raise ValueError(f"the price files are in different currencies "
                         f"({books[0].currency}, {books[1].currency})")  # fmt: skip
    cost_p = sizing.machine_cost(hs.prefill.m, books[0])
    cost_d = sizing.machine_cost(hs.decode.m, books[1])
    rates = [float(x) for x in args.target_rps.split(",")]
    available = {k: v for k, v in (("prefill", args.available),
                                   ("decode", args.decode_available)) if v is not None}  # fmt: skip
    if any(v < 1 for v in available.values()):
        raise ValueError("--available and --decode-available must be at least 1")
    rows = disagg.size_mix(hs, rates, prefill_cost=cost_p, decode_cost=cost_d,
                           available=available)  # fmt: skip
    out: dict[str, Any] = {"currency": books[0].currency,
                           "machine_cost": {"prefill": cost_p, "decode": cost_d},
           "prices_sha256": {"prefill": books[0].sha256, "decode": books[1].sha256},
           "rows": rows}  # fmt: skip
    if args.price_map or args.entry_price:
        gs = disagg.mix_graph(hs, prefill_cost=cost_p, decode_cost=cost_d,
                              currency=books[0].currency, available=available)  # fmt: skip
        disagg.bound_mix_pools(gs, rates[0], available=available)
        out["price"] = _price_answers(args, gs, rates[0])
    if args.deployment:
        if len(rates) != 1:
            raise ValueError("--deployment records one layout: give one --target-rps rate")
        cur = books[0].currency
        prices = {"prefill": disagg.Priced(args.prices, cost_p, cur),
                  "decode": disagg.Priced(args.decode_prices, cost_d, cur)}  # fmt: skip
        if rows[0]["cheapest"] == "mixed":
            rec = disagg.mixed_deployment(hs, rows[0], prices, available)
            if rec is None:
                raise ValueError("no deployment record: the outer solve lost its mix")
            out["record"] = rec
            return out
        opt = disagg.cheapest_mix(hs, rates[0], prefill_cost=cost_p, decode_cost=cost_d,
                                  available=available)  # fmt: skip
        if opt is None:
            raise ValueError("no deployment record: no mix meets the targets at that rate")
        out["record"] = disagg.mix_deployment(hs, opt, prices, available)
    return out


def _decode_formats(args: argparse.Namespace, formats: dict[str, Any]) -> dict[str, Any] | None:
    """The decode machine's formats: the prefill ones with any ``--decode-*`` overrides."""
    over = {"weight_format": args.decode_weights, "kv_format": args.decode_kv,
            "expert_format": args.decode_experts}  # fmt: skip
    if not any(over.values()):
        return None
    return {**formats, **{k: v for k, v in over.items() if v}}


def _hetero_refusal(args: argparse.Namespace) -> str | None:
    """Why ``lamport pd --decode-machine`` can't run with these flags, or None."""
    why = None
    if args.link_bytes_per_s is None:
        why = "--decode-machine needs --link-bytes-per-s (per-device bandwidth between them)"
    elif args.tail and (args.simulate or args.deployment or args.target_rps):
        why = ("--tail simulates and certifies P99s; drop --simulate, --deployment and "
               "--target-rps with it")  # fmt: skip
    elif (args.engine or args.decode_engine) and args.target_rps:
        why = ("--target-rps --deployment writes a plan-only record (launches for machine "
               "copies aren't written yet); drop --engine and --decode-engine")  # fmt: skip
    elif (args.engine or args.decode_engine) and not args.deployment:
        why = ("with --decode-machine, launch settings go into the deployment record: add "
               "--deployment FILE (--engine for the prefill machine, --decode-engine for the "
               "decode machine)")  # fmt: skip
    if why is None and (args.price_map or args.entry_price):
        why = _price_refusal(args)
    return why


def _print_mix(result: dict[str, Any]) -> None:
    """``--target-rps``'s table and any ``--price-map`` / ``--entry-price`` answers."""
    if "mix" not in result:
        return
    print(disagg.mix_report(result["mix"]))
    for o in result["mix"].get("price", ()):
        print(pricemap.report(o))


def _pd_hetero(args: argparse.Namespace, formats: dict[str, Any]) -> int:
    """``lamport pd --decode-machine``: prefill on ``--machine``, decode on the other."""
    why = _hetero_refusal(args)
    if why:
        print(f"lamport pd: {why}", file=sys.stderr)
        return 2
    if args.decode_calibration and not args.calibration:
        print("lamport pd: the prefill machine is uncalibrated; add --calibration for it",
              file=sys.stderr)  # fmt: skip
    link = (args.link_latency_us * 1e-6,
            _core.parse_quantity("bytes_per_s", args.link_bytes_per_s))  # fmt: skip
    try:
        cap = args.link_capacity_bytes_per_s
        hs = disagg.HeteroSizer(
            args.model, args.machine, args.decode_machine, args.workload, link=link,
            link_capacity=None if cap is None else _core.parse_quantity("bytes_per_s", cap),
            decode_formats=_decode_formats(args, formats),
            handoff=disagg.Handoff(args.link_overhead_us * 1e-6, args.kv_relayout,
                                   args.kv_layerwise),
            calibration=args.calibration, decode_calibration=args.decode_calibration,
            simulate_requests=args.simulate,
            ttft_target_s=args.ttft_target_ms / 1e3 if args.ttft_target_ms else None,
            tpot_target_s=args.tpot_target_ms / 1e3 if args.tpot_target_ms else None,
            formats=formats, chunk=args.chunk, budget=args.budget,
            max_model_len=args.max_model_len, speculative=args.speculative,
            prefix_cache=not args.no_prefix_cache, prefix_cache_tier=args.prefix_cache_tier,
            decode_prefix_cache_tier=args.decode_prefix_cache_tier,
        )  # fmt: skip
        result = tail.HeteroTailPlanner(hs, **_tail_options(args)).run() if args.tail else hs.run()
    except (ValueError, bench.BenchError, OSError) as e:
        print(f"lamport pd: {e}", file=sys.stderr)
        return 2
    result["calibration_sha256"] = _calibration_note(args.calibration, "prefill machine: ")
    result["decode_calibration_sha256"] = _calibration_note(args.decode_calibration,
                                                            "decode machine: ")  # fmt: skip
    if args.target_rps:
        try:
            result["mix"] = _pd_mix(args, hs)
        except ValueError as e:
            print(f"lamport pd: {e}", file=sys.stderr)
            return 2
    print(tail.hetero_report(result) if args.tail else disagg.hetero_report(result))
    _print_mix(result)
    if args.output:
        _write_json(args.output, result)
        print(f"wrote {args.output}")
    if args.deployment and "mix" in result:
        rec = result["mix"].pop("record")
        _write_json(args.deployment, rec)
        pools = ", ".join(f"{p['count']} x {p['id']}" for p in rec["pools"])
        print(f"wrote {args.deployment} (deployment-v2: the cheapest layout at "
              f"{args.target_rps} req/s, {pools}; plan only)")  # fmt: skip
        return 0
    if args.deployment:
        if result["verdict"] != "pair the machines" or hs.best_paired is None:
            print(f"lamport pd: no deployment record written: the verdict is "
                  f"'{result['verdict']}'; plan each machine with its own lamport pd",
                  file=sys.stderr)  # fmt: skip
            return 0
        rec = disagg.paired_deployment(hs, hs.best_paired, args.engine or (),
                                       args.decode_engine or ())  # fmt: skip
        _write_json(args.deployment, rec)
        print(f"wrote {args.deployment} (deployment-v2)")
        for role in rec["roles"]:
            if not role.get("launch"):
                print(f"  {role['name']}: plan only (no engine given for its machine; add "
                      f"--{'decode-' if role['name'] == 'decode' else ''}engine if one runs "
                      "it)")  # fmt: skip
    return 0


def _pd_formats(args: argparse.Namespace) -> dict[str, Any]:
    formats: dict[str, Any] = {"weight_format": args.weights, "kv_format": args.kv}
    if args.experts:
        formats["expert_format"] = args.experts
    if args.state:
        formats["state_format"] = args.state
    if _lora(args):
        formats["lora"] = _lora(args)
    return formats


def _pd_shared_refusal(args: argparse.Namespace) -> str | None:
    """Why ``lamport pd --mix`` can't run with these flags, or None."""
    for flag, why in (
        ("decode_machine", "--decode-machine (the mix is placed on one machine)"),
        ("tail", "--tail (the waits are means; no P99 for a shared machine yet)"),
        ("simulate", "--simulate (the serving simulator models one model)"),
        ("engine", "--engine (launch files are per model)"),
        ("deployment", "--deployment (a record of one model's layout)"),
        ("target_rps", "--target-rps"),
    ):
        if getattr(args, flag):
            return f"--mix does not combine with {why}"
    return None


def _pd_shared(args: argparse.Namespace, formats: dict[str, Any]) -> int:
    """``lamport pd --mix``: size the mix as a whole on one machine."""
    why = _pd_shared_refusal(args)
    if why:
        print(f"lamport pd: {why}", file=sys.stderr)
        return 2
    try:
        mix, focus = _mix_args(args) or ([], None)
        kw = dict(formats=formats, chunk=args.chunk, budget=args.budget,
                  max_model_len=args.max_model_len, calibration=args.calibration)  # fmt: skip
        res = residency.size_mix(
            mix, args.machine, args.workload,
            ttft_target_s=args.ttft_target_ms / 1e3 if args.ttft_target_ms else None,
            tpot_target_s=args.tpot_target_ms / 1e3 if args.tpot_target_ms else None,
            sizer_kwargs=kw, reconfig_s=_reconfig_s(args), focus=focus,
        )  # fmt: skip
    except (ValueError, bench.BenchError, OSError) as e:
        print(f"lamport pd: {e}", file=sys.stderr)
        return 2
    print(residency.report(res))
    if args.output:
        _write_json(args.output, res.to_json())
        print(f"wrote {args.output}")
    return 0


def _pd_speculative(args: argparse.Namespace) -> int | None:
    """Set ``args.speculative`` for ``pd``; an exit code if refused. Refused where the step
    model ignores it: the request simulator and tail planner emit one token per step, and the
    multi-model mix sizes plain decode."""
    try:
        spec = speculative.from_args(args)
        for flag in ("simulate", "tail", "mix"):
            if spec is not None and getattr(args, flag):
                raise ValueError(f"--spec-k with --{flag} isn't supported yet: the request "
                                 "simulator emits one token per step")  # fmt: skip
    except ValueError as e:
        print(f"lamport pd: {e}", file=sys.stderr)
        return 2
    _print_speculative(spec, args)
    args.speculative = spec
    return None


# Flags a graph file replaces (machines, calibration, prices, links per pool) or that need one
# model's layout (launches, records, the simulator), refused with --deployment-graph.
_GRAPH_REFUSED = ("machine", "decode_machine", "mix",
                  "calibration", "decode_calibration", "prices", "decode_prices", "available",
                  "decode_available", "link_bytes_per_s", "link_capacity_bytes_per_s",
                  "link_overhead_us", "kv_relayout", "kv_layerwise", "decode_engine",
                  "decode_weights", "decode_kv", "decode_experts", "prefix_cache_tier",
                  "decode_prefix_cache_tier")  # fmt: skip


def _graph_refusal(args: argparse.Namespace) -> str | None:
    """Why ``pd --deployment-graph`` can't run with these flags, or None."""
    for flag in _GRAPH_REFUSED:
        if getattr(args, flag):
            later = flag == "mix"
            what = "not for graphs yet" if later else "the graph file sets it per pool or link"
            return f"--{flag.replace('_', '-')} with --deployment-graph: {what}"
    if args.tail and (args.target_rps or args.deployment):
        return (
            "--tail with --deployment-graph certifies the highest rate: drop --target-rps "
            "and --deployment"
        )
    if args.tail and args.simulate:
        return "--tail simulates already; drop --simulate"
    if args.engine and not args.deployment:
        return ("with --deployment-graph, launch settings go into the deployment record: add "
                "--deployment FILE")  # fmt: skip
    if args.robust_pick and (args.tail or args.simulate):
        return "--robust-pick with --tail or --simulate: not yet; certify the pick separately"
    return _price_refusal(args)


def _price_refusal(args: argparse.Namespace) -> str | None:
    """Why ``--price-map`` or ``--entry-price`` can't run with these flags, or None."""
    if not (args.price_map or args.entry_price):
        return None
    if not args.target_rps or "," in args.target_rps:
        return "--price-map and --entry-price need one --target-rps rate"
    if args.tail or args.deployment or args.simulate or args.robust_pick:
        return ("--price-map and --entry-price answer on their own: drop --tail, "
                "--deployment, --simulate and --robust-pick")  # fmt: skip
    return None


def _graph_notes(args: argparse.Namespace, gs: graph.GraphSizer) -> None:
    """Each pool's calibration note, and warnings for vendor files next to the output."""
    for p in gs.pools:
        if p.calibration_note:
            print(f"{p.id}: {p.calibration_note}")
    files = [f for p in gs.pools for f in (p.machine, p.prices, p.calibration)]
    for w in vendor.leak_warnings(files, [args.output]):
        print(f"lamport: warning: {w}", file=sys.stderr)


def _price_answers(args: argparse.Namespace, gs: graph.GraphSizer,
                   rate: float) -> list[dict[str, Any]]:  # fmt: skip
    """``--price-map`` and ``--entry-price`` on a graph at one rate."""
    outs = []
    if args.price_map:
        pool, lo, hi = _price_range(args.price_map)
        outs.append(pricemap.price_map(gs, rate, pool, lo, hi, exact=args.exact))
    if args.entry_price:
        outs.append(pricemap.entry_price(gs, rate, args.entry_price, exact=args.exact))
    return outs


def _pd_price(args: argparse.Namespace, gs: graph.GraphSizer, rate: float) -> int:
    """``--price-map`` and ``--entry-price`` on a graph at one rate."""
    outs = _price_answers(args, gs, rate)
    print("\n".join(pricemap.report(o) for o in outs))
    if args.output:
        _write_json(args.output, outs[0] if len(outs) == 1 else outs)
        print(f"wrote {args.output}")
    return 0


def _price_range(spec: str) -> tuple[str, float, float]:
    """``POOL=LO:HI`` of ``--price-map``."""
    pool, sep, rng = spec.partition("=")
    lo, sep2, hi = rng.partition(":")
    if not (sep and sep2 and pool):
        raise ValueError(f"--price-map wants POOL=LO:HI, got {spec!r}")
    return pool, float(lo), float(hi)


def _pd_graph(args: argparse.Namespace, formats: dict[str, Any]) -> int:
    """``lamport pd --deployment-graph``: the outer solve over a graph file's pools."""
    if why := _graph_refusal(args):
        print(f"lamport pd: {why}", file=sys.stderr)
        return 2
    try:
        rates = [float(x) for x in args.target_rps.split(",")] if args.target_rps else None
        if args.deployment and rates is not None and len(rates) != 1:
            raise ValueError("--deployment records one layout: give one --target-rps rate")

        def make(tpot_s: float | None) -> graph.GraphSizer:
            return graph.GraphSizer(
                args.deployment_graph, args.model, args.workload, formats=formats,
                ttft_target_s=args.ttft_target_ms / 1e3 if args.ttft_target_ms else None,
                tpot_target_s=tpot_s, chunk=args.chunk, budget=args.budget,
                max_model_len=args.max_model_len, speculative=args.speculative,
                engines=tuple(args.engine or ()), prefix_cache=not args.no_prefix_cache,
            )  # fmt: skip

        gs = make(args.tpot_target_ms / 1e3 if args.tpot_target_ms else None)
        _graph_notes(args, gs)
        if args.price_map or args.entry_price:
            assert rates is not None  # _graph_refusal
            return _pd_price(args, gs, rates[0])
        if args.tail:
            result = tail.GraphTailPlanner(gs, exact=args.exact, **_tail_options(args)).run()
        else:
            rp = (robust.load(), functools.cache(make)) if args.robust_pick else None
            result = graph.run(gs, rates, exact=args.exact, robust_pick=rp)
            if args.simulate and (sol := gs.raw(exact=args.exact)) is not None:
                result["simulation"] = graph.simulate_solution(gs, sol, requests=args.simulate)
        # With --robust-pick the record is the pick's, solved at its scenario's target.
        record_gs = robust.record_sizer(result, gs, bool(rates))
        record = (record_gs.deployment(rates[0] if rates else None, exact=args.exact)
                  if args.deployment else None)  # fmt: skip
    except (ValueError, OSError, yaml.YAMLError) as e:
        print(f"lamport pd: {e}", file=sys.stderr)
        return 2
    print(tail.graph_report(result) if args.tail else graph.report(result))
    if args.output:
        _write_json(args.output, result)
        print(f"wrote {args.output}")
    if args.deployment:
        if record is None:
            print("lamport pd: no deployment record written: no deployment meets the targets",
                  file=sys.stderr)  # fmt: skip
            return 0
        _write_json(args.deployment, record)
        launched = sum(bool(r.get("launch")) for r in record["roles"])
        what = f"{launched} with launch settings" if launched else "plan only"
        print(f"wrote {args.deployment} (deployment-v2, kind graph: {len(record['roles'])} "
              f"roles on {len(record['pools'])} pools; {what})")  # fmt: skip
    return 0


def _burst_refusal(args: argparse.Namespace) -> int | None:
    """Flags ``pd`` refuses before sizing: --replacement-timing and --burst-trace misuse."""
    if args.replacement_timing and (
        args.simulate <= 0 or args.tail or args.mix or args.decode_machine or args.deployment_graph
    ):
        print(
            "lamport pd: --replacement-timing needs --simulate on a single machine", file=sys.stderr
        )
        return 2
    if not (args.burst_trace or args.burst):
        return None
    why = None
    if not (args.burst_trace and args.burst > 0):
        why = "--burst-trace and --burst (at least 1) go together"
    elif args.deployment_graph or args.mix or args.decode_machine:
        why = "--burst-trace: one model on one --machine, not yet on a graph, a mix or two machines"
    elif args.tail:
        why = "--burst-trace with --tail: not yet; replay the mean-target layout"
    if why is None:
        return None
    print(f"lamport pd: {why}", file=sys.stderr)
    return 2


def _pd_burst(args: argparse.Namespace, sizer: disagg.Sizer, result: dict[str, Any]) -> None:
    """``--burst-trace``: the recovery estimate of the layout the verdict picks."""
    if not args.burst_trace:
        return
    kind = "disaggregated" if result["verdict"] == "disaggregate" else "colocated"
    lay = sizer.best.get(kind)
    if lay is None:
        raise ValueError(f"no layout to replay: {result['verdict']}")
    result["burst_recovery"] = burst.layout_recovery(
        sizer, lay, burst.load_sessions(args.burst_trace), burst=args.burst,
        tau_s=args.burst_tau, horizon_s=args.burst_horizon,
        hash_tokens=args.burst_hash_tokens, seeds=(args.seed, args.seed + 1, args.seed + 2),
    )  # fmt: skip


def _pd_other(args: argparse.Namespace, formats: dict[str, Any]) -> int | None:
    """``pd`` on a graph file, a mix or two machines; None for one model on one machine."""
    if args.deployment_graph:
        return _pd_graph(args, formats)
    if (args.price_map or args.entry_price) and not args.decode_machine:
        print("lamport pd: --price-map and --entry-price need --deployment-graph or "
              "--decode-machine", file=sys.stderr)  # fmt: skip
        return 2
    if not args.machine:
        print("lamport pd: give --machine (or --deployment-graph)", file=sys.stderr)
        return 2
    if args.mix:
        return _pd_shared(args, formats)
    if args.decode_machine:
        return _pd_hetero(args, formats)
    return None


def _pd(args: argparse.Namespace) -> int:
    formats = _pd_formats(args)
    if (code := _burst_refusal(args) or _pd_speculative(args)) is not None:
        return code
    if (code := _pd_other(args, formats)) is not None:
        return code
    for flag in ("decode_calibration", "link_bytes_per_s", "link_capacity_bytes_per_s",
                 "target_rps", "decode_prices", "decode_weights", "decode_kv", "decode_experts",
                 "link_overhead_us", "kv_relayout", "kv_layerwise", "decode_engine",
                 "available", "decode_available", "decode_prefix_cache_tier"):  # fmt: skip
        if getattr(args, flag):
            print(f"lamport pd: --{flag.replace('_', '-')} needs --decode-machine",
                  file=sys.stderr)  # fmt: skip
            return 2
    try:
        sizer = disagg.Sizer(
            args.model, args.machine, args.workload,
            ttft_target_s=args.ttft_target_ms / 1e3 if args.ttft_target_ms else None,
            tpot_target_s=args.tpot_target_ms / 1e3 if args.tpot_target_ms else None,
            formats=formats, chunk=args.chunk, budget=args.budget,
            max_model_len=args.max_model_len, engines=args.engine or (),
            simulate_requests=args.simulate, calibration=args.calibration,
            speculative=args.speculative, prefix_cache=not args.no_prefix_cache,
            prefix_cache_tier=args.prefix_cache_tier,
        )  # fmt: skip
        if args.tail and args.deployment:
            raise ValueError("--deployment records the mean-target layout; drop --tail")
        result = _pd_tail(args, sizer) if args.tail else _pd_mean(args, sizer)
        record = _pd_record(sizer, result) if args.deployment else None
        _pd_burst(args, sizer, result)
    except (ValueError, bench.BenchError, OSError) as e:
        print(f"lamport pd: {e}", file=sys.stderr)
        return 2
    result["calibration_sha256"] = _calibration_note(args.calibration)
    print(tail.report(result) if args.tail else disagg.report(result))
    if "burst_recovery" in result:
        print(burst.report(result["burst_recovery"]))
    if args.output:
        _write_json(args.output, result)
        print(f"wrote {args.output}")
        out = Path(args.output)
        for pool, by_engine in result.get("launch", {}).items():
            for engine, launch in by_engine.items():
                path = out.with_name(f"{out.stem}.{pool}.{engine}.json")
                _write_json(str(path), launch)
                flag = "" if launch["realisable"] else " (not realisable, see unrealised)"
                print(f"wrote {path}{flag}: lamport serve {path} --model <model>")
        for engine, cmd in result.get("router", {}).items():
            print(f"{engine} router: {cmd}")
    elif args.engine:
        print("lamport pd: pass -o to write the launch files", file=sys.stderr)
    _write_record(args.deployment, record)
    return 0


def _afd(args: argparse.Namespace) -> int:
    formats: dict[str, Any] = {"weight_format": args.weights, "kv_format": args.kv}
    if args.experts:
        formats["expert_format"] = args.experts
    link = None
    if args.ffn_machine is not None:
        if args.link_bytes_per_s is None:
            print("lamport afd: --ffn-machine needs --link-bytes-per-s", file=sys.stderr)
            return 2
        link = (args.link_latency_us * 1e-6,
                _core.parse_quantity("bytes_per_s", args.link_bytes_per_s))  # fmt: skip
    try:
        mbs = tuple(int(x) for x in args.microbatches.split(","))
        planner_ = afd.AfdPlanner(args.model, args.machine, concurrency=args.concurrency,
                                  context=args.context, formats=formats, microbatches=mbs,
                                  ffn_machine=args.ffn_machine, link=link,
                                  calibration=args.calibration,
                                  ffn_calibration=args.ffn_calibration)  # fmt: skip
        result = planner_.run()
    except (ValueError, OSError) as e:
        print(f"lamport afd: {e}", file=sys.stderr)
        return 2
    result["calibration_sha256"] = _calibration_note(args.calibration)
    if args.ffn_calibration:
        result["ffn_calibration_sha256"] = _calibration_note(args.ffn_calibration, "FFN machine: ")
    print(afd.report(result))
    if args.output:
        _write_json(args.output, result)
        print(f"wrote {args.output}")
    if args.deployment:
        if planner_.best is None or result["verdict"] != "disaggregate attention and FFN":
            print(f"lamport afd: no deployment record written: the verdict is "
                  f"'{result['verdict']}'", file=sys.stderr)  # fmt: skip
            return 0
        try:
            rec = afd.deployment(planner_, planner_.best)
        except ValueError as e:
            print(f"lamport afd: {e}", file=sys.stderr)
            return 2
        _write_json(args.deployment, rec)
        print(f"wrote {args.deployment} (deployment-v2, kind afd)")
    return 0


def _add_afd_parser(sub: Any) -> None:
    p = sub.add_parser(
        "afd",
        help="attention-FFN disaggregation against colocated decode, on one machine or "
        "attention on one and the FFN on another",
    )
    p.add_argument("--model", required=True, help="HF config.json or its directory")
    p.add_argument("--machine", required=True, help="machine file (attention, or both halves)")
    p.add_argument("--ffn-machine", help="machine file for the FFN instance, if different")
    p.add_argument(
        "--link-bytes-per-s", help="per-device bandwidth between the two machines, e.g. 64GB/s"
    )
    p.add_argument(
        "--link-latency-us", type=float, default=5.0, help="latency between them (default 5)"
    )
    p.add_argument("--concurrency", type=int, required=True, help="requests decoding together")
    p.add_argument("--context", type=float, required=True, help="context of each, tokens")
    p.add_argument("--microbatches", default="1,2,3,4", help="micro-batch counts to try")
    p.add_argument("--weights", default="bf16")
    p.add_argument("--experts", help="routed-expert weight format if different")
    p.add_argument("--kv", default="bf16")
    p.add_argument(
        "--calibration",
        help="<name>.calib.yaml from 'lamport calibrate fit', or "
        "'public[:engine]' for the shipped public calibration of this machine",
    )
    p.add_argument(
        "--ffn-calibration", help="calibration for --ffn-machine (a file, or 'public[:engine]')"
    )
    p.add_argument("-o", "--output", help="write the result as JSON")
    p.add_argument(
        "--deployment",
        help="write the recommended AFD layout as a deployment-v2 record (attention and ffn "
        "roles, each half's plan, the activations links), when the verdict is to disaggregate",
    )
    p.set_defaults(func=_afd)


def _add_request_args(p: argparse.ArgumentParser) -> None:
    """``pd``'s options on the workload's requests: their length cap and prefix reuse."""
    p.add_argument("--max-model-len", type=int, help="drop requests longer than this")
    p.add_argument(
        "--no-prefix-cache",
        action="store_true",
        help="ignore the workload's prefix_cache (engines run with prefix caching off)",
    )
    p.add_argument(
        "--prefix-cache-tier",
        metavar="TIER",
        help="extend the prefix cache into this lower tier of --machine (e.g. host), as KV "
        "offloading does; hits from it wait for their KV to be read back",
    )
    p.add_argument(
        "--decode-prefix-cache-tier",
        metavar="TIER",
        help="the same for --decode-machine (e.g. ddr on SN40L)",
    )
    p.add_argument(
        "--burst-trace",
        metavar="JSONL",
        help="session trace (start_s, complete_s, session, input_length, output_length, "
        "hash_ids per request): replay the chosen layout with LRU block caches and estimate "
        "whether it recovers from --burst extra sessions (#485; a model estimate)",
    )
    p.add_argument("--burst", type=int, default=0, metavar="N",
                   help="extra sessions started at once, a third into the replay")  # fmt: skip
    p.add_argument("--burst-tau", type=float, default=60.0, metavar="S",
                   help="seconds the layout has to come back (default 60)")  # fmt: skip
    p.add_argument("--burst-horizon", type=float, default=600.0, metavar="S",
                   help="seconds replayed (default 600)")  # fmt: skip
    p.add_argument("--burst-hash-tokens", type=int, default=16, metavar="T",
                   help="tokens per hash in the trace's hash_ids (default 16)")  # fmt: skip


def _add_mix_args(p: argparse.ArgumentParser, *, sizes: bool) -> None:
    g = p.add_argument_group(
        "multi-model residency",
        "several models on one machine whose device keeps only the active model in its hot "
        "tier (device.multi_model; SN40L). Switching to a model costs its weights over the "
        "store tier's bandwidth plus reconfig_ns",
    )
    g.add_argument("--mix", action="append", metavar="MODEL=SHARE",
                   help="a model of the mix and its share of requests (repeatable; include "
                   "--model). " + ("Sizes the mix as a whole: the machine is shared, each "
                   "model's wait for the server comes out of its TTFT, and the output gives the "
                   "total rate, each model's tier footprint, and which models do not run at "
                   "all" if sizes else "Plans each model on the hot tier and reports its "
                   "footprint, switch-in time and cold-start TTFT (pd --mix sizes the mix)")
                   )  # fmt: skip
    g.add_argument("--reconfig-ms", type=float,
                   help="what-if: reconfiguration time per model switch, when the machine file "
                   "has none or to test another value (reported as assumed)")  # fmt: skip


def _add_graph_args(p: Any) -> None:
    p.add_argument("--machine", help="machine file (prefill, or both pools)")
    p.add_argument(
        "--deployment-graph",
        metavar="FILE",
        help="a deployment-graph-v1 file instead of --machine: machine pools (each a count of "
        "one machine file), the links between them and what each may run; the outer solve "
        "picks how many machines run prefill, decode or whole requests, and where the KV goes",
    )
    p.add_argument(
        "--exact",
        action="store_true",
        help="with --deployment-graph: solve over every pool and decode target exactly, not "
        "only those the LP relaxation uses most (slower above 5 pools or 6 decode targets)",
    )
    p.add_argument(
        "--robust-pick",
        action="store_true",
        help="with --deployment-graph: also solve at slower and faster TPOT scenarios (held-out "
        "model error on the public corpus) and report the plan with the smallest worst-case "
        "shortfall; it cut missed TPOT targets from 14%% to 1%% on held-out models, about 4x the "
        "solve time (#361)",
    )


def _add_price_flags(p: Any) -> None:
    p.add_argument(
        "--target-rps",
        help="with --decode-machine: target request rates, comma-separated; sizes the cheapest "
        "count of each machine for each (needs --prices and --decode-prices)",
    )
    p.add_argument(
        "--price-map",
        metavar="POOL=LO:HI",
        help="with one --target-rps rate and --deployment-graph (POOL is a pool id) or "
        "--decode-machine (POOL is prefill or decode): the cheapest fleet at every machine "
        "price of POOL from LO to HI, the other pools at their prices, exact (#544)",
    )
    p.add_argument(
        "--entry-price",
        metavar="POOL",
        help="with one --target-rps rate and --deployment-graph or --decode-machine (POOL as "
        "for --price-map): the highest machine price at which POOL is still in the cheapest "
        "fleet, the other pools at their prices (#547)",
    )


def _add_pd_simulation_args(p: argparse.ArgumentParser) -> None:
    _add_replacement_timing(p)
    p.add_argument(
        "--simulate",
        type=int,
        default=0,
        metavar="N",
        help="check both layouts by simulating N requests (verdict from the simulated rates "
        "unless --replacement-timing is set)",
    )


def _add_pd_parser(sub: Any) -> None:
    p = sub.add_parser(
        "pd", help="size prefill and decode pools: disaggregate or colocate, and how many devices"
    )
    speculative.add_args(p)
    p.add_argument("--model", required=True, help="HF config.json or its directory")
    _add_graph_args(p)
    p.add_argument(
        "--decode-machine",
        help="machine file for the decode instances, if different: pair the two machines or "
        "run each separately",
    )
    p.add_argument(
        "--decode-engine",
        action="append",
        choices=["vllm", "sglang"],
        help="with --decode-machine and --deployment: the engine that runs the decode machine "
        "(repeatable); without it the decode role is plan-only. --engine is the prefill "
        "machine's",
    )
    p.add_argument(
        "--deployment",
        metavar="FILE",
        help="write the recommended layout as a deployment-v2 record (each role's machine, "
        "plan and instances, and the link between them); with --deployment-graph, the "
        "highest-rate deployment, or the cheapest at one --target-rps rate",
    )
    _add_price_flags(p)
    p.add_argument(
        "--prices", help="with --target-rps: prices-v1 or silicon-v1 file, prefill machine"
    )
    p.add_argument("--decode-prices", help="with --target-rps: price file for --decode-machine")
    p.add_argument(
        "--link-overhead-us",
        type=float,
        default=0.0,
        help="with --decode-machine: the KV connector's fixed cost per request, measured "
        "(default 0, not modelled)",
    )
    p.add_argument(
        "--kv-relayout",
        action="store_true",
        help="with --decode-machine: the decode side re-blocks the KV (page size or head layout "
        "differ): one more read and write of it on arrival",
    )
    p.add_argument(
        "--kv-layerwise",
        action="store_true",
        help="with --decode-machine: the KV streams layer by layer during prefill (LMCache, "
        "Mooncake), so most of it is hidden; vLLM's NIXL connector sends after prefill",
    )
    p.add_argument("--decode-weights", help="with --decode-machine: its weight format")
    p.add_argument(
        "--decode-kv", help="with --decode-machine: its KV format (converted on arrival)"
    )
    p.add_argument("--decode-experts", help="with --decode-machine: its routed-expert format")
    p.add_argument(
        "--decode-calibration",
        help="calibration for --decode-machine (a file, or 'public[:engine]')",
    )
    p.add_argument(
        "--link-bytes-per-s",
        help="with --decode-machine: per-device bandwidth between the machines, e.g. 50GB/s",
    )
    p.add_argument(
        "--available",
        type=int,
        help="with --target-rps: machine copies of --machine that can be had (default: no limit)",
    )
    p.add_argument(
        "--decode-available",
        type=int,
        help="with --target-rps: machine copies of --decode-machine that can be had",
    )
    p.add_argument(
        "--link-capacity-bytes-per-s",
        help="with --decode-machine: the whole link's bandwidth, e.g. 400GB/s; every request's "
        "KV must fit it (default: the per-device bandwidth times the smaller side's devices)",
    )
    p.add_argument(
        "--link-latency-us",
        type=float,
        default=10.0,
        help="with --decode-machine: latency between them (default 10)",
    )
    p.add_argument("--workload", required=True, help="workload-v1 file")
    p.add_argument(
        "--calibration",
        help="<name>.calib.yaml from 'lamport calibrate fit', or "
        "'public[:engine]' for the shipped public calibration of this machine",
    )
    p.add_argument(
        "--ttft-target-ms",
        type=float,
        help="mean TTFT target, P99 with --tail (or in the workload)",
    )
    p.add_argument(
        "--tpot-target-ms", type=float, help="TPOT target, P99 with --tail (or in the workload)"
    )
    p.add_argument("--weights", default="bf16")
    p.add_argument("--experts", help="routed-expert weight format if different")
    p.add_argument(
        "--state", help="recurrent-state format of linear-attention layers (default bf16)"
    )
    _add_lora(p)
    p.add_argument("--kv", default="bf16")
    p.add_argument("--chunk", type=int, default=8192, help="prefill-instance chunk, tokens")
    p.add_argument(
        "--budget",
        type=int,
        default=2048,
        help="colocated token budget per step (vLLM max-num-batched-tokens)",
    )
    _add_request_args(p)
    _add_mix_args(p, sizes=True)
    _add_pd_simulation_args(p)
    p.add_argument(
        "--engine",
        action="append",
        choices=["vllm", "sglang"],
        help="write launch settings for the recommended layout: <output>.<pool>.<engine>.json",
    )
    t = p.add_argument_group(
        "P99 targets (--tail)",
        "the TTFT and TPOT targets become P99 targets, and a layout's rate is accepted only "
        "when simulated replications put the upper confidence bound of each P99 within it",
    )
    t.add_argument("--tail", action="store_true", help="plan to P99 targets, with confidence")
    t.add_argument("--confidence", type=float, default=0.95, help="for --tail (default 0.95)")
    t.add_argument("--replications", type=int, default=8, help="independent runs per rate")
    t.add_argument("--requests", type=int, default=1000, help="requests per run")
    t.add_argument("--warmup", type=float, default=0.1, help="share of each run dropped")
    t.add_argument("--iterations", type=int, default=6, help="bisection steps on the rate")
    t.add_argument("--candidates", type=int, default=2,
                   help="best analytic layouts of each kind to check; with "
                        "--deployment-graph, re-solves to certify beside the answer")  # fmt: skip
    t.add_argument(
        "--cv",
        type=float,
        default=1.0,
        help="inter-arrival coefficient of variation (1: Poisson, >1: burstier)",
    )
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--trace", help="timestamped trace replayed instead of the workload's "
                   "lengths and arrivals (BurstGPT or Azure CSV, Mooncake JSONL)")  # fmt: skip
    p.add_argument("-o", "--output", help="write the result as JSON")
    p.set_defaults(func=_pd)


def _hal_conformance(args: argparse.Namespace) -> int:
    from lamport.hal import conformance, remote  # noqa: PLC0415 - only this command needs them

    if (args.fixture is None) == (args.connect is None) or (args.remote and args.connect):
        print("lamport hal-conformance: give a fixture (optionally with --remote) or --connect",
              file=sys.stderr)  # fmt: skip
        return 2
    proc = None
    try:
        if args.connect:
            token = os.environ.get(remote.TOKEN_ENV, "")
            backend = remote.RemoteBackend(args.connect, token)
            fx: Mapping[str, Any] = {**backend.fixture(), "backend": backend}
        elif args.remote:
            backend, data, proc = remote.spawn(args.fixture)
            fx = {**data, "backend": backend}
        else:
            fx = conformance.load_fixture(args.fixture)
    except (ImportError, AttributeError, ValueError, TypeError, HalError) as e:
        print(f"lamport hal-conformance: {e}", file=sys.stderr)
        return 2
    try:
        level = int(fx["backend"].describe()["hal_level"])
        results = conformance.run(fx)
    finally:
        fx["backend"].close()
        if proc is not None:
            proc.wait(30)
    print(conformance.report(results, level))
    if args.output:
        _write_json(args.output, {"schema": "hal-conformance-v1",
                                  "fixture": args.fixture or args.connect,
                                  "transport": "socket" if args.remote or args.connect
                                  else "in-process",
                                  "hal_level": level,
                                  "results": [r.__dict__ for r in results]})  # fmt: skip
    return 1 if any(r.status == "fail" for r in results) else 0


def _hal_serve(args: argparse.Namespace) -> int:
    from lamport.hal import conformance, remote  # noqa: PLC0415 - only this command needs them

    token = os.environ.get(remote.TOKEN_ENV)
    if not token:
        if not args.token_file:
            print(f"lamport hal-serve: set {remote.TOKEN_ENV} or give --token-file",
                  file=sys.stderr)  # fmt: skip
            return 2
        token = remote.new_token()
        fd = os.open(args.token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(token)
    try:
        fx = conformance.load_fixture(args.fixture)
        address = (remote.default_address() if args.listen == "auto"
                   else remote.Address.parse(args.listen))  # fmt: skip
        data = {k: v for k, v in fx.items() if k != "backend"}
        server = remote.Server(fx["backend"], address, token, data)
    except (ImportError, AttributeError, ValueError, TypeError, OSError) as e:
        print(f"lamport hal-serve: {e}", file=sys.stderr)
        return 2
    print(f"{remote.LISTENING}{server.address}", flush=True)
    server.serve_forever()
    return 0


def _add_hal_parsers(sub: Any) -> None:
    p = sub.add_parser(
        "hal-conformance", help="run the HAL conformance suite against a backend (docs/hal.md)"
    )
    p.add_argument("fixture", nargs="?", help="module:function returning the fixture, "
                   "e.g. lamport.hal.sim:fixture")  # fmt: skip
    p.add_argument("--remote", action="store_true",
                   help="serve the fixture's backend from a child process and test it through "
                   "the HAL socket")  # fmt: skip
    p.add_argument("--connect", metavar="ADDRESS",
                   help="test a running 'lamport hal-serve' (unix:PATH or tcp:127.0.0.1:PORT; "
                   "token from LAMPORT_HAL_TOKEN)")  # fmt: skip
    p.add_argument("-o", "--output", help="write the results as JSON")
    p.set_defaults(func=_hal_conformance)

    p = sub.add_parser("hal-serve", help="serve a HAL backend over a local socket (docs/hal.md s5)")
    p.add_argument("fixture", help="module:function returning a fixture with the backend")
    p.add_argument("--listen", default="auto",
                   help="unix:PATH, tcp:127.0.0.1:PORT, or auto (a fresh Unix socket, else a free "
                   "loopback port); prints 'listening on ADDRESS'")  # fmt: skip
    p.add_argument(
        "--token-file", help="without LAMPORT_HAL_TOKEN: write a new token here (mode 0600)"
    )
    p.set_defaults(func=_hal_serve)


def _add_detect_parser(sub: Any) -> None:
    p = sub.add_parser(
        "detect", help="generate a machine file for this GPU host (nvidia-smi or amd-smi)"
    )
    p.add_argument("-o", "--output", help="write the machine file here and validate it")
    p.add_argument("--name", default="this-host", help="machine name")
    p.add_argument(
        "--from",
        dest="from_files",
        nargs=2,
        metavar=("GPUS", "TOPOLOGY"),
        help="saved outputs from a remote host: NVIDIA 'nvidia-smi --query-gpu="
        + detect.QUERY
        + " --format=csv,noheader,nounits' and 'nvidia-smi topo -m', or AMD "
        "'amd-smi "
        + " ".join(detect.AMD_STATIC)
        + "' and 'amd-smi "
        + " ".join(detect.AMD_TOPOLOGY)
        + "'",
    )
    p.add_argument("--gpu", help="datasheet entry to use when the reported name isn't listed")
    p.add_argument("--host-memory-bytes", type=int, help="host memory (with --from)")
    p.set_defaults(func=_detect)


def _add_serve_parser(sub: Any) -> None:
    p = sub.add_parser(
        "serve",
        help="run vLLM or SGLang with a plan's launch settings (from 'lamport plan --engine')",
    )
    p.add_argument("launch", help="engine-launch-v1 file, e.g. plan.vllm.json")
    p.add_argument("--model", required=True, help="model to serve (Hugging Face id or path)")
    p.add_argument("--replica", type=int, help="replica to start (plans with several replicas)")
    p.add_argument("--port", type=int, help="port of replica 0; replica i uses port + i")
    p.add_argument("--engine-bin", help="engine executable (default: vllm, or this Python)")
    p.add_argument("--dry-run", action="store_true", help="print the command(s), don't run")
    p.add_argument(
        "--allow-override",
        action="store_true",
        help="let engine arguments after -- override planned flags",
    )
    p.add_argument("--force", action="store_true", help="run a plan marked not realisable")
    p.set_defaults(func=_serve, extra=[])


def _add_plan_parser(sub: Any) -> None:
    p = sub.add_parser("plan", help="search splits and placement; write the plan IR")
    speculative.add_args(p)
    p.add_argument("--model", required=True, help="HF config.json or its directory")
    p.add_argument("--machine", required=True, help="machine file")
    p.add_argument("--concurrency", type=int)
    p.add_argument("--context", type=float, help="tokens per request")
    p.add_argument("--workload", help="workload-v1 file (instead of --concurrency and --context)")
    _add_replacement_timing(p)
    p.add_argument(
        "--sim-requests",
        type=int,
        default=1000,
        help="with --workload: requests to simulate for TTFT under load (0 skips it)",
    )
    p.add_argument("--devices", type=int, help="devices to use (default: all)")
    p.add_argument("--weights", default="bf16", help="weight format")
    p.add_argument(
        "--experts", help="routed-expert weight format if different, e.g. mxfp4 for gpt-oss"
    )
    p.add_argument(
        "--state", help="recurrent-state format of linear-attention layers (default bf16)"
    )
    _add_lora(p)
    p.add_argument("--kv", default="bf16", help="KV format")
    p.add_argument("--compute", help="compute format (default: weight format if supported)")
    p.add_argument("--groups", default="1", help="in-flight groups to consider, e.g. 1,2,4")
    p.add_argument(
        "--mode", choices=["hal", "engine"], help="default: engine with --engine, else hal"
    )
    p.add_argument("--tpot-target-ms", type=float)
    p.add_argument("-o", "--output", default="plan.json")
    p.add_argument("--export", help="also write the vendor-neutral export here")
    p.add_argument(
        "--export-shardy", metavar="FILE", help="also write JAX/Shardy shardings (sharding-v1)"
    )
    p.add_argument(
        "--export-dtensor", metavar="FILE", help="also write a PyTorch DTensor plan (sharding-v1)"
    )
    p.add_argument(
        "--calibration",
        help="<name>.calib.yaml from 'lamport calibrate fit', or "
        "'public[:engine]' for the shipped public calibration of this machine",
    )
    p.add_argument(
        "--engine-calibration",
        action="append",
        metavar="ENGINE=FILE",
        help="with multiple --engine options: calibration file for one engine (repeatable)",
    )
    p.add_argument(
        "--kv-probability",
        type=float,
        help="with --workload: size KV so a batch of independent requests fits on a step with "
        "this probability, e.g. 0.99 (default: the steady-state batch, which fits on average)",
    )
    p.add_argument(
        "--engine",
        action="append",
        choices=["vllm", "sglang"],
        help="plan for this engine (repeatable); multiple engines are compared independently",
    )
    p.add_argument(
        "--knob",
        action="append",
        help="opt into an engine launch knob from its profile (repeatable), e.g. text_only "
        "(--limit-mm-per-prompt image 0) or vision_data_parallel (--mm-encoder-tp-mode data); "
        "see 'lamport legal --explain'",
    )
    p.add_argument("--max-model-len", type=int, help="longest request to accept (tokens)")
    p.add_argument("--usd-per-device-hour", type=float, help="device price, for $ per token")
    p.add_argument(
        "--redundant-experts-per-rank",
        default="0",
        help="hot-expert replicas per EP device to consider, e.g. 0,1,2 (MoE with EP)",
    )
    p.add_argument(
        "--even-stages", action="store_true", help="don't rebalance layers per pipeline stage"
    )
    p.add_argument(
        "--exact-stages",
        action="store_true",
        help="search every division of layers among pipeline stages, exactly and jointly with "
        "placement (seconds on dense models, minutes on large MoE models)",
    )
    _add_mix_args(p, sizes=False)
    p.set_defaults(func=_plan)


def _add_size_parser(sub: Any) -> None:
    p = sub.add_parser(
        "size",
        help="pre-silicon sizing: vary one machine parameter, or find the cheapest machine "
        "meeting a TPOT target (--tpot-target-ms with --prices, several --vary)",
    )
    speculative.add_args(p)
    p.add_argument("--model", required=True)
    p.add_argument("--machine", required=True)
    p.add_argument(
        "--vary",
        required=True,
        action="append",
        help="PARAM=V1,V2,... e.g. tier.sram.capacity_bytes=128MB,256MB (repeat to search a grid)",
    )
    p.add_argument(
        "--tpot-target-ms",
        help="find the cheapest machine on the --vary grid meeting this TPOT (comma list: "
        "one answer per target)",
    )
    p.add_argument("--prices", help="prices-v1 file pricing the varied parameters")
    p.add_argument(
        "--ttft-target-ms",
        type=float,
        help="with --tpot-target-ms: the plan must also meet this unloaded TTFT",
    )
    p.add_argument(
        "--prompt", type=int, help="prompt tokens for the TTFT target (default: the context)"
    )
    p.add_argument(
        "--jobs", type=int, help="machines planned in parallel (default: up to 8, one per CPU)"
    )
    p.add_argument(
        "--calibration",
        help="<name>.calib.yaml from 'lamport calibrate fit', or 'public[:engine]' for the "
        "shipped public calibration: size on the calibrated model",
    )
    p.add_argument(
        "--bracket",
        action="store_true",
        help="with --calibration: also size at the pessimistic and optimistic ends of every "
        "fitted value's 95%% interval",
    )
    p.add_argument(
        "--confidence",
        type=float,
        help="with --calibration and --tpot-target-ms: the cheapest machine meeting each target "
        "with at least this joint confidence over the fitted values (e.g. 0.95), and its premium",
    )
    p.add_argument(
        "--which-to-measure",
        action="store_true",
        help="with --confidence: rank the calibration's fitted values by what more runs of "
        "each would save (power calculation, same spread)",
    )
    p.add_argument(
        "--extra-runs", type=int, default=8, help="runs added per value for --which-to-measure"
    )
    p.add_argument(
        "--floors",
        action="store_true",
        help="with --tpot-target-ms: per target, the least of each varied capacity, bandwidth "
        "and peak any machine needs (others at their grid maxima; holds off the grid too), and "
        "how far each could shrink at the cheapest machine",
    )
    p.add_argument(
        "--frontier",
        action="store_true",
        help="with --prices: every machine on the grid that no other beats on both cost and "
        "TPOT (exact), with the cost per ms saved; --bracket flags points fragile within the "
        "calibration's intervals",
    )
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--context", type=float, required=True)
    p.add_argument("--weights", default="bf16")
    p.add_argument("--experts", help="routed-expert weight format if different")
    p.add_argument(
        "--state", help="recurrent-state format of linear-attention layers (default bf16)"
    )
    _add_lora(p)
    p.add_argument("--kv", default="bf16")
    p.add_argument("--compute")
    p.add_argument("--groups", default="1")
    p.add_argument("--mode", choices=["hal", "engine"], default="hal")
    p.add_argument("-o", "--output", help="write rows as JSON")
    p.set_defaults(func=_size)


def _add_report_parser(sub: Any) -> None:
    p = sub.add_parser("report", help="one Markdown report from a plan, sizing and calibration")
    p.add_argument("plan", help="plan from 'lamport plan -o'")
    p.add_argument("--sizing", help="inverse sizing from 'lamport size --tpot-target-ms -o'")
    p.add_argument(
        "--calibration",
        help="<name>.calib.yaml from 'lamport calibrate fit', or "
        "'public[:engine]' for the shipped public calibration of this machine",
    )
    p.add_argument("--machine", help="the machine file, to list every assumption and its source")
    p.add_argument("--title")
    p.add_argument("-o", "--output", required=True, help="Markdown file to write")
    p.set_defaults(func=_report)


def _add_vendor_parser(sub: Any) -> None:
    p = sub.add_parser("vendor", help="private vendor workspaces")
    vsub = p.add_subparsers(dest="action", required=True)
    v = vsub.add_parser(
        "init", help="create a private workspace for a vendor's machine, prices and calibration"
    )
    v.add_argument("directory", help="where to create it (not inside the public repository)")
    v.add_argument("--name", required=True, help="vendor or machine name, e.g. acme-x1")
    v.add_argument("--from", dest="template",
                   help="machine file to start from (copied, renamed); without it, the "
                   "'lamport schema --draft' draft is written")  # fmt: skip
    v.set_defaults(func=_vendor_init)


def _add_schema_parser(sub: Any) -> None:
    p = sub.add_parser(
        "schema",
        help="print the machine file JSON Schema, or with --draft a draft machine file",
    )
    p.add_argument(
        "--draft",
        action="store_true",
        help="print a draft machine file instead: every schema field, required ones empty, "
        "optional ones commented out, a source on every block with figures, and no figures",
    )
    p.add_argument("--name", help="with --draft: the machine name to fill in, e.g. acme-x1")
    p.set_defaults(func=_schema)


def _add_legal_parser(sub: Any) -> None:
    p = sub.add_parser(
        "legal",
        help="which splits each engine accepts on N devices, and why not (engine profiles)",
    )
    p.add_argument("--model", required=True, help="HF config.json or its directory")
    p.add_argument("--devices", type=int, default=0, help="device count: every split's verdict")
    p.add_argument("--codesign", metavar="TP,TP,...",
                   help="TP sizes a model must shard on: the values each head count and width "
                   "must take, e.g. 6,12,24")  # fmt: skip
    p.add_argument("--engine", action="append", choices=["vllm", "sglang"],
                   help="engine to check (repeatable; default vllm)")  # fmt: skip
    p.add_argument("--explain", action="store_true",
                   help="list each refused split's rules and sources, the nearest legal split, "
                   "and model values at which the rule would hold")  # fmt: skip
    p.add_argument("--json", action="store_true", help="print the legality-v1 document")
    p.set_defaults(func=_legal)


def _legal(args: argparse.Namespace) -> int:
    from lamport import legal  # noqa: PLC0415

    tps = [int(t) for t in args.codesign.split(",")] if args.codesign else []
    if (args.devices < 1 and not tps) or any(t < 1 for t in tps):
        print("give --devices N (N >= 1), --codesign TP,..., or both", file=sys.stderr)
        return 2
    doc = legal.legality(str(planner._config_path(args.model)), args.engine or ["vllm"],
                         args.devices, tps)  # fmt: skip
    print(json.dumps(doc, indent=1) if args.json else legal.render(doc, args.explain), end="")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(prog="lamport", description=__doc__)
    parser.add_argument("--version", action="version", version=f"lamport {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="validate machine files")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=_check)

    _add_export_parser(sub)

    _add_plan_parser(sub)
    _add_serve_parser(sub)
    _add_detect_parser(sub)
    _add_bench_parser(sub)
    _add_pd_parser(sub)
    _add_afd_parser(sub)
    _add_hal_parsers(sub)

    _add_size_parser(sub)

    cal = sub.add_parser(
        "calibrate",
        help="calibration: 'kit MACHINE', 'fit MEASUREMENTS', "
        "'public [--list | CORPUS... --machine M]', 'pooled --machine M' or "
        "'import RESULTS... --machine M'",
    )
    cal.add_argument("action", choices=["kit", "fit", "public", "pooled", "import"])
    cal.add_argument(
        "path",
        nargs="*",
        help="machine file (kit), filled-in measurements (fit), or published-measurement "
        "corpus files (public; e.g. calibrations/public/corpus/inferencemax.yaml)",
    )
    cal.add_argument("-o", "--output", help="write here instead of stdout")
    cal.add_argument(
        "--list",
        action="store_true",
        help="public: list shipped public calibrations and their measured accuracy",
    )
    cal.add_argument("--machine", help="public, pooled: machine file stem under machines/")
    cal.add_argument(
        "--engine", default=None, help="public: fit this engine's points (default vllm)"
    )
    cal.add_argument(
        "--params",
        default="bw,hop,c0",
        help="public: parameters to fit, from bw, hop, c0, layer, decode, prefill "
        "(default bw,hop,c0: the set that holds up on held-out models)",
    )
    cal.add_argument(
        "--prefill",
        action="store_true",
        help="public: also fit prefill efficiency from TTFT (decode held); it beat "
        "the default on held-out data for B200 and MI300X/MI355X, not on H100/H200",
    )
    _add_public_report_args(cal)
    _add_import_args(cal)
    _add_pooled_args(cal)
    cal.set_defaults(command="calibrate", func=_calibrate)

    _add_vendor_parser(sub)
    _add_report_parser(sub)

    _add_legal_parser(sub)

    _add_schema_parser(sub)

    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if argv and argv[0] in ("serve", "bench") and "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    if argv and argv[0] == "calibrate":
        # parse_intermixed_args lets options precede nargs="*" paths on Python < 3.12.8.
        args = cal.parse_intermixed_args(argv[1:])
    else:
        args = parser.parse_args(argv)
    if extra:
        args.extra = extra
    engine_comparison = (
        args.command == "plan"
        and len(set(getattr(args, "engine", None) or [])) > 1
        and (
            getattr(args, "calibration", None) == "public"
            or getattr(args, "engine_calibration", None)
        )
    )
    if public.is_public(getattr(args, "calibration", None)) and not engine_comparison:
        _resolve_public(args)
    _resolve_role_calibrations(args)
    _warn_leaks(args)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
