"""The ``lamport`` command line."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lamport import __version__, _core, machine, planner, sizing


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


def _plan(args: argparse.Namespace) -> int:
    try:
        return _plan_checked(args)
    except ValueError as e:
        print(f"lamport plan: {e}", file=sys.stderr)
        return 2


def _plan_checked(args: argparse.Namespace) -> int:
    result = planner.plan(
        args.model,
        args.machine,
        concurrency=args.concurrency,
        context=args.context,
        workload=args.workload,
        devices=args.devices,
        weight_format=args.weights,
        kv_format=args.kv,
        compute_format=args.compute,
        groups=[int(g) for g in args.groups.split(",")],
        mode=args.mode or ("engine" if args.engine else "hal"),
        tpot_target_s=args.tpot_target_ms / 1e3 if args.tpot_target_ms else None,
        export=args.export is not None,
        calibration=args.calibration,
        engines=args.engine or [],
        max_model_len=args.max_model_len,
        usd_per_device_hour=args.usd_per_device_hour,
        redundant_per_rank=[int(r) for r in args.redundant_experts_per_rank.split(",")],
        uneven_stages=not args.even_stages,
    )
    if result is None:
        print("no feasible plan: the model and KV do not fit this machine", file=sys.stderr)
        return 1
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
        f"{prov['bound']['gap']:.2f}x its split's lower bound (uncalibrated model)"
    )
    a = ir["analysis"]
    b = a["breakdown"]
    parts = {
        "memory": b["memory_bound_s"], "compute": b["compute_bound_s"], "sync": b["sync_s"],
        "cold experts": b["cold_expert_s"], "overhead": b["overhead_s"], "head": b["head_s"],
        "host": b["host_s"],
    }  # fmt: skip
    total = sum(parts.values()) or 1.0
    print(
        f"stage {b['critical_stage']} time: "
        + ", ".join(f"{k} {v / total:.0%}" for k, v in parts.items() if v > 0)
        + "; layers limited by "
        + ", ".join(f"{k} {n}" for k, n in sorted(b["bottlenecks"].items()))
    )
    line = f"unloaded TTFT ({a['ttft_prompt_tokens']}-token prompt): {a['ttft_unloaded_s']:.3f} s"
    if "goodput_tok_s" in a:
        line += f"; goodput at target {a['goodput_tok_s']:.0f} tok/s"
    if "usd_per_mtok" in a:
        line += f"; ${a['usd_per_mtok']:.3f} per million tokens"
    print(line)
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
    if args.export:
        Path(args.export).write_text(json.dumps(result["export"], indent=2), encoding="utf-8")
        print(f"wrote {args.export}")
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


def _calibrate(args: argparse.Namespace) -> int:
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
    param, _, raw = args.vary.partition("=")
    values = [sizing.parse_value(param, v) for v in raw.split(",")]
    rows = sizing.size(
        args.model,
        args.machine,
        param,
        values,
        concurrency=args.concurrency,
        context=args.context,
        weight_format=args.weights,
        kv_format=args.kv,
        compute_format=args.compute,
        groups=[int(g) for g in args.groups.split(",")],
        mode=args.mode,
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


def _schema(args: argparse.Namespace) -> int:
    print(json.dumps(machine.schema(), indent=2))
    return 0


def _add_plan_parser(sub: Any) -> None:
    p = sub.add_parser("plan", help="search splits and placement; write the plan IR")
    p.add_argument("--model", required=True, help="HF config.json or its directory")
    p.add_argument("--machine", required=True, help="machine file")
    p.add_argument("--concurrency", type=int)
    p.add_argument("--context", type=float, help="tokens per request")
    p.add_argument("--workload", help="workload-v1 file (instead of --concurrency and --context)")
    p.add_argument("--devices", type=int, help="devices to use (default: all)")
    p.add_argument("--weights", default="bf16", help="weight format")
    p.add_argument("--kv", default="bf16", help="KV format")
    p.add_argument("--compute", help="compute format (default: weight format if supported)")
    p.add_argument("--groups", default="1", help="in-flight groups to consider, e.g. 1,2,4")
    p.add_argument(
        "--mode", choices=["hal", "engine"], help="default: engine with --engine, else hal"
    )
    p.add_argument("--tpot-target-ms", type=float)
    p.add_argument("-o", "--output", default="plan.json")
    p.add_argument("--export", help="also write the vendor-neutral export here")
    p.add_argument("--calibration", help="<name>.calib.yaml from 'lamport calibrate fit'")
    p.add_argument(
        "--engine",
        action="append",
        choices=["vllm", "sglang"],
        help="also write launch settings for this engine (repeatable): <output>.<engine>.json",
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
    p.set_defaults(func=_plan)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(prog="lamport", description=__doc__)
    parser.add_argument("--version", action="version", version=f"lamport {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="validate machine files")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=_check)

    _add_plan_parser(sub)

    p = sub.add_parser("size", help="pre-silicon sizing: vary one machine parameter")
    p.add_argument("--model", required=True)
    p.add_argument("--machine", required=True)
    p.add_argument(
        "--vary", required=True, help="PARAM=V1,V2,... e.g. tier.sram.capacity_bytes=128MB,256MB"
    )
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--context", type=float, required=True)
    p.add_argument("--weights", default="bf16")
    p.add_argument("--kv", default="bf16")
    p.add_argument("--compute")
    p.add_argument("--groups", default="1")
    p.add_argument("--mode", choices=["hal", "engine"], default="hal")
    p.add_argument("-o", "--output", help="write rows as JSON")
    p.set_defaults(func=_size)

    p = sub.add_parser(
        "calibrate", help="vendor calibration kit: 'kit MACHINE' or 'fit MEASUREMENTS'"
    )
    p.add_argument("action", choices=["kit", "fit"])
    p.add_argument("path", help="machine file (kit) or filled-in measurements (fit)")
    p.add_argument("-o", "--output", help="write here instead of stdout")
    p.set_defaults(func=_calibrate)

    p = sub.add_parser("schema", help="print the machine file JSON Schema")
    p.set_defaults(func=_schema)

    args = parser.parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
