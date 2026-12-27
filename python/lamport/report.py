"""``lamport report``: one Markdown file for a pilot or design review.

It gathers a plan (``lamport plan -o``), optionally an inverse-sizing run (``lamport size -o``
with ``--tpot-target-ms``), a calibration (``lamport calibrate fit``) and the machine file, and
states every assumption with its source and confidence. Nothing is recomputed: the report shows
what the files say, with their SHA-256 hashes, so a reader can check it against them.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from lamport import __version__, _core, machine

_CONF_ORDER = ["assumed", "vendor_claim", "paper", "vendor_doc", "measured"]


def _ms(s: float | None) -> str:
    return "—" if s is None else f"{s * 1e3:.3f} ms"


def _gib(b: float) -> str:
    return f"{b / 2**30:.2f} GiB"


def _si(v: float, unit: str) -> str:
    for scale, prefix in ((1e15, "P"), (1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= scale:
            return f"{v / scale:g}{prefix}{unit}"
    return f"{v:g}{unit}"


def _value(param: str, v: float) -> str:
    """A grid value in machine-file units (decimal prefixes, as the files use)."""
    field = param.rsplit(".", 1)[-1]
    if field == "capacity_bytes":
        return _si(v, "B")
    if field.endswith("bytes_per_s"):
        return _si(v, "B/s")
    if field == "devices":
        return str(int(v))
    if param.startswith("peak."):
        return _si(v, "FLOPS")
    return f"{v:g}"


def format_value(param: str, v: float) -> str:
    """A parameter's value in machine-file units, e.g. ``250MB``, ``2TB/s``."""
    return _value(param, v)


def _workload(w: dict[str, Any]) -> str:
    parts = [f"{w['concurrency']} concurrent requests"] if "concurrency" in w else []
    if "mean_context" in w:
        parts.append(f"mean context {w['mean_context']:,.0f} tokens")
    parts += [f"{k} {v}" for k, v in w.items() if k not in ("concurrency", "mean_context")]
    return ", ".join(parts)


def _split(s: dict[str, Any]) -> str:
    text = f"TP {s['tp']} x PP {s['pp']} x DP {s['dp']}"
    if s.get("expert_parallel"):
        text += ", expert parallel"
    if s.get("groups_in_flight", 1) > 1:
        text += f", {s['groups_in_flight']} groups in flight"
    return text


def _fractions(f: dict[str, float]) -> str:
    return ", ".join(f"{t} {v:.1%}" for t, v in sorted(f.items(), key=lambda kv: -kv[1]) if v > 0)


def _plan_section(ir: dict[str, Any]) -> list[str]:
    pv, pred, an = ir["provenance"], ir["prediction"], ir["analysis"]
    br = an["breakdown"]
    causes = (("memory_bound_s", "memory reads"), ("compute_bound_s", "compute"),
              ("sync_s", "synchronisation"), ("cold_expert_s", "cold-expert misses"),
              ("overhead_s", "per-layer overhead"), ("head_s", "embedding and head"),
              ("encoder_s", "vision encoder"), ("draft_s", "draft model"),
              ("host_s", "host per step"))  # fmt: skip
    total = sum(br.get(k, 0.0) for k, _ in causes)
    out = [
        "## Recommended deployment",
        "",
        "| | |",
        "|---|---|",
        f"| Split | {_split(ir['split'])} |",
        f"| Predicted TPOT | {_ms(pred['tpot_s'])} |",
        f"| Throughput | {pred['throughput_tok_s']:,.0f} tokens/s |",
        f"| Unloaded TTFT ({an['ttft_prompt_tokens']}-token prompt) "
        f"| {_ms(an['ttft_unloaded_s'])} |",
        f"| Gap to the split's lower bound | {pv['bound']['gap']:.3f}x"
        + (
            f"; placement within {100 * g:.2g}% of optimal, not proven (node limit)"
            if (g := pv["bound"].get("placement_mip_gap")) is not None
            else ""
        )
        + " |",
        f"| Formats | weights {ir['formats']['weights']}, KV {ir['formats']['kv']} |",
        f"| Workload | {_workload(pv['workload'])} |",
        "",
        "Where the critical stage's time goes:",
        "",
        "| Cause | Time | Share |",
        "|---|---|---|",
    ]
    for key, name in causes:
        v = br.get(key, 0.0)
        if v == 0 and key not in ("memory_bound_s", "host_s"):
            continue  # a cause this plan doesn't have
        share = v / total if total > 0 else 0.0
        out.append(f"| {name} | {_ms(v)} | {share:.0%} |")
    bn = ", ".join(f"{k} ({v} layers)" for k, v in sorted(br["bottlenecks"].items(),
                                                          key=lambda kv: -kv[1]))  # fmt: skip
    out += ["", f"Layers are limited by: {bn}.", ""]
    room = an.get("kv_room")
    if room:
        out += [
            f"Memory on the tightest device (tier {room['tier']}, stage {room['stage']}): "
            f"weights {_gib(room['weights_bytes'])}, LoRA {_gib(room['lora_bytes'])}, "
            f"room for KV {_gib(room['kv_room_bytes'])} of {_gib(room['limit_bytes'])}.",
            "",
        ]
    out += [
        "### Placement",
        "",
        "| Layers | Weights (attention, MLP) | KV cache |",
        "|---|---|---|",
    ]
    for g in ir["placement"]:
        c = g["classes"]
        a, b = g["layers"]["start"], g["layers"]["end"] - 1
        span = str(a) if a == b else f"{a}-{b}"
        weights = f"{_fractions(c.get('attn_qkv', {}))}; {_fractions(c.get('mlp', {}))}"
        out.append(f"| {span} | {weights} | {_fractions(c.get('kv', {}))} |")
    out += [
        "",
        f"Embedding: {_fractions(ir['embedding'])}. LM head: {_fractions(ir['lm_head'])}.",
        "",
    ]
    return out


def _machine(params: list[str], values: list[float]) -> str:
    return "; ".join(f"{p} = {_value(p, v)}" for p, v in zip(params, values, strict=True))


def _point_plan(b: dict[str, Any]) -> str:
    return f"{_split(b['split'])}, TPOT {_ms(b['tpot_s'])}" if b["split"] else "—"


def _sizing_header(sz: dict[str, Any], title: str) -> list[str]:
    out = [
        f"## {title}",
        "",
        f"Grid of {sz['grid_size']} machines over {', '.join(sz['params'])}; "
        f"{sz['evaluated']} planned. Costs in {sz['currency']} from the price file "
        f"(sha256 {sz.get('prices_sha256', '?')[:12]}).",
    ]
    if sz.get("calibration_sha256"):
        sha = sz["calibration_sha256"][:12]
        out.append(f"Sized on the calibrated model (calibration sha256 {sha}); prices apply to "
                   "nominal figures.")  # fmt: skip
    else:
        out.append("Sized on the uncalibrated model.")
    if sz.get("ttft_target_s") is not None:
        out.append(f"Every answer also meets unloaded TTFT ≤ {_ms(sz['ttft_target_s'])} for a "
                   f"{sz['prompt_tokens']}-token prompt.")  # fmt: skip
    return out


def _frontier_section(sz: dict[str, Any]) -> list[str]:
    out = _sizing_header(sz, "Cost/TPOT frontier")
    out.append("Every machine on the grid that no other matches or beats on both cost and TPOT "
               "(exact on the grid, under the model).")  # fmt: skip
    head = "| Cost | TPOT | Cost per ms saved | Machine | Plan |"
    rule = "|---|---|---|---|---|"
    if sz.get("bracket"):
        head, rule = head + " TPOT across intervals | Within the intervals |", rule + "---|---|"
    out += ["", head, rule]
    for fp in sz["points"]:
        b = fp["point"]
        per = "—" if fp["per_ms"] is None else f"{fp['per_ms']:,.2f}"
        row = (f"| {b['cost']:,.2f} | {_ms(b['tpot_s'])} | {per} | "
               f"{_machine(sz['params'], b['values'])} | {_point_plan(b)} |")  # fmt: skip
        if sz.get("bracket"):
            verdict = ("robust" if not fp["fragile"]
                       else "fragile at the " + " and ".join(fp["fragile"]) + " end")  # fmt: skip
            row += (f" {_ms(fp['pessimistic_tpot_s'])} to {_ms(fp['optimistic_tpot_s'])} | "
                    f"{verdict} |")  # fmt: skip
        out.append(row)
    if sz.get("warnings"):
        out += ["", "Warnings: " + "; ".join(sz["warnings"])]
    out.append("")
    return out


def _confidence_section(sz: dict[str, Any]) -> list[str]:
    est, bd = sz["estimate"] | {"prices_sha256": sz.get("prices_sha256", "?")}, sz["bound"]
    out = _sizing_header(est, f"Cheapest hardware meeting the targets with confidence "
                              f"≥ {bd['confidence']:g}")  # fmt: skip
    out.append(f"Each of {len(bd['covered'])} fitted values is at its one-sided "
               f"{bd['per_value_level']:.4%} bound (Bonferroni). This covers uncertainty in the "
               "fitted values, not error in the model's form.")  # fmt: skip
    if bd["assumed_exact"]:
        out.append("Assumed exact (no interval): " + ", ".join(bd["assumed_exact"]) + ".")
    out += ["", "| TPOT target | Cost at this confidence | Premium | Machine | Plan at the bound "
            "| Estimate's machine at the bound | Cheapest on the grid? |",
            "|---|---|---|---|---|---|---|"]  # fmt: skip
    for a in sz["answers"]:
        r, e = a["robust"], a["estimate"]
        if r is None:
            out.append(f"| {_ms(a['tpot_target_s'])} | — | | no machine on the grid meets it | | |")
            continue
        prem = "—" if a["premium"] is None else f"{a['premium']:+.1%}"
        at = a["estimate_at_bound_s"]
        held = "—" if e is None else "no plan" if at is None else f"{_ms(at)}, misses it"
        if at is not None and e is not None and at <= a["tpot_target_s"]:
            held = f"{_ms(at)}, meets it"
        cert = "—"
        if a.get("certified"):
            cert = f"certified (confidence ≥ {sz['joint']:g})"
        elif a.get("lower") is not None:
            cert = f"not certified: costs at least {a['lower']['cost']:,.2f}"
        out.append(f"| {_ms(a['tpot_target_s'])} | {r['cost']:,.2f} | {prem} | "
                   f"{_machine(sz['estimate']['params'], r['values'])} | {_point_plan(r)} | "
                   f"{held} | {cert} |")  # fmt: skip
    if sz.get("warnings"):
        out += ["", "Warnings: " + "; ".join(sz["warnings"])]
    out.append("")
    return out


def _floor_cells(f: dict[str, Any]) -> tuple[str, str]:
    p = f["param"]
    if f["above"] is None and f["meets"] is None:
        return "missed at the largest value", "—"
    if f["above"] is None:
        return "none found", f"{_value(p, f['meets'])} (least searched)"
    return _value(p, f["above"]), _value(p, f["meets"])


def _floors_section(fl: list[dict[str, Any]]) -> list[str]:
    conf = fl[0].get("confidence") if fl else None
    sure = "" if conf is None else f" These hold with confidence ≥ {conf:g}."
    out = ["### Necessary floors", "",
           "With every other parameter at its grid maximum, the best plan misses the target at "
           "the first value and meets it at the second. TPOT only improves as a resource grows, "
           "so any machine within the grid's ranges, on the grid or between its values, needs "
           f"more than the first.{sure} Slack: the same with the rest of the cheapest machine "
           "held fixed.", "",
           "| TPOT target | Parameter | Needs more than | Suffices | Cheapest machine's value "
           "| Its slack: needs more than |", "|---|---|---|---|---|---|"]  # fmt: skip
    for r in fl:
        slack = {f["param"]: f for f in r.get("slack", [])}
        for f in r["floors"]:
            above, meets = _floor_cells(f)
            s = slack.get(f["param"])
            own = "—" if s is None else _value(f["param"], s["own"])
            s_above = "—" if s is None else _floor_cells(s)[0]
            out.append(f"| {_ms(r['tpot_target_s'])} | {f['param']} | {above} | {meets} | {own} "
                       f"| {s_above} |")  # fmt: skip
    out.append("")
    return out


def _sizing_section(sz: dict[str, Any]) -> list[str]:
    out = _sizing_tables(sz)
    if sz.get("floors"):
        out += _floors_section(sz["floors"])
    return out


def _sizing_tables(sz: dict[str, Any]) -> list[str]:
    # The three shapes of `lamport size -o`: a frontier, sizing at a confidence level, and the
    # cheapest machine per target (which also lists every planned machine as "points").
    if "answers" in sz:
        return _confidence_section(sz)
    if "results" not in sz:
        return _frontier_section(sz)
    out = _sizing_header(sz, "Cheapest hardware meeting the targets")
    out += ["", "| TPOT target | Cost | Machine | Plan | Binding |", "|---|---|---|---|---|"]
    for r in sz["results"]:
        b = r["best"]
        if b is None:
            out.append(f"| {_ms(r['tpot_target_s'])} | — | no machine on the grid meets it | | |")
            continue
        mach = "; ".join(f"{p} = {_value(p, v)}" + (" (floor)" if p in r["at_floor"] else "")
                         for p, v in zip(sz["params"], b["values"], strict=True))  # fmt: skip
        plan = f"{_split(b['split'])}, TPOT {_ms(b['tpot_s'])}" if b["split"] else "—"
        if b.get("ttft_s") is not None:
            plan += f", TTFT {_ms(b['ttft_s'])}"
        binds = "; ".join(f"{s['param']} (at {_value(s['param'], s['value'])}: {_ms(s['tpot_s'])})"
                          for s in r["steps"] if s["binding"]) or "none"  # fmt: skip
        out.append(f"| {_ms(r['tpot_target_s'])} | {b['cost']:,.2f} | {mach} | {plan} | {binds} |")
    if sz.get("warnings"):
        out += ["", "Warnings: " + "; ".join(sz["warnings"])]
    out.append("")
    return out


def _calibration_section(cal: dict[str, Any] | None, sha: str | None, ir_cal: str) -> list[str]:
    out = ["## Calibration", ""]
    if cal is None:
        if ir_cal == "uncalibrated":
            return [*out, "**Uncalibrated.** Predicted times come from the machine file alone and "
                    "are not checked against this hardware. Use them to compare options; see "
                    "Lamport's accuracy statement (`docs/accuracy.md`).", ""]  # fmt: skip
        return [*out, f"The plan used calibration sha256 {ir_cal[:12]} (file not given).", ""]
    if sha is not None and ir_cal not in (sha, "uncalibrated"):
        out.append(f"**Warning:** the plan used calibration {ir_cal[:12]}, not this file "
                   f"({sha[:12]}).")  # fmt: skip
    elif ir_cal == "uncalibrated":
        out.append("**Warning:** the plan was made without this calibration.")
    out += [f"Calibration of {cal['machine']} (sha256 {(sha or '?')[:12]}; environment: "
            f"{cal.get('environment', '?')}). Fitted values with 95% intervals:", "",
            "| Quantity | Value | 95% interval | Points |", "|---|---|---|---|"]  # fmt: skip

    def row(name: str, f: dict[str, Any] | None) -> None:
        if not f or f.get("value") is None:
            return
        lo, hi = f.get("lo"), f.get("hi")
        ci = f"{lo:.4g} - {hi:.4g}" if lo is not None and hi is not None else "not determined"
        out.append(f"| {name} | {f['value']:.4g} | {ci} | {f['n']} |")

    for group, label in (("tier_read_bytes_per_s", "read bandwidth, bytes/s"),
                         ("efficiency", "efficiency"), ("alpha_s", "link latency, s"),
                         ("beta_bytes_per_s", "link bandwidth, bytes/s")):  # fmt: skip
        for k, f in sorted((cal.get(group) or {}).items()):
            row(f"{k} {label}", f)
    row("per-layer overhead, s", cal.get("overhead_layer_s"))
    row("host time per step, s", cal.get("c0_s"))
    row("host time per request, s", cal.get("c1_s"))
    out.append("")
    return out


def _sources(m: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    found: list[tuple[str, dict[str, Any]]] = []

    def walk(o: Any, where: str) -> None:
        if isinstance(o, dict):
            src = o.get("source")
            if isinstance(src, dict) and "confidence" in src:
                found.append((where, src))
            for k, v in o.items():
                if k != "source":
                    walk(v, f"{where}.{k}" if where else k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                label = v.get("id") or v.get("name") or v.get("level") if isinstance(v, dict) else i
                walk(v, f"{where}[{label}]")

    walk(m, "")
    return found


def _assumptions_section(m: dict[str, Any], sha: str, ir_sha: str) -> list[str]:
    out = ["## Assumptions", ""]
    if sha != ir_sha:
        out.append(f"**Warning:** this machine file (sha256 {sha[:12]}) is not the one the plan "
                   f"used ({ir_sha[:12]}).")  # fmt: skip
    srcs = _sources(m)
    srcs.sort(key=lambda s: _CONF_ORDER.index(s[1]["confidence"])
              if s[1]["confidence"] in _CONF_ORDER else 99)  # fmt: skip
    out += [f"Every figure in machine file `{m['name']}` with its source, weakest first:", "",
            "| Figure | Confidence | Source |", "|---|---|---|"]  # fmt: skip
    for where, s in srcs:
        ref = str(s.get("ref", "")).replace("|", "\\|")
        out.append(f"| `{where}` | {s['confidence']} | {ref} |")
    out.append("")
    return out


def build(
    plan_path: str | Path,
    *,
    sizing_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
    machine_path: str | Path | None = None,
    title: str | None = None,
) -> str:
    """The report as Markdown."""
    ir = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if ir.get("schema") != "plan-v1":
        raise ValueError(f"{plan_path}: not a plan-v1 file (lamport plan -o)")
    pv = ir["provenance"]
    heading = title or f"{pv['model']} on {pv['machine']}"
    lines = [
        f"# {heading}",
        "",
        f"Lamport {pv['lamport_version']} plan; report by Lamport {__version__} on "
        f"{date.today().isoformat()}. Predictions are from Lamport's analytic model "
        "(`docs/accuracy.md`); every input is identified by its SHA-256 below.",
        "",
    ]
    lines += _plan_section(ir)
    if sizing_path is not None:
        lines += _sizing_section(json.loads(Path(sizing_path).read_text(encoding="utf-8")))
    cal, cal_sha = None, None
    if calibration_path is not None:
        text, cal_sha = _core.load_calibration(str(calibration_path))
        cal = json.loads(text)
    lines += _calibration_section(cal, cal_sha, pv["calibration"])
    if machine_path is not None:
        m = machine.load(machine_path)
        lines += _assumptions_section(m.data, m.sha256, pv["machine_sha256"])
    lines += [
        "## Inputs",
        "",
        "| Input | SHA-256 |",
        "|---|---|",
        f"| model config `{pv['model']}` | `{pv['config_sha256']}` |",
        f"| machine `{pv['machine']}` | `{pv['machine_sha256']}` |",
        f"| calibration | `{pv['calibration']}` |",
        "",
        f"Search space: {pv['split_space']}.",
        "",
    ]
    return "\n".join(lines)
