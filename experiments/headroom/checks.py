"""Trust checks A, B and E (``docs/headroom-test.md`` §3).

A: SN40L, Llama-3.1-8B decode, 16 chips, against ~1,100 tok/s (SambaNova's Hot Chips 2024
   measurement; DFModel models 1,188). Batch size is not stated; batch 1 is assumed.
B: Corsair, Llama-3-70B, against ~2 ms/token (vendor claim, card count not stated).
E: every machine file reproduces its vendor totals (the Rust validator).

The checks are not fitted: no parameter is tuned to make them pass. Calibration sensitivity is
reported next to each result instead.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from common import RESULTS, ROOT, load_machine, load_model, provenance, scale_out
from lamport import machine as rust_machine
from lamport.reference.costmodel import (
    Calib,
    CostModel,
    Plan,
    State,
    StepResult,
    fill_fastest_first,
)
from lamport.reference.layers import ModelLayers


def divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def best_plan(
    model: ModelLayers,
    machine: dict[str, Any],
    state: State,
    base: Plan,
    calib: Calib,
    *,
    devices: int | None = None,
) -> tuple[Plan, StepResult] | None:
    """Lowest-TPOT feasible plan over TP x PP splits of ``devices`` (fill fastest first)."""
    n = devices or machine["device_count"]
    cm = CostModel(model, machine, calib)
    best: tuple[Plan, StepResult] | None = None
    for tp in divisors(n):
        pp = n // tp
        if pp > len(model.layers):
            continue
        plan = dataclasses.replace(base, tp=tp, pp=pp)
        try:
            plan = fill_fastest_first(model, machine, plan, state, calib)
            r = cm.step(plan, state)
        except ValueError:
            continue
        if r.feasible and (best is None or r.tpot < best[1].tpot):
            best = (plan, r)
    return best


def _bottlenecks(r: StepResult) -> dict[str, int]:
    out: dict[str, int] = {}
    for lc in r.layers:
        out[lc.bottleneck] = out.get(lc.bottleneck, 0) + 1
    return out


def check_a(calibs: Iterable[tuple[str, Calib]]) -> dict[str, Any]:
    model, mprov = load_model("llama-3.1-8b")
    machine, hprov = load_machine("sn40l-16")
    target, band = 1100.0, 0.15
    state = State(contexts=np.array([1024.0]))
    rows = []
    for label, calib in calibs:
        found = best_plan(model, machine, state, Plan(), calib)
        if found is None:
            rows.append({"calibration": label, "result": "no feasible plan"})
            continue
        plan, r = found
        tok_s = 1.0 / r.tpot
        rows.append(
            {
                "calibration": label,
                "tp": plan.tp,
                "pp": plan.pp,
                "placement": plan.default_placement,
                "tpot_ms": r.tpot * 1e3,
                "tokens_per_s_per_user": tok_s,
                "error_vs_reference": tok_s / target - 1.0,
                "pass": abs(tok_s / target - 1.0) <= band,
                "host_overhead_ms": r.t_cpu * 1e3,
                "sync_ms": sum(lc.t_sync for lc in r.layers) * 1e3,
                "bottlenecks": _bottlenecks(r),
                "provenance": provenance(calib, **mprov, **hprov),
            }
        )
    return {"check": "A", "reference_tok_s": target, "band": band, "batch": 1, "rows": rows}


def corsair(cards: int) -> dict[str, Any]:
    """Corsair with ``cards`` cards. Up to 8 cards share a PCIe switch (Hot Chips 2025 slide 9);
    beyond that, servers connect through NICs (2 us, slide 21). NIC bandwidth per card is not
    published; 400 Gb/s per card is assumed (6.25 GB/s per chiplet)."""
    base, _ = load_machine("corsair-1card")
    if cards == 1:
        return base
    per_server = min(cards, 8)
    m = scale_out(
        base,
        {"level": "server", "devices": per_server, "bytes_per_s": 8e9, "hop_ns": 650.0},
        f"corsair-{cards}card",
    )
    if cards > 8:
        m = scale_out(
            m,
            {"level": "rack", "devices": cards // 8, "bytes_per_s": 6.25e9, "hop_ns": 2000.0},
            f"corsair-{cards}card",
        )
    return m


def check_b(calib: Calib) -> dict[str, Any]:
    model, mprov = load_model("llama-3.1-70b")
    state = State(contexts=np.array([1024.0]))
    base = Plan(weight_format="mxint4", compute_format="mxint4", kv_format="fp8")
    target = 2e-3
    rows = []
    for cards in (1, 2, 4, 8, 16, 32, 64):
        m = corsair(cards)
        found = best_plan(model, m, state, base, calib)
        if found is None:
            rows.append({"cards": cards, "result": "does not fit"})
            continue
        plan, r = found
        rows.append(
            {
                "cards": cards,
                "tp": plan.tp,
                "pp": plan.pp,
                "placement": plan.default_placement,
                "tpot_ms": r.tpot * 1e3,
                "sync_ms": sum(lc.t_sync for lc in r.layers) * 1e3,
                "bottlenecks": _bottlenecks(r),
            }
        )
    meets = [row["cards"] for row in rows if row.get("tpot_ms", 1e9) <= target * 1e3 * 1.2]
    return {
        "check": "B",
        "reference_tpot_ms": target * 1e3,
        "band": 0.20,
        "verdict": (
            "cannot be checked: the claim does not state the card count"
            + (
                f"; the model reaches it within 20% from {min(meets)} cards"
                if meets
                else "; the model does not reach it at <= 64 cards"
            )
        ),
        "rows": rows,
        "provenance": provenance(calib, **mprov, machine="corsair-1card (+ scale-out levels)"),
    }


def check_e() -> dict[str, Any]:
    rows = []
    for path in sorted((ROOT / "machines").glob("*.yaml")):
        r = rust_machine.check(path)
        rows.append(
            {
                "machine": path.stem,
                "pass": r.ok,
                "weakest_source": r.weakest_confidence,
                "issues": [str(i) for i in r.issues],
            }
        )
    return {"check": "E", "rows": rows, "pass": all(row["pass"] for row in rows)}


def main() -> int:
    default = Calib()
    no_host = dataclasses.replace(default, c0_s=0.0, c1_s=0.0)
    no_host_no_layer = dataclasses.replace(no_host, overhead_layer_s=0.0)
    results = {
        "A": check_a(
            [
                ("default (uncalibrated)", default),
                ("no host overhead", no_host),
                ("no host or per-layer overhead", no_host_no_layer),
            ]
        ),
        "B": check_b(default),
        "E": check_e(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "checks.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    print("Check A: SN40L-16, Llama-3.1-8B, batch 1, reference ~1,100 tok/s (+-15%)")
    for row in results["A"]["rows"]:
        print(
            f"  {row['calibration']:32s} tp={row.get('tp')} pp={row.get('pp')} "
            f"{row.get('tokens_per_s_per_user', 0):7.0f} tok/s "
            f"({row.get('error_vs_reference', 0):+.0%}) pass={row.get('pass')} "
            f"host={row.get('host_overhead_ms', 0):.2f}ms sync={row.get('sync_ms', 0):.2f}ms"
        )
    print("Check B: Corsair, Llama-3-70B (MXINT4 weights, FP8 KV), reference ~2 ms/token")
    for row in results["B"]["rows"]:
        if "tpot_ms" in row:
            print(
                f"  {row['cards']:3d} cards tp={row['tp']:3d} pp={row['pp']:2d} "
                f"tpot={row['tpot_ms']:7.2f}ms sync={row['sync_ms']:.2f}ms "
                f"sram={row['placement'].get('sram', 0):.0%} {row['bottlenecks']}"
            )
        else:
            print(f"  {row['cards']:3d} cards: {row['result']}")
    print(f"  verdict: {results['B']['verdict']}")
    print(f"Check E: machine totals and validation: pass={results['E']['pass']}")
    for row in results["E"]["rows"]:
        print(f"  {row['machine']:24s} pass={row['pass']} weakest source={row['weakest_source']}")
    print(f"written {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
