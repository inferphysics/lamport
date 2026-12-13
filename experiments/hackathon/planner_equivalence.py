"""Equivalence sweep comparing ``lamport plan`` between two builds (e.g. ``main`` vs a PR branch).

Runs ``lamport.planner.plan`` (the planner behind ``lamport plan``) in isolated worker
subprocesses under ``--base-python`` and ``--head-python`` across:

1. Every shipped model under ``models/*/config.json`` x every shipped machine under
   ``machines/*.yaml``, in both ``hal`` and ``engine`` modes, across multiple
   ``(concurrency, context)`` points.
2. Synthetic validated machines exercising every fallback path in ``placement.rs``:
   more than 8 memory tiers, more than 5 paths, shared nodes spanning multiple paths,
   and a combined machine hitting all three simultaneously.
3. End-to-end ``lamport plan`` CLI smoke checks comparing emitted ``plan.json`` files.

For every case, compares feasibility, chosen split (including pipeline stages), TPOT to
``1e-9``, the full ties list (splits and TPOTs to ``1e-9``), and per-layer placements
(including ``embedding`` and ``lm_head``).

Example:
    uv run python experiments/hackathon/planner_equivalence.py \\
        --base-python /path/to/main/.venv/bin/python \\
        --head-python .venv/bin/python
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POINTS = "1:1024,32:4096,128:16384"
DEFAULT_MODES = "hal,engine"
DEFAULT_GROUPS = "1,2"
FALLBACK_MODELS = ("gemma-3-1b", "llama-3.1-8b", "qwen3-30b-a3b")


def _src() -> dict[str, str]:
    return {"ref": "synthetic fallback test", "confidence": "assumed"}


def _tier(
    name: str,
    kind: str,
    path: str,
    cap: str,
    *,
    read_bw: str | None = None,
    uses: list[str] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "path": path,
        "capacity_bytes": cap,
        "kv_formats": ["bf16"],
        "uses": uses or ["weights", "kv"],
        "source": _src(),
    }
    if read_bw is not None:
        doc["read_bytes_per_s"] = read_bw
    return doc


def _path(
    pid: str,
    read_bw: str,
    lat_ns: int,
    *,
    write_bw: str | None = None,
    via: list[str] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": pid,
        "read_bytes_per_s": read_bw,
        "latency_ns": lat_ns,
        "source": _src(),
    }
    if write_bw is not None:
        doc["write_bytes_per_s"] = write_bw
        doc["duplex"] = "full"
    if via is not None:
        doc["via"] = via
    return doc


def _fallback_machine_doc(
    name: str,
    description: str,
    paths: list[dict[str, Any]],
    tiers: list[dict[str, Any]],
    peak_bf16: float,
    *,
    device_count: int = 4,
    shared_nodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": "machine-v1",
        "name": name,
        "description": description,
        "cost_kind": "layerwise",
        "device_count": device_count,
        "device": {
            "paths": paths,
            "tiers": tiers,
            "compute": {
                "peak_flops_per_s": {"bf16": peak_bf16},
                "efficiency": {"decode": 0.7, "prefill": 0.75, "attention": 0.6},
                "source": _src(),
            },
        },
        "topology": [
            {
                "level": "node",
                "devices": device_count,
                "bytes_per_s": "450GB/s",
                "hop_ns": 200,
                "source": _src(),
            }
        ],
        "capabilities": {"hal_level": 0, "decode_from_host": False},
    }
    if shared_nodes:
        doc["shared_nodes"] = shared_nodes
    return doc


def _fallback_machines() -> dict[str, dict[str, Any]]:
    """Synthetic machines exercising every fallback path in ``placement.rs``."""
    return {
        # nt = 9 > 8: skips HAL unconstrained, Balas LP, and HalAgg MILP.
        "fallback-9tiers-3paths": _fallback_machine_doc(
            "fallback-9tiers-3paths",
            "Synthetic 9-tier 3-path machine exercising nt > 8 fallback",
            paths=[
                _path("sram_bus", "20TB/s", 20),
                _path("hbm_bus", "3TB/s", 200),
                _path("host_bus", "64GB/s", 1200, write_bw="64GB/s"),
            ],
            tiers=[
                _tier(
                    "sram0",
                    "sram",
                    "sram_bus",
                    "256MB",
                    read_bw="20TB/s",
                    uses=["weights", "kv", "scratch"],
                ),
                _tier("sram1", "sram", "sram_bus", "512MB", read_bw="12TB/s"),
                _tier("hbm0", "hbm", "hbm_bus", "4GB", read_bw="3TB/s"),
                _tier("hbm1", "hbm", "hbm_bus", "8GB", read_bw="2TB/s"),
                _tier("hbm2", "hbm", "hbm_bus", "16GB", read_bw="1TB/s"),
                _tier("host0", "host", "host_bus", "32GB", read_bw="64GB/s"),
                _tier("host1", "host", "host_bus", "64GB", read_bw="48GB/s"),
                _tier("host2", "host", "host_bus", "128GB", read_bw="32GB/s"),
                _tier("nvme0", "nvme", "host_bus", "1TB", read_bw="8GB/s", uses=["kv"]),
            ],
            peak_bf16=500e12,
        ),
        # np = 6 > 5: skips HAL and Engine aggregated formulations.
        "fallback-6paths-6tiers": _fallback_machine_doc(
            "fallback-6paths-6tiers",
            "Synthetic 6-path 6-tier machine exercising np > 5 fallback in HAL and Engine",
            paths=[
                _path("p0", "20TB/s", 20),
                _path("p1", "4TB/s", 150),
                _path("p2", "1.5TB/s", 300),
                _path("p3", "400GB/s", 500),
                _path("p4", "100GB/s", 900),
                _path("p5", "25GB/s", 2000),
            ],
            tiers=[
                _tier("t0", "sram", "p0", "256MB", uses=["weights", "kv", "scratch"]),
                _tier("t1", "hbm", "p1", "6GB"),
                _tier("t2", "hbm", "p2", "12GB"),
                _tier("t3", "lpddr", "p3", "24GB"),
                _tier("t4", "host", "p4", "128GB"),
                _tier("t5", "nvme", "p5", "1TB"),
            ],
            peak_bf16=500e12,
        ),
        # Shared node spanning two paths (disjoint_path_nodes = false).
        "fallback-shared-node": _fallback_machine_doc(
            "fallback-shared-node",
            "Synthetic machine with a shared node spanning two paths",
            paths=[
                _path("hbm", "3TB/s", 300),
                _path("pcie_a", "80GB/s", 900, write_bw="80GB/s", via=["host_fabric"]),
                _path("pcie_b", "60GB/s", 1100, write_bw="60GB/s", via=["host_fabric"]),
            ],
            tiers=[
                _tier("hbm", "hbm", "hbm", "8GB", uses=["weights", "kv", "scratch"]),
                _tier("host_a", "host", "pcie_a", "64GB"),
                _tier("host_b", "host", "pcie_b", "256GB"),
            ],
            peak_bf16=800e12,
            device_count=8,
            shared_nodes=[
                {"id": "host_fabric", "bytes_per_s": "300GB/s", "devices": "all", "source": _src()}
            ],
        ),
        # Combined: np = 6 > 5, nt = 9 > 8, and a shared node spanning 3 paths.
        "fallback-shared-6paths-9tiers": _fallback_machine_doc(
            "fallback-shared-6paths-9tiers",
            "Synthetic machine combining >5 paths, >8 tiers, and shared node spanning 3 paths",
            paths=[
                _path("p0", "16TB/s", 25),
                _path("p1", "3TB/s", 200),
                _path("p2", "1TB/s", 350),
                _path("p3", "120GB/s", 800, via=["io_hub"]),
                _path("p4", "80GB/s", 1000, via=["io_hub"]),
                _path("p5", "40GB/s", 1500, via=["io_hub"]),
            ],
            tiers=[
                _tier(
                    "t0", "sram", "p0", "256MB", read_bw="16TB/s", uses=["weights", "kv", "scratch"]
                ),
                _tier("t1", "hbm", "p1", "4GB", read_bw="3TB/s"),
                _tier("t2", "hbm", "p1", "6GB", read_bw="2TB/s"),
                _tier("t3", "lpddr", "p2", "12GB", read_bw="1TB/s"),
                _tier("t4", "lpddr", "p2", "16GB", read_bw="600GB/s"),
                _tier("t5", "host", "p3", "32GB", read_bw="120GB/s"),
                _tier("t6", "host", "p4", "64GB", read_bw="80GB/s"),
                _tier("t7", "host", "p5", "128GB", read_bw="40GB/s"),
                _tier("t8", "nvme", "p5", "1TB", read_bw="10GB/s", uses=["kv"]),
            ],
            peak_bf16=600e12,
            shared_nodes=[
                {"id": "io_hub", "bytes_per_s": "320GB/s", "devices": "all", "source": _src()}
            ],
        ),
    }


@dataclass(frozen=True)
class Case:
    suite: str
    model: str
    model_path: str
    machine: str
    machine_path: str
    mode: str
    concurrency: int
    context: int
    weight_format: str
    kv_format: str
    groups: tuple[int, ...]
    uneven_stages: bool = True

    @property
    def label(self) -> str:
        ev = "" if self.uneven_stages else " even"
        return (
            f"[{self.suite}] {self.model} @ {self.machine} "
            f"mode={self.mode} c={self.concurrency} ctx={self.context} w={self.weight_format}{ev}"
        )


@dataclass
class Comparison:
    case: str
    suite: str
    status: str  # "ok", "infeasible", "placement_diff", "mismatch"
    base_s: float
    head_s: float
    base_tpot_s: float = 0.0
    head_tpot_s: float = 0.0
    tpot_rel_diff: float = 0.0
    cycle_rel_diff: float = 0.0
    tie_tpot_rel_diff: float = 0.0
    placement_max_diff: float = 0.0
    placement_diff_layers: int = 0
    split_match: bool = True
    coarse_split_match: bool = True
    ties_match: bool = True
    reason: str = ""


def _worker_main() -> int:
    """Persistent worker loop reading JSON cases on stdin and writing JSON results on stdout."""
    from lamport import _core, planner

    meta = {"core_file": str(Path(_core.__file__).resolve()), "python": sys.executable}
    sys.stdout.write(json.dumps(meta) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        t0 = time.perf_counter()
        try:
            res = planner.plan(
                req["model_path"],
                req["machine_path"],
                concurrency=int(req["concurrency"]),
                context=float(req["context"]),
                weight_format=req["weight_format"],
                kv_format=req["kv_format"],
                groups=tuple(int(g) for g in req["groups"]),
                mode=req["mode"],
                uneven_stages=bool(req.get("uneven_stages", True)),
            )
            elapsed = time.perf_counter() - t0
            if res is None:
                out: dict[str, Any] = {"ok": True, "feasible": False, "elapsed_s": elapsed}
            else:
                ir = res["ir"]
                out = {
                    "ok": True,
                    "feasible": True,
                    "elapsed_s": elapsed,
                    "split": ir["split"],
                    "prediction": ir["prediction"],
                    "embedding": ir["embedding"],
                    "lm_head": ir["lm_head"],
                    "placement": ir["placement"],
                    "ties": res["ties"],
                    "search": res["search"],
                }
        except Exception as exc:
            out = {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "elapsed_s": time.perf_counter() - t0,
            }
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
    return 0


class _WorkerPool:
    """Runs batches of cases through a persistent subprocess for a given Python interpreter."""

    def __init__(self, python_exe: str, script_path: Path) -> None:
        self._proc = subprocess.Popen(
            [python_exe, str(script_path), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        header = self._proc.stdout.readline()
        if not header:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"worker failed to start ({python_exe}): {err}")
        info = json.loads(header)
        self.core_file: str = info["core_file"]

    def run_case(self, case: Case) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        payload = {
            "model_path": case.model_path,
            "machine_path": case.machine_path,
            "concurrency": case.concurrency,
            "context": case.context,
            "weight_format": case.weight_format,
            "kv_format": case.kv_format,
            "groups": list(case.groups),
            "mode": case.mode,
            "uneven_stages": case.uneven_stages,
        }
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"worker crashed on {case.label}: {err}")
        result: dict[str, Any] = json.loads(line)
        return result

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        self._proc.wait(timeout=30)


def _rel_diff(a: float, b: float) -> float:
    scale = max(abs(a), abs(b), 1e-18)
    return abs(a - b) / scale


def _expand_layers(groups: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, float]]]:
    layers: dict[int, dict[str, dict[str, float]]] = {}
    for g in groups:
        start = int(g["layers"]["start"])
        end = int(g["layers"]["end"])
        classes = g["classes"]
        for i in range(start, end):
            layers[i] = classes
    return layers


def _frac_max_diff(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    return max(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) for k in keys)


def _compare_placements(
    base: dict[str, Any], head: dict[str, Any], tol: float
) -> tuple[float, int, str]:
    max_diff = 0.0
    diff_layers = 0
    first_detail = ""

    for special in ("embedding", "lm_head"):
        d = _frac_max_diff(base[special], head[special])
        max_diff = max(max_diff, d)
        if d > tol and not first_detail:
            first_detail = f"{special} diff={d:.3e}"

    base_layers = _expand_layers(base["placement"])
    head_layers = _expand_layers(head["placement"])
    if set(base_layers) != set(head_layers):
        return 1.0, max(len(base_layers), len(head_layers)), "layer index sets differ"

    for idx in sorted(base_layers):
        bc, hc = base_layers[idx], head_layers[idx]
        if set(bc) != set(hc):
            return 1.0, diff_layers + 1, f"layer {idx} classes differ"
        layer_max = 0.0
        for cls in bc:
            d = _frac_max_diff(bc[cls], hc[cls])
            layer_max = max(layer_max, d)
            max_diff = max(max_diff, d)
            if d > tol and not first_detail:
                first_detail = f"layer {idx}.{cls} diff={d:.3e}"
        if layer_max > tol:
            diff_layers += 1

    return max_diff, diff_layers, first_detail


def _tie_key(t: dict[str, Any]) -> tuple[Any, ...]:
    return (
        t["tp"],
        t["dp"],
        t["pp"],
        t["expert_parallel"],
        t["groups_in_flight"],
        t.get("redundant_experts", 0),
    )


def _compare_results(
    case: Case,
    base: dict[str, Any],
    head: dict[str, Any],
    *,
    tpot_tol: float,
    placement_tol: float,
) -> Comparison:
    base_s = float(base.get("elapsed_s", 0.0))
    head_s = float(head.get("elapsed_s", 0.0))

    if base["ok"] != head["ok"]:
        return Comparison(
            case=case.label,
            suite=case.suite,
            status="mismatch",
            base_s=base_s,
            head_s=head_s,
            split_match=False,
            ties_match=False,
            reason=f"error parity: base ok={base['ok']} head ok={head['ok']}",
        )
    if not base["ok"]:
        same_err = base.get("error_type") == head.get("error_type") and base.get(
            "error"
        ) == head.get("error")
        return Comparison(
            case=case.label,
            suite=case.suite,
            status="infeasible" if same_err else "mismatch",
            base_s=base_s,
            head_s=head_s,
            reason="" if same_err else f"error differs: {base.get('error')} vs {head.get('error')}",
        )

    if base["feasible"] != head["feasible"]:
        return Comparison(
            case=case.label,
            suite=case.suite,
            status="mismatch",
            base_s=base_s,
            head_s=head_s,
            split_match=False,
            ties_match=False,
            reason=f"feasibility: base={base['feasible']} head={head['feasible']}",
        )
    if not base["feasible"]:
        return Comparison(
            case=case.label,
            suite=case.suite,
            status="infeasible",
            base_s=base_s,
            head_s=head_s,
        )

    reasons: list[str] = []
    split_match = base["split"] == head["split"]
    coarse_split_match = _tie_key(base["split"]) == _tie_key(head["split"])
    if not split_match:
        reasons.append(f"split differs: base={base['split']} vs head={head['split']}")

    base_tpot = float(base["prediction"]["tpot_s"])
    head_tpot = float(head["prediction"]["tpot_s"])
    tpot_rel = _rel_diff(base_tpot, head_tpot)
    cycle_rel = _rel_diff(
        float(base["prediction"]["cycle_s"]), float(head["prediction"]["cycle_s"])
    )
    if tpot_rel > tpot_tol:
        reasons.append(
            f"tpot rel diff {tpot_rel:.3e} > {tpot_tol:.1e} "
            f"(base={base_tpot:.12e}, head={head_tpot:.12e})"
        )
    if cycle_rel > tpot_tol:
        reasons.append(f"cycle rel diff {cycle_rel:.3e} > {tpot_tol:.1e}")

    base_ties = {_tie_key(t): float(t["tpot_s"]) for t in base["ties"]["plans"]}
    head_ties = {_tie_key(t): float(t["tpot_s"]) for t in head["ties"]["plans"]}
    ties_match = set(base_ties) == set(head_ties)
    tie_tpot_rel = 0.0
    worst_tie_detail = ""
    if not ties_match:
        reasons.append(f"ties differ: base={sorted(base_ties)} vs head={sorted(head_ties)}")
    else:
        for k, bt in base_ties.items():
            ht = head_ties[k]
            d = _rel_diff(bt, ht)
            if d > tie_tpot_rel:
                tie_tpot_rel = d
                worst_tie_detail = f"tie={k} base={bt:.12e} head={ht:.12e}"
        if tie_tpot_rel > tpot_tol:
            ties_match = False
            reasons.append(
                f"tie tpot rel diff {tie_tpot_rel:.3e} > {tpot_tol:.1e} ({worst_tie_detail})"
            )

    p_max, p_layers, p_detail = _compare_placements(base, head, placement_tol)

    if reasons:
        status = "mismatch"
        reason = "; ".join(reasons)
    elif p_max > placement_tol:
        status = "placement_diff"
        reason = f"equal-cost placement diff ({p_detail}; tpot_rel={tpot_rel:.3e})"
    else:
        status = "ok"
        reason = ""

    return Comparison(
        case=case.label,
        suite=case.suite,
        status=status,
        base_s=base_s,
        head_s=head_s,
        base_tpot_s=base_tpot,
        head_tpot_s=head_tpot,
        tpot_rel_diff=tpot_rel,
        cycle_rel_diff=cycle_rel,
        tie_tpot_rel_diff=tie_tpot_rel,
        placement_max_diff=p_max,
        placement_diff_layers=p_layers,
        split_match=split_match,
        coarse_split_match=coarse_split_match,
        ties_match=ties_match,
        reason=reason,
    )


def _parse_points(spec: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            continue
        c_str, ctx_str = item.split(":", 1)
        out.append((int(c_str), int(ctx_str)))
    return out


def _machine_formats(machine_path: Path) -> tuple[str, str]:
    from lamport import machine

    data = machine.load(machine_path).data
    compute_fmts = list(data["device"]["compute"]["peak_flops_per_s"].keys())
    kv_fmts = sorted({f for t in data["device"]["tiers"] for f in t.get("kv_formats", [])})
    w_fmt = "bf16" if "bf16" in compute_fmts else compute_fmts[0]
    kv_fmt = "bf16" if "bf16" in kv_fmts else kv_fmts[0]
    return w_fmt, kv_fmt


def _write_fallbacks(tmp_dir: Path) -> dict[str, Path]:
    from lamport import machine

    fb_paths: dict[str, Path] = {}
    for name, doc in _fallback_machines().items():
        p = tmp_dir / f"{name}.yaml"
        p.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        chk = machine.check(p)
        if not chk.ok:
            issues = "; ".join(str(i) for i in chk.issues)
            raise RuntimeError(f"synthetic fallback machine {name} failed check: {issues}")
        fb_paths[name] = p
    return fb_paths


def _build_cases(
    *,
    points: list[tuple[int, int]],
    modes: list[str],
    groups: tuple[int, ...],
    model_filter: set[str] | None,
    machine_filter: set[str] | None,
    include_shipped: bool,
    include_fallbacks: bool,
    uneven_stages: bool,
    tmp_dir: Path,
) -> list[Case]:
    cases: list[Case] = []
    model_dirs = sorted(p.parent for p in (ROOT / "models").glob("*/config.json"))

    if include_shipped:
        machine_files = sorted((ROOT / "machines").glob("*.yaml"))
        m_fmts = {p.stem: _machine_formats(p) for p in machine_files}
        for m_dir in model_dirs:
            if model_filter and m_dir.name not in model_filter:
                continue
            for m_file in machine_files:
                if machine_filter and m_file.stem not in machine_filter:
                    continue
                w_fmt, kv_fmt = m_fmts[m_file.stem]
                for mode in modes:
                    for conc, ctx in points:
                        cases.append(
                            Case(
                                suite="shipped",
                                model=m_dir.name,
                                model_path=str(m_dir),
                                machine=m_file.stem,
                                machine_path=str(m_file),
                                mode=mode,
                                concurrency=conc,
                                context=ctx,
                                weight_format=w_fmt,
                                kv_format=kv_fmt,
                                groups=groups,
                                uneven_stages=uneven_stages,
                            )
                        )

    if include_fallbacks:
        fb_paths = _write_fallbacks(tmp_dir)
        for m_name in FALLBACK_MODELS:
            if model_filter and m_name not in model_filter:
                continue
            m_dir = ROOT / "models" / m_name
            for fb_name, fb_path in fb_paths.items():
                if machine_filter and fb_name not in machine_filter:
                    continue
                for mode in modes:
                    for conc, ctx in points:
                        cases.append(
                            Case(
                                suite="fallback",
                                model=m_name,
                                model_path=str(m_dir),
                                machine=fb_name,
                                machine_path=str(fb_path),
                                mode=mode,
                                concurrency=conc,
                                context=ctx,
                                weight_format="bf16",
                                kv_format="bf16",
                                groups=groups,
                                uneven_stages=uneven_stages,
                            )
                        )

    return cases


def _run_queue(
    work: queue.Queue[Case],
    total: int,
    progress_state: list[int],
    progress_lock: threading.Lock,
    t_start: float,
    base_python: str,
    head_python: str,
    script_path: Path,
    allow_same_core: bool,
    tpot_tol: float,
    placement_tol: float,
) -> tuple[str, str, list[Comparison]]:
    base_w = _WorkerPool(base_python, script_path)
    head_w = _WorkerPool(head_python, script_path)
    try:
        if not allow_same_core and base_w.core_file == head_w.core_file:
            raise RuntimeError(
                f"--base-python and --head-python loaded the same _core module: {base_w.core_file}"
            )
        results: list[Comparison] = []
        while True:
            try:
                case = work.get_nowait()
            except queue.Empty:
                break
            b = base_w.run_case(case)
            h = head_w.run_case(case)
            cmp_res = _compare_results(case, b, h, tpot_tol=tpot_tol, placement_tol=placement_tol)
            results.append(cmp_res)
            with progress_lock:
                progress_state[0] += 1
                if cmp_res.status == "mismatch":
                    progress_state[1] += 1
                elif cmp_res.status == "placement_diff":
                    progress_state[2] += 1
                done, mism, pdiff = progress_state
                if done == total or done % 100 == 0 or cmp_res.status == "mismatch":
                    elapsed = time.perf_counter() - t_start
                    extra = f" [MISMATCH: {cmp_res.case}]" if cmp_res.status == "mismatch" else ""
                    print(
                        f"  progress: {done}/{total} ({elapsed:.1f}s) "
                        f"mismatches={mism} placement_diffs={pdiff}{extra}",
                        flush=True,
                    )
        return base_w.core_file, head_w.core_file, results
    finally:
        base_w.close()
        head_w.close()


def _cli_smoke(
    base_python: str,
    head_python: str,
    tmp_dir: Path,
    *,
    tpot_tol: float,
    placement_tol: float,
) -> list[Comparison]:
    """Verify end-to-end ``lamport plan`` CLI invocation on shipped and fallback cases."""
    fb_paths = _write_fallbacks(tmp_dir)
    smoke_specs = [
        ("llama-3.1-70b", str(ROOT / "machines" / "h100x8-nvlink.yaml"), "hal", 32, 4096, "bf16"),
        ("llama-3.1-70b", str(ROOT / "machines" / "sn40l-16.yaml"), "hal", 32, 4096, "bf16"),
        (
            "qwen3-30b-a3b",
            str(ROOT / "machines" / "h100x8-nvlink.yaml"),
            "engine",
            32,
            4096,
            "bf16",
        ),
        (
            "llama-3.1-8b",
            str(ROOT / "machines" / "corsair-2card-bridged.yaml"),
            "hal",
            16,
            4096,
            "mxint8",
        ),
        ("llama-3.1-8b", str(fb_paths["fallback-9tiers-3paths"]), "hal", 32, 4096, "bf16"),
        ("llama-3.1-8b", str(fb_paths["fallback-6paths-6tiers"]), "hal", 32, 4096, "bf16"),
        ("llama-3.1-8b", str(fb_paths["fallback-shared-node"]), "hal", 32, 4096, "bf16"),
    ]

    out: list[Comparison] = []
    for idx, (m_name, m_path, mode, conc, ctx, w_fmt) in enumerate(smoke_specs):
        case = Case(
            suite="cli",
            model=m_name,
            model_path=str(ROOT / "models" / m_name),
            machine=Path(m_path).stem,
            machine_path=m_path,
            mode=mode,
            concurrency=conc,
            context=ctx,
            weight_format=w_fmt,
            kv_format="bf16",
            groups=(1, 2),
        )
        irs: list[dict[str, Any]] = []
        for tag, py in (("base", base_python), ("head", head_python)):
            out_file = tmp_dir / f"cli_{idx}_{tag}.json"
            cmd = [
                py,
                "-m",
                "lamport.cli",
                "plan",
                "--model",
                case.model_path,
                "--machine",
                case.machine_path,
                "--concurrency",
                str(conc),
                "--context",
                str(ctx),
                "--weights",
                w_fmt,
                "--kv",
                "bf16",
                "--groups",
                "1,2",
                "--mode",
                mode,
                "-o",
                str(out_file),
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            elapsed = time.perf_counter() - t0
            if proc.returncode == 1:
                irs.append({"ok": True, "feasible": False, "elapsed_s": elapsed})
            elif proc.returncode == 0:
                ir = json.loads(out_file.read_text(encoding="utf-8"))
                irs.append(
                    {
                        "ok": True,
                        "feasible": True,
                        "elapsed_s": elapsed,
                        "split": ir["split"],
                        "prediction": ir["prediction"],
                        "embedding": ir["embedding"],
                        "lm_head": ir["lm_head"],
                        "placement": ir["placement"],
                        "ties": {"band": 0.1, "plans": []},
                    }
                )
            else:
                irs.append(
                    {
                        "ok": False,
                        "error_type": f"exit-{proc.returncode}",
                        "error": proc.stderr.strip(),
                        "elapsed_s": elapsed,
                    }
                )
        out.append(
            _compare_results(case, irs[0], irs[1], tpot_tol=tpot_tol, placement_tol=placement_tol)
        )
    return out


def _summarize(results: list[Comparison], suite: str) -> None:
    sub = [r for r in results if r.suite == suite]
    if not sub:
        return
    feasible = [r for r in sub if r.status != "infeasible"]
    ok = [r for r in sub if r.status == "ok"]
    infeas = [r for r in sub if r.status == "infeasible"]
    pdiff = [r for r in sub if r.status == "placement_diff"]
    mism = [r for r in sub if r.status == "mismatch"]
    max_tpot = max((r.tpot_rel_diff for r in feasible), default=0.0)
    max_cycle = max((r.cycle_rel_diff for r in feasible), default=0.0)
    max_tie = max((r.tie_tpot_rel_diff for r in feasible), default=0.0)
    max_place = max((r.placement_max_diff for r in ok), default=0.0)
    base_tot = sum(r.base_s for r in sub)
    head_tot = sum(r.head_s for r in sub)
    speedup = base_tot / head_tot if head_tot > 0 else 0.0
    print(
        f"suite={suite:8s} total={len(sub):4d} feasible={len(feasible):4d} "
        f"infeasible={len(infeas):4d} exact={len(ok):4d} "
        f"placement_diff={len(pdiff):3d} mismatch={len(mism):3d} | "
        f"max_tpot_rel={max_tpot:.2e} max_cycle_rel={max_cycle:.2e} "
        f"max_tie_rel={max_tie:.2e} max_ok_place={max_place:.2e} | "
        f"time base={base_tot:.1f}s head={head_tot:.1f}s ({speedup:.1f}x)"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--base-python", help="Python interpreter with baseline (main) lamport")
    p.add_argument("--head-python", default=sys.executable, help="Candidate Python interpreter")
    p.add_argument("--allow-same-core", action="store_true", help="Allow identical _core binaries")
    p.add_argument("--points", default=DEFAULT_POINTS, help="Comma-separated concurrency:context")
    p.add_argument("--modes", default=DEFAULT_MODES, help="Comma-separated modes (hal,engine)")
    p.add_argument("--groups", default=DEFAULT_GROUPS, help="Comma-separated pipeline groups")
    p.add_argument("--models", help="Optional comma-separated model subset")
    p.add_argument("--machines", help="Optional comma-separated machine subset")
    p.add_argument("--skip-shipped", action="store_true", help="Skip shipped model x machine sweep")
    p.add_argument("--skip-fallbacks", action="store_true", help="Skip synthetic fallback sweep")
    p.add_argument("--skip-cli-smoke", action="store_true", help="Skip CLI smoke check")
    p.add_argument(
        "--even-stages",
        action="store_true",
        help="Disable heuristic stage rebalancing (passes --even-stages / uneven_stages=False)",
    )
    p.add_argument("--tpot-tol", type=float, default=1e-9, help="Relative TPOT tolerance")
    p.add_argument(
        "--placement-tol",
        type=float,
        default=1e-6,
        help="Max absolute per-layer fraction tolerance before flagging placement_diff",
    )
    p.add_argument(
        "--strict-placements",
        action="store_true",
        help="Also exit non-zero on equal-cost placement differences",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=min(4, max(1, (os.cpu_count() or 2) // 2)),
        help="Worker pairs (kept modest to avoid HiGHS thread oversubscription on main)",
    )
    p.add_argument("--json", type=Path, help="Optional path to write full JSON results")
    args = p.parse_args(argv)

    if args.worker:
        return _worker_main()

    if not args.base_python:
        p.error("--base-python is required")

    points = _parse_points(args.points)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    groups = tuple(int(g.strip()) for g in args.groups.split(",") if g.strip())
    model_filter = {s.strip() for s in args.models.split(",") if s.strip()} if args.models else None
    machine_filter = (
        {s.strip() for s in args.machines.split(",") if s.strip()} if args.machines else None
    )

    script_path = Path(__file__).resolve()
    t_wall = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="lamport-equiv-") as tmp:
        tmp_dir = Path(tmp)
        cases = _build_cases(
            points=points,
            modes=modes,
            groups=groups,
            model_filter=model_filter,
            machine_filter=machine_filter,
            include_shipped=not args.skip_shipped,
            include_fallbacks=not args.skip_fallbacks,
            uneven_stages=not args.even_stages,
            tmp_dir=tmp_dir,
        )
        print(
            f"Running {len(cases)} planner cases across {args.jobs} worker pair(s) "
            f"(points={points}, modes={modes}, groups={groups})..."
        )
        n_workers = max(1, min(args.jobs, len(cases))) if cases else 1
        all_results: list[Comparison] = []
        base_core = ""
        head_core = ""
        if cases:
            work: queue.Queue[Case] = queue.Queue()
            for c in cases:
                work.put(c)
            progress_state = [0, 0, 0]
            progress_lock = threading.Lock()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [
                    pool.submit(
                        _run_queue,
                        work,
                        len(cases),
                        progress_state,
                        progress_lock,
                        t_wall,
                        args.base_python,
                        args.head_python,
                        script_path,
                        args.allow_same_core,
                        args.tpot_tol,
                        args.placement_tol,
                    )
                    for _ in range(n_workers)
                ]
                for fut in concurrent.futures.as_completed(futs):
                    bc, hc, res = fut.result()
                    base_core, head_core = bc, hc
                    all_results.extend(res)

        if not args.skip_cli_smoke:
            all_results.extend(
                _cli_smoke(
                    args.base_python,
                    args.head_python,
                    tmp_dir,
                    tpot_tol=args.tpot_tol,
                    placement_tol=args.placement_tol,
                )
            )

    all_results.sort(key=lambda r: (r.suite, r.case))
    wall_s = time.perf_counter() - t_wall

    print(f"base _core: {base_core}")
    print(f"head _core: {head_core}")
    print(f"wall time:  {wall_s:.1f}s")
    for suite in ("shipped", "fallback", "cli"):
        _summarize(all_results, suite)

    mismatches = [r for r in all_results if r.status == "mismatch"]
    pdiffs = [r for r in all_results if r.status == "placement_diff"]

    if mismatches:
        print(f"\nMISMATCHES ({len(mismatches)}):")
        for r in mismatches[:50]:
            print(f"  {r.case}: {r.reason}")
        if len(mismatches) > 50:
            print(f"  ... ({len(mismatches) - 50} more)")

    if pdiffs:
        print(f"\nEQUAL-COST PLACEMENT DIFFERENCES ({len(pdiffs)}):")
        for r in pdiffs[:50]:
            print(
                f"  {r.case}: max_diff={r.placement_max_diff:.3e} "
                f"layers={r.placement_diff_layers} tpot_rel={r.tpot_rel_diff:.3e} ({r.reason})"
            )
        if len(pdiffs) > 50:
            print(f"  ... ({len(pdiffs) - 50} more)")

    if args.json:
        payload = {
            "base_core": base_core,
            "head_core": head_core,
            "wall_s": wall_s,
            "tpot_tol": args.tpot_tol,
            "placement_tol": args.placement_tol,
            "results": [asdict(r) for r in all_results],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")

    if mismatches:
        return 1
    if args.strict_placements and pdiffs:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
