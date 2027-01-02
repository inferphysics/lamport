"""Score a Lamport hackathon submission: one number per challenge (``HACKATHON.md``).

Usage: ``python experiments/hackathon/score.py <challenge> [args]``. Each prints the score, the
checks it ran and a leaderboard row to paste into the pull request.

Challenges:
  bench FILE                       1  measured A/B: `lamport bench ab -o FILE` output
  calibration CALIB HELDOUT        2  your GPU's calibration, scored on held-out runs
  ttft                             3  TTFT under load (after serving.py)
  transfer                         4  model transfer on AMD/B200 (after evaluate.py)
  machine FILE                     5  a new machine file
  chip SIZING SILICON              8  cheapest chip: `lamport size -o SIZING` with a silicon file

Challenges 6 (models), 7 (corpus) and 9 (planner speed) are scored by their own checks: the
model tests, `evaluate.py`, and `cargo bench`; see HACKATHON.md.

For challenges 3, 4 and 7, refresh `inferencemax.yaml` with
`python experiments/public_calibration/fetch_inferencemax.py` before running
`evaluate.py` or `serving.py`. The 2026-12-17 file has 3,819 points and SHA-256
`ca104b891578355449432008b0355724ed04761af682b1cb3fbe0b11a22d50a4`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from lamport import _core, machine, public
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "public_calibration"

# Baselines on main at 6864c14 (mean over machines of the per-machine median |error|).
BASELINE_TTFT = 0.2903  # challenge 3: TTFT + serving overhead, 186 replayed runs
BASELINE_TPUT = 0.1378  # challenge 3 guard: output tokens/s per GPU must not get worse
BASELINE_LOMO = 0.2939  # challenge 4: held-out model, B200 and MI300X/MI325X/MI355X
BASELINE_LOSO = 0.1638  # challenge 4 guard: held-out run must not get worse
GUARD_SLACK = 0.005  # half a point of noise allowed on a guard
TRANSFER_MACHINES = ("b200x8-nvlink", "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi")
CHIP_TARGET_S = 0.010  # challenge 8: Llama-3.1-70B at 10 ms/token
_END = re.compile(r"\b(low|lower|high|upper) end\b", re.IGNORECASE)  # one end taken


def _row(challenge: str, score: str, notes: str) -> None:
    print("\nleaderboard row (paste into your PR):")
    print(f"| {challenge} | @<you> | {score} | {notes} | <PR link> |")


def _fail(msg: str) -> int:
    print(f"NOT SCORED: {msg}", file=sys.stderr)
    return 1


def bench(path: Path) -> int:
    """Challenge 1: the measured throughput ratio of Lamport's plan over the engine default."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    cmp_ = doc.get("comparison")
    if not cmp_ or cmp_.get("schema") != "bench-compare-v1" or "baseline" not in doc:
        return _fail("not a `lamport bench ab -o` result (needs baseline, plan, comparison)")
    if cmp_.get("warnings"):
        return _fail("the run has warnings: " + "; ".join(cmp_["warnings"]))
    m = cmp_["metrics"]
    tput = m.get("output_tok_s", {})
    if "ratio" not in tput:
        return _fail("not enough data for output tokens/s")
    lo, hi = tput["ci95"]
    print(f"output tokens/s, plan / default: {tput['ratio']:.3f} (95% CI {lo:.3f}-{hi:.3f}), "
          f"{tput['verdict']}")  # fmt: skip
    for k in ("tpot_mean_s", "ttft_p50_s"):
        if "ratio" in m.get(k, {}):
            print(f"{k}, plan / default: {m[k]['ratio']:.3f} ({m[k]['verdict']})")
    print("Every honest result counts, including no difference or a loss.")
    _row("1 measured A/B", f"{tput['ratio']:.3f}x [{lo:.2f}, {hi:.2f}]",
         f"{doc['plan']['model']}, concurrency {doc['plan']['concurrency']}, <GPU>")  # fmt: skip
    return 0


class _FilePredictor(public.Predictor):
    """Predicts with a calibration file through the planner's own loading path."""

    def __init__(self, base: dict[str, Any], calib: Path | None, name: str) -> None:
        super().__init__(ROOT, base, public.space(base, ()))
        self.calib, self.name = calib, name

    def _cm(self, model: str, x: np.ndarray) -> Any:
        key = (model, ())
        if key not in self._cache:
            cfg = ROOT / "models" / model / "config.json"
            self._cache[key] = _core.CostModel(
                str(cfg), str(ROOT / "machines" / f"{self.name}.yaml"), "{}",
                None if self.calib is None else str(self.calib))  # fmt: skip
        return self._cache[key]


def calibration(calib: Path, heldout: Path) -> int:
    """Challenge 2: median |error| of the calibration on held-out measured points."""
    doc = json.loads(_core.load_calibration(str(calib))[0])
    name = doc["machine"]
    if not (ROOT / "machines" / f"{name}.yaml").is_file():
        return _fail(f"no machines/{name}.yaml: submit the machine file with the calibration")
    base = machine.load(ROOT / "machines" / f"{name}.yaml").data
    cal, unc = _FilePredictor(base, calib, name), _FilePredictor(base, None, name)
    x = np.zeros(0)
    e_cal, e_unc, pts, skipped = [], [], [], 0
    for p in public.load_corpus(heldout):
        if p.machine != name or p.metric not in ("tpot", "itl", "e2e"):
            continue
        try:
            e_cal.append(cal.predict(p, x) / p.value - 1)
            e_unc.append(unc.predict(p, x) / p.value - 1)
        except ValueError:
            skipped += 1  # doesn't fit in memory on Lamport's reserve
            continue
        pts.append(p)
    if len(pts) < 5 or len({(p.model, p.tp, p.concurrency) for p in pts}) < 3:
        return _fail("need at least 5 held-out decode points (TPOT, ITL or end-to-end latency) "
                     "over 3 configurations on this machine")  # fmt: skip
    if skipped:
        print(f"{skipped} points left out: they don't fit in memory on Lamport's reserve")
    med, med_u = float(np.median(np.abs(e_cal))), float(np.median(np.abs(e_unc)))
    print(f"{name}: {len(pts)} held-out points; median |error| {med:.1%} calibrated, "
          f"{med_u:.1%} uncalibrated")  # fmt: skip
    _row("2 calibrate your GPU", f"{med:.1%}", f"{name}, {len(pts)} points, uncal. {med_u:.0%}")
    return 0


def ttft() -> int:
    """Challenge 3: TTFT under load (plus serving overhead) on the replayed runs."""
    path = RESULTS / "serving.json"
    if not path.is_file():
        return _fail("run experiments/public_calibration/serving.py first")
    result = json.loads(path.read_text(encoding="utf-8"))
    rows = result["rows"]
    label = "3 TTFT under load"
    if result.get("with_same_deployment_history"):
        label += " with same-deployment history"
        print(label)
    index = json.loads((ROOT / "calibrations" / "public" / "index.json").read_text("utf-8"))
    tt, tp = [], []
    for m in sorted({r["machine"] for r in rows}):
        rs = [r for r in rows if r["machine"] == m]
        t0 = (index.get(f"{m}.vllm", {}).get("ttft") or {}).get("serving_overhead_s", 0.0)
        tt.append(np.median([abs((r["calibrated"]["ttft"] + t0) / r["published"]["ttft"] - 1)
                             for r in rs]))  # fmt: skip
        tp.append(np.median([abs(r["calibrated"]["tput_per_gpu"] / r["published"]["tput_per_gpu"]
                                 - 1) for r in rs]))  # fmt: skip
    s, g = float(np.mean(tt)), float(np.mean(tp))
    print(f"TTFT error {s:.1%} (baseline {BASELINE_TTFT:.1%}); throughput error {g:.1%} "
          f"(must stay <= {BASELINE_TPUT + GUARD_SLACK:.1%}); {len(rows)} runs")  # fmt: skip
    if g > BASELINE_TPUT + GUARD_SLACK:
        return _fail("throughput error got worse")
    _row(label, f"{s:.1%}", f"throughput {g:.1%}, {len(rows)} runs")
    return 0


def transfer() -> int:
    """Challenge 4: held-out-model TPOT error on B200 and the AMD GPUs."""
    path = RESULTS / "summary.json"
    if not path.is_file():
        return _fail("run experiments/public_calibration/evaluate.py first")
    rows = {r["machine"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
    if not all(m in rows for m in TRANSFER_MACHINES):
        return _fail(f"summary.json must cover {', '.join(TRANSFER_MACHINES)}")
    lomo = float(np.mean([rows[m]["leave_one_model_out"]["median_abs"] for m in TRANSFER_MACHINES]))
    loso = float(np.mean([rows[m]["leave_one_source_out"]["median_abs"]
                          for m in TRANSFER_MACHINES]))  # fmt: skip
    print(f"held-out model {lomo:.1%} (baseline {BASELINE_LOMO:.1%}); held-out run {loso:.1%} "
          f"(must stay <= {BASELINE_LOSO + GUARD_SLACK:.1%})")  # fmt: skip
    if loso > BASELINE_LOSO + GUARD_SLACK:
        return _fail("held-out-run error got worse")
    _row("4 model transfer", f"{lomo:.1%}", f"held-out run {loso:.1%}")
    return 0


def _confidences(node: Any, out: list[str]) -> None:
    if isinstance(node, dict):
        src = node.get("source")
        if isinstance(src, dict) and "confidence" in src:
            out.append(str(src["confidence"]))
        for v in node.values():
            _confidences(v, out)
    elif isinstance(node, list):
        for v in node:
            _confidences(v, out)


def _range_ends(node: Any, where: str = "") -> list[str]:
    """Figures whose ref says it took one end of a published range."""
    out: list[str] = []
    if isinstance(node, dict):
        src = node.get("source")
        if isinstance(src, dict) and _END.search(str(src.get("ref", ""))):
            out.append(where or "<top>")
        for k, v in node.items():
            out += _range_ends(v, f"{where}.{k}" if where else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out += _range_ends(v, f"{where}[{i}]")
    return out


def _count_ranges(node: Any) -> int:
    if isinstance(node, dict):
        return int("range" in node and "source" in node) + sum(map(_count_ranges, node.values()))
    if isinstance(node, list):
        return sum(map(_count_ranges, node))
    return 0


def machine_file(path: Path) -> int:
    """Challenge 5: the machine file validates; the share of its figures that are sourced."""
    check = machine.check(path)
    if not check.ok:
        return _fail("; ".join(str(i) for i in check.issues))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    conf: list[str] = []
    _confidences(raw, conf)
    if not conf:
        return _fail("no sourced figures found")
    sourced = sum(c != "assumed" for c in conf) / len(conf)
    print(f"{raw['name']}: valid; {len(conf)} figures, {sourced:.0%} not assumed "
          f"({', '.join(f'{c} {conf.count(c)}' for c in sorted(set(conf)))})")  # fmt: skip
    _row("5 new hardware", f"{sourced:.0%} sourced", f"{raw['name']}, add a trust check")
    return 0


def _silicon_problem(raw: Any, path: Path, sizing_doc: dict[str, Any]) -> str | None:
    """Why this silicon file can't be scored with this sizing output, or None."""
    if not isinstance(raw, dict) or raw.get("schema") != "silicon-v1":
        return "not a silicon-v1 file"
    try:
        book = load_silicon(path)  # strict: sources, units, ranges at their midpoint
    except ValueError as e:
        return str(e)
    if sizing_doc.get("prices_sha256") != book.sha256:
        return ("the sizing output wasn't made with this silicon file (prices_sha256 differs): "
                "re-run lamport size with it")  # fmt: skip
    ends = _range_ends(raw)
    if ends:
        return (f"{', '.join(ends)}: a figure published as a range is taken at its midpoint, "
                "with range: [lo, hi] (HACKATHON.md, challenge 8)")  # fmt: skip
    return None


def chip(sizing: Path, silicon_path: Path) -> int:
    """Challenge 8: the cheapest design meeting 10 ms/token, and how sourced its figures are."""
    doc = json.loads(sizing.read_text(encoding="utf-8"))
    hits = [c for c in doc.get("results", [])
            if math.isclose(c["tpot_target_s"], CHIP_TARGET_S) and c.get("best")]  # fmt: skip
    if not hits:
        return _fail("the sizing output has no answer for --tpot-target-ms 10")
    best = hits[0]["best"]
    if best.get("excluded"):
        return _fail(f"the answer breaks a design rule: {best['excluded']}")
    raw = yaml.safe_load(silicon_path.read_text(encoding="utf-8"))
    problem = _silicon_problem(raw, silicon_path, doc)
    if problem:
        return _fail(problem)
    conf: list[str] = []
    _confidences(raw, conf)
    assumed = conf.count("assumed")
    ranged = _count_ranges(raw)
    tpot_ms = best["tpot_s"] * 1e3
    print(f"cost {best['cost']:,.0f} {doc.get('currency', '')} at TPOT {tpot_ms:.2f} ms; "
          f"{assumed} of {len(conf)} silicon figures assumed; "
          f"{ranged} published as a range, taken at the midpoint")  # fmt: skip
    _row("8 cheapest chip", f"{best['cost']:,.0f}", f"{assumed} assumed figures")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="challenge", required=True)
    sub.add_parser("bench").add_argument("file", type=Path)
    c = sub.add_parser("calibration")
    c.add_argument("calib", type=Path)
    c.add_argument("heldout", type=Path, help="corpus file of measurements not used in the fit")
    sub.add_parser("ttft")
    sub.add_parser("transfer")
    sub.add_parser("machine").add_argument("file", type=Path)
    c = sub.add_parser("chip")
    c.add_argument("sizing", type=Path)
    c.add_argument("silicon", type=Path)
    a = ap.parse_args()
    if a.challenge == "bench":
        return bench(a.file)
    if a.challenge == "calibration":
        return calibration(a.calib, a.heldout)
    if a.challenge == "ttft":
        return ttft()
    if a.challenge == "transfer":
        return transfer()
    if a.challenge == "machine":
        return machine_file(a.file)
    return chip(a.sizing, a.silicon)


if __name__ == "__main__":
    sys.exit(main())
