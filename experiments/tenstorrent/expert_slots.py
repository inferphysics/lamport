"""Expert-slot dispatch on Tenstorrent MoE decode (issue #358).

tt-metal's dynamic-count ``sparse_matmul`` visits every routed-expert slot a device holds, with a
grid-wide round trip per slot, whether or not a token routes to it (tt-metal#55553). Lamport reads
only the routed experts, so it predicts MoE decode on p300x2 3-6x too fast. This fits the two
per-engine dispatch terms (``slot``: seconds per expert slot per MoE layer; ``active``: per active
expert) on one MoE model's measured points and predicts the other model held out.

Usage::

    curl -LO https://raw.githubusercontent.com/tenstorrent/tt-inference-server/fb0c4bef3c2a36a5c59a30797973ba02c20c4e56/reference_config/benchmarking/benchmark_targets/model_performance_reference.json
    python experiments/tenstorrent/expert_slots.py model_performance_reference.json

Kill criteria (#358): held-out error above 40%, or the slot cost differing more than 3x between
the two models.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "tenstorrent"))
sys.path.insert(0, str(ROOT / "python"))

import per_model as pm  # noqa: E402
from lamport import machine, public  # noqa: E402

NAMES = ("slot", "active")


def predict(base: dict, pts: list[public.Point], fixed: dict[str, float]) -> list[float]:
    sp = public.space(base, (), fixed)
    pr = public.Predictor(ROOT, base, sp)
    return [pr.predict(p, np.asarray(sp.start)) for p in pts]


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    base = machine.load(ROOT / "machines" / f"{pm.MACHINE}.yaml").data
    pts = [p for p in pm.points(Path(argv[0]), int(base["device_count"]))
           if p.metric == "tpot" and p.model in pm.MOE]  # fmt: skip
    by = {m: [p for p in pts if p.model == m] for m in sorted(pm.MOE)}
    unc = {m: predict(base, by[m], {}) for m in by}
    print(f"{pm.MACHINE}, BF16 weights, TPOT. Source: {pm.REF_URL}\n")
    fits = {}
    runs = [("gemma-4-26b-a4b", "qwen3.6-35b-a3b", None),
            ("qwen3.6-35b-a3b", "gemma-4-26b-a4b", None),
            # Variant: drop the one 32k-token point, whose excess over the model grows with
            # context (attention, not expert dispatch) and so confounds the slot cost.
            ("gemma-4-26b-a4b", "qwen3.6-35b-a3b", 8192)]  # fmt: skip
    for train, test, max_isl in runs:
        tr = [p for p in by[train] if max_isl is None or p.isl <= max_isl]
        names = NAMES if len(tr) >= len(NAMES) else ("slot",)
        fixed = {} if names == NAMES else {"active": fits["gemma-4-26b-a4b"]["active"]}
        f = public.fit_points(ROOT, pm.MACHINE, tr, names, fixed=fixed)
        est = {e.name: e.value for e in f.estimates} | fixed
        if max_isl is None:
            fits[train] = est
        held = predict(base, by[test], est)
        fit_err = np.median(np.abs(np.array(f.predicted) / [p.value for p in tr] - 1))
        err = [h / p.value - 1 for h, p in zip(held, by[test], strict=True)]
        cut = f", ISL <= {max_isl}" if max_isl else ""
        print(
            f"Fit on {train} ({len(tr)} points{cut}, {', '.join(names)}"
            + (f"; active held at {fixed['active'] * 1e6:.2f} us" if fixed else "")
            + "):"
        )
        print(
            f"  slot {est['slot'] * 1e6:.2f} us, active {est.get('active', 0) * 1e6:.2f} us "
            f"per MoE layer; in-sample median |error| {fit_err:.1%}"
        )
        print(f"  held out, {test}:")
        for p, h, u, e in zip(by[test], held, unc[test], err, strict=True):
            print(
                f"    concurrency {p.concurrency:3}, ISL {p.isl:6}: "
                f"measured {p.value * 1e3:6.2f} ms, "
                f"uncalibrated {u * 1e3:6.2f}, held-out {h * 1e3:6.2f} ({e:+.1%})"
            )
        print(f"  median |held-out error| {np.median(np.abs(err)):.1%}\n")
    ratio = fits["gemma-4-26b-a4b"]["slot"] / fits["qwen3.6-35b-a3b"]["slot"]
    print(f"slot cost, gemma / qwen fit: {ratio:.2f}x (kill above 3x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
