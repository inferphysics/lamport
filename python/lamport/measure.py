"""Which measurement to take next: the value of each calibration measurement for a sizing
decision.

:func:`lamport.sizing.cheapest_with_confidence` sizes at a confidence level over a calibration's
fitted values, and certifies when no cheaper machine can meet the target. Its answer depends on
how wide the fitted values' intervals are. This module asks, for each fitted value, what the
answer would be after ``extra_runs`` more measurements of that value alone, and ranks the values
by what they would save.

**Projection.** The standard power calculation: the new runs have the spread of the old ones,
so the standard error shrinks by ``sqrt(n / (n + extra))`` and the 95% interval uses Student's
t at the new degrees of freedom (as ``lamport calibrate fit`` builds it). Efficiencies and link
bandwidths are reciprocals of a fitted slope, so their interval is narrowed on the slope. The
estimate is kept where it is. Real runs will also move the estimate; the projection says where
measuring is worth it, not what it will find.

Each projected calibration is written to a temporary file and read back by the same strict
loader as a real one, then sized by the same exact search. Values fitted without an interval
(``assumed exact``) are listed apart: measuring them makes the confidence statement
unconditional rather than cheaper.
"""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lamport import _core, machine, sizing, tdist

_NEG_INF, _POS_INF = "__lamport_neg_inf__", "__lamport_pos_inf__"


def _narrow(field: str, f: dict[str, Any], extra: int) -> dict[str, Any] | None:
    """``f`` with ``extra`` more runs of the same spread; ``None`` if it has no interval."""
    _, inverted, offset = sizing._FIT[field]
    n = int(f["n"])
    v, lo, hi = float(f["value"]), f.get("lo"), f.get("hi")
    t95, t95_new = tdist.t975(n - offset), tdist.t975(n + extra - offset)
    if lo is None or hi is None or not math.isfinite(t95):
        return None
    shrink = math.sqrt(n / (n + extra))
    if inverted:
        if not (v > 0 and lo > 0):
            return None
        b = 1.0 / v
        half = t95_new * (1.0 / lo - b) / t95 * shrink
        new_lo, new_hi = 1.0 / (b + half), (1.0 / (b - half) if b - half > 0 else math.inf)
    else:
        half = t95_new * (hi - v) / t95 * shrink
        new_lo, new_hi = v - half, v + half
    return {"value": v, "lo": new_lo, "hi": new_hi, "n": n + extra}


def _write(c: dict[str, Any], path: Path) -> None:
    """A ``calib-v1`` file (JSON is YAML); infinite interval ends as YAML ``.inf``."""

    def fix(x: Any) -> Any:
        if isinstance(x, dict):
            # The loader gives an interval end it couldn't determine as null (infinite).
            ends = {"lo": -math.inf, "hi": math.inf}
            return {k: fix(ends[k] if v is None and k in ends else v) for k, v in x.items()}
        if isinstance(x, float) and math.isinf(x):
            return _POS_INF if x > 0 else _NEG_INF
        return x

    text = json.dumps(fix(c), indent=1)
    text = text.replace(f'"{_POS_INF}"', ".inf").replace(f'"{_NEG_INF}"', "-.inf")
    path.write_text(text, encoding="utf-8")


def _with(c: dict[str, Any], label: str, f: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(json.dumps(c))
    field, _, name = label.partition(".")
    if name:
        out[field][name] = f
    else:
        out[field] = f
    return out


@dataclass(frozen=True)
class Outcome:
    """One target after the projected runs: the cost at the confidence level, its premium over
    the estimate's answer, and whether it is certified the cheapest on the grid."""

    tpot_target_s: float
    cost: float | None
    premium: float | None
    certified: bool
    lower_cost: float | None


@dataclass(frozen=True)
class Option:
    """Measuring one fitted value ``extra_runs`` more times (``label`` ``"none"``: as now)."""

    label: str
    n_now: int
    outcomes: list[Outcome]
    saving: float  # summed over targets, in the price file's currency
    certified_gained: int


@dataclass(frozen=True)
class MeasureResult:
    """The baseline, the options ranked best first, and the values without an interval."""

    confidence: float
    extra_runs: int
    baseline: Option
    options: list[Option]
    assumed_exact: list[str]
    currency: str


def _outcomes(r: sizing.ConfidentResult) -> list[Outcome]:
    return [Outcome(a.tpot_target_s, None if a.robust is None else a.robust.cost, a.premium,
                    a.certified, None if a.lower is None else a.lower.cost)
            for a in r.answers]  # fmt: skip


def which_to_measure(
    model: str | Path,
    machine_path: str | Path,
    grid: Mapping[str, Sequence[float]],
    prices: sizing.PriceBook,
    tpot_targets_s: Sequence[float],
    *,
    calibration: str | Path,
    confidence: float,
    extra_runs: int = 8,
    **kw: Any,
) -> MeasureResult:
    """Rank the calibration's fitted values by what ``extra_runs`` more measurements of each
    would save at ``confidence`` (see the module docstring). ``kw`` as
    :func:`lamport.sizing.cheapest_with_confidence`."""
    if extra_runs < 1:
        raise ValueError("extra_runs must be at least 1")
    m = machine.load(machine_path).data
    text, _ = _core.load_calibration(str(calibration))
    c = json.loads(text)
    if c["machine"] != m["name"]:
        raise ValueError(f"calibration is for {c['machine']!r}, machine is {m['name']!r}")

    def size(path: str | Path) -> sizing.ConfidentResult:
        return sizing.cheapest_with_confidence(
            model, machine_path, grid, prices, tpot_targets_s, calibration=path,
            confidence=confidence, **kw,
        )  # fmt: skip

    base = size(calibration)
    base_out = _outcomes(base)
    baseline = Option("none", 0, base_out, 0.0, 0)
    options: list[Option] = []
    with tempfile.TemporaryDirectory() as tmp:
        for field, label, f in sizing._fitted(c):
            if label in base.bound.assumed_exact:
                continue
            narrowed = _narrow(field, f, extra_runs)
            if narrowed is None:
                continue
            path = Path(tmp) / f"{len(options)}.calib.yaml"
            _write(_with(c, label, narrowed), path)
            outs = _outcomes(size(path))
            saving = sum((a.cost - b.cost) for a, b in zip(base_out, outs, strict=True)
                         if a.cost is not None and b.cost is not None)  # fmt: skip
            gained = sum(b.certified and not a.certified
                         for a, b in zip(base_out, outs, strict=True))  # fmt: skip
            options.append(Option(label, int(f["n"]), outs, saving, gained))
    options.sort(key=lambda o: (-o.saving, -o.certified_gained, o.label))
    return MeasureResult(confidence, extra_runs, baseline, options, list(base.bound.assumed_exact),
                         prices.currency)  # fmt: skip
