"""Pre-silicon sizing.

:func:`size` shows how the best plan changes as one machine parameter varies. :func:`cheapest`
is the inverse: over a grid of several parameters, the cheapest machine whose best plan meets a
TPOT target, under a ``prices-v1`` file, with the constraints that bind
(``docs/design/sizing.md``).

Each machine runs the full planner (Rust split search + exact placement) on a what-if copy of the
machine. Parameters are named by path:

- ``tier.<name>.capacity_bytes``, ``tier.<name>.read_bytes_per_s`` (the tier's path bandwidth)
- ``level.<name>.bytes_per_s``, ``level.<name>.hop_ns``, ``level.<name>.devices`` (units at that
  level, e.g. cards; ``device_count`` follows)
- ``peak.<format>`` (FLOPS), ``efficiency.<decode|prefill|attention>``

Values use the machine-file unit rules (``"256MB"``, ``"2TB/s"``, plain numbers). A varied machine
is hypothetical, so its ``vendor_totals`` are dropped.
"""

from __future__ import annotations

import copy
import dataclasses
import heapq
import itertools
import json
import math
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from lamport import _core, machine, tdist
from lamport.silicon import SiliconBook, load_silicon
from lamport.speculative import Speculative

_DIMS = {"capacity_bytes": "bytes", "read_bytes_per_s": "bytes_per_s",
         "bytes_per_s": "bytes_per_s", "hop_ns": "ns"}  # fmt: skip
# Fields the best plan's TPOT can only improve with (more capacity, bandwidth or compute never
# removes a plan or slows one), which the inverse search prunes on.
_MONOTONE = ("capacity_bytes", "read_bytes_per_s", "bytes_per_s")


@dataclass(frozen=True)
class SizingRow:
    """Best plan at one parameter value."""

    value: float
    feasible: bool
    tpot_s: float | None
    throughput_tok_s: float | None
    split: dict[str, Any] | None
    bottlenecks: dict[str, int]


def parse_value(param: str, text: str) -> float:
    """A parameter value with exact unit rules (numbers for peaks and efficiencies)."""
    field = param.rsplit(".", 1)[-1]
    if field == "devices":
        n = int(text)
        if n < 1:
            raise ValueError(f"{param} must be >= 1")
        return float(n)
    dim = _DIMS.get(field)
    if dim is None:
        return float(text)
    return _core.parse_quantity(dim, text)


def _tier(m: dict[str, Any], name: str) -> dict[str, Any]:
    tier: dict[str, Any] | None = next((t for t in m["device"]["tiers"] if t["name"] == name), None)
    if tier is None:
        raise ValueError(f"unknown tier {name!r}")
    return tier


def _level(m: dict[str, Any], name: str) -> dict[str, Any]:
    level: dict[str, Any] | None = next((lv for lv in m["topology"] if lv["level"] == name), None)
    if level is None:
        raise ValueError(f"unknown topology level {name!r}")
    return level


def value_of(m: dict[str, Any], param: str) -> float:
    """A parameter's value in a normalized machine (same paths as :func:`vary`)."""
    kind, _, rest = param.partition(".")
    if kind == "tier":
        name, field = rest.rsplit(".", 1)
        tier = _tier(m, name)
        if field == "capacity_bytes":
            return float(tier["capacity_bytes"])
        if field == "read_bytes_per_s":
            path = next(p for p in m["device"]["paths"] if p["id"] == tier["path"])
            return float(path["read_bytes_per_s"])
        raise ValueError(f"unsupported tier field {field!r}")
    if kind == "level":
        name, field = rest.rsplit(".", 1)
        if field not in ("bytes_per_s", "hop_ns", "devices"):
            raise ValueError(f"unknown level parameter {param!r}")
        return float(_level(m, name)[field])
    if kind == "peak":
        peaks = m["device"]["compute"]["peak_flops_per_s"]
        if rest not in peaks:
            raise ValueError(f"no peak for format {rest!r}")
        return float(peaks[rest])
    if kind == "efficiency":
        return float(m["device"]["compute"]["efficiency"][rest])
    raise ValueError(f"unknown parameter {param!r}")


def _vary_level(out: dict[str, Any], param: str, value: float) -> None:
    name, field = param.partition(".")[2].rsplit(".", 1)
    level = next((lv for lv in out["topology"] if lv["level"] == name), None)
    if level is None or field not in ("bytes_per_s", "hop_ns", "devices"):
        raise ValueError(f"unknown level parameter {param!r}")
    if field != "devices":
        level[field] = value
        return
    if any(isinstance(s.get("devices"), list) for s in out.get("shared_nodes", [])):
        raise ValueError(
            f"{param}: the machine lists devices on shared nodes, which a different device "
            "count would invalidate"
        )
    level["devices"] = int(value)
    out["device_count"] = math.prod(int(lv["devices"]) for lv in out["topology"])


def vary(m: dict[str, Any], param: str, value: float) -> dict[str, Any]:
    """A what-if copy of a normalized machine with one parameter set."""
    out = copy.deepcopy(m)
    out.pop("vendor_totals", None)
    kind, _, rest = param.partition(".")
    if kind == "tier":
        name, field = rest.rsplit(".", 1)
        tier = next((t for t in out["device"]["tiers"] if t["name"] == name), None)
        if tier is None:
            raise ValueError(f"unknown tier {name!r}")
        if field == "capacity_bytes":
            tier["capacity_bytes"] = value
        elif field == "read_bytes_per_s":
            path = next(p for p in out["device"]["paths"] if p["id"] == tier["path"])
            path["read_bytes_per_s"] = value
            tier.pop("read_bytes_per_s", None)
        else:
            raise ValueError(f"unsupported tier field {field!r}")
    elif kind == "level":
        _vary_level(out, param, value)
    elif kind == "peak":
        out["device"]["compute"]["peak_flops_per_s"][rest] = value
    elif kind == "efficiency":
        if rest not in ("decode", "prefill", "attention"):
            raise ValueError(f"unknown efficiency kind {rest!r}")
        out["device"]["compute"]["efficiency"][rest] = value
    else:
        raise ValueError(f"unknown parameter {param!r}")
    return out


def _state(concurrency: int, context: float, speculative: Speculative | None) -> dict[str, Any]:
    state: dict[str, Any] = {"contexts": [float(context)] * concurrency}
    return state if speculative is None else speculative.apply(state)


def _draft(speculative: Speculative | None) -> str | None:
    if speculative is None or speculative.draft_model is None:
        return None
    return str(speculative.draft_model)


def size(
    model: str | Path,
    machine_path: str | Path,
    param: str,
    values: Sequence[float],
    *,
    concurrency: int,
    context: float,
    weight_format: str = "bf16",
    kv_format: str = "bf16",
    compute_format: str | None = None,
    expert_format: str | None = None,
    state_format: str | None = None,
    lora: Mapping[str, int] | None = None,
    groups: Sequence[int] = (1,),
    mode: str = "hal",
    calibration: str | Path | None = None,
    speculative: Speculative | None = None,
) -> list[SizingRow]:
    """Best plan for each value of ``param`` (on the calibrated model, if a calibration is
    given; see :class:`SizingCalibration`)."""
    base_machine = machine.load(machine_path).data
    cal = None if calibration is None else load_calibration(calibration, base_machine)
    config = Path(model) / "config.json" if Path(model).is_dir() else Path(model)
    plan = _formats(weight_format, kv_format, compute_format, expert_format=expert_format,
                    state_format=state_format, lora=lora)  # fmt: skip
    state = json.dumps(_state(concurrency, context, speculative))
    rows = []
    for v in values:
        m = calibrate_machine(vary(base_machine, param, v), cal)
        cm = _core.CostModel.from_machine_json(str(config), json.dumps(m),
                                               cal.calib_json if cal else "{}",
                                               _draft(speculative))  # fmt: skip
        r = json.loads(cm.search(plan, state, int(m["device_count"]), list(groups), mode))
        best = r["best"]
        if best is None:
            rows.append(SizingRow(v, False, None, None, None, {}))
            continue
        step, p = best["step"], best["plan"]
        bn: dict[str, int] = {}
        for lc in step["layers"]:
            bn[lc["bottleneck"]] = bn.get(lc["bottleneck"], 0) + 1
        split = {k: p[k] for k in ("tp", "dp", "pp", "expert_parallel", "groups_in_flight")}
        rows.append(SizingRow(v, True, step["tpot"], step["throughput"], split, bn))
    return rows


# --- Calibration on hypothetical machines -----------------------------------------------------


@dataclass(frozen=True)
class SizingCalibration:
    """A ``lamport calibrate fit`` result, in a form that carries over to what-if machines.

    Measured bandwidths become fractions of the machine file's nominal figures, applied to each
    varied machine's nominal figures (a memory system that reaches 75% of its datasheet bandwidth
    is assumed to reach 75% of a faster one's). Efficiencies, link latencies and overheads are
    absolute, as in ``lamport plan --calibration``. Prices always apply to the nominal machine."""

    tier_ratio: dict[str, float]
    level_ratio: dict[str, float]
    level_hop_ns: dict[str, float]
    efficiency: dict[str, float]
    calib_json: str
    sha256: str


def _tier_nominal_bw(m: dict[str, Any], tier: dict[str, Any]) -> float:
    if tier.get("read_bytes_per_s") is not None:
        return float(tier["read_bytes_per_s"])
    return float(
        next(p for p in m["device"]["paths"] if p["id"] == tier["path"])["read_bytes_per_s"]
    )


Bound = Literal["value", "pessimistic", "optimistic"]


def _pick(f: dict[str, Any], bound: Bound, higher_is_faster: bool) -> float:
    """The estimate, or the end of its 95% interval that makes the machine slowest
    (pessimistic) or fastest (optimistic); the estimate where no interval was determined."""
    v = float(f["value"])
    if bound == "value":
        return v
    lo, hi = f.get("lo"), f.get("hi")
    slow, fast = (lo, hi) if higher_is_faster else (hi, lo)
    end = slow if bound == "pessimistic" else fast
    return v if end is None else float(end)


#: How each fitted field of a ``calib-v1`` file was fitted (``calibrate.rs``): whether a higher
#: value makes the machine faster, whether the stored value is the reciprocal of an OLS slope
#: (efficiency = 1 / slope, bandwidth = 1 / slope), and the fit's residual degrees of freedom as
#: ``n - offset`` (a mean: n - 1; an OLS coefficient: n - 2).
_FIT = {
    "tier_read_bytes_per_s": (True, False, 1),
    "efficiency": (True, True, 2),
    "overhead_layer_s": (False, False, 1),
    "c0_s": (False, False, 2),
    "c1_s": (False, False, 2),
    "alpha_s": (False, False, 2),
    "beta_bytes_per_s": (True, True, 2),
}

Pick = Callable[[str, dict[str, Any]], float]


def _fitted(c: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """``(field, label, fitted)`` for every fitted value the sizer applies."""
    out = []
    for field in ("tier_read_bytes_per_s", "efficiency", "alpha_s"):
        out += [(field, f"{field}.{k}", f) for k, f in c.get(field, {}).items()]
    for k in c.get("alpha_s", {}):
        b = c.get("beta_bytes_per_s", {}).get(k)
        if b is not None:
            out.append(("beta_bytes_per_s", f"beta_bytes_per_s.{k}", b))
    if c.get("overhead_layer_s"):
        out.append(("overhead_layer_s", "overhead_layer_s", c["overhead_layer_s"]))
    if c.get("c0_s") and c.get("c1_s"):
        out += [(k, k, c[k]) for k in ("c0_s", "c1_s")]
    return out


def _read_calibration(path: str | Path, m: dict[str, Any]) -> tuple[dict[str, Any], str]:
    text, sha = _core.load_calibration(str(path))
    c = json.loads(text)
    if c["machine"] != m["name"]:
        raise ValueError(f"calibration is for {c['machine']!r}, machine is {m['name']!r}")
    return c, sha


def _build_calibration(c: dict[str, Any], sha: str, m: dict[str, Any],
                       pick: Pick) -> SizingCalibration:  # fmt: skip
    """The calibration with every fitted value chosen by ``pick(label, fitted)``."""
    tier_ratio = {}
    for name, f in c.get("tier_read_bytes_per_s", {}).items():
        bw = pick(f"tier_read_bytes_per_s.{name}", f)
        if not bw > 0:
            raise ValueError(f"tier {name}: the bandwidth bound is {bw:.3g} B/s; its interval "
                             "is too wide at this level (measure more)")  # fmt: skip
        tier_ratio[name] = bw / _tier_nominal_bw(m, _tier(m, name))
    level_ratio, hop = {}, {}
    for name, f in c.get("alpha_s", {}).items():
        hop[name] = max(0.0, pick(f"alpha_s.{name}", f)) * 1e9
        b = c.get("beta_bytes_per_s", {}).get(name)
        if b is not None:
            level_ratio[name] = (pick(f"beta_bytes_per_s.{name}", b)
                                 / float(_level(m, name)["bytes_per_s"]))  # fmt: skip
    eff = {k: min(1.0, max(1e-6, pick(f"efficiency.{k}", f)))
           for k, f in c.get("efficiency", {}).items()}  # fmt: skip
    calib: dict[str, Any] = {}
    # This constructor bypasses calibrate::apply for varied machines. Mirror its
    # profile gate for point estimates and both types of confidence bounds.
    if c.get("prefill_profile") is not None and "prefill" not in eff:
        calib["prefill_profile"] = c["prefill_profile"]
    if c.get("overhead_layer_s"):
        calib["overhead_layer_s"] = max(0.0, pick("overhead_layer_s", c["overhead_layer_s"]))
    if c.get("c0_s") and c.get("c1_s"):
        calib["c0_s"] = max(0.0, pick("c0_s", c["c0_s"]))
        calib["c1_s"] = max(0.0, pick("c1_s", c["c1_s"]))
    return SizingCalibration(tier_ratio, level_ratio, hop, eff, json.dumps(calib), sha)


def load_calibration(
    path: str | Path, m: dict[str, Any], bound: Bound = "value"
) -> SizingCalibration:
    """Read a calibration for the normalized machine ``m`` (refused if it's for another).

    ``bound`` takes every fitted value at its estimate, or at the end of its 95% interval that
    makes the machine slowest (``pessimistic``: low bandwidths and efficiencies, high latencies
    and overheads) or fastest (``optimistic``). TPOT is monotone in each, so the two bounds
    bracket the answer within the calibration's intervals."""
    c, sha = _read_calibration(path, m)

    def pick(label: str, f: dict[str, Any]) -> float:
        return _pick(f, bound, _FIT[label.split(".", 1)[0]][0])

    return _build_calibration(c, sha, m, pick)


@dataclass(frozen=True)
class ConfidenceBound:
    """How a calibration was taken to a joint confidence level (:func:`load_confidence`).

    Every value in ``covered`` sits at its one-sided ``per_value_level`` bound on the slow side;
    by Bonferroni, all of them are on the fast side of their bounds at once with confidence at
    least ``confidence``. Values in ``assumed_exact`` had no interval (too few points) and sit at
    their estimates: the statement is conditional on them."""

    confidence: float
    per_value_level: float
    covered: list[str]
    assumed_exact: list[str]


Side = Literal["slow", "fast"]


def _bound(field: str, f: dict[str, Any], level: float, side: Side = "slow") -> float | None:
    """The one-sided ``level`` confidence bound of a fitted value on its slow or fast side,
    from its stored 95% interval (``None``: no interval was determined)."""
    faster, inverted, offset = _FIT[field]
    df = int(f["n"]) - offset
    v, lo, hi = f["value"], f.get("lo"), f.get("hi")
    t95 = tdist.t975(df)
    if df <= 0 or lo is None or hi is None or not math.isfinite(t95):
        return None
    tq = tdist.quantile(level, df)
    if inverted:
        # The fit's interval is on the slope b = 1 / value: the slow side is the larger slope.
        if not (v > 0 and lo > 0):
            return None
        b, se = 1.0 / v, (1.0 / lo - 1.0 / v) / t95
        slope = b + tq * se if side == "slow" else b - tq * se
        if slope <= 0:
            if field == "efficiency":
                return 1.0  # unbounded above, but no unit beats its peak
            raise ValueError(f"{field}: the interval is too wide for a fast-side bound at this "
                             "level (measure more)")  # fmt: skip
        return float(1.0 / slope)
    se = (hi - v) / t95
    up = (side == "fast") == faster
    return float(v + tq * se if up else v - tq * se)


def load_confidence(
    path: str | Path, m: dict[str, Any], confidence: float, side: Side = "slow"
) -> tuple[SizingCalibration, ConfidenceBound]:
    """The calibration with every fitted value at the slow-side bound that makes the joint
    statement hold: with confidence at least ``confidence``, every true value is on the fast
    side of the one used (Bonferroni over the values with intervals, so no independence is
    assumed). TPOT is monotone in each value, so a plan meeting a target on this calibration
    meets it on the true values with that confidence. The intervals are the fit's Student t
    intervals; the bound at another level is rescaled from them exactly.

    ``side="fast"`` is the mirror image: every true value is on the slow side of the one used,
    so a machine whose best plan misses a target on this calibration misses it on the true
    values with that confidence (a fast-side efficiency is capped at 1).

    This covers uncertainty in the fitted values only, not error in the model's form."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("the confidence must be strictly between 0 and 1")
    c, sha = _read_calibration(path, m)
    fitted = _fitted(c)
    covered = [label for field, label, f in fitted if _bound(field, f, 0.975) is not None]
    exact = [label for _, label, _ in fitted if label not in covered]
    level = 1.0 - (1.0 - confidence) / max(1, len(covered))

    def pick(label: str, f: dict[str, Any]) -> float:
        b = _bound(label.split(".", 1)[0], f, level, side) if label in covered else None
        return float(f["value"]) if b is None else b

    cal = _build_calibration(c, sha, m, pick)
    return cal, ConfidenceBound(confidence, level, covered, exact)


def calibrate_machine(m: dict[str, Any], cal: SizingCalibration | None) -> dict[str, Any]:
    """``m`` (possibly varied) with the calibration applied; ``m`` itself is not changed."""
    if cal is None:
        return m
    out = copy.deepcopy(m)
    for name, r in cal.tier_ratio.items():
        tier = _tier(out, name)
        tier["read_bytes_per_s"] = r * _tier_nominal_bw(m, _tier(m, name))
    for name, r in cal.level_ratio.items():
        lv = _level(out, name)
        lv["bytes_per_s"] = r * float(lv["bytes_per_s"])
    for name, ns in cal.level_hop_ns.items():
        _level(out, name)["hop_ns"] = ns
    out["device"]["compute"]["efficiency"].update(cal.efficiency)
    return out


# --- Inverse sizing ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PriceBook:
    """A loaded ``prices-v1`` file: price per unit of each parameter's value, per device."""

    currency: str
    per_device: float
    unit: dict[str, float]
    sha256: str


Book = PriceBook | SiliconBook
"""What a machine costs: linear prices (``prices-v1``) or the silicon model (``silicon-v1``)."""


def load_prices(path: str | Path) -> Book:
    """Load a ``prices-v1`` file (structure checked in the Rust core; ``per`` quantities here),
    or a ``silicon-v1`` file (:mod:`lamport.silicon`)."""
    head = Path(path).read_text(encoding="utf-8")
    if re.search(r"^schema:\s*['\"]?silicon-v1", head, re.M):
        return load_silicon(path)
    text, sha = _core.load_prices(str(path))
    data = json.loads(text)
    unit = {}
    for param, p in data["prices"].items():
        field = param.rsplit(".", 1)[-1]
        if field in ("devices", "hop_ns") or param.startswith("efficiency."):
            raise ValueError(f"prices.{param}: only capacities, bandwidths and peaks are priced")
        per = parse_value(param, p["per"])
        if not per > 0:
            raise ValueError(f"prices.{param}.per must be > 0")
        unit[param] = float(p["price"]) / per
    fixed = data.get("per_device")
    return PriceBook(data["currency"], float(fixed["price"]) if fixed else 0.0, unit, sha)


def machine_cost(m: dict[str, Any], prices: Book) -> float:
    """``device_count x (per_device + sum of price x value)`` for a normalized machine, or the
    silicon model's cost."""
    if isinstance(prices, SiliconBook):
        return prices.cost(m)
    per = prices.per_device + sum(u * value_of(m, p) for p, u in prices.unit.items())
    return float(m["device_count"]) * per


@dataclass(frozen=True)
class Point:
    """One evaluated machine: grid values (in ``InverseResult.params`` order), its cost and the
    best plan's TPOT (``None``: no plan fits, or none meets the TTFT target) and unloaded TTFT
    (with a TTFT target)."""

    values: tuple[float, ...]
    cost: float
    tpot_s: float | None
    split: dict[str, Any] | None
    bottleneck: str | None
    ttft_s: float | None = None
    excluded: str | None = None  # design rule broken (silicon model): never an answer


@dataclass(frozen=True)
class Step:
    """The best machine with one parameter moved one grid value down or up."""

    param: str
    direction: str  # "down" or "up"
    value: float
    tpot_s: float | None
    cost_delta: float
    binding: bool  # down, and the target is then missed


@dataclass(frozen=True)
class Cheapest:
    """The cheapest machine on the grid meeting one TPOT target (``best`` is ``None`` when no
    machine on the grid meets it), and its one-step neighbours."""

    tpot_target_s: float
    best: Point | None
    steps: list[Step]
    at_floor: list[str]  # parameters at the grid's smallest value (the grid may go lower)


@dataclass(frozen=True)
class InverseResult:
    """Answers per TPOT target; ``ttft_target_s`` (with ``prompt_tokens``) applies to all."""

    params: list[str]
    grids: list[list[float]]
    currency: str
    grid_size: int
    evaluated: int
    results: list[Cheapest]
    points: list[Point]
    warnings: list[str]
    ttft_target_s: float | None = None
    prompt_tokens: int | None = None
    calibration_sha256: str | None = None
    # Machines ruled out by the TPOT floor without planning (#548).
    cut: int = 0


Idx = tuple[int, ...]


def _cuts_on() -> bool:
    """``LAMPORT_DESIGN_CUTS=0`` plans every machine the search reaches, for comparison."""
    return os.environ.get("LAMPORT_DESIGN_CUTS", "1") != "0"


def _formats(weight_format: str, kv_format: str, compute_format: str | None, *,
             expert_format: str | None, state_format: str | None,
             lora: Mapping[str, int] | None) -> str:  # fmt: skip
    base: dict[str, object] = {"weight_format": weight_format, "kv_format": kv_format,
                               "compute_format": compute_format}  # fmt: skip
    if expert_format is not None:
        base["expert_format"] = expert_format
    if state_format is not None:
        base["state_format"] = state_format
    if lora is not None:
        base["lora"] = dict(lora)
    return json.dumps(base)


def _tpot(p: Point) -> float:
    return math.inf if p.tpot_s is None else p.tpot_s


class _Inverse:
    """The grid, the planner oracle (memoised) and the cost-ordered search."""

    def __init__(self, config: Path, base_machine: dict[str, Any],
                 grid: Mapping[str, Sequence[float]], prices: Book, *, plan_json: str,
                 state_json: str, groups: Sequence[int], mode: str,
                 ttft: tuple[float, int] | None = None, workers: int = 1,
                 calibration: SizingCalibration | None = None,
                 draft: str | None = None) -> None:  # fmt: skip
        self.config, self.base, self.prices = config, base_machine, prices
        self.draft = draft
        self.plan_json, self.state_json, self.groups, self.mode = (
            plan_json,
            state_json,
            groups,
            mode,
        )
        self.params = list(grid)
        if not self.params:
            raise ValueError("give at least one parameter to vary")
        if isinstance(prices, SiliconBook):
            prices.check(base_machine)
        else:
            for param in prices.unit:
                value_of(base_machine, param)  # unknown parameters fail here
        self.devices = [i for i, p in enumerate(self.params) if self._check(p)]
        self.monotone = [i for i in range(len(self.params)) if i not in self.devices]
        self.grids = [sorted(set(map(float, grid[p]))) for p in self.params]
        if any(not g or g[0] <= 0 for g in self.grids):
            raise ValueError("every grid value must be > 0")
        self.ttft = ttft  # (target seconds, prompt tokens)
        self.calibration = calibration
        self.workers = max(1, workers)
        self.pool = ThreadPoolExecutor(self.workers) if self.workers > 1 else None
        self.memo: dict[Idx, Point] = {}
        self.warnings: set[str] = set()
        # Per machine: a lower bound on its best plan's TPOT, and the limit it was tightened to.
        self.floors: dict[Idx, tuple[float, float]] = {}
        self.cut: set[Idx] = set()
        # The floor is checked against every search on plain decoding (#365); a drafter's
        # speculative step is left to the planner.
        self.cuts = _cuts_on() and draft is None

    def _check(self, param: str) -> bool:
        """Validate a varied parameter; ``True`` for a device count."""
        field = param.rsplit(".", 1)[-1]
        if field == "devices":
            _level(self.base, param.split(".")[1])
            return True
        if field not in _MONOTONE and not param.startswith("peak."):
            raise ValueError(
                f"{param}: the inverse search varies capacities, bandwidths, peaks and device "
                "counts (more of each costs more and never slows the best plan)"
            )
        value = value_of(self.base, param)
        if isinstance(self.prices, SiliconBook):
            # Cost must grow along the axis (the search's exactness rests on it).
            if not self.prices.per_device(
                vary(self.base, param, value * 1.5)
            ) > self.prices.per_device(self.base):
                raise ValueError(f"{param} is varied but costs nothing in the silicon model")
        elif self.prices.unit.get(param, 0.0) <= 0.0:
            raise ValueError(f"{param} is varied but has no positive price in the price file")
        return False

    def machine(self, idx: Idx) -> dict[str, Any]:
        return self.machine_at(tuple(g[i] for g, i in zip(self.grids, idx, strict=True)))

    def machine_at(self, values: tuple[float, ...]) -> dict[str, Any]:
        """The machine with each parameter at the given value, on the grid or off it."""
        m = self.base
        for p, v in zip(self.params, values, strict=True):
            m = vary(m, p, v)
        return m

    def cost(self, idx: Idx) -> float:
        return machine_cost(self.machine(idx), self.prices)

    def le(self, a: Idx, b: Idx) -> bool:
        """``a`` is no larger than ``b`` on every monotone axis and equal on device counts."""
        return all(a[i] <= b[i] for i in self.monotone) and all(a[i] == b[i] for i in self.devices)

    def evaluate(self, idx: Idx) -> Point:
        if idx not in self.memo:
            self._record(idx, self._plan(idx))
        return self.memo[idx]

    def evaluate_many(self, idxs: Sequence[Idx]) -> None:
        """Plan every unplanned point, in parallel when there are workers (the Rust search
        releases the GIL); results are recorded in the given order."""
        todo = [i for i in dict.fromkeys(idxs) if i not in self.memo]
        if self.pool is not None and len(todo) > 1:
            pts = list(self.pool.map(self._plan, todo))
        else:
            pts = [self._plan(i) for i in todo]
        for i, pt in zip(todo, pts, strict=True):
            self._record(i, pt)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown()

    def _record(self, idx: Idx, pt: Point) -> None:
        self._check_monotone(idx, pt)
        self.memo[idx] = pt

    def _plan(self, idx: Idx) -> Point:
        """The best plan on one grid machine (no shared state: safe in a worker thread)."""
        return self.plan_at(tuple(g[i] for g, i in zip(self.grids, idx, strict=True)))

    def _model_at(self, m: dict[str, Any]) -> Any:
        cal = self.calibration
        return _core.CostModel.from_machine_json(str(self.config),
                                                 json.dumps(calibrate_machine(m, cal)),
                                                 cal.calib_json if cal else "{}",
                                                 self.draft)  # fmt: skip

    def valid_at(self, values: tuple[float, ...]) -> bool:
        """The machine file's rules hold at these values (e.g. tiers stay fastest first)."""
        try:
            self._model_at(self.machine_at(values))
        except ValueError:
            return False
        return True

    def plan_at(self, values: tuple[float, ...]) -> Point:
        """The best plan with each parameter at the given value, on the grid or off it (not
        memoised; no shared state: safe in a worker thread)."""
        m = self.machine_at(values)  # nominal: what is priced
        # A design rule the machine breaks disqualifies it as an answer; it is still planned, as
        # its TPOT is real and the pruning may use it.
        excluded = self.prices.excluded(m) if isinstance(self.prices, SiliconBook) else None
        cm = self._model_at(m)
        limit, prompt = self.ttft if self.ttft else (None, 0)
        r = json.loads(cm.search(self.plan_json, self.state_json, int(m["device_count"]),
                                 list(self.groups), self.mode, True, limit, prompt))  # fmt: skip
        best = r["best"]
        if best is None:
            pt = Point(values, machine_cost(m, self.prices), None, None, None, excluded=excluded)
        else:
            step, p = best["step"], best["plan"]
            bn: dict[str, int] = {}
            for lc in step["layers"]:
                bn[lc["bottleneck"]] = bn.get(lc["bottleneck"], 0) + 1
            split = {k: p[k] for k in ("tp", "dp", "pp", "expert_parallel", "groups_in_flight")}
            top = max(bn, key=lambda k: bn[k]) if bn else None
            pt = Point(values, machine_cost(m, self.prices), float(step["tpot"]), split, top,
                       best.get("ttft_s"), excluded)  # fmt: skip
        return pt

    def floor_at(self, idx: Idx, target: float) -> float:
        """A lower bound on the TPOT of every plan the search can return at ``idx``, without
        planning it (#548): per split the search tries, its roofline bound, tightened below
        ``target`` by the capacity-aware relaxation of its placement (the bound the search
        itself prunes by, #365), minimised over the splits. Infinite if no split fits even
        fractionally. A TTFT target only narrows the plans, so the bound holds with one."""
        got = self.floors.get(idx)
        # A floor tightened below a higher limit decides ``> target`` the same way.
        if got is not None and (got[0] > target or got[1] >= target):
            return got[0]
        m = self.machine(idx)
        cm = self._model_at(m)
        f = cm.tpot_floor(self.plan_json, self.state_json, int(m["device_count"]),
                          list(self.groups), [], [0], False, False, [], self.mode, target,
                          None)  # fmt: skip
        v = math.inf if f is None else float(f)
        self.floors[idx] = (v, target)
        return v

    def _ruled_out(self, idx: Idx, target: float) -> bool:
        """``idx`` misses ``target`` without planning: a machine at least as large misses it
        (planned, or by its floor), or its own floor does."""
        if any(_tpot(q) > target and self.le(idx, i) for i, q in self.memo.items()):
            return True
        if not self.cuts:
            return False
        if any(f > target and self.le(idx, i) for i, (f, _) in self.floors.items()):
            return True
        if idx in self.memo:
            return False
        if self.floor_at(idx, target) > target:
            self.cut.add(idx)
            return True
        return False

    def _check_monotone(self, idx: Idx, pt: Point) -> None:
        """The pruning rests on TPOT never growing with resources: check every comparable pair."""
        for other, q in self.memo.items():
            if self.le(other, idx):
                small, large = q, pt
            elif self.le(idx, other):
                small, large = pt, q
            else:
                continue
            if _tpot(large) > _tpot(small) * (1 + 1e-9):
                self.warnings.add(f"TPOT grew with resources: {large.values} is slower than "
                                  f"{small.values}, so the search may not be exact")  # fmt: skip

    def search(self, target: float) -> Idx | None:
        """The cheapest grid point meeting ``target``: cheapest first, skipping points below one
        known to miss it."""
        # The largest machine of each device count first: if it misses the target, every
        # machine with those device counts does, and none of them needs planning.
        tops = list(itertools.product(*(range(len(self.grids[i])) if i in self.devices
                                        else (len(self.grids[i]) - 1,)
                                        for i in range(len(self.params)))))  # fmt: skip
        self.evaluate_many(tops)
        if all(_tpot(self.memo[t]) > target for t in tops):
            return None
        start: Idx = (0,) * len(self.params)
        heap = [(self.cost(start), start)]
        seen = {start}
        while heap:
            # Pop the next cheapest points not already ruled out (up to one per worker), plan
            # them together, then accept the first in cost order that meets the target: every
            # cheaper point was popped before it and missed, so the answer is the same as one
            # at a time.
            batch: list[Idx] = []
            while heap and len(batch) < self.workers:
                _, idx = heapq.heappop(heap)
                for k in range(len(self.params)):
                    if idx[k] + 1 < len(self.grids[k]):
                        nb = (*idx[:k], idx[k] + 1, *idx[k + 1 :])
                        if nb not in seen:
                            seen.add(nb)
                            heapq.heappush(heap, (self.cost(nb), nb))
                if not self._ruled_out(idx, target):
                    batch.append(idx)
            self.evaluate_many(batch)
            for idx in batch:
                if _tpot(self.memo[idx]) <= target and self.memo[idx].excluded is None:
                    return idx
        return None

    def explain(self, target: float, found: Idx) -> Cheapest:
        """The best point with each parameter moved one grid value down and up."""
        best = self.evaluate(found)
        self.evaluate_many([(*found[:k], found[k] + d, *found[k + 1 :])
                            for k in range(len(self.params)) for d in (-1, 1)
                            if 0 <= found[k] + d < len(self.grids[k])])  # fmt: skip
        steps = []
        for k, param in enumerate(self.params):
            for d, name in ((-1, "down"), (1, "up")):
                j = found[k] + d
                if not 0 <= j < len(self.grids[k]):
                    continue
                q = self.evaluate((*found[:k], j, *found[k + 1 :]))
                steps.append(Step(param, name, self.grids[k][j], q.tpot_s, q.cost - best.cost,
                                  name == "down" and _tpot(q) > target))  # fmt: skip
        floor = [p for k, p in enumerate(self.params) if found[k] == 0]
        return Cheapest(target, best, steps, floor)


@dataclass(frozen=True)
class _Setup:
    config: Path
    plan_json: str
    state_json: str
    ttft: tuple[float, int] | None
    workers: int
    base: dict[str, Any]
    draft: str | None = None


def _setup(model: str | Path, machine_path: str | Path, *, concurrency: int, context: float,
           weight_format: str, kv_format: str, compute_format: str | None,
           expert_format: str | None, state_format: str | None,
           lora: Mapping[str, int] | None, ttft_target_s: float | None,
           prompt_tokens: int | None, workers: int | None,
           speculative: Speculative | None = None) -> _Setup:  # fmt: skip
    config = Path(model) / "config.json" if Path(model).is_dir() else Path(model)
    plan_json = _formats(weight_format, kv_format, compute_format, expert_format=expert_format,
                         state_format=state_format, lora=lora)  # fmt: skip
    state = json.dumps(_state(concurrency, context, speculative))
    ttft = None
    if ttft_target_s is not None:
        prompt = max(1, round(context)) if prompt_tokens is None else int(prompt_tokens)
        if not (ttft_target_s > 0 and prompt >= 1):
            raise ValueError("the TTFT target must be > 0 and the prompt >= 1 token")
        ttft = (float(ttft_target_s), prompt)
    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    return _Setup(
        config,
        plan_json,
        state,
        ttft,
        workers,
        machine.load(machine_path).data,
        _draft(speculative),
    )


def _inverse(st: _Setup, grid: Mapping[str, Sequence[float]], prices: Book, *,
             groups: Sequence[int], mode: str,
             cal: SizingCalibration | None) -> _Inverse:  # fmt: skip
    return _Inverse(st.config, st.base, grid, prices, plan_json=st.plan_json,
                    state_json=st.state_json, groups=groups, mode=mode, ttft=st.ttft,
                    workers=st.workers, calibration=cal, draft=st.draft)  # fmt: skip


def _answers(inv: _Inverse, targets: Sequence[float]) -> list[Cheapest]:
    results = []
    for target in sorted(set(map(float, targets)), reverse=True):
        found = inv.search(target)
        results.append(Cheapest(target, None, [], []) if found is None
                       else inv.explain(target, found))  # fmt: skip
    return results


def _result(inv: _Inverse, prices: Book, st: _Setup, results: list[Cheapest],
            cal: SizingCalibration | None) -> InverseResult:  # fmt: skip
    return InverseResult(
        inv.params,
        inv.grids,
        prices.currency,
        math.prod(len(g) for g in inv.grids),
        len(inv.memo),
        results,
        list(inv.memo.values()),
        sorted(inv.warnings),
        None if st.ttft is None else st.ttft[0],
        None if st.ttft is None else st.ttft[1],
        None if cal is None else cal.sha256,
        len(inv.cut - inv.memo.keys()),
    )


def cheapest(
    model: str | Path,
    machine_path: str | Path,
    grid: Mapping[str, Sequence[float]],
    prices: Book,
    tpot_targets_s: Sequence[float],
    *,
    concurrency: int,
    context: float,
    weight_format: str = "bf16",
    kv_format: str = "bf16",
    compute_format: str | None = None,
    expert_format: str | None = None,
    state_format: str | None = None,
    lora: Mapping[str, int] | None = None,
    groups: Sequence[int] = (1,),
    mode: str = "hal",
    ttft_target_s: float | None = None,
    prompt_tokens: int | None = None,
    workers: int | None = None,
    speculative: Speculative | None = None,
    calibration: str | Path | None = None,
    calibration_bound: Bound = "value",
) -> InverseResult:
    """The cheapest machine on ``grid`` (every combination of the given values) whose best plan
    meets each TPOT target, exactly. With ``ttft_target_s``, the plan must also bring one
    ``prompt_tokens``-token request (default: the context) to its first token within it, alone
    (unloaded TTFT); each split is then judged on its TPOT-optimal placement.

    Machines are visited cheapest first. The best plan's TPOT only improves as a capacity,
    bandwidth or peak grows, so a machine below one already found too slow (equal on any
    ``level.*.devices``, where more devices aren't assumed to help) is skipped without planning,
    and the first machine that meets the target is the cheapest on the grid. Every varied
    parameter except a device count must be priced, so cost grows along every axis. The
    assumption is checked on every comparable pair of planned machines (``warnings``).

    ``calibration`` (a ``lamport calibrate fit`` file for this machine) plans every machine on the
    calibrated model (:class:`SizingCalibration`); prices stay on the nominal figures.
    ``calibration_bound`` uses the pessimistic or optimistic ends of its 95% intervals
    (:func:`load_calibration`).

    ``workers`` machines are planned at a time (default: up to 8, one per CPU); the answer is
    the same for any number, and more workers may plan a few more machines."""
    st = _setup(model, machine_path, concurrency=concurrency, context=context,
                weight_format=weight_format, kv_format=kv_format, compute_format=compute_format,
                expert_format=expert_format, state_format=state_format, lora=lora,
                ttft_target_s=ttft_target_s, prompt_tokens=prompt_tokens,
                workers=workers, speculative=speculative)  # fmt: skip
    cal = (None if calibration is None
           else load_calibration(calibration, st.base, calibration_bound))  # fmt: skip
    inv = _inverse(st, grid, prices, groups=groups, mode=mode, cal=cal)
    try:
        results = _answers(inv, tpot_targets_s)
    finally:
        inv.close()
    return _result(inv, prices, st, results, cal)


# --- Sizing at a confidence level -------------------------------------------------------------


@dataclass(frozen=True)
class ConfidentAnswer:
    """One TPOT target: the cheapest machine on the calibration's estimates, the cheapest whose
    plan meets the target at the confidence bound (``robust``; its plan and TPOT are those at
    the bound), the cost premium of the confidence (``robust.cost / estimate.cost - 1``), and
    the estimate's machine's TPOT at the bound (``estimate_at_bound_s``; ``None``: no plan).

    ``lower`` is the cheapest machine meeting the target at the fast-side bound: with the same
    confidence, no machine on the grid cheaper than it meets the target (``None``: none on the
    grid does). ``certified``: it costs the same as ``robust``, so with confidence at least
    ``ConfidentResult.joint`` the robust machine is the cheapest on the grid that meets the
    target."""

    tpot_target_s: float
    estimate: Point | None
    robust: Point | None
    premium: float | None
    estimate_at_bound_s: float | None
    lower: Point | None = None
    certified: bool = False


@dataclass(frozen=True)
class ConfidentResult:
    """:func:`cheapest_with_confidence`: answers on the estimates (``estimate``), at the slow-side
    confidence bound (``robust``) and at the fast-side one (``lower``), compared per target in
    ``answers``. Each bound holds with confidence ``bound.confidence``; both at once (the
    certificate) with ``joint`` = 2 x confidence - 1, by Bonferroni."""

    bound: ConfidenceBound
    estimate: InverseResult
    robust: InverseResult
    answers: list[ConfidentAnswer]
    warnings: list[str]
    lower: InverseResult | None = None
    joint: float | None = None


def _check_calibration_monotone(slow: _Inverse, fast: _Inverse, what: str) -> list[str]:
    """The confidence statements rest on TPOT never shrinking towards the slow side: check every
    machine planned on both calibrations."""
    out = []
    for idx in sorted(slow.memo.keys() & fast.memo.keys()):
        a, b = fast.memo[idx], slow.memo[idx]
        if _tpot(b) < _tpot(a) * (1 - 1e-9):
            out.append(f"{a.values}: faster {what}, so the confidence statement may not "
                       "hold")  # fmt: skip
    return out


def cheapest_with_confidence(
    model: str | Path,
    machine_path: str | Path,
    grid: Mapping[str, Sequence[float]],
    prices: Book,
    tpot_targets_s: Sequence[float],
    *,
    calibration: str | Path,
    confidence: float,
    concurrency: int,
    context: float,
    weight_format: str = "bf16",
    kv_format: str = "bf16",
    compute_format: str | None = None,
    expert_format: str | None = None,
    state_format: str | None = None,
    lora: Mapping[str, int] | None = None,
    groups: Sequence[int] = (1,),
    mode: str = "hal",
    ttft_target_s: float | None = None,
    prompt_tokens: int | None = None,
    workers: int | None = None,
    speculative: Speculative | None = None,
) -> ConfidentResult:
    """The cheapest machine on ``grid`` whose best plan meets each TPOT target with confidence
    at least ``confidence`` over the calibration's fitted values (:func:`load_confidence`), next
    to the cheapest on the estimates, and the premium the confidence costs. The robust answer's
    plan is the one to deploy.

    A third search at the fast-side bound gives a lower bound on the cost: with the same
    confidence, every cheaper machine on the grid misses the target, because its best plan
    misses it even with every fitted value at its fast end. When the two costs agree the
    answer is certified as the cheapest on the grid. All three searches are exact on the grid
    (:func:`cheapest`)."""
    st = _setup(model, machine_path, concurrency=concurrency, context=context,
                weight_format=weight_format, kv_format=kv_format, compute_format=compute_format,
                expert_format=expert_format, state_format=state_format, lora=lora,
                ttft_target_s=ttft_target_s, prompt_tokens=prompt_tokens,
                workers=workers, speculative=speculative)  # fmt: skip
    est_cal = load_calibration(calibration, st.base)
    rob_cal, bound = load_confidence(calibration, st.base, confidence)
    low_cal, _ = load_confidence(calibration, st.base, confidence, "fast")
    est = _inverse(st, grid, prices, groups=groups, mode=mode, cal=est_cal)
    rob = _inverse(st, grid, prices, groups=groups, mode=mode, cal=rob_cal)
    low = _inverse(st, grid, prices, groups=groups, mode=mode, cal=low_cal)
    try:
        est_res, rob_res = _answers(est, tpot_targets_s), _answers(rob, tpot_targets_s)
        low_res = _answers(low, tpot_targets_s)
        answers = []
        for e, r, lw in zip(est_res, rob_res, low_res, strict=True):
            at_bound = None
            if e.best is not None:
                idx = tuple(g.index(v) for g, v in zip(est.grids, e.best.values, strict=True))
                at_bound = rob.evaluate(idx).tpot_s
            premium = (None if e.best is None or r.best is None or e.best.cost <= 0
                       else r.best.cost / e.best.cost - 1.0)  # fmt: skip
            certified = (r.best is not None and lw.best is not None
                         and math.isclose(lw.best.cost, r.best.cost, rel_tol=1e-12))  # fmt: skip
            answers.append(ConfidentAnswer(e.tpot_target_s, e.best, r.best, premium, at_bound,
                                           lw.best, certified))  # fmt: skip
    finally:
        for inv in (est, rob, low):
            inv.close()
    warnings = (_check_calibration_monotone(rob, est, "at the slow-side bound than at the estimate")
                + _check_calibration_monotone(est, low, "at the estimate than at the fast-side "
                                              "bound"))  # fmt: skip
    warnings = sorted(set(warnings) | est.warnings | rob.warnings | low.warnings)
    return ConfidentResult(bound, _result(est, prices, st, est_res, est_cal),
                           _result(rob, prices, st, rob_res, rob_cal), answers, warnings,
                           _result(low, prices, st, low_res, low_cal),
                           max(0.0, 2.0 * confidence - 1.0))  # fmt: skip


# --- The exact cost/TPOT frontier -------------------------------------------------------------


@dataclass(frozen=True)
class FrontierPoint:
    """One machine on the frontier. ``per_ms``: the extra cost per millisecond of TPOT saved
    over the previous (cheaper, slower) point. With a bracket, the machine's TPOT at the slow
    and fast ends of the calibration's intervals, and the ends at which another grid machine
    dominates it (``fragile``; empty: on the frontier at the estimate and both ends)."""

    point: Point
    per_ms: float | None
    pessimistic_tpot_s: float | None = None
    optimistic_tpot_s: float | None = None
    fragile: tuple[str, ...] = ()


@dataclass(frozen=True)
class FrontierResult:
    """:func:`frontier`: the Pareto-optimal machines on the grid, cheapest (slowest) first."""

    params: list[str]
    grids: list[list[float]]
    currency: str
    grid_size: int
    evaluated: int
    points: list[FrontierPoint]
    warnings: list[str]
    ttft_target_s: float | None = None
    prompt_tokens: int | None = None
    calibration_sha256: str | None = None
    bracket: bool = False
    # Machines ruled out by the TPOT floor without planning (#548).
    cut: int = 0


def _staircase(inv: _Inverse) -> list[Point]:
    """Every Pareto-optimal (cost, TPOT) on the grid, by repeated exact searches each asking
    for a strictly lower TPOT than the last answer (they share the planned machines)."""
    pts: list[Point] = []
    target = sys.float_info.max
    while (found := inv.search(target)) is not None:
        p = inv.memo[found]
        if pts and math.isclose(pts[-1].cost, p.cost, rel_tol=1e-12):
            pts.pop()  # same cost, faster: the earlier answer is dominated
        pts.append(p)
        target = math.nextafter(_tpot(p), 0.0)
    return pts


def _dominated(cost: float, tpot: float, front: Sequence[Point]) -> bool:
    """Some point with a plan is as cheap and as fast, one of them strictly (a machine with no
    plan, ``tpot`` infinite, is dominated by any point with a plan that is as cheap)."""
    return any(q.tpot_s is not None and q.cost <= cost and q.tpot_s <= tpot
               and (q.cost < cost or q.tpot_s < tpot) for q in front)  # fmt: skip


def frontier(
    model: str | Path,
    machine_path: str | Path,
    grid: Mapping[str, Sequence[float]],
    prices: Book,
    *,
    concurrency: int,
    context: float,
    weight_format: str = "bf16",
    kv_format: str = "bf16",
    compute_format: str | None = None,
    expert_format: str | None = None,
    state_format: str | None = None,
    lora: Mapping[str, int] | None = None,
    groups: Sequence[int] = (1,),
    mode: str = "hal",
    ttft_target_s: float | None = None,
    prompt_tokens: int | None = None,
    workers: int | None = None,
    speculative: Speculative | None = None,
    calibration: str | Path | None = None,
    bracket: bool = False,
) -> FrontierResult:
    """The exact cost/TPOT frontier on ``grid``: every machine no other machine on the grid
    matches or beats on both cost and its best plan's TPOT (one machine per such pair), from
    the cheapest machine with any plan to the fastest. Each comes from the exact search of
    :func:`cheapest` asking for a strictly lower TPOT than the previous, so the frontier is
    exact on the grid under the model, with the same monotonicity check.

    With ``bracket`` (needs ``calibration``) the frontier is also found at the slow and fast
    ends of the calibration's 95% intervals, and a point is ``fragile`` at an end where another
    machine dominates it there. The ends move every fitted value together, so this checks the
    two corners, not every combination."""
    if bracket and calibration is None:
        raise ValueError("a bracketed frontier needs a calibration")
    st = _setup(model, machine_path, concurrency=concurrency, context=context,
                weight_format=weight_format, kv_format=kv_format, compute_format=compute_format,
                expert_format=expert_format, state_format=state_format, lora=lora,
                ttft_target_s=ttft_target_s, prompt_tokens=prompt_tokens,
                workers=workers, speculative=speculative)  # fmt: skip
    bounds: tuple[Bound, ...] = ("value", "pessimistic", "optimistic") if bracket else ("value",)
    invs: dict[Bound, _Inverse] = {}
    for b in bounds:
        cal = None if calibration is None else load_calibration(calibration, st.base, b)
        invs[b] = _inverse(st, grid, prices, groups=groups, mode=mode, cal=cal)
    try:
        fronts = {b: _staircase(inv) for b, inv in invs.items()}
        est = invs["value"]
        points: list[FrontierPoint] = []
        for i, p in enumerate(fronts["value"]):
            prev = fronts["value"][i - 1] if i else None
            per_ms = (None if prev is None
                      else (p.cost - prev.cost) / ((_tpot(prev) - _tpot(p)) * 1e3))  # fmt: skip
            if not bracket:
                points.append(FrontierPoint(p, per_ms))
                continue
            idx = tuple(g.index(v) for g, v in zip(est.grids, p.values, strict=True))
            at = {b: invs[b].evaluate(idx) for b in ("pessimistic", "optimistic")}
            fragile = tuple(b for b in ("pessimistic", "optimistic")
                            if _dominated(p.cost, _tpot(at[b]), fronts[b]))  # fmt: skip
            points.append(FrontierPoint(p, per_ms, at["pessimistic"].tpot_s,
                                        at["optimistic"].tpot_s, fragile))  # fmt: skip
    finally:
        for inv in invs.values():
            inv.close()
    est = invs["value"]
    warnings = set().union(*(inv.warnings for inv in invs.values()))
    return FrontierResult(
        est.params,
        est.grids,
        prices.currency,
        math.prod(len(g) for g in est.grids),
        sum(len(inv.memo) for inv in invs.values()),
        points,
        sorted(warnings),
        None if st.ttft is None else st.ttft[0],
        None if st.ttft is None else st.ttft[1],
        None if est.calibration is None else est.calibration.sha256,
        bracket,
        sum(len(inv.cut - inv.memo.keys()) for inv in invs.values()),
    )


# --- Necessary resource floors ----------------------------------------------------------------


@dataclass(frozen=True)
class Floor:
    """A necessary minimum of one varied parameter for one target. With every other parameter
    at its largest grid value (each combination of device counts tried), the best plan misses
    the target at ``above`` and meets it at ``meets``. The best plan's TPOT only improves as a
    parameter grows, so any machine whose other parameters are within the grid's ranges, on the
    grid or between its values, needs more than ``above``.

    ``above`` is ``None`` when the target is met even at the search's lowest value (``meets``):
    ``low_ratio`` times the largest, or the least value the machine file allows (a tier must
    stay faster than the next), whichever is higher. No floor was found above it. Both are
    ``None`` when the target is missed even at the grid's largest value of every parameter."""

    param: str
    above: float | None
    meets: float | None
    own: float | None = None  # slack only: the machine's own value of the parameter


@dataclass(frozen=True)
class FloorResult:
    """:func:`floors` for one TPOT target. ``confidence``: the floors were found with every
    fitted value at its fast-side bound, so they hold with at least that confidence.

    ``slack`` (when a machine is given for the target): the same search with every other
    parameter held at that machine's values instead of the grid's maxima. Each parameter of
    that machine could shrink to just above ``above``, off the grid, and still meet the
    target; ``meets`` equal to the machine's own value means it can't shrink at all."""

    tpot_target_s: float
    floors: list[Floor]
    planned: int
    warnings: list[str]
    calibration_sha256: str | None = None
    confidence: float | None = None
    machine: tuple[float, ...] | None = None
    slack: list[Floor] = dataclasses.field(default_factory=list)


class _FloorSearch:
    """Parallel k-section on one parameter with the others at their grid maxima."""

    def __init__(self, inv: _Inverse, target: float, rel_tol: float) -> None:
        self.inv, self.target, self.rel_tol = inv, target, rel_tol
        self.planned = 0
        self.warnings: set[str] = set()

    def meets(self, values: Sequence[tuple[float, ...]]) -> list[bool]:
        pool = self.inv.pool
        pts = (list(pool.map(self.inv.plan_at, values)) if pool is not None and len(values) > 1
               else [self.inv.plan_at(v) for v in values])  # fmt: skip
        self.planned += len(values)
        return [_tpot(p) <= self.target for p in pts]

    def lowest_valid(self, at: Callable[[float], tuple[float, ...]], lo: float,
                     hi: float) -> float:  # fmt: skip
        """``lo``, or the least value above it the machine file allows (``hi`` is allowed: it
        is on the grid). The rules that bind below a grid value (a tier's bandwidth must stay
        above the next tier's) hold from some value up, so a bisection finds it."""
        if self.inv.valid_at(at(lo)):
            return lo
        while hi / lo > 1.0 + self.rel_tol / 10:
            mid = math.sqrt(lo * hi)
            lo, hi = (lo, mid) if self.inv.valid_at(at(mid)) else (mid, hi)
        return hi

    def threshold(self, at: Callable[[float], tuple[float, ...]], lo: float,
                  hi: float) -> tuple[float, float]:  # fmt: skip
        """``(miss, meet)`` within ``rel_tol``, given a miss at ``lo`` and a meet at ``hi``."""
        w = self.inv.workers
        while hi / lo > 1.0 + self.rel_tol:
            r = (hi / lo) ** (1.0 / (w + 1))
            xs = [lo * r**j for j in range(1, w + 1)]
            ok = self.meets([at(x) for x in xs])
            first = next((j for j, o in enumerate(ok) if o), None)
            if first is not None and not all(ok[first:]):
                self.warnings.add(f"TPOT grew with a resource near {xs[first]:.4g}, so the floor "
                                  "may not be exact")  # fmt: skip
            if first is None:
                lo = xs[-1]
            else:
                if first > 0:
                    lo = xs[first - 1]
                hi = xs[first]
        return lo, hi

    def floor(self, k: int, low_ratio: float, around: tuple[float, ...] | None = None) -> Floor:
        """Others at the grid maxima (every device-count combination), or at ``around``."""
        inv = self.inv
        param = inv.params[k]
        top = inv.grids[k][-1] if around is None else around[k]
        if around is None:
            combos = list(itertools.product(*(range(len(inv.grids[i])) for i in inv.devices)))
        else:
            combos = [tuple(inv.grids[i].index(around[i]) for i in inv.devices)]
        best: tuple[float | None, float | None] = (None, None)
        for combo in combos:
            dev = dict(zip(inv.devices, combo, strict=True))

            def at(x: float, dev: dict[int, int] = dev) -> tuple[float, ...]:
                if around is not None:
                    return tuple(x if i == k else v for i, v in enumerate(around))
                return tuple(x if i == k else inv.grids[i][dev[i]] if i in dev else g[-1]
                             for i, g in enumerate(inv.grids))  # fmt: skip

            upper = top if best[1] is None else best[1]
            low = self.lowest_valid(at, top * low_ratio, top)
            hit_top, hit_low = self.meets([at(upper), at(low)])
            if not hit_top:
                continue  # this combination's threshold is above the best so far
            if hit_low:
                return Floor(param, None, low, None if around is None else top)
            best = self.threshold(at, low, upper)
        return Floor(param, *best, None if around is None else top)


def floors(
    model: str | Path,
    machine_path: str | Path,
    grid: Mapping[str, Sequence[float]],
    prices: Book,
    tpot_targets_s: Sequence[float],
    *,
    concurrency: int,
    context: float,
    weight_format: str = "bf16",
    kv_format: str = "bf16",
    compute_format: str | None = None,
    expert_format: str | None = None,
    state_format: str | None = None,
    lora: Mapping[str, int] | None = None,
    groups: Sequence[int] = (1,),
    mode: str = "hal",
    ttft_target_s: float | None = None,
    prompt_tokens: int | None = None,
    workers: int | None = None,
    speculative: Speculative | None = None,
    calibration: str | Path | None = None,
    confidence: float | None = None,
    rel_tol: float = 1e-3,
    low_ratio: float = 1e-4,
    machines: Mapping[float, tuple[float, ...]] | None = None,
) -> list[FloorResult]:
    """Per TPOT target, a necessary minimum of every varied capacity, bandwidth and peak
    (:class:`Floor`), found to ``rel_tol`` by a parallel k-section between ``low_ratio`` times
    the grid's largest value and that value, with the other parameters at their maxima. Device
    counts aren't assumed monotone; every combination is tried, and the smallest floor kept.

    With ``calibration``, on the calibrated model; with ``confidence`` too, with every fitted
    value at its fast-side bound (:func:`load_confidence`), so each floor holds with at least
    that confidence. The monotonicity the floors rest on is checked within each search.

    ``machines`` maps a target to grid values (e.g. its cheapest answer) to report each
    parameter's slack at that machine (:class:`FloorResult`)."""
    if not (0 < rel_tol < 1 and 0 < low_ratio < 1):
        raise ValueError("rel_tol and low_ratio must be in (0, 1)")
    if confidence is not None and calibration is None:
        raise ValueError("a confidence level needs a calibration")
    st = _setup(model, machine_path, concurrency=concurrency, context=context,
                weight_format=weight_format, kv_format=kv_format, compute_format=compute_format,
                expert_format=expert_format, state_format=state_format, lora=lora,
                ttft_target_s=ttft_target_s, prompt_tokens=prompt_tokens,
                workers=workers, speculative=speculative)  # fmt: skip
    cal = None
    if calibration is not None:
        cal = (load_calibration(calibration, st.base) if confidence is None
               else load_confidence(calibration, st.base, confidence, "fast")[0])  # fmt: skip
    inv = _inverse(st, grid, prices, groups=groups, mode=mode, cal=cal)
    out = []
    try:
        for target in sorted(set(map(float, tpot_targets_s)), reverse=True):
            fs = _FloorSearch(inv, target, rel_tol)
            found = [fs.floor(k, low_ratio) for k in inv.monotone]
            around = None if machines is None else machines.get(target)
            slack = [] if around is None else [fs.floor(k, low_ratio, tuple(map(float, around)))
                                               for k in inv.monotone]  # fmt: skip
            out.append(FloorResult(target, found, fs.planned, sorted(fs.warnings),
                                   None if cal is None else cal.sha256, confidence,
                                   None if around is None else tuple(around), slack))  # fmt: skip
    finally:
        inv.close()
    return out
