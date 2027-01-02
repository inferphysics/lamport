"""Public calibration: fit a machine's calibration to published end-to-end measurements.

``lamport calibrate fit`` needs micro-benchmarks run on the hardware. Most people sizing a
deployment have none, but vendors, open benchmarks and engine projects publish end-to-end
results: inter-token latency at a stated concurrency, or the end-to-end latency of a fixed batch.
This module fits the few machine parameters the uncalibrated model gets wrong to such a corpus,
through the same cost model ``lamport plan`` uses, and writes an ordinary ``calib-v1`` file.

What is fitted, per machine (each optional, by what the data can identify):

- ``bw``: the achieved fraction of the fast tier's datasheet read bandwidth;
- ``hop``: the latency of one hop at the machine's fabric level (collective latency);
- ``c0``: host time per step (scheduler, sampling, launch);
- ``layer``: overhead per layer (kernel launches, synchronisation);
- ``decode`` / ``prefill``: compute efficiency of decode and prefill.

Estimation is maximum a posteriori on log-ratio residuals ``ln(predicted / published)``, with a
weak log-normal prior centred on each uncalibrated default (so a parameter the data says nothing
about stays at its default rather than drifting). Intervals are 95% Wald intervals from a
cluster-robust (by source) sandwich covariance, so several rows from one page count as one
witness. Held-out accuracy is leave-one-source-out: each source is predicted by a fit that never
saw it.

How each published metric is predicted (documented in ``docs/design/public-calibration.md``):

- ``itl`` / ``tpot`` at concurrency ``C`` under continuous batching: a decode step of ``C``
  requests at the mean decode context ``isl + osl/2``. A mean also carries the prefill work of the
  other requests, spread over the steps (``(C-1)·isl/osl`` prompt tokens per step, the fluid
  limit of chunked prefill); a median does not, since most steps carry no prefill.
- ``throughput`` (output tokens/s, total) at concurrency ``C``: ``C`` over the mean step above.
- ``e2e`` of a static batch ``B``: one prefill of ``B·isl`` tokens, then ``osl - 1`` decode steps
  whose context grows from ``isl``; the sum is Simpson's rule over the decode steps.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from lamport import _core, detect, machine, tdist

Metric = Literal["itl", "tpot", "throughput", "e2e", "ttft"]
METRICS: tuple[str, ...] = ("itl", "tpot", "throughput", "e2e", "ttft")
PARAMS: tuple[str, ...] = ("bw", "hop", "c0", "layer", "decode", "prefill", "t0", "slot", "active")
# Expert dispatch per MoE layer (#358), zero unless fitted or fixed: per routed-expert slot on the
# device ("slot") and per active expert ("active"). Their fit starts from 1 us, the order of the
# per-slot cost tt-metal reports for its dynamic-count sparse_matmul (tt-metal#55553).
EXPERT_DISPATCH_START_S = 1e-6
DECODE_PARAMS: tuple[str, ...] = ("bw", "hop", "c0")  # stage 1: from TPOT
PREFILL_PARAMS: tuple[str, ...] = ("prefill", "t0")  # stage 2: from TTFT, decode held
JOINT_PARAMS: tuple[str, ...] = ("bw", "hop", "c0", "prefill", "t0")  # joint TPOT + TTFT fit
# Assumed canonical Zipf's law (alpha = 1.0, confidence: assumed) for MoE expert activation skew
# in public benchmarks on native-precision MoE kernels. Serving studies document skewed/Zipfian
# expert loads (MoE-Infinity, arXiv:2401.14361; Pre-gated MoE, arXiv:2308.12066; Lina, USENIX ATC
# 2023), though InferenceMAX uses synthetic random-token prompts whose exact expert histogram has
# not been published. Scoped to machines with native hardware compute for the expert format
# (excluding software-dequantised MXFP4 on Hopper/CDNA3 where unpack/padding masks skew).
MOE_ZIPF_EXPONENT: float = 1.0
_UNSCALED_FORMATS: dict[str, str] = {
    "nvfp4": "fp4",
    "mxfp4": "fp4",
    "mxfp8": "fp8",
    "mxint8": "int8",
    "mxint4": "int4",
}
_LAYER_ENGINES: frozenset[str] = frozenset({"vllm", "trtllm"})


@functools.lru_cache(maxsize=64)
def _zipf_expert_popularity(experts: int, top_k: int, exponent: float) -> tuple[float, ...]:
    """Water-filled Zipf expert selection probabilities summing to ``top_k``, each in (0, 1]."""
    weights = np.array([(i + 1) ** (-exponent) for i in range(experts)], dtype=float)
    lo, hi = 0.0, float(top_k) / float(weights.min())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(np.minimum(1.0, mid * weights).sum()) < top_k:
            lo = mid
        else:
            hi = mid
    probs = np.minimum(1.0, 0.5 * (lo + hi) * weights)
    uncapped = probs < 1.0
    if np.any(uncapped):
        rem = float(top_k) - float(probs[~uncapped].sum())
        probs[uncapped] *= rem / float(probs[uncapped].sum())
    probs = np.minimum(1.0, probs)
    return tuple(float(v) for v in probs)


@functools.lru_cache(maxsize=64)
def default_expert_popularity(
    root: Path, model: str, exponent: float = MOE_ZIPF_EXPONENT
) -> tuple[float, ...] | None:
    """Default Zipfian expert popularity for MoE models read from ``models/<model>/config.json``."""
    cfg_path = root / "models" / model / "config.json"
    if not cfg_path.is_file():
        return None
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = raw.get("text_config", raw)
    experts = tc.get("num_local_experts") or tc.get("n_routed_experts") or tc.get("num_experts")
    top_k = tc.get("num_experts_per_tok") or tc.get("top_k_experts") or tc.get("experts_per_token")
    if not experts or not top_k or int(experts) <= 1 or int(top_k) >= int(experts):
        return None
    return _zipf_expert_popularity(int(experts), int(top_k), exponent)


def _has_native_expert_compute(base: Mapping[str, Any], p: Point) -> bool:
    """True when the machine's ``peak_flops_per_s`` natively supports the expert format (or its
    unscaled hardware format), i.e., expert GEMMs do not require software dequantisation."""
    peaks = base.get("device", {}).get("compute", {}).get("peak_flops_per_s", {})
    fmt = p.expert_format or p.weight_format
    return fmt in peaks or _UNSCALED_FORMATS.get(fmt, fmt) in peaks


def expert_popularity(root: Path, base: Mapping[str, Any], p: Point) -> tuple[float, ...] | None:
    """The model's expert popularity when the machine computes the expert format natively."""
    if not _has_native_expert_compute(base, p):
        return None
    return default_expert_popularity(root, p.model)


# Engine token budget per step for chunked prefill (vLLM's default max-num-batched-tokens for
# online serving); a TTFT is the sum of the steps that prefill its prompt in chunks of it.
PREFILL_CHUNK = 8192
DEFAULT_T0_S = 0.01  # per-request serving overhead in a published TTFT (starting value)
# TTFT is fitted where it is prefill compute plus serving overhead; higher concurrency adds
# queueing, which ``lamport pd`` simulates itself.
TTFT_MAX_CONCURRENCY = 16


def prefill_point(p: Point) -> bool:
    """A TTFT point the prefill stage fits: low enough concurrency that queueing is small."""
    return p.metric == "ttft" and p.concurrency <= TTFT_MAX_CONCURRENCY


# Uncalibrated defaults (the model's own) and the prior's spread: one sigma is a factor of
# PRIOR_FACTOR either way. Wide enough that ten agreeing points overrule it.
DEFAULT_C0_S = 5e-4
DEFAULT_C1_S = 5e-6
DEFAULT_LAYER_S = 5e-6
PRIOR_FACTOR = 3.0
# Bounds, as multiples of the starting value (bw and efficiencies are also capped at 1).
_LOW, _HIGH = 1e-3, 1e3


@dataclass(frozen=True)
class Source:
    """Where a measurement was published."""

    url: str
    kind: str  # primary-vendor | open-benchmark | engine-project | third-party | academic
    date: str
    evidence: str  # raw-file | page | snippet


@dataclass(frozen=True)
class Point:
    """One published measurement and the configuration it was taken at."""

    id: str
    source: Source
    engine: str
    model: str  # directory under models/
    machine: str  # file stem under machines/
    tp: int
    metric: Metric
    statistic: str  # mean | median
    value: float  # seconds for itl/tpot/e2e; tokens/s for throughput
    concurrency: int
    isl: int
    osl: int
    dp: int = 1
    pp: int = 1
    expert_parallel: bool = False
    weight_format: str = "bf16"
    kv_format: str = "bf16"
    expert_format: str | None = None
    engine_version: str = ""
    # All requests start together and none follows (a benchmark whose prompt count is at most
    # its concurrency): no prompt arrives while the batch decodes.
    single_batch: bool = False
    notes: str = ""


def _req(d: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise ValueError(f"{where}: missing {key!r}")
    return d[key]


_POINT_KEYS = {
    "id", "source", "engine", "engine_version", "model", "machine", "tp", "pp", "dp",
    "expert_parallel", "weight_format", "kv_format", "expert_format", "metric", "statistic",
    "value", "unit", "concurrency", "isl", "osl", "single_batch", "notes",
}  # fmt: skip
_UNITS = {"ms": 1e-3, "s": 1.0, "tok/s": 1.0}


def load_corpus(path: str | Path) -> list[Point]:
    """Read a corpus file (YAML: ``points:`` list), strictly: unknown keys are refused."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("points"), list):
        raise ValueError(f"{path}: expected a mapping with a 'points' list")
    out: list[Point] = []
    seen: set[str] = set()
    for i, d in enumerate(raw["points"]):
        where = f"{path}: points[{i}]"
        if not isinstance(d, dict):
            raise ValueError(f"{where}: not a mapping")
        extra = set(d) - _POINT_KEYS
        if extra:
            raise ValueError(f"{where}: unknown keys {sorted(extra)}")
        pid = str(_req(d, "id", where))
        if pid in seen:
            raise ValueError(f"{where}: duplicate id {pid!r}")
        seen.add(pid)
        metric = str(_req(d, "metric", where))
        if metric not in METRICS:
            raise ValueError(f"{where}: metric must be one of {METRICS}")
        unit = str(_req(d, "unit", where))
        if unit not in _UNITS or (metric == "throughput") != (unit == "tok/s"):
            raise ValueError(f"{where}: unit {unit!r} does not fit metric {metric!r}")
        statistic = str(d.get("statistic", "mean"))
        if statistic not in ("mean", "median"):
            raise ValueError(f"{where}: statistic must be mean or median")
        value = float(_req(d, "value", where)) * _UNITS[unit]
        if not value > 0 or not math.isfinite(value):
            raise ValueError(f"{where}: value must be positive")
        s = _req(d, "source", where)
        source = Source(str(_req(s, "url", where)), str(_req(s, "kind", where)),
                        str(s.get("date", "")), str(_req(s, "evidence", where)))  # fmt: skip
        if source.evidence not in ("raw-file", "page"):
            raise ValueError(
                f"{where}: evidence must be raw-file or page (snippets are not fitted)"
            )
        p = Point(
            id=pid, source=source, engine=str(_req(d, "engine", where)),
            engine_version=str(d.get("engine_version", "")), model=str(_req(d, "model", where)),
            machine=str(_req(d, "machine", where)), tp=int(_req(d, "tp", where)),
            dp=int(d.get("dp", 1)), pp=int(d.get("pp", 1)),
            expert_parallel=bool(d.get("expert_parallel", False)),
            weight_format=str(d.get("weight_format", "bf16")),
            kv_format=str(d.get("kv_format", "bf16")),
            expert_format=None if d.get("expert_format") is None else str(d["expert_format"]),
            metric=metric,  # type: ignore[arg-type]
            statistic=statistic, value=value, concurrency=int(_req(d, "concurrency", where)),
            isl=int(_req(d, "isl", where)), osl=int(_req(d, "osl", where)),
            single_batch=bool(d.get("single_batch", False)), notes=str(d.get("notes", "")),
        )  # fmt: skip
        if min(p.tp, p.pp, p.dp, p.concurrency, p.isl, p.osl) < 1:
            raise ValueError(f"{where}: tp, dp, concurrency, isl and osl must be >= 1")
        out.append(p)
    return out


# --- The machine under a parameter vector ----------------------------------------------------


@dataclass(frozen=True)
class Space:
    """The parameters fitted for one machine, their starting values and the fast tier."""

    names: tuple[str, ...]
    start: np.ndarray  # natural units
    tier: str
    level: str | None
    nominal_bw: float
    fixed: tuple[tuple[str, float], ...] = ()  # held, not fitted (e.g. decode in stage 2)


def _fast_tier(m: dict[str, Any]) -> dict[str, Any]:
    """The largest fast tier that holds weights: the one published runs read them from (HBM on
    RNGD, not its 256 MB of SRAM; the only one on a GPU)."""
    kinds: tuple[str, ...] = ("hbm", "gddr", "sram")
    # On a unified GPU the sole LPDDR tier serves weights. In a mixed system the
    # larger LPDDR pool must not outrank the existing on-device choice (see #285).
    if len(m["device"]["tiers"]) == 1:
        kinds += ("lpddr",)
    fast = [t for t in m["device"]["tiers"]
            if "weights" in t.get("uses", []) and t.get("kind") in kinds]  # fmt: skip
    if not fast:
        raise ValueError(f"{m['name']}: no fast weight tier")
    tier: dict[str, Any] = max(fast, key=lambda t: float(t["capacity_bytes"]))
    return tier


def _nominal_bw(m: dict[str, Any], tier: dict[str, Any]) -> float:
    path = next(p for p in m["device"]["paths"] if p["id"] == tier["path"])
    bw = float(path["read_bytes_per_s"])
    cap = tier.get("read_bytes_per_s")
    return bw if cap is None else min(bw, float(cap))


def _native_fp4_machine(m: Mapping[str, Any], engine: str | None = None) -> bool:
    """True when the machine declares a native FP4 compute peak and charges per-layer overhead.

    B200 (Blackwell) and MI355X (CDNA4) list an ``fp4`` peak (or its block-scaled key); dataflow
    machines force per-layer overhead to zero, so they keep ``c0``. Blackwell's native FP4 Tensor
    Cores are documented at
    https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/, while CDNA3
    (MI300X/MI325X) has no FP4 matrix core (AMD ROCm precision support, matrix core support:
    https://rocm.docs.amd.com/en/docs-7.0.0/reference/precision-support.html) and vLLM's AITER
    CK MXFP4 MoE kernels require gfx950
    (https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py#L420-L426),
    so MXFP4 experts dequantise in software there (see ``_software_dequant``). Native FP4 kernels
    are short, so a per-layer launch/synchronisation residual dominates and transfers with layer
    count; on software-dequantised machines the per-layer dequantisation time confounds it. Only
    vLLM and TensorRT-LLM fit it: the SGLang B200/MI355X decode corpora do not pin a per-layer
    slope, because only two models have more than two points (B200: 61 and 94 layers, which fit a
    layer near the 5 us prior) while two shallow two-point cookbook entries (36 and 48 layers)
    move it to 79 us.
    """
    if m.get("cost_kind") == "dataflow":
        return False
    if engine is not None and engine not in _LAYER_ENGINES:
        return False
    peaks = m.get("device", {}).get("compute", {}).get("peak_flops_per_s", {})
    return any(_UNSCALED_FORMATS.get(k, k) == "fp4" for k in peaks)


def space(
    m: dict[str, Any],
    names: Sequence[str],
    fixed: Mapping[str, float] | None = None,
    *,
    engine: str | None = None,
) -> Space:
    """Fit ``names``; hold ``fixed`` at the given values.

    On a native-FP4 machine, fitting the step-level host overhead ``c0`` fits the per-layer
    kernel/synchronisation overhead ``layer`` instead so overhead transfers with model depth;
    machines without native FP4 keep ``c0`` (see ``_native_fp4_machine``).
    """
    fixed = dict(fixed or {})
    requested = tuple(names)
    unknown = (set(requested) | set(fixed)) - set(PARAMS)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    if set(requested) & set(fixed):
        raise ValueError("a parameter can't be both fitted and fixed")
    names = requested
    if (
        "c0" in names
        and "layer" not in names
        and "layer" not in fixed
        and _native_fp4_machine(m, engine)
    ):
        names = tuple("layer" if n == "c0" else n for n in names)
    tier = _fast_tier(m)
    level = m["topology"][-1]["level"] if m.get("topology") else None
    eff = m["device"]["compute"]["efficiency"]
    start = {
        "bw": 1.0,
        "hop": float(m["topology"][-1]["hop_ns"]) * 1e-9 if level else 1e-6,
        "c0": DEFAULT_C0_S,
        "layer": DEFAULT_LAYER_S,
        "decode": float(eff["decode"]),
        "prefill": float(eff["prefill"]),
        "t0": DEFAULT_T0_S,
        "slot": EXPERT_DISPATCH_START_S,
        "active": EXPERT_DISPATCH_START_S,
    }
    ordered = tuple(n for n in PARAMS if n in names)
    if "hop" in ordered and level is None:
        raise ValueError(f"{m['name']}: no topology level, so 'hop' can't be fitted")
    return Space(ordered, np.array([start[n] for n in ordered]), tier["name"], level,
                 _nominal_bw(m, tier), tuple(sorted(fixed.items())))  # fmt: skip


def _values(sp: Space, x: np.ndarray) -> dict[str, float]:
    """Every parameter's value: the fixed ones, then the fitted ``x``."""
    return dict(sp.fixed) | dict(zip(sp.names, (float(v) for v in x), strict=True))


def apply(m: dict[str, Any], sp: Space, x: np.ndarray) -> tuple[dict[str, Any], dict[str, float]]:
    """The machine and the Calib JSON fields for parameter values ``x`` (natural units)."""
    v = _values(sp, x)
    out = copy.deepcopy(m)
    if "bw" in v:
        tier = next(t for t in out["device"]["tiers"] if t["name"] == sp.tier)
        tier["read_bytes_per_s"] = v["bw"] * sp.nominal_bw
    if "hop" in v:
        lvl = next(lv for lv in out["topology"] if lv["level"] == sp.level)
        lvl["hop_ns"] = v["hop"] * 1e9
    eff = out["device"]["compute"]["efficiency"]
    for k in ("decode", "prefill"):
        if k in v:
            eff[k] = v[k]
    calib = {
        "overhead_layer_s": v.get("layer", DEFAULT_LAYER_S),
        "c0_s": v.get("c0", DEFAULT_C0_S),
        "c1_s": DEFAULT_C1_S,
        "expert_slot_s": v.get("slot", 0.0),
        "expert_active_s": v.get("active", 0.0),
    }
    return out, calib


# --- Predicting a published metric ---------------------------------------------------------------


@dataclass
class Predictor:
    """Predicts points on one base machine, caching the cost model per parameter vector."""

    root: Path
    base: dict[str, Any]
    sp: Space
    _cache: dict[tuple[str, tuple[float, ...]], Any] = field(default_factory=dict)

    def _cm(self, model: str, x: np.ndarray) -> Any:
        key = (model, tuple(float(v) for v in x))
        cm = self._cache.get(key)
        if cm is None:
            if len(self._cache) > 256:
                self._cache.clear()
            m, calib = apply(self.base, self.sp, x)
            cfg = self.root / "models" / model / "config.json"
            cm = _core.CostModel.from_machine_json(str(cfg), json.dumps(m), json.dumps(calib))
            self._cache[key] = cm
        return cm

    @functools.cached_property
    def _gfx942_reference(self) -> Predictor:
        """Keep the BF16 reference separate from other versions of the same model."""
        # Preserve the cost-model loader (including file-backed calibrations). Its cache
        # key doesn't contain an engine version, so the two spaces mustn't share it.
        other = copy.copy(self)
        other.sp = replace(self.sp, fixed=(*self.sp.fixed, ("prefill", _GFX942_BF16_PREFILL)))
        other._cache = {}
        return other

    def predict(self, p: Point, x: np.ndarray) -> float:
        use_reference = (
            _gfx942_triton(p)
            and p.weight_format == "bf16"
            and p.expert_format == "mxfp4"
            and not p.expert_parallel
            and "prefill" not in self.sp.names
            and "prefill" not in dict(self.sp.fixed)
            and self.base["device"]["compute"]["efficiency"]["prefill"]
            == detect.DEFAULT_PREFILL_EFFICIENCY
        )
        cm = (self._gfx942_reference if use_reference else self)._cm(p.model, x)
        plan = _plan(p, self.sp.tier, self.base)
        pop = expert_popularity(self.root, self.base, p)

        sampled = _samples_last_position(p)

        def step(
            contexts: list[float], prefill: int = 0, prefill_ctx: int = 0, prompts: int = 0
        ) -> float:
            st: dict[str, Any] = {
                "contexts": contexts,
                "prefill_tokens": prefill,
                "prefill_context": prefill_ctx,
                # The same cached calibration can be evaluated across several engines.
                "source_engine": p.engine,
            }
            if pop is not None:
                st["expert_popularity"] = list(pop)
            payload = json.dumps(st)
            if sampled:
                r = json.loads(cm.sampled_step(plan, payload, prompts or int(prefill > 0)))
            else:
                r = json.loads(cm.step(plan, payload))
            if not r["feasible"]:
                raise ValueError(f"{p.id}: configuration does not fit on {p.machine}")
            return float(r["cycle"])

        c = p.concurrency
        if p.metric == "ttft" and p.single_batch:
            # All C prompts queue at once and prefill in order, in chunks of the engine's budget:
            # request k waits for k prompts, so the mean wait is (C + 1) / 2 prompts.
            one = sum(
                step([], min(PREFILL_CHUNK, p.isl - start), start)
                for start in range(0, p.isl, PREFILL_CHUNK)
            )
            return (c + 1) / 2 * one + _values(self.sp, x).get("t0", 0.0)
        if p.metric == "ttft":
            # The prompt, in chunks of the engine's budget, alongside the other C - 1 requests
            # decoding; plus the per-request serving overhead (HTTP, tokenisation, scheduling,
            # waiting for the step in flight), which is no part of prefill compute.
            others = [float(p.isl) + p.osl / 2] * (c - 1)
            t = 0.0
            for start in range(0, p.isl, PREFILL_CHUNK):
                t += step(others, min(PREFILL_CHUNK, p.isl - start), start)
            return t + _values(self.sp, x).get("t0", 0.0)
        if p.metric in ("itl", "tpot", "throughput"):
            ctx = [float(p.isl) + p.osl / 2] * c
            # A completed request frees one of C slots. Its replacement prefills
            # while the other C - 1 requests decode, just as in the TTFT path.
            # Keep whole prompts: even one can touch almost every MoE expert.
            mixed = (p.statistic == "mean" or p.metric == "throughput") and not p.single_batch
            n, remainder = divmod(c - 1, p.osl) if mixed else (0, 0)
            t = step(ctx[: c - n], n * p.isl, prompts=n)
            if remainder:
                r = remainder / p.osl
                t = (1 - r) * t + r * step(ctx[: c - n - 1], (n + 1) * p.isl, prompts=n + 1)
            return c / t if p.metric == "throughput" else t
        # e2e of a static batch: one prefill, then osl - 1 decode steps (Simpson's rule).
        t_pf = step([], c * p.isl, prompts=c)
        n = p.osl - 1
        if n <= 0:
            return t_pf
        lo, mid, hi = (step([float(p.isl + k)] * c) for k in (1, 1 + n / 2, n))
        return t_pf + n * (lo + 4 * mid + hi) / 6


def _samples_last_position(p: Point) -> bool:
    """Ordinary vLLM generation with unquantized vocabulary tables in InferenceMAX."""
    prefix = "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/"
    if p.engine != "vllm" or p.dp != 1 or p.pp != 1 or not p.source.url.startswith(prefix):
        return False
    if p.model == "llama-3.1-70b":
        return (
            not p.engine_version
            and p.weight_format in {"fp8", "nvfp4", "mxfp4"}
            and (
                p.source.url.removeprefix(prefix)
                in {"18924448230/attempts/2", "18924487526/attempts/3", "18924543242/attempts/2"}
            )
        )
    return (
        p.model == "gpt-oss-120b"
        and p.weight_format == "bf16"
        and p.expert_format == "mxfp4"
        and p.engine_version
        in {
            "vllm/vllm-openai:v0.15.1",
            "vllm/vllm-openai:v0.18.0",
            "vllm/vllm-openai:v0.21.0",
            "vllm/vllm-openai:v0.22.0",
            "vllm/vllm-openai-rocm:v0.17.0",
            "vllm/vllm-openai-rocm:v0.22.0",
        }
    )


def _expert_alignment(p: Point) -> int | None:
    """Known vLLM ROCm MXFP4 layouts on gfx942, in elements per axis.

    See docs/design/public-calibration.md for the versioned allocation code.
    No inference on gfx950 (AITER), unknown versions or other engines.
    """
    if (
        p.engine != "vllm"
        or (p.expert_format or p.weight_format) != "mxfp4"
        or p.machine not in ("mi300x8-xgmi", "mi325x8-xgmi")
    ):
        return None
    image, _, tag = p.engine_version.rpartition(":")
    if image != "vllm/vllm-openai-rocm":
        return None
    if tag in ("v0.17.0", "v0.18.0"):
        return 128
    if tag in ("v0.19.0", "v0.20.0", "v0.21.0", "v0.22.0", "v0.23.0"):
        return 256
    return None


_VLLM_SM90_MARLIN_TAGS = frozenset(
    {"v0.17.0", "v0.18.0", "v0.19.0", "v0.20.0", "v0.21.0", "v0.22.0", "v0.23.0"}
)
_VLLM_GFX942_TRITON_TAGS = frozenset(
    {"v0.17.0", "v0.18.0", "v0.19.0", "v0.20.0", "v0.21.0", "v0.22.0", "v0.23.0"}
)


# The existing 0.38 W4A16 factor is relative to achieved hipBLASLt BF16.
# ROCm/aiter#6778, MI300X, M=4096, all eight shapes: 575.9 TFLOP/s geometric
# mean / 1307.4 dense BF16 peak. Assumed for prefill until an efficiency is supplied.
_GFX942_BF16_PREFILL = 0.44


def _gfx942_triton(p: Point) -> bool:
    image, _, tag = p.engine_version.rpartition(":")
    return (
        p.engine == "vllm"
        and p.machine in ("mi300x8-xgmi", "mi325x8-xgmi")
        and image == "vllm/vllm-openai-rocm"
        and tag in _VLLM_GFX942_TRITON_TAGS
    )


def _sm90_marlin(p: Point) -> bool:
    image, _, tag = p.engine_version.rpartition(":")
    return (
        p.engine == "vllm"
        and p.machine in ("h100x8-nvlink", "h100x8-pcie", "h200x8-nvlink")
        and image == "vllm/vllm-openai"
        and tag in _VLLM_SM90_MARLIN_TAGS
    )


def _software_dequant(p: Point) -> float | None:
    """Known software-dequantised MXFP4 MoE compute rate (fraction of BF16 peak) for the kernel
    dispatched by the published upstream vLLM image on GPUs without native FP4 matrix units.

    See docs/design/public-calibration.md for the versioned dispatch sources and primary MoE
    microbenchmark derivations. Returns None (1.0) for native-FP4 GPUs (B200, MI355X), newer
    vLLM releases where Humming is prioritised on SM90 (>= v0.32.0), other engines, or
    unreviewed image tags.
    """
    if p.engine != "vllm" or (p.expert_format or p.weight_format) != "mxfp4":
        return None
    if _sm90_marlin(p):
        # vLLM Humming blog (2026-10-21), humming-w4a16-moe-performance-en.svg (SM90 H200 MXFP4
        # MoE, M=2048-8192): Humming Grouped is 1.900-2.212x (mean 2.091x) over vLLM Marlin ->
        # Marlin / Humming = 1/2.091 = 0.478x (rounded 0.48); Humming W4A16 is 0.995x cuBLAS BF16.
        return 0.48
    if _gfx942_triton(p):
        # ROCm/aiter#8454 (MI300X gfx942 Triton moe_gemm_a16w4, M=8192 TP4/TP8 physical 256-padded
        # w13/w2 geomean 221.2 TFLOPS) / ROCm/aiter#6778 (MI300X hipBLASLt BF16 M=4096 geomean
        # 575.9 TFLOPS across 8 shapes) = 0.384x (rounded 0.38).
        return 0.38
    return None


@functools.lru_cache(maxsize=64)
def _bundled_machine_data(machine_name: str) -> Mapping[str, Any] | None:
    path = Path(__file__).resolve().parents[2] / "machines" / f"{machine_name}.yaml"
    if not path.is_file():
        return None
    return machine.load(path).data


def _expert_row_padding(p: Point, base: Mapping[str, Any] | None = None) -> str | None:
    """Per-expert M-dimension row padding for vLLM Marlin MXFP4 MoE kernels on non-native-FP4
    CUDA GPUs (gated on device capabilities rather than a hardcoded machine-name list)."""
    if p.engine != "vllm" or (p.expert_format or p.weight_format) != "mxfp4":
        return None
    image, _, tag = p.engine_version.rpartition(":")
    if image != "vllm/vllm-openai" or tag not in _VLLM_SM90_MARLIN_TAGS:
        return None
    m = base if base is not None else _bundled_machine_data(p.machine)
    if m is None or m.get("cost_kind") == "dataflow" or _has_native_expert_compute(m, p):
        return None
    return "marlin"


def _plan(p: Point, tier: str, base: Mapping[str, Any] | None = None) -> str:
    align = _expert_alignment(p)
    dequant = _software_dequant(p)
    padding = _expert_row_padding(p, base)
    return json.dumps({
        "tp": p.tp, "pp": p.pp, "dp": p.dp, "expert_parallel": p.expert_parallel,
        "weight_format": p.weight_format, "kv_format": p.kv_format,
        **({"expert_format": p.expert_format} if p.expert_format else {}),
        **({"expert_alignment": align} if align is not None else {}),
        **({"software_dequant": dequant} if dequant is not None else {}),
        **({"expert_row_padding": padding} if padding is not None else {}),
        "act_format": "bf16", "default_placement": {tier: 1.0},
        "placement": {"kv": {tier: 1.0}},
    })  # fmt: skip


# --- Fitting -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Estimate:
    """A fitted parameter: value, 95% interval and whether the data moved it off the prior."""

    name: str
    value: float
    lo: float
    hi: float
    start: float
    identified: bool  # posterior sd < half the prior sd in log space


@dataclass(frozen=True)
class Fit:
    machine: str
    estimates: tuple[Estimate, ...]
    points: tuple[Point, ...]
    predicted: tuple[float, ...]  # at the fit
    uncalibrated: tuple[float, ...]
    sources: int

    def errors(self) -> np.ndarray:
        return np.array([p / q.value - 1 for p, q in zip(self.predicted, self.points, strict=True)])


def _from_z(sp: Space, z: np.ndarray) -> np.ndarray:
    x: np.ndarray = sp.start * np.exp(np.clip(z, math.log(_LOW), math.log(_HIGH)))
    for i, n in enumerate(sp.names):
        if n in ("bw", "decode", "prefill"):
            x[i] = min(x[i], 1.0)
    return x


def _residuals(pr: Predictor, pts: Sequence[Point], z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = _from_z(pr.sp, z)
    r = np.array([math.log(pr.predict(p, x) / p.value) for p in pts])
    prior = z / math.log(PRIOR_FACTOR)
    return r, prior


def _jacobian(
    f: Callable[[np.ndarray], np.ndarray],
    z: np.ndarray,
    f0: np.ndarray,
    sp: Space,
    h: float = 1e-4,
) -> np.ndarray:
    """Forward differences, stepping backwards for a parameter at its upper bound (a step
    into the clip would see a zero derivative and the parameter could never leave the bound)."""
    jac = np.empty((f0.size, z.size))
    x0 = _from_z(sp, z)
    for j in range(z.size):
        dz = np.zeros_like(z)
        dz[j] = h
        step = h if _from_z(sp, z + dz)[j] != x0[j] else -h
        dz[j] = step
        jac[:, j] = (f(z + dz) - f0) / step
    return jac


def _sigma(r: np.ndarray, k: int) -> float:
    """Residual scale (log units), floored at 5%: published numbers are rounded and noisy."""
    dof = max(r.size - k, 1)
    return max(math.sqrt(float(r @ r) / dof), 0.05)


# Huber's tuning constant: 95% efficiency at the Gaussian, in units of the robust scale.
HUBER_C = 1.345


def _mad_scale(r: np.ndarray) -> float:
    """Robust residual scale: 1.4826 x the median absolute deviation (the Gaussian sd when the
    residuals are Gaussian), floored at 5% like ``_sigma``."""
    med = float(np.median(r))
    return max(float(np.median(np.abs(r - med))) * 1.4826, 0.05)


def _huber_weights(r: np.ndarray, s: float) -> np.ndarray:
    """IRLS weights of the Huber loss: 1 within ``HUBER_C`` scales, ``HUBER_C / |r/s|`` beyond."""
    u = np.abs(r) / s
    w: np.ndarray = np.where(u <= HUBER_C, 1.0, HUBER_C / np.maximum(u, 1e-12))
    return w


def _metric_scales(
    pts: Sequence[Point], r: np.ndarray, k: int, *, robust: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    """Per-metric residual scales (decode vs TTFT) and optional Huber weights.

    When all points are in one metric group, every point shares a single scalar scale (identical to
    homoscedastic fitting). When decode and TTFT points are fitted jointly, each group uses its
    own dispersion so noisier TTFT residuals do not downweight tighter TPOT points, and points
    within each metric group are inverse-cluster-weighted by source URL so larger benchmark runs
    do not outweigh smaller runs."""
    is_ttft = np.array([p.metric == "ttft" for p in pts], dtype=bool)
    mixed = bool(np.any(is_ttft) and np.any(~is_ttft))
    if robust:
        s = np.empty_like(r)
        w = np.empty_like(r)
        for mask in (~is_ttft, is_ttft):
            if np.any(mask):
                sm = _mad_scale(r[mask])
                s[mask] = sm
                w[mask] = _huber_weights(r[mask], sm)
    else:
        s = np.empty_like(r)
        w = None
        for mask in (~is_ttft, is_ttft):
            if np.any(mask):
                s[mask] = _sigma(r[mask], k)
    if mixed:
        if w is None:
            w = np.ones_like(r)
        for mask in (~is_ttft, is_ttft):
            idx = np.where(mask)[0]
            counts: dict[str, int] = {}
            for i in idx:
                u = pts[i].source.url
                counts[u] = counts.get(u, 0) + 1
            mean_c = len(idx) / len(counts)
            for i in idx:
                w[i] *= mean_c / counts[pts[i].source.url]
    return s, w


def fit_points(
    root: str | Path,
    machine_name: str,
    pts: Sequence[Point],
    names: Sequence[str],
    *,
    iterations: int = 40,
    fixed: Mapping[str, float] | None = None,
    robust: bool = False,
    engine: str | None = None,
) -> Fit:
    """Fit ``names`` for one machine to ``pts`` (all on that machine), holding ``fixed``.

    ``robust``: Huber loss by iteratively reweighted least squares, on a MAD residual scale (per
    metric group when decode and TTFT are fitted jointly), so a few wild points (a TTFT dominated
    by queueing the model leaves out) pull the fit less; intervals use the same weights."""
    root = Path(root)
    if any(p.machine != machine_name for p in pts):
        raise ValueError("every point must be on the machine being fitted")
    if not pts:
        raise ValueError(f"no points for {machine_name}")
    base = machine.load(root / "machines" / f"{machine_name}.yaml").data
    sp = space(base, names, fixed, engine=engine)
    pr = Predictor(root, base, sp)
    k = len(sp.names)
    z = np.zeros(k)
    x0 = sp.start.copy()
    uncal = tuple(pr.predict(p, x0) for p in pts)

    def stacked(zz: np.ndarray, s: np.ndarray, sw: np.ndarray | None = None) -> np.ndarray:
        r, prior = _residuals(pr, pts, zz)
        return np.concatenate([r / s if sw is None else sw * r / s, prior])

    r0 = np.array([math.log(u / p.value) for u, p in zip(uncal, pts, strict=True)])
    # Robust: weights held within an LM step, refreshed (with the scale) after each.
    s, w = _metric_scales(pts, r0, 0, robust=robust)
    lam = 1e-2
    for _ in range(iterations):
        sw = None if w is None else np.sqrt(w)
        f0 = stacked(z, s, sw)
        jac = _jacobian(functools.partial(stacked, s=s, sw=sw), z, f0, sp)
        g = jac.T @ f0
        h = jac.T @ jac
        while True:
            dz = -np.linalg.solve(h + lam * np.diag(np.diag(h) + 1e-12), g)
            f1 = stacked(z + dz, s, sw)
            if f1 @ f1 < f0 @ f0:
                z, lam = z + dz, max(lam / 3, 1e-6)
                break
            lam *= 4
            if lam > 1e8:
                break
        r, _ = _residuals(pr, pts, z)
        s_new, w = _metric_scales(pts, r, k, robust=robust)
        if lam > 1e8 or (np.max(np.abs(dz)) < 1e-5 and float(np.max(np.abs(s_new - s))) < 1e-4):
            s = s_new
            break
        s = s_new
    est, pred = _estimates(pr, pts, z, s, w)
    return Fit(machine_name, est, tuple(pts), pred, uncal,
               len({p.source.url for p in pts}))  # fmt: skip


def _estimates(
    pr: Predictor,
    pts: Sequence[Point],
    z: np.ndarray,
    s: np.ndarray,
    w: np.ndarray | None = None,
) -> tuple[tuple[Estimate, ...], tuple[float, ...]]:
    """Estimates and intervals at ``z``; ``s`` are per-point residual scales and ``w`` are
    per-point IRLS weights (a robust fit), which weight information and score alike."""
    sp = pr.sp
    k = len(sp.names)
    x = _from_z(sp, z)
    pred = tuple(pr.predict(p, x) for p in pts)
    r = np.array([math.log(q / p.value) for q, p in zip(pred, pts, strict=True)])

    def res(zz: np.ndarray) -> np.ndarray:
        return _residuals(pr, pts, zz)[0]

    jr = _jacobian(res, z, r, sp)
    inv_var = (1.0 if w is None else w) / (s**2)
    jw = jr * inv_var[:, None]
    prior_prec = np.eye(k) / math.log(PRIOR_FACTOR) ** 2
    bread = np.linalg.inv(jw.T @ jr + prior_prec)
    # Cluster-robust meat: score contributions summed within each source.
    clusters: dict[str, np.ndarray] = {}
    for i, p in enumerate(pts):
        g = jw[i] * r[i]
        clusters[p.source.url] = clusters.get(p.source.url, np.zeros(k)) + g
    n_c = len(clusters)
    meat = sum((np.outer(g, g) for g in clusters.values()), np.zeros((k, k)))
    if n_c > 1:
        meat *= n_c / (n_c - 1)
    cov_model = bread
    cov_robust = bread @ meat @ bread + bread @ prior_prec @ bread
    cov = np.maximum(cov_model, cov_robust) if n_c > 1 else cov_model
    t = tdist.quantile(0.975, max(n_c - 1, 1)) if n_c > 1 else 1.96
    out = []
    for i, n in enumerate(sp.names):
        sd = math.sqrt(max(float(cov[i, i]), 0.0))
        lo = _from_z(sp, np.where(np.arange(k) == i, z - t * sd, z))[i]
        hi = _from_z(sp, np.where(np.arange(k) == i, z + t * sd, z))[i]
        out.append(Estimate(n, float(x[i]), float(lo), float(hi), float(sp.start[i]),
                            sd < 0.5 * math.log(PRIOR_FACTOR)))  # fmt: skip
    return tuple(out), pred


# --- Held-out accuracy -------------------------------------------------------------------------


@dataclass(frozen=True)
class HeldOut:
    point: Point
    predicted: float  # by a fit that never saw this point's source
    uncalibrated: float

    @property
    def error(self) -> float:
        return self.predicted / self.point.value - 1

    @property
    def error_uncalibrated(self) -> float:
        return self.uncalibrated / self.point.value - 1


def leave_one_source_out(
    root: str | Path,
    machine_name: str,
    pts: Sequence[Point],
    names: Sequence[str],
    *,
    fixed: Mapping[str, float] | None = None,
    fixed_for: Callable[[str], Mapping[str, float]] | None = None,
    robust: bool = False,
    engine: str | None = None,
) -> list[HeldOut]:
    """Predict each source's points from a fit to all other sources on the machine. Held
    parameters are ``fixed``, or ``fixed_for(url)`` (e.g. stage-1 values fitted without that
    source, so no stage sees it). "Uncalibrated" is every default, with no serving overhead.
    ``robust`` is passed to each fit (see ``fit_points``)."""
    root = Path(root)
    base = machine.load(root / "machines" / f"{machine_name}.yaml").data
    sp_unc = space(base, [n for n in names if n != "t0"], engine=engine)
    pr0 = Predictor(root, base, sp_unc)
    out = []
    for url in sorted({p.source.url for p in pts}):
        held = [p for p in pts if p.source.url == url]
        rest = [p for p in pts if p.source.url != url]
        fx = fixed_for(url) if fixed_for is not None else fixed
        sp = space(base, names, fx, engine=engine)
        if rest:
            f = fit_points(root, machine_name, rest, names, fixed=fx, robust=robust, engine=engine)
            x = np.array([e.value for e in f.estimates])
        else:
            x = sp.start
        pr = Predictor(root, base, sp)
        for p in held:
            out.append(HeldOut(p, pr.predict(p, x), pr0.predict(p, sp_unc.start)))
    return out


# --- Writing the calibration file ------------------------------------------------------------


def _fitted(value: float, lo: float, hi: float, n: int) -> dict[str, Any]:
    return {"value": value, "lo": lo, "hi": hi, "n": n}


def corpus_sha256(pts: Sequence[Point]) -> str:
    canon = json.dumps(
        [
            {k: v for k, v in p.__dict__.items() if k != "source"} | {"source": p.source.__dict__}
            for p in sorted(pts, key=lambda q: q.id)
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _environment(pts: Sequence[Point]) -> str:
    parts = []
    for engine in sorted({p.engine for p in pts}):
        versions = sorted(
            {p.engine_version for p in pts if p.engine == engine and p.engine_version}
        )
        parts.append(engine + (f" ({', '.join(versions)})" if versions else ""))
    sources = len({p.source.url for p in pts})
    return f"public calibration: {'; '.join(parts)}; {len(pts)} points from {sources} sources"


def _prefill_profile(points: Sequence[Point]) -> str | None:
    """Record an explicit profile from structured benchmark inputs at export time."""
    if {p.engine for p in points} != {"vllm"}:
        return None
    routed = [p for p in points if (p.expert_format or p.weight_format) == "mxfp4"]
    if routed and all(_sm90_marlin(p) for p in routed):
        return "vllm_marlin"
    return "vllm"


def to_calibration(f: Fit, base: dict[str, Any], prefill: Fit | None = None) -> dict[str, Any]:
    """The ``calib-v1`` document for a fit (and a stage-2 ``prefill`` fit from TTFT, whose
    prefill efficiency it adds; the serving overhead ``t0`` is reported, not written, as no
    planner adds it). Parameters not fitted are left out (they stay at the machine file's or the
    model's defaults); ``n`` is the number of points behind each value."""
    sp = space(base, [e.name for e in f.estimates if e.name != "t0"])
    e = {x.name: x for x in f.estimates}
    n = len(f.points)
    if prefill is not None:
        e |= {x.name: x for x in prefill.estimates if x.name == "prefill"}
    pts = list(f.points) + (list(prefill.points) if prefill is not None else [])
    doc: dict[str, Any] = {
        "schema": "calib-v1",
        "machine": base["name"],
        "data_sha256": corpus_sha256(pts),
        "environment": _environment(pts),
        "tier_read_bytes_per_s": {},
        "efficiency": {},
        "overhead_layer_s": None,
        "c0_s": None,
        "c1_s": None,
        "alpha_s": {},
        "beta_bytes_per_s": {},
    }
    if "bw" in e:
        b = e["bw"]
        doc["tier_read_bytes_per_s"][sp.tier] = _fitted(
            b.value * sp.nominal_bw, b.lo * sp.nominal_bw, b.hi * sp.nominal_bw, n
        )
    for k in ("decode", "prefill"):
        if k in e:
            nk = len(prefill.points) if k == "prefill" and prefill is not None else n
            doc["efficiency"][k] = _fitted(e[k].value, e[k].lo, e[k].hi, nk)
    if "layer" in e:
        doc["overhead_layer_s"] = _fitted(e["layer"].value, e["layer"].lo, e["layer"].hi, n)
    if "c0" in e:
        doc["c0_s"] = _fitted(e["c0"].value, e["c0"].lo, e["c0"].hi, n)
        doc["c1_s"] = _fitted(DEFAULT_C1_S, DEFAULT_C1_S, DEFAULT_C1_S, 0)
    # A single card's zero hop is structural. Exporting it as fitted would put
    # log(0 / 0) in the pool used to calibrate other SGLang machines.
    if "hop" in e and sp.level is not None and e["hop"].start > 0:
        doc["alpha_s"][sp.level] = _fitted(e["hop"].value, e["hop"].lo, e["hop"].hi, n)
    for k, field_ in (("slot", "expert_slot_s"), ("active", "expert_active_s")):
        if k in e:
            doc[field_] = _fitted(e[k].value, e[k].lo, e[k].hi, n)
    if "prefill" not in doc["efficiency"] and (profile := _prefill_profile(pts)):
        doc["prefill_profile"] = profile
    return doc


def write_calibration(doc: Mapping[str, Any], path: str | Path) -> None:
    """Write as JSON-flavoured YAML (the strict loader reads it); ``None`` fields dropped."""
    body = {k: v for k, v in doc.items() if v is not None}
    header = (
        "# Public calibration (lamport calibrate public): fitted to published measurements,\n"
        "# not to this deployment. See docs/design/public-calibration.md.\n"
    )
    Path(path).write_bytes((header + json.dumps(body, indent=2) + "\n").encode("utf-8"))


def _finite(value: Any) -> Any:
    """Replace NaN and infinities with ``None`` so JSON output stays valid RFC 8259."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def _error_stats(err: Sequence[float]) -> dict[str, float | None]:
    if not err:
        return {"median_abs": None, "p90_abs": None, "max_abs": None, "bias": None}
    e = np.asarray(err, dtype=float)
    a = np.abs(e)
    return {
        "median_abs": float(np.median(a)),
        "p90_abs": float(np.percentile(a, 90)),
        "max_abs": float(np.max(a)),
        "bias": float(np.median(e)),
    }


def _estimate_dict(e: Estimate) -> dict[str, Any]:
    return {
        "value": float(e.value),
        "lo": float(e.lo),
        "hi": float(e.hi),
        "start": float(e.start),
        "identified": bool(e.identified),
    }


def _fit_errors_dict(f: Fit) -> dict[str, Any]:
    err = [float(x) for x in f.errors()]
    unc = [float(u / p.value - 1) for u, p in zip(f.uncalibrated, f.points, strict=True)]
    points = [
        {
            "id": p.id,
            "source": p.source.url,
            "model": p.model,
            "metric": p.metric,
            "published": float(p.value),
            "predicted": float(pred),
            "uncalibrated": float(u),
            "error": e,
            "error_uncalibrated": eu,
        }
        for p, pred, u, e, eu in zip(f.points, f.predicted, f.uncalibrated, err, unc, strict=True)
    ]
    return {
        "in_sample": _error_stats(err),
        "uncalibrated": _error_stats(unc),
        "points": points,
    }


def _held_out_dict(held_out: Sequence[HeldOut]) -> dict[str, Any]:
    err = [float(h.error) for h in held_out]
    unc = [float(h.error_uncalibrated) for h in held_out]
    return {
        **_error_stats(err),
        "uncalibrated": _error_stats(unc),
        "points": [
            {
                "id": h.point.id,
                "source": h.point.source.url,
                "model": h.point.model,
                "metric": h.point.metric,
                "published": float(h.point.value),
                "predicted": float(h.predicted),
                "uncalibrated": float(h.uncalibrated),
                "error": float(h.error),
                "error_uncalibrated": float(h.error_uncalibrated),
            }
            for h in held_out
        ],
    }


def fit_report(
    f: Fit,
    *,
    engine: str,
    dropped_infeasible: int = 0,
    held_out: Sequence[HeldOut] | None = None,
    prefill: Fit | None = None,
    output: str | Path | None = None,
    data_sha256: str | None = None,
) -> dict[str, Any]:
    """JSON-ready summary of a public calibration fit: estimates, 95% intervals and errors."""
    errors = _fit_errors_dict(f)
    if held_out is not None:
        errors["held_out"] = _held_out_dict(held_out)
    payload: dict[str, Any] = {
        "schema": "calib-public-v1",
        "machine": f.machine,
        "engine": engine,
        "points": len(f.points),
        "dropped_infeasible": dropped_infeasible,
        "sources": f.sources,
        "estimates": {e.name: _estimate_dict(e) for e in f.estimates},
        "errors": errors,
    }
    if prefill is not None:
        payload["prefill"] = {
            "points": len(prefill.points),
            "sources": prefill.sources,
            "estimates": {e.name: _estimate_dict(e) for e in prefill.estimates},
            "errors": _fit_errors_dict(prefill),
        }
    if output is not None:
        payload["output"] = str(output)
    if data_sha256 is not None:
        payload["data_sha256"] = data_sha256
    result: dict[str, Any] = _finite(payload)
    return result


# --- Using a shipped public calibration ----------------------------------------------------------

PUBLIC_DIR = Path("calibrations") / "public"


def public_dir() -> Path:
    """``calibrations/public`` under the working directory, else beside the package (a checkout)."""
    here = Path.cwd() / PUBLIC_DIR
    if here.is_dir():
        return here
    return Path(__file__).resolve().parents[2] / PUBLIC_DIR


@dataclass(frozen=True)
class Resolved:
    """A shipped public calibration and its measured accuracy (``index.json``)."""

    path: Path
    machine: str
    engine: str
    accuracy: dict[str, Any] | None

    def describe(self) -> str:
        head = f"public calibration for {self.machine} ({self.engine})"
        a = self.accuracy
        if not a:
            return f"{head}: no measured accuracy recorded"
        parts = [f"median error {100 * a['held_out_run']:.0f}% on held-out benchmark runs"]
        if a.get("held_out_model") is not None:
            parts.append(f"{100 * a['held_out_model']:.0f}% on a held-out model")
        for e in a.get("external", []):
            parts.append(f"{100 * e['median_abs']:.0f}% against {e['source']} (never fitted)")
        metric = a.get("decode_metric", "TPOT")
        text = (f"{head}: {metric} median error " + ", ".join(parts).removeprefix("median error ")
                + "; fitted to published results, not your deployment")  # fmt: skip
        t = a.get("ttft")
        if t and t.get("prefill_shipped"):
            tp = [f"{100 * t['held_out_run']:.0f}% on held-out runs"]
            if t.get("held_out_model") is not None:
                tp.append(f"{100 * t['held_out_model']:.0f}% on a held-out model")
            text += (f"\n  TTFT (prefill calibrated): median error {', '.join(tp)}, "
                     f"with about {1e3 * t['serving_overhead_s']:.0f} ms of serving overhead "
                     "per request that Lamport's TTFT leaves out")  # fmt: skip
        elif t:
            text += ("\n  TTFT: prefill left at the model's default (a fitted value didn't beat it "
                     "on held-out data)")  # fmt: skip
        return text


def is_public(spec: str | None) -> bool:
    return spec is not None and (spec == "public" or spec.startswith("public:"))


def resolve(spec: str, machine_name: str, engine: str | None = None) -> Resolved:
    """``public`` or ``public:<engine>`` to the shipped calibration for ``machine_name``. The
    engine is the spec's, else ``engine``, else vLLM."""
    eng = spec.split(":", 1)[1] if ":" in spec else (engine or "vllm")
    d = public_dir()
    path = d / f"{machine_name}.{eng}.calib.yaml"
    if not path.is_file():
        have = sorted(p.name.removesuffix(".calib.yaml") for p in d.glob("*.calib.yaml"))
        raise ValueError(f"no public calibration for {machine_name} on {eng}; available: "
                         f"{', '.join(have) or 'none'} (fit one with 'lamport calibrate "
                         "public')")  # fmt: skip
    index = d / "index.json"
    acc = None
    if index.is_file():
        acc = json.loads(index.read_text(encoding="utf-8")).get(f"{machine_name}.{eng}")
    return Resolved(path, machine_name, eng, acc)


def shipped(directory: str | Path | None = None) -> list[Resolved]:
    """Every shipped public calibration listed in ``index.json``, sorted by key."""
    d = public_dir() if directory is None else Path(directory)
    index = d / "index.json"
    if not index.is_file():
        raise ValueError(f"no public calibration index at {index}")
    raw = json.loads(index.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{index}: expected a JSON object")
    out: list[Resolved] = []
    for key in sorted(raw):
        machine_name, sep, engine = key.rpartition(".")
        if not sep or not machine_name or not engine:
            raise ValueError(f"{index}: key {key!r} must be '<machine>.<engine>'")
        acc = raw[key]
        if acc is not None and not isinstance(acc, dict):
            raise ValueError(f"{index}: entry for {key!r} must be an object")
        out.append(Resolved(d / f"{key}.calib.yaml", machine_name, engine, acc))
    return out


def _pct(value: Any) -> str:
    return "-" if value is None else f"{100 * float(value):.0f}%"


def _format_ttft(ttft: Mapping[str, Any] | None) -> str:
    if not ttft:
        return "-"
    if not ttft.get("prefill_shipped"):
        return "default"
    parts = [f"{_pct(ttft.get('held_out_run'))} run"]
    if ttft.get("held_out_model") is not None:
        parts.append(f"{_pct(ttft['held_out_model'])} model")
    return " / ".join(parts)


def _format_external(external: Sequence[Mapping[str, Any]] | None) -> str:
    if not external:
        return "-"
    return ", ".join(f"{e['source']} {_pct(e.get('median_abs'))} ({e['points']})" for e in external)


def format_shipped(entries: Sequence[Resolved]) -> str:
    """Plain-text table of shipped public calibrations and their measured accuracy."""
    if not entries:
        return "no shipped public calibrations found"
    headers = (
        "machine",
        "engine",
        "points",
        "sources",
        "uncal",
        "held-out run",
        "held-out model",
        "ttft (prefill)",
        "external",
    )
    right = {2, 3, 4, 5, 6}
    rows: list[tuple[str, ...]] = []
    for r in entries:
        a = r.accuracy or {}
        pts = "-" if a.get("points") is None else str(a["points"])
        srcs = "-" if a.get("sources") is None else str(a["sources"])
        rows.append(
            (
                r.machine,
                r.engine,
                pts,
                srcs,
                _pct(a.get("uncalibrated")),
                _pct(a.get("held_out_run")),
                _pct(a.get("held_out_model")),
                _format_ttft(a.get("ttft")),
                _format_external(a.get("external")),
            )
        )
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]

    def fmt(cells: tuple[str, ...]) -> str:
        return "  ".join(
            f"{c:>{w}s}" if i in right else f"{c:<{w}s}"
            for i, (c, w) in enumerate(zip(cells, widths, strict=True))
        ).rstrip()

    return "\n".join([fmt(headers), *(fmt(row) for row in rows)])
