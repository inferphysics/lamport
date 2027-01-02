"""Reference cost model v3 (``docs/design/cost-model.md``): the decode step on one plan and state.

Written for clarity, not speed: it is the oracle the Rust core is checked against, and the model
the headroom experiment runs on. Section numbers in comments refer to ``cost-model.md``.

Device layout of a plan: TP innermost, then attention-DP, then PP outermost. With expert
parallelism on, routed experts are split as whole experts across the ``tp * dp`` devices of a stage
(the EP group); otherwise each expert is split by intermediate across TP.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special  # type: ignore[import-untyped]

from lamport.reference.layers import (
    Layer,
    ModelLayers,
    Tensor,
    _index_read_tokens,
    index_prefill_queries,
    kv_read_bytes,
    prefill_pairs,
    read_tokens,
    shard_factor,
    stored_bytes,
)

FloatArray = npt.NDArray[np.float64]

FORMAT_BITS: dict[str, float] = {
    "fp32": 32, "tf32": 32, "bf16": 16, "fp16": 16, "fp8": 8, "int8": 8, "fp4": 4, "int4": 4,
    "mxint8": 8.25, "mxfp8": 8.25, "mxint4": 4.25, "mxfp4": 4.25, "nvfp4": 4.5,
}  # fmt: skip


def fmt_bytes(fmt: str) -> float:
    """Bytes per element, including amortised block-scale overhead."""
    return FORMAT_BITS[fmt] / 8.0


# --------------------------------------------------------------------------------------------
# Inputs


@dataclass(frozen=True)
class Calib:
    """Calibrated parameters (§11). Defaults are uncalibrated assumptions."""

    overhead_layer_s: float = 5e-6  # per layer: kernel launches, synchronisation
    c0_s: float = 5e-4  # host scheduler per micro-batch
    c1_s: float = 5e-6  # host scheduler per request
    rho: float = 1.0  # routing correlation (§2): T_eff = rho * T
    reserve_fraction: Mapping[str, float] = field(
        default_factory=lambda: {"hbm": 0.10, "gddr": 0.10, "sram": 0.05, "stacked_dram": 0.05}
    )
    # Expert dispatch per MoE layer (#358): per routed-expert slot on the device, for kernels that
    # visit every slot (tt-metal's dynamic-count sparse_matmul), and per active expert on the
    # busiest device. Zero by default: indexed kernels skip idle slots.
    expert_slot_s: float = 0.0
    expert_active_s: float = 0.0
    prefill_profile: Literal["vllm", "vllm_marlin"] | None = None


@dataclass(frozen=True)
class Plan:
    """A split plus placement (§1).

    ``placement`` maps a tensor class (``attn_qkv``, ``mlp``, ``expert``, ``kv``, ...) to tier
    fractions; classes not listed default to ``default_placement``. ``expert_tiers`` optionally
    assigns each routed expert (by index) to a tier, overriding the ``expert`` fractions; with
    tiers below the first this is cold-expert tiering (§2), realisable only in HAL mode.
    ``layer_placement`` overrides the class placement for individual layers (by layer index).
    ``redundant_experts`` (with expert parallelism) adds that many replicas of the hottest
    experts and balances expert load over the EP devices (EPLB-style, :func:`balanced_experts`);
    0 keeps experts in contiguous blocks (vLLM's default ``linear`` placement).
    """

    tp: int = 1
    pp: int = 1
    dp: int = 1
    expert_parallel: bool = False
    stage_layers: tuple[int, ...] | None = None
    weight_format: str = "bf16"
    expert_format: str | None = None  # routed experts; the weight format when None
    kv_format: str = "bf16"
    state_format: str | None = None  # recurrent SSM state (Gated DeltaNet); BF16 when None
    act_format: str = "bf16"
    compute_format: str | None = None
    placement: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    default_placement: Mapping[str, float] | None = None
    expert_tiers: Sequence[str] | None = None
    groups_in_flight: int = 1
    layer_placement: Mapping[int, Mapping[str, Mapping[str, float]]] = field(default_factory=dict)
    redundant_experts: int = 0
    lora: Mapping[str, int] | None = None  # {"adapters": slots, "rank": max rank}

    expert_alignment: int | None = None  # physical matrix granularity per routed-expert shard
    software_dequant: float | None = None  # non-native narrow-weight GEMM rate in (0, 1]
    expert_row_padding: str | None = None  # per-expert M-tile padding ("marlin" or None)
    prefill_allreduce: str | None = None  # vLLM BF16 tensor-parallel fabric

    def __post_init__(self) -> None:
        a = self.expert_alignment
        if a is not None and (type(a) is not int or not 1 <= a <= 65535):
            raise ValueError("expert_alignment must be an integer in [1, 65535]")
        sd = self.software_dequant
        if sd is not None and (
            isinstance(sd, bool)
            or not isinstance(sd, (int, float))
            or not math.isfinite(sd)
            or not (0.0 < float(sd) <= 1.0)
        ):
            raise ValueError("software_dequant must be a finite number in (0, 1]")
        erp = self.expert_row_padding
        if erp is not None and erp != "marlin":
            raise ValueError("expert_row_padding must be 'marlin' or None")
        if self.prefill_allreduce not in (None, "nvlink4", "nvlink5"):
            raise ValueError("prefill_allreduce must be 'nvlink4', 'nvlink5' or None")

    @property
    def devices(self) -> int:
        return self.tp * self.dp * self.pp

    @property
    def states_format(self) -> str:
        return self.state_format or "bf16"

    def to_json(self) -> str:
        """The plan in the Rust core's JSON form (``lamport_core::cost::Plan``)."""
        return json.dumps({
            "tp": self.tp, "pp": self.pp, "dp": self.dp, "expert_parallel": self.expert_parallel,
            "stage_layers": None if self.stage_layers is None else list(self.stage_layers),
            "weight_format": self.weight_format, "kv_format": self.kv_format,
            **({"expert_format": self.expert_format} if self.expert_format else {}),
            **({"expert_alignment": self.expert_alignment} if self.expert_alignment else {}),
            **(
                {"software_dequant": float(self.software_dequant)}
                if self.software_dequant is not None
                else {}
            ),
            **(
                {"expert_row_padding": self.expert_row_padding}
                if self.expert_row_padding is not None
                else {}
            ),
            **({"prefill_allreduce": self.prefill_allreduce} if self.prefill_allreduce else {}),
            **({"state_format": self.state_format} if self.state_format else {}),
            "act_format": self.act_format, "compute_format": self.compute_format,
            "placement": {k: dict(v) for k, v in self.placement.items()},
            "default_placement": None if self.default_placement is None
            else dict(self.default_placement),
            "expert_tiers": None if self.expert_tiers is None else list(self.expert_tiers),
            "groups_in_flight": self.groups_in_flight,
            "layer_placement": {str(k): {c: dict(f) for c, f in v.items()}
                                for k, v in self.layer_placement.items()},
            "redundant_experts": self.redundant_experts,
            **({"lora": dict(self.lora)} if self.lora else {}),
        })  # fmt: skip

    def stages(self, n_layers: int) -> tuple[int, ...]:
        """Layers per stage; even split with the remainder on the first stages by default."""
        if self.stage_layers is not None:
            if sum(self.stage_layers) != n_layers or len(self.stage_layers) != self.pp:
                raise ValueError("stage_layers must have pp entries summing to the layer count")
            return self.stage_layers
        base, rem = divmod(n_layers, self.pp)
        return tuple(base + (1 if s < rem else 0) for s in range(self.pp))


@dataclass(frozen=True)
class State:
    """The decode state of one in-flight group (§1).

    ``contexts`` holds one context length per request of the group (``B_g = len(contexts)``).
    ``expert_popularity`` is ``p_e`` per expert with ``sum = top_k``; ``None`` means uniform.
    """

    contexts: FloatArray
    prefill_tokens: int = 0
    prefill_context: int = 0
    prefill_images: float = 0.0  # images the vision encoder processes in this step
    spec_k: int = 0
    acceptance: tuple[float, ...] = ()
    expert_popularity: FloatArray | None = None
    source_engine: str | None = None  # set by a measured workload, absent for ordinary plans

    @property
    def batch(self) -> int:
        return len(self.contexts)

    def to_json(self) -> str:
        """The state in the Rust core's JSON form (``lamport_core::cost::State``)."""
        pop = self.expert_popularity
        return json.dumps({
            "contexts": [float(x) for x in self.contexts],
            "prefill_tokens": int(self.prefill_tokens),
            "prefill_context": int(self.prefill_context),
            "prefill_images": float(self.prefill_images),
            "spec_k": int(self.spec_k),
            "acceptance": [float(a) for a in self.acceptance],
            "expert_popularity": None if pop is None else [float(x) for x in pop],
            **({"source_engine": self.source_engine} if self.source_engine is not None else {}),
        })  # fmt: skip

    def tokens_per_step(self) -> float:
        """§5: 1 + sum_j prod_{i<=j} a_i."""
        if len(self.acceptance) != self.spec_k:
            raise ValueError("acceptance must have spec_k entries")
        return 1.0 + float(np.sum(np.cumprod(self.acceptance))) if self.spec_k else 1.0


# --------------------------------------------------------------------------------------------
# Machine helpers


_UNSCALED_FORMAT = {
    "nvfp4": "fp4",
    "mxfp4": "fp4",
    "mxfp8": "fp8",
    "mxint8": "int8",
    "mxint4": "int4",
}


# Relative margin within which two read limits are the same limit (step.rs ``TIE_REL``): rounding
# in how the times are summed mustn't decide which one is named.
_TIE_REL = 1e-12


def _outranks(t: float, best: float) -> bool:
    """Whether a limit of ``t`` s replaces ``best`` as the bottleneck (ties keep the first)."""
    return t > best * (1.0 + _TIE_REL)


def _unscaled(fmt: str) -> str:
    return _UNSCALED_FORMAT.get(fmt, fmt)


def _marlin_block_m(tokens: float, top_k: int, experts: int) -> int:
    """Tile size ``block_size_m`` selected by vLLM's Marlin MoE kernel, floored at 16.

    Pinned to vLLM v0.22.0 (commit ``0b3ba88f165976e77ca5e6a7a3f5bba4562b80af``),
    ``vllm/model_executor/layers/fused_moe/experts/marlin_moe.py`` lines 325-331."""
    if experts <= 0 or tokens <= 0.0 or top_k <= 0:
        return 16
    avg = tokens * top_k / experts
    block = 64
    for b in (8, 16, 32, 48, 64):
        block = b
        if avg / b < 0.9:
            break
    return max(block, 16)


def _expected_padded_rows(lam: float, block_m: int) -> float:
    """Expected padded row count ``E[ceil(N / block_m) * block_m]`` for ``N ~ Poisson(lam)``."""
    if lam <= 0.0:
        return 0.0
    if block_m <= 1:
        return lam
    if lam > 4.0 * block_m:
        return lam + 0.5 * (block_m - 1)
    k_max = int(lam + 6.0 * math.sqrt(max(lam, 1.0)) + 2 * block_m)
    pk = math.exp(-lam)
    e_pad = 0.0
    for k in range(1, k_max + 1):
        pk *= lam / k
        if pk < 1e-14 and k > lam:
            break
        padded = ((k + block_m - 1) // block_m) * block_m
        e_pad += pk * padded
    return e_pad


def _expected_padded_row_ratio(
    tokens: float, pop: FloatArray | None, experts: int, top_k: int, block_m: int
) -> float:
    """Expected padded-to-unpadded routed row ratio across all experts."""
    if tokens <= 0.0 or experts <= 0 or top_k <= 0 or block_m <= 1:
        return 1.0
    denom = tokens * top_k
    if pop is not None:
        padded = sum(_expected_padded_rows(tokens * float(pe), block_m) for pe in pop)
        return max(padded / denom, 1.0)
    lam = denom / experts
    return max(_expected_padded_rows(lam, block_m) / lam, 1.0)


class MachineView:
    """Read-only accessors over a normalized machine dict."""

    def __init__(self, m: Mapping[str, Any]):
        self.m = m
        self.paths = {p["id"]: p for p in m["device"]["paths"]}
        self.tiers = {t["name"]: t for t in m["device"]["tiers"]}
        self.tier_order = [t["name"] for t in m["device"]["tiers"]]
        self.nodes = {n["id"]: n for n in m.get("shared_nodes", [])}
        self.cost_kind: str = m["cost_kind"]
        self.compute = m["device"]["compute"]

    def tier_bw(self, tier: str) -> float:
        t = self.tiers[tier]
        bw = float(self.paths[t["path"]]["read_bytes_per_s"])
        cap = t.get("read_bytes_per_s")
        return min(bw, float(cap)) if cap else bw

    def peak(self, fmt: str) -> float:
        peaks = self.compute["peak_flops_per_s"]
        if fmt in peaks:
            return float(peaks[fmt])
        base = _unscaled(fmt)
        if base in peaks:
            return float(peaks[base])
        # Fall back to the fastest format no narrower than the requested one is not knowable;
        # use the bf16 peak if present, else the smallest listed peak (conservative).
        return float(peaks.get("bf16", min(peaks.values())))

    def level_for(self, n: int) -> tuple[float, float]:
        """(alpha_s, beta_bytes_per_s) for a group of n consecutive devices (innermost first).
        On a mesh level (``link_bytes_per_s``) the group uses its k - 1 direct links to the other
        k units it spans."""
        if n <= 1:
            return 0.0, math.inf
        cum, alpha, beta = 1, 0.0, math.inf
        for lvl in self.m["topology"]:
            if lvl["devices"] > 1:
                alpha = max(alpha, float(lvl["hop_ns"]) * 1e-9)
                b = float(lvl["bytes_per_s"])
                link = lvl.get("link_bytes_per_s")
                if link is not None:
                    k = min(-(-n // cum), lvl["devices"])
                    b = min(b, (k - 1) * float(link))
                beta = min(beta, b)
            cum *= lvl["devices"]
            if cum >= n:
                return alpha, beta
        raise ValueError(f"group of {n} devices exceeds the machine ({cum})")

    def node_sharers(self, node: str, plan_devices: int) -> int:
        devs = self.nodes[node]["devices"]
        return plan_devices if devs == "all" else min(len(devs), plan_devices)


# --------------------------------------------------------------------------------------------
# Expectation of the slowest device (§2)


def balanced_experts(p: FloatArray, ep: int, redundant: int) -> list[list[tuple[int, float]]]:
    """EPLB-style expert placement: ``(expert, share of its load)`` on each of ``ep`` devices.

    1. Replicas: ``redundant`` times, give one more replica to the expert with the highest load
       per replica ``p_e / r_e`` (ties: lowest index), never more than ``ep`` per expert.
    2. Packing: replicas in decreasing load order (ties: lowest expert index) go to the device
       with the least load (ties: lowest index) that has a free slot and no replica of that
       expert. Every device has ``(E + redundant) / ep`` slots.

    Deterministic; the Rust core implements the same steps. O(R·E + (E+R)·ep).
    """
    e = len(p)
    if (e + redundant) % ep:
        raise ValueError(f"experts + redundant_experts ({e} + {redundant}) must divide by EP {ep}")
    reps = [1] * e
    for _ in range(redundant):
        best = -1
        for i in range(e):
            if reps[i] < ep and (best < 0 or p[i] / reps[i] > p[best] / reps[best]):
                best = i
        if best < 0:
            raise ValueError("more redundant experts than EP devices can hold")
        reps[best] += 1
    items = sorted(
        ((float(p[i] / reps[i]), i) for i in range(e) for _ in range(reps[i])),
        key=lambda x: (-x[0], x[1]),
    )
    slots = (e + redundant) // ep
    load = [0.0] * ep
    held: list[list[tuple[int, float]]] = [[] for _ in range(ep)]
    for share_load, i in items:
        best = -1
        for d in range(ep):
            free = len(held[d]) < slots and all(j != i for j, _ in held[d])
            if free and (best < 0 or load[d] < load[best]):
                best = d
        if best < 0:
            raise ValueError("cannot place expert replicas on distinct devices")
        held[best].append((i, 1.0 / reps[i]))
        load[best] += share_load
    return held


def device_expert_moments(
    groups: Sequence[Sequence[tuple[int, float]]],
    p: FloatArray,
    tokens: float,
    rho: float,
    per_expert: float,
    *,
    mask: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Mean and variance of expert bytes read per device. A replica with share ``s`` of expert
    ``e`` is touched with probability ``1 - (1 - s·p_e)^(rho·T)``."""
    mu, var = [], []
    for g in groups:
        idx = np.array([e for e, _ in g], dtype=np.int64)
        share = np.array([s for _, s in g], dtype=np.float64)
        t = touched_probability(np.asarray(p)[idx] * share, tokens, rho)
        if mask is not None:
            t = t * np.asarray(mask)[idx]
        mu.append(float(np.sum(t)) * per_expert)
        var.append(float(np.sum(t * (1.0 - t))) * per_expert * per_expert)
    return np.array(mu), np.array(var)


def touched_probability(p: FloatArray, tokens: float, rho: float) -> FloatArray:
    """P(expert touched in a step) = 1 - (1 - p_e)^(rho * T)  (§2 †)."""
    return np.asarray(1.0 - np.power(1.0 - np.clip(p, 0.0, 1.0), rho * tokens), dtype=np.float64)


def expected_max_normal(mu: FloatArray, var: FloatArray) -> float:
    """E[max_d X_d] for independent X_d ~ N(mu_d, var_d) truncated at 0 (times are >= 0).

    Computed as the integral of 1 - prod_d Phi((x - mu_d) / sd_d) over x >= 0 on a fine grid.
    Complexity O(D * G) for G = 4096 grid points.
    """
    mu = np.asarray(mu, dtype=np.float64)
    sd = np.sqrt(np.maximum(np.asarray(var, dtype=np.float64), 0.0))
    if mu.size == 0:
        return 0.0
    if np.all(sd == 0):
        return float(max(mu.max(), 0.0))
    hi = float(np.max(mu + 8.0 * sd))
    if hi <= 0:
        return 0.0
    x = np.linspace(0.0, hi, 4097)
    z = (x[None, :] - mu[:, None]) / np.where(sd > 0, sd, 1.0)[:, None]
    cdf = np.where(sd[:, None] > 0, special.ndtr(z), (x[None, :] >= mu[:, None]).astype(float))
    integrand = 1.0 - np.prod(cdf, axis=0)
    return float(np.trapezoid(integrand, x))


class RankLoad(NamedTuple):
    """Work of the busiest DP rank in one step."""

    contexts: FloatArray
    query_tokens: float
    ep_tokens: float


# --------------------------------------------------------------------------------------------
# Results


@dataclass
class LayerCost:
    """Cost of one layer on the slowest device of its stage (§3)."""

    index: int
    t_read: float
    t_comp: float
    t_sync: float
    t_cold: float
    t_layer: float
    bottleneck: str


@dataclass
class StepResult:
    """Decode step of one plan and state."""

    feasible: bool
    tokens_per_step: float
    t_cpu: float
    stage_times: list[float]
    cycle: float
    tpot: float
    throughput: float
    t_draft: float
    layers: list[LayerCost]
    capacity_used: dict[str, float]  # bytes per device per tier (worst stage)
    capacity_limit: dict[str, float]
    realisable_engine: bool  # False if the plan uses HAL-only features (cold-expert tiering)
    notes: list[str] = field(default_factory=list)
    padding_waste: float = 0.0
    t_encoder: float = 0.0  # vision encoder time, in stage_times[0]


# --------------------------------------------------------------------------------------------
# The model


class CostModel:
    """Reference cost model for one (model, machine) pair."""

    def __init__(self, model: ModelLayers, machine: Mapping[str, Any], calib: Calib | None = None):
        self.model = model
        self.mv = MachineView(machine)
        self.calib = calib or Calib()
        self.activation_bw = self._activation_bandwidth()
        self.draft_cm = None if model.draft is None else CostModel(model.draft, machine, calib)

    # ---- speculative decoding (s5) ----------------------------------------------------------

    def drafter(self) -> tuple[CostModel, tuple[Layer, ...], bool] | None:
        """``(cost model, layers, own head)``: the draft model, else the MTP layers (which
        share this model's head), else ``None``."""
        if self.draft_cm is not None:
            return self.draft_cm, self.draft_cm.model.layers, True
        if self.model.mtp_layers:
            return self, self.model.mtp_layers, False
        return None

    @staticmethod
    def drafter_plan(plan: Plan, own_head: bool) -> Plan:
        """The plan the drafter runs with (as the Rust core's ``drafter_plan``): with a
        ``draft`` placement all of its weights and KV sit there (MTP layers still read the
        target's head); without one, MTP layers keep the plan and a draft model takes the
        default placement. One stage, the plan's TP and DP."""
        draft = plan.placement.get("draft")
        if not own_head and draft is None:
            return plan
        default: Mapping[str, float] | None
        if draft is not None:
            placement = {k: v for k, v in plan.placement.items() if not own_head and k == "lm_head"}
            default = dict(draft)
        else:
            placement, default = {}, plan.default_placement
        return dataclasses.replace(
            plan, layer_placement={}, pp=1, stage_layers=None, placement=placement,
            default_placement=default, expert_tiers=None if own_head else plan.expert_tiers,
        )  # fmt: skip

    @staticmethod
    def drafter_state(state: State, own_head: bool) -> State:
        return State(
            contexts=state.contexts,
            expert_popularity=None if own_head else state.expert_popularity,
        )

    def _drafter_or_raise(self) -> tuple[CostModel, tuple[Layer, ...], bool]:
        d = self.drafter()
        if d is None:
            raise ValueError(
                "speculative decoding needs a drafter: this model has no MTP layers, "
                "so give a draft model"
            )
        return d

    def draft_time(self, plan: Plan, state: State, hal: bool = False) -> float:
        """``k`` sequential drafter passes (its layers, then its or the shared head)."""
        if not state.spec_k:
            return 0.0
        cm, layers, own_head = self._drafter_or_raise()
        dplan = self.drafter_plan(plan, own_head)
        dstate = self.drafter_state(state, own_head)
        per_pass = sum(cm._layer_cost(m, dplan, dstate, hal)[0].t_layer for m in layers)
        per_pass += cm._head_time(dplan, dstate)
        return state.spec_k * per_pass

    def drafter_bytes(self, plan: Plan, state: State) -> dict[str, float]:
        """Bytes per tier the drafter stores on the last stage when speculating: its weights,
        its KV for every request, and a draft model's embedding and head."""
        if not state.spec_k:
            return {}
        cm, layers, own_head = self._drafter_or_raise()
        dplan = self.drafter_plan(plan, own_head)
        dstate = self.drafter_state(state, own_head)
        ranks = cm._rank_contexts(dstate, dplan)
        kvb, sb = fmt_bytes(dplan.kv_format), fmt_bytes(dplan.states_format)
        used: dict[str, float] = {}
        for layer in layers:
            for tier, b in cm._layer_weight_bytes(layer, dplan).items():
                used[tier] = used.get(tier, 0.0) + b
            kv = dplan.groups_in_flight * stored_bytes(layer, ranks, dstate, kvb, sb)
            kv *= cm._kv_share(layer, dplan)
            for tier, f in cm._fractions(dplan, "kv", layer.index).items():
                used[tier] = used.get(tier, 0.0) + kv * f
        if own_head:
            b = cm.model.vocab_params * fmt_bytes(dplan.weight_format)
            for tier, f in cm._fractions(dplan, "lm_head").items():
                used[tier] = used.get(tier, 0.0) + b / dplan.tp * f
        return used

    # ---- placement ------------------------------------------------------------------------

    def _fractions(self, plan: Plan, cls: str, layer: int | None = None) -> dict[str, float]:
        frac = None
        if layer is not None and layer in plan.layer_placement:
            frac = plan.layer_placement[layer].get(cls)
        frac = frac or plan.placement.get(cls) or plan.default_placement
        if frac is None:
            frac = {self.mv.tier_order[0]: 1.0}
        total = sum(frac.values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"placement of {cls!r} sums to {total}, not 1")
        for t in frac:
            if t not in self.mv.tiers:
                raise ValueError(f"placement of {cls!r} names unknown tier {t!r}")
        return dict(frac)

    def _expert_tier_list(self, plan: Plan, n_experts: int) -> list[str] | None:
        if plan.expert_tiers is None:
            return None
        if len(plan.expert_tiers) != n_experts:
            raise ValueError("expert_tiers must name a tier for every routed expert")
        return list(plan.expert_tiers)

    # ---- per-layer pieces -----------------------------------------------------------------

    def _dense_bytes(self, layer: Layer, plan: Plan) -> dict[str, dict[str, float]]:
        """Per device: tier -> class -> bytes of non-expert weights."""
        wb = fmt_bytes(plan.weight_format)
        out: dict[str, dict[str, float]] = {}
        for t in layer.tensors:
            if t.shard == "expert" or t.cls == "hash_table":
                continue
            b = t.params * t.count * shard_factor(t, layer, plan.tp) * wb
            for tier, f in self._fractions(plan, t.cls, layer.index).items():
                out.setdefault(tier, {}).setdefault(t.cls, 0.0)
                out[tier][t.cls] += b * f
        return out

    def _ep_size(self, plan: Plan) -> int:
        return plan.tp * plan.dp if plan.expert_parallel else 1

    def _expert_devices(
        self, layer: Layer, plan: Plan, p: FloatArray
    ) -> list[list[tuple[int, float]]]:
        """``(expert, share)`` on each EP device: contiguous blocks, or balanced with
        ``plan.redundant_experts`` replicas."""
        assert layer.moe is not None
        ep = self._ep_size(plan)
        if plan.redundant_experts == 0:
            return [
                [(int(e), 1.0) for e in a] for a in np.array_split(np.arange(layer.moe.experts), ep)
            ]
        if not plan.expert_parallel or ep < 2:
            raise ValueError("redundant_experts needs expert parallelism over >= 2 devices")
        if plan.expert_tiers is not None:
            raise ValueError("redundant_experts can't be combined with expert_tiers")
        return balanced_experts(p, ep, plan.redundant_experts)

    def _expert_slots(self, layer: Layer, plan: Plan) -> int:
        """Routed-expert copies on the fullest EP device."""
        assert layer.moe is not None
        ep = self._ep_size(plan)
        return -(-(layer.moe.experts + plan.redundant_experts) // ep)

    def _popularity(self, layer: Layer, state: State) -> FloatArray:
        assert layer.moe is not None
        e, k = layer.moe.experts, layer.moe.top_k
        if state.expert_popularity is None:
            return np.full(e, k / e)
        p = np.asarray(state.expert_popularity, dtype=np.float64)
        if p.shape != (e,):
            raise ValueError(f"expert_popularity must have {e} entries")
        if abs(p.sum() - k) > 1e-6 * k:
            raise ValueError(f"expert_popularity must sum to top_k = {k}")
        return p

    def _rank_contexts(self, state: State, plan: Plan) -> list[FloatArray]:
        """Requests of the group spread over DP ranks (longest-first, round-robin)."""
        c = np.sort(np.asarray(state.contexts, dtype=np.float64))[::-1]
        return [c[r :: plan.dp] for r in range(plan.dp)]

    def _tokens(self, state: State, plan: Plan) -> tuple[list[float], float]:
        """(query tokens per DP rank in the step, tokens reaching the EP group)."""
        per_tok = 1 + state.spec_k
        ranks = self._rank_contexts(state, plan)
        toks = [
            len(r) * per_tok + (state.prefill_tokens if i == 0 else 0) for i, r in enumerate(ranks)
        ]
        return [float(t) for t in toks], float(sum(toks))

    def _slow_rank(self, plan: Plan, state: State) -> tuple[FloatArray, float, float]:
        """(contexts, query tokens, tokens reaching the EP group) of the busiest DP rank."""
        rank_ctx = self._rank_contexts(state, plan)
        rank_tokens, t_ep = self._tokens(state, plan)
        r = max(range(plan.dp), key=lambda i: (rank_tokens[i], float(np.sum(rank_ctx[i]))))
        return rank_ctx[r], rank_tokens[r], t_ep

    def _weights_bound(self) -> bool:
        return self.mv.cost_kind == "in_memory_compute" and bool(
            self.mv.m["device"].get("weights_bound_to_compute")
        )

    def _kv_share(self, layer: Layer, plan: Plan) -> float:
        """Fraction of a layer's KV one device holds: by KV heads; latent caches replicate."""
        if not layer.kv_heads:
            return 1.0
        return math.ceil(layer.kv_heads / plan.tp) / layer.kv_heads

    @staticmethod
    def lora_elements(layer: Layer, plan: Plan) -> float:
        """LoRA elements of one adapter slot of ``layer`` on one device: ``A`` (r x in) and
        ``B`` (out x r), split as vLLM shards adapters."""
        if not plan.lora:
            return 0.0
        tp = plan.tp
        kv_share = math.ceil(layer.kv_heads / tp) / layer.kv_heads if layer.kv_heads else 1.0
        per = {"col": lambda i, o: i + o / tp, "kv": lambda i, o: i + o * kv_share,
               "row": lambda i, o: i / tp + o, "rep": lambda i, o: i + o}  # fmt: skip
        return float(plan.lora["rank"] * sum(per[s](i, o) for i, o, s in layer.lora))

    def lora_stored_bytes(self, layer: Layer, plan: Plan) -> float:
        """The preallocated adapter slots of ``layer`` on one device (BF16)."""
        return (plan.lora["adapters"] if plan.lora else 0) * self.lora_elements(layer, plan) * 2

    def lora_read_bytes(self, layer: Layer, plan: Plan, requests: float) -> float:
        """Adapter bytes a step reads: one slot per distinct adapter, at most one per request."""
        if not plan.lora:
            return 0.0
        return min(plan.lora["adapters"], requests) * self.lora_elements(layer, plan) * 2

    def _dense_and_kv_reads(
        self, layer: Layer, plan: Plan, state: State, ctx: FloatArray, prefill: bool
    ) -> dict[str, float]:
        """Bytes read per tier on one device: non-expert weights and KV (§2, §4)."""
        compute_tier = self.mv.tier_order[0]
        bound = self._weights_bound()
        reads: dict[str, float] = {}
        for tier, by_cls in self._dense_bytes(layer, plan).items():
            if bound and tier == compute_tier:
                continue  # in-memory compute: resident weights have no read cost (§4)
            reads[tier] = reads.get(tier, 0.0) + sum(by_cls.values())
        pre = float(state.prefill_context) if prefill else None
        kv = kv_read_bytes(
            layer, ctx, pre, fmt_bytes(plan.kv_format), fmt_bytes(plan.states_format)
        )
        kv *= self._kv_share(layer, plan)
        for tier, f in self._fractions(plan, "kv", layer.index).items():
            reads[tier] = reads.get(tier, 0.0) + kv * f
        lora = self.lora_read_bytes(layer, plan, len(ctx) + (1 if prefill else 0))
        if lora:
            for tier, f in self._fractions(plan, "attn_qkv", layer.index).items():
                if not (bound and tier == compute_tier):
                    reads[tier] = reads.get(tier, 0.0) + lora * f
        return reads

    def _expert_elements(self, layer: Layer, plan: Plan) -> int:
        """Full expert including any local matrix padding and the original biases."""
        moe = layer.moe
        assert moe is not None
        a = plan.expert_alignment
        if a is None:
            return moe.params_per_expert
        h, i = self.model.hidden, moe.intermediate
        block = a if plan.expert_parallel else a * max(1, plan.tp)
        hp = (h + a - 1) // a * a
        ip = (i + block - 1) // block * block
        return moe.params_per_expert + 3 * (hp * ip - h * i)

    def _expert_reads(
        self, layer: Layer, plan: Plan, state: State, t_ep: float, reads: dict[str, float]
    ) -> tuple[float, bool]:
        """Add expected routed-expert reads of the slowest EP device to ``reads``.

        Returns ``(t_cold, uses_cold_tiering)``: with per-expert tiers, experts outside the first
        tier are fetched after the gate runs, so their time is on the critical path (§2).
        """
        assert layer.moe is not None
        moe = layer.moe
        mv = self.mv
        p = self._popularity(layer, state)
        ep = self._ep_size(plan)
        per_expert = self._expert_elements(layer, plan) * fmt_bytes(
            plan.expert_format or plan.weight_format
        )
        if ep == 1:
            per_expert /= plan.tp
        ptouch = touched_probability(p, t_ep, self.calib.rho)
        groups = self._expert_devices(layer, plan, p)
        first = mv.tier_order[0]
        bound = self._weights_bound()

        def slowest(mask: FloatArray) -> float:
            mu, var = device_expert_moments(groups, p, t_ep, self.calib.rho, per_expert, mask=mask)
            return expected_max_normal(mu, var)

        tier_of = self._expert_tier_list(plan, moe.experts)
        if tier_of is None:
            # Every expert is split across tiers in the same proportions.
            emax = slowest(np.ones(moe.experts))
            for tier, f in self._fractions(plan, "expert", layer.index).items():
                if not (bound and tier == first):
                    reads[tier] = reads.get(tier, 0.0) + emax * f
            return 0.0, False
        t_cold, cold = 0.0, False
        for tier in sorted(set(tier_of)):
            mask = np.array([tier_of[e] == tier for e in range(moe.experts)], dtype=np.float64)
            emax = slowest(mask)
            if tier == first:
                if not bound:
                    reads[tier] = reads.get(tier, 0.0) + emax
                continue
            cold = True
            lat = float(mv.paths[mv.tiers[tier]["path"]].get("latency_ns", 0.0)) * 1e-9
            p_any = 1.0 - float(np.prod(1.0 - ptouch[mask > 0]))
            t_cold += p_any * lat + emax / mv.tier_bw(tier)
        return t_cold, cold

    def _read_time(self, plan: Plan, reads: dict[str, float]) -> tuple[float, str]:
        """§3: tiers on one path add; paths run in parallel; shared nodes cap all their users."""
        mv = self.mv
        path_time: dict[str, float] = {}
        path_bytes: dict[str, float] = {}
        for tier, nbytes in reads.items():
            path = mv.tiers[tier]["path"]
            path_time[path] = path_time.get(path, 0.0) + nbytes / mv.tier_bw(tier)
            path_bytes[path] = path_bytes.get(path, 0.0) + nbytes
        best, label = 0.0, "none"
        node_bytes: dict[str, float] = {}
        for path, secs in path_time.items():
            lat = float(mv.paths[path].get("latency_ns", 0.0)) * 1e-9
            if _outranks(secs + lat, best):
                label = f"read:{path}"
            best = max(best, secs + lat)
            for node in mv.paths[path].get("via", []):
                node_bytes[node] = node_bytes.get(node, 0.0) + path_bytes[path]
        for node, nbytes in node_bytes.items():
            secs = (
                nbytes * mv.node_sharers(node, plan.devices) / float(mv.nodes[node]["bytes_per_s"])
            )
            if _outranks(secs, best):
                label = f"node:{node}"
            best = max(best, secs)
        return best, label

    def _compute_format(self, plan: Plan) -> str:
        if plan.compute_format:
            return plan.compute_format
        peaks = self.mv.compute["peak_flops_per_s"]
        if plan.weight_format in peaks:
            return plan.weight_format
        base = _unscaled(plan.weight_format)
        return base if base in peaks else "bf16"

    def _weight_peak(
        self, fmt: str, cap: float | None = None, software_dequant: float | None = None
    ) -> float:
        peaks = self.mv.compute["peak_flops_per_s"]
        if fmt in peaks or _unscaled(fmt) in peaks:
            p = self.mv.peak(fmt)
            return min(p, cap) if cap is not None else p
        if "bf16" in peaks:
            fallback_fmt, p = "bf16", float(peaks["bf16"])
        else:
            fallback_fmt, raw = min(peaks.items(), key=lambda kv: float(kv[1]))
            p = float(raw)
        if cap is not None:
            p = min(p, cap)
        if software_dequant is not None and fmt_bytes(fmt) < fmt_bytes(fallback_fmt):
            p *= float(software_dequant)
        return p

    def _dense_peak(self, plan: Plan) -> float:
        if plan.compute_format:
            return self.mv.peak(plan.compute_format)
        return self._weight_peak(plan.weight_format, None, plan.software_dequant)

    def _expert_flops(
        self, layer: Layer, plan: Plan, state: State, t_dev: float, t_ep: float
    ) -> float:
        if layer.moe is None:
            return 0.0
        moe = layer.moe
        if self._ep_size(plan) > 1:
            p = self._popularity(layer, state)
            busiest = max(sum(p[e] * s for e, s in g) for g in self._expert_devices(layer, plan, p))
            flops = 2.0 * t_ep * busiest * self._expert_elements(layer, plan)
            moe_tokens = t_ep
        else:
            flops = 2.0 * t_dev * moe.top_k * self._expert_elements(layer, plan) / plan.tp
            moe_tokens = t_dev
        if plan.expert_row_padding == "marlin":
            pop = None if state.expert_popularity is None else self._popularity(layer, state)
            block_m = _marlin_block_m(moe_tokens, moe.top_k, moe.experts)
            flops *= _expected_padded_row_ratio(moe_tokens, pop, moe.experts, moe.top_k, block_m)
        return float(flops)

    def _compute_time(self, layer: Layer, plan: Plan, state: State, load: RankLoad) -> float:
        """§3: active-parameter GEMMs plus attention, per kind and efficiency."""
        ctx, t_dev, t_ep = load
        mv = self.mv
        peaks = mv.compute["peak_flops_per_s"]
        peak = self._dense_peak(plan)
        act_base = _unscaled(plan.act_format)
        if plan.act_format in peaks:
            act_peak = float(peaks[plan.act_format])
        elif act_base in peaks:
            act_peak = float(peaks[act_base])
        else:
            act_peak = peak
        if plan.compute_format:
            expert_peak = peak
        else:
            ef = plan.expert_format or plan.weight_format
            if ef == plan.weight_format:
                expert_peak = peak
            else:
                cap = act_peak if fmt_bytes(ef) < fmt_bytes(plan.act_format) else None
                expert_peak = self._weight_peak(ef, cap, plan.software_dequant)
        eff = mv.compute["efficiency"]
        mm_params = sum(
            t.params * shard_factor(t, layer, plan.tp)
            for t in layer.tensors
            if t.shard != "expert" and t.cls not in ("norm", "hash_table")
        )
        expert_flops = self._expert_flops(layer, plan, state, t_dev, t_ep)
        n_decode = len(ctx) * (1 + state.spec_k)
        prefill = state.prefill_tokens if t_dev > n_decode else 0
        index_q = _index_read_tokens(layer, ctx)
        attn = (
            read_tokens(layer, ctx) * layer.attn_flops_decode
            + float(np.sum(index_q)) * layer.index_flops
        ) * (1 + state.spec_k)
        if prefill:
            n, c0 = prefill, state.prefill_context
            attn += prefill_pairs(layer, n, c0) * layer.attn_flops_prefill
            attn += index_prefill_queries(layer, n, c0) * layer.index_flops
        attn += (n_decode + prefill) * layer.state_flops
        attn /= plan.tp
        lora_params = self.lora_elements(layer, plan)
        dec = n_decode / max(t_dev, 1.0)
        attn_peak = min(act_peak, peak)

        def gemm_time(flops: float, p: float) -> float:
            return float(
                flops * dec / (p * eff["decode"]) + flops * (1 - dec) / (p * eff["prefill"])
            )

        # Only base dense projections use the assumed block-FP4 prefill rate.
        # Input packing stays in the activation streams. See fp4_prefill.py.
        if (
            prefill
            and self._uses_profile(state)
            and plan.weight_format in ("nvfp4", "mxfp4")
            and plan.act_format == "bf16"
            and plan.compute_format is None
            and _unscaled(self._compute_format(plan)) == "fp4"
        ):
            rate = min(eff["prefill"], 0.50)
            dense_time = 2 * mm_params / peak * (n_decode / eff["decode"] + prefill / rate)
            dense_time += gemm_time(2 * t_dev * lora_params, peak)
        else:
            dense_time = gemm_time(2 * t_dev * (mm_params + lora_params), peak)

        return float(
            dense_time
            + gemm_time(expert_flops, expert_peak)
            + attn / (attn_peak * eff["attention"])
        )

    def _sync_time(self, layer: Layer, plan: Plan, state: State, rank: RankLoad) -> float:
        """§6: TP all-reduces; EP dispatch and combine on the most-loaded device."""
        ctx, t_dev, t_ep = rank
        mv = self.mv
        h = self.model.hidden
        ab = fmt_bytes(plan.act_format)
        ep_moe = layer.moe is not None and plan.expert_parallel
        total = 0.0
        if plan.tp > 1:
            alpha, beta = mv.level_for(plan.tp)
            # One all-reduce after the mixer and one after a TP-sharded FFN (none with expert
            # parallelism); a single-mixer hybrid layer (Nemotron-H) has only its own.
            n = int(_has_attention(layer)) + int(_has_ffn(layer) and not ep_moe)
            size = t_dev * h * ab
            reduction = _allreduce(size, plan.tp, alpha, beta)
            if (
                t_dev > len(ctx) * (1 + state.spec_k)
                and plan.act_format == "bf16"
                and plan.prefill_allreduce is not None
                and plan.tp in (2, 4, 8)
                and self._uses_profile(state)
            ):
                # Keep the decode portion at its original cost. Extend the same message
                # along the measured time curve, without starting another collective.
                us, gb_s = _REDUCTIONS[plan.prefill_allreduce][plan.tp]
                pivot = 8 * 1024**2

                def curve(payload: float) -> float:
                    small = min(payload, pivot) * max(us * 1e-6 / pivot, 1 / beta)
                    large = max(payload - pivot, 0.0) / min(gb_s * 1e9, beta)
                    return small + large

                d = len(ctx) * (1 + state.spec_k) * h * ab
                reduction = _allreduce(d, plan.tp, alpha, beta) + (curve(size) - curve(d))
            total += n * reduction
        if ep_moe:
            ep = self._ep_size(plan)
            alpha, beta = mv.level_for(ep)
            p = self._popularity(layer, state)
            load = max(sum(p[e] * s for e, s in g) for g in self._expert_devices(layer, plan, p))
            recv = t_ep * load * h * ab * (ep - 1) / ep
            total += 2 * (alpha + recv / beta)
        return total

    def _expert_dispatch_time(self, layer: Layer, plan: Plan, state: State, t_ep: float) -> float:
        """Expert dispatch of one MoE layer (#358): ``expert_slot_s`` per routed-expert slot on
        the device plus ``expert_active_s`` per active expert on the busiest device."""
        if layer.moe is None:
            return 0.0
        t = self.calib.expert_slot_s * self._expert_slots(layer, plan)
        if self.calib.expert_active_s > 0:
            p = self._popularity(layer, state)
            groups = self._expert_devices(layer, plan, p)
            mu, var = device_expert_moments(groups, p, t_ep, self.calib.rho, 1.0)
            t += self.calib.expert_active_s * expected_max_normal(mu, var)
        return t

    def _uses_profile(self, state: State) -> bool:
        return (
            self.activation_bw > 0
            and state.prefill_tokens > 0
            and state.source_engine in (None, "vllm")
        )

    def _layer_key(self, layer: Layer, state: State) -> Layer:
        """Share equivalent blocks as before whenever the profile cannot affect this step."""
        if self._uses_profile(state):
            return dataclasses.replace(layer, index=0)
        return dataclasses.replace(layer, index=0, norm_streams=0, dense_width=0)

    def _activation_bandwidth(self) -> float:
        """The fallback scales the physical path, not the calibrated weight tier."""
        if self.calib.prefill_profile is None or self.mv.cost_kind != "layerwise":
            return 0.0
        tiers = [
            t
            for t in self.mv.tiers.values()
            if t["kind"] in {"hbm", "gddr"} and "weights" in t["uses"]
        ]
        if not tiers:
            return 0.0
        tier = max(tiers, key=lambda t: t["capacity_bytes"])
        return 0.54 * float(self.mv.paths[tier["path"]]["read_bytes_per_s"])

    def _outer_norms(self, plan: Plan, state: State) -> tuple[float, float]:
        """Placement-independent time at the embedding and the head, respectively."""
        if not self._uses_profile(state):
            return 0.0, 0.0
        stream = self.model.hidden * fmt_bytes(plan.act_format) * state.prefill_tokens
        time = stream / self.activation_bw
        return (2.0 * time if self.model.embedding_norm else 0.0), 4.0 * time

    def _ffn_streams(self, layer: Layer) -> tuple[int, int]:
        """Width of the dense/shared path and number of activation input/output streams.
        Here we can check the gate independently using the inventory's parameter counts
        with or without affine biases, given the logical width of one branch.
        """
        h, moe = self.model.hidden, layer.moe
        if moe is not None:
            width, params = moe.intermediate, moe.params_per_expert
        elif layer.dense_width:
            width = layer.dense_width
            params = sum(t.params * t.count for t in layer.tensors if t.cls == "mlp")
        else:
            return 0, 0
        up_down = 2 * width * h
        streams = 2 if params in (up_down, up_down + width + h) else 3
        return (moe.shared_params // (streams * h) if moe is not None else width), streams

    def _layer_overhead(self, layer: Layer, plan: Plan, state: State, prefill: bool) -> float:
        fixed = 0.0 if self.mv.cost_kind == "dataflow" else self.calib.overhead_layer_s
        if not prefill or not self._uses_profile(state):
            return fixed
        n, h, tp = state.prefill_tokens, self.model.hidden, plan.tp
        ab, kb = fmt_bytes(plan.act_format), fmt_bytes(plan.kv_format)
        elements = float(h * layer.norm_streams)
        width = layer.kv_elements_per_token - (layer.index_kv if layer.compressed else 0)
        kv = width * self._kv_share(layer, plan)
        inputs = 0.0
        if layer.kv_heads and kv:
            q = layer.attn_flops_prefill / (4 * tp)
            elements += 2 * q + kv
            inputs += h + q
        width, streams = self._ffn_streams(layer)
        if width:
            elements += streams * width / tp
            inputs += h + width / tp
        if (
            self.calib.prefill_profile == "vllm_marlin"
            and layer.moe is not None
            and not plan.expert_parallel
            and (plan.expert_format or plan.weight_format) == "mxfp4"
        ):
            k = layer.moe.top_k
            elements += k * streams * layer.moe.intermediate / tp + (k + 1) * h
        pack = 0.0
        if plan.weight_format in {"fp8", "nvfp4", "mxfp4"}:
            pack = inputs * (ab + fmt_bytes(plan.weight_format))
        writes = n * kv
        if layer.compressed:
            ratio, _, stored, index = layer.compressed
            start = state.prefill_context
            writes += ((start + n) // ratio - start // ratio) * (stored + index)
        return fixed + (n * (elements * ab + pack) + writes * (ab + kb)) / self.activation_bw

    def _layer_cost(
        self, layer: Layer, plan: Plan, state: State, hal: bool
    ) -> tuple[LayerCost, bool]:
        """Cost of one layer on the slowest device; second value: uses HAL-only features."""
        ctx, t_dev, t_ep = self._slow_rank(plan, state)
        prefill = t_dev > len(ctx) * (1 + state.spec_k)
        reads = self._dense_and_kv_reads(layer, plan, state, ctx, prefill)
        t_cold, cold = 0.0, False
        if layer.moe is not None:
            t_cold, cold = self._expert_reads(layer, plan, state, t_ep, reads)
        t_read, bottleneck = self._read_time(plan, reads)
        load = RankLoad(ctx, t_dev, t_ep)
        t_comp = self._compute_time(layer, plan, state, load)
        if t_comp > t_read:
            bottleneck = "compute"
        t_sync = self._sync_time(layer, plan, state, load)
        overhead = self._layer_overhead(layer, plan, state, prefill)
        t_layer = (max(t_read, t_comp) + overhead + t_cold + t_sync
                   + self._expert_dispatch_time(layer, plan, state, t_ep))  # fmt: skip
        if t_cold > max(t_read, t_comp):
            bottleneck = "cold_expert"
        cost = LayerCost(layer.index, t_read, t_comp, t_sync, t_cold, t_layer, bottleneck)
        return cost, cold and not hal

    # ---- capacity -------------------------------------------------------------------------

    def _layer_weight_bytes(self, layer: Layer, plan: Plan) -> dict[str, float]:
        """Weight bytes of one layer held by one device, per tier (first EP device for experts)."""
        wb = fmt_bytes(plan.weight_format)
        used = {t: 0.0 for t in self.mv.tier_order}
        lora = self.lora_stored_bytes(layer, plan)
        for tier, f in self._fractions(plan, "attn_qkv", layer.index).items():
            used[tier] += lora * f
        for t in layer.tensors:
            if t.shard != "expert":
                b = t.params * t.count * shard_factor(t, layer, plan.tp) * wb
                for tier, f in self._fractions(plan, t.cls, layer.index).items():
                    used[tier] += b * f
                continue
            assert layer.moe is not None
            ep = self._ep_size(plan)
            eb = fmt_bytes(plan.expert_format or plan.weight_format)
            per_expert = (
                self._expert_elements(layer, plan) * eb * (1.0 if ep > 1 else 1.0 / plan.tp)
            )
            tiers = self._expert_tier_list(plan, layer.moe.experts)
            if tiers is None:
                slots = self._expert_slots(layer, plan)
                for tier, f in self._fractions(plan, "expert", layer.index).items():
                    used[tier] += slots * per_expert * f
            else:
                local = np.array_split(np.arange(layer.moe.experts), ep)[0]
                for e in local:
                    used[tiers[int(e)]] += per_expert
        return used

    def _capacity(
        self,
        plan: Plan,
        state: State,
        layers_by_stage: list[list[Layer]],
        vocab_format: str | None = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Bytes per device per tier on the fullest stage, and the usable limit per tier.

        KV is counted for all ``G`` in-flight groups at the busiest DP rank's context total.
        """
        mv = self.mv
        limit = {
            t: float(mv.tiers[t]["capacity_bytes"])
            * (1 - self.calib.reserve_fraction.get(mv.tiers[t]["kind"], 0.0))
            for t in mv.tier_order
        }
        ranks = self._rank_contexts(state, plan)
        kvb, sb = fmt_bytes(plan.kv_format), fmt_bytes(plan.states_format)
        vocab_bytes = fmt_bytes(vocab_format or plan.weight_format)
        emb = self.model.vocab * self.model.hidden * vocab_bytes / plan.tp
        head = self.model.vocab * self.model.head_width * vocab_bytes / plan.tp
        worst = {t: 0.0 for t in mv.tier_order}
        last = len(layers_by_stage) - 1
        for s, layers in enumerate(layers_by_stage):
            used = {t: 0.0 for t in mv.tier_order}
            for layer in layers:
                for tier, b in self._layer_weight_bytes(layer, plan).items():
                    used[tier] += b
                kv = plan.groups_in_flight * stored_bytes(layer, ranks, state, kvb, sb)
                kv *= self._kv_share(layer, plan)
                for tier, f in self._fractions(plan, "kv", layer.index).items():
                    used[tier] += kv * f
            heads = (["embedding"] if s == 0 else []) + (
                ["lm_head"] if s == last and not (self.model.tied and plan.pp == 1) else []
            )
            for cls in heads:
                b = emb + self.vision_bytes(plan) if cls == "embedding" else head
                for tier, f in self._fractions(plan, cls).items():
                    used[tier] += b * f
            if s == last:
                for tier, b in self.drafter_bytes(plan, state).items():
                    used[tier] += b
            for tier, b in used.items():
                worst[tier] = max(worst[tier], b)
        return worst, limit

    def vision_bytes(self, plan: Plan) -> float:
        """Vision encoder and projector bytes per device, stored with the embedding: BF16,
        matmuls split by tensor parallelism, the rest replicated."""
        if self.model.vision is None:
            return 0.0
        mm, rest, _ = self.model.vision
        return (mm / plan.tp + rest) * 2.0

    def _encoder_time(self, plan: Plan, state: State) -> float:
        """Encoding ``state.prefill_images`` images on the first stage: compute at the plan's
        prefill peak, or one read of the encoder from the embedding's tiers."""
        if state.prefill_images < 0 or not math.isfinite(state.prefill_images):
            raise ValueError("prefill_images must be >= 0")
        if self.model.vision is None or state.prefill_images == 0:
            return 0.0
        comp = (state.prefill_images * self.model.vision[2] / plan.tp) / (
            self.mv.peak(self._compute_format(plan))
            * float(self.mv.compute["efficiency"]["prefill"])
        )
        b = self.vision_bytes(plan)
        read = sum(
            b * f / self.mv.tier_bw(t) for t, f in self._fractions(plan, "embedding").items()
        )
        return max(comp, read)

    # ---- step -----------------------------------------------------------------------------

    def _vocab_sync(self, plan: Plan, state: State, rows: int) -> float:
        """TP embedding reduction on all inputs, ring gather on the selected logits."""
        if plan.tp == 1 or not rows:
            return 0.0
        alpha, beta = self.mv.level_for(plan.tp)
        width = fmt_bytes(plan.act_format)
        inputs = len(state.contexts) + state.prefill_tokens
        reduce = _allreduce(inputs * self.model.hidden * width, plan.tp, alpha, beta)
        logits = rows * self.model.vocab * width
        return reduce + (plan.tp - 1) * alpha + (1 - 1 / plan.tp) * logits / beta

    def _head_time(self, plan: Plan, state: State, sampled_rows: int | None = None) -> float:
        """LM head on the last stage: read the (vocab-parallel) matrix, then the GEMM."""
        mv = self.mv
        wb = fmt_bytes(plan.weight_format if sampled_rows is None else plan.act_format)
        b = self.model.vocab * self.model.head_width * wb / plan.tp
        t_read = 0.0
        for tier, f in self._fractions(plan, "lm_head").items():
            if mv.cost_kind == "in_memory_compute" and tier == mv.tier_order[0]:
                continue
            t_read += b * f / mv.tier_bw(tier)
        if sampled_rows is None:
            tokens, _ = self._tokens(state, plan)
            rows = max(tokens)
            peak = self._dense_peak(plan)
        else:
            rows = float(sampled_rows)
            peak = mv.peak(plan.act_format)
        flops = 2.0 * rows * self.model.vocab * self.model.head_width / plan.tp
        return max(t_read, flops / (peak * float(mv.compute["efficiency"]["decode"])))

    def bucket(self, state: State) -> tuple[int, int] | None:
        """The smallest compiled shape (batch, seq) covering ``state``, if the machine declares
        shape buckets (§4); smallest by padded tokens, then by batch. Raises if none covers it."""
        buckets = (self.mv.m.get("capabilities") or {}).get("shape_buckets")
        if not buckets:
            return None
        need_b = state.batch
        need_s = int(np.ceil(max(state.contexts))) if state.batch else 0
        fits = [(b["batch"] * b["seq"], b["batch"], b["seq"]) for b in buckets
                if b["batch"] >= need_b and b["seq"] >= need_s]  # fmt: skip
        if not fits:
            raise ValueError(f"no compiled shape covers batch {need_b} x seq {need_s}")
        _, b, s = min(fits)
        return b, s

    def padded(self, state: State) -> State:
        """``state`` at its compiled shape (itself without shape buckets)."""
        shape = self.bucket(state)
        if shape is None:
            return state
        return dataclasses.replace(state, contexts=np.full(shape[0], float(shape[1])))

    def step(self, plan: Plan, state: State, hal: bool = False) -> StepResult:
        """Decode step time, TPOT and throughput (§3, §5).

        With shape buckets (§4) the step runs at the padded shape: every slot of the bucket's
        batch at the bucket's sequence length (time, reads and KV capacity), while throughput
        counts only real requests. ``padding_waste`` is the padded share of token positions.
        Prefill chunks are not bucketed (v0.1 limit).
        """
        shape = self.bucket(state)
        if shape is None:
            return self._step(plan, state, hal)
        b, s = shape
        padded = dataclasses.replace(state, contexts=np.full(b, float(s)))
        r = self._step(plan, padded, hal)
        real_b = state.batch
        r.throughput = plan.groups_in_flight * real_b * r.tokens_per_step / r.cycle
        r.padding_waste = 1.0 - float(np.sum(state.contexts)) / (b * s)
        return r

    def stage_overhead(self, plan: Plan, hal: bool) -> float:
        """Engine step overhead each extra pipeline stage pays in series (§5, decision 0013).

        Engines run every stage as its own worker step, so a token pays c0 per stage. Not in HAL
        mode or on dataflow machines, whose stages aren't engine workers.
        """
        if plan.pp > 1 and not hal and self.mv.cost_kind != "dataflow":
            return self.calib.c0_s
        return 0.0

    def sampled_step(self, plan: Plan, state: State, prompts: int) -> StepResult:
        """Generate with one selected position per request and unquantized vocabulary tables."""
        if plan.dp != 1 or plan.pp != 1 or state.spec_k or self.bucket(state) is not None:
            raise ValueError("sampling needs unpadded TP generation")
        if not 0 <= prompts <= state.prefill_tokens or bool(prompts) != bool(state.prefill_tokens):
            raise ValueError("invalid prefill request count")
        return self._step(plan, state, sampled_rows=len(state.contexts) + prompts)

    def _step(
        self, plan: Plan, state: State, hal: bool = False, sampled_rows: int | None = None
    ) -> StepResult:
        if plan.devices > self.mv.m["device_count"]:
            raise ValueError(
                f"plan uses {plan.devices} devices; machine has {self.mv.m['device_count']}"
            )
        layers = list(self.model.layers)
        sizes = plan.stages(len(layers))
        by_stage: list[list[Layer]] = []
        i = 0
        for n in sizes:
            by_stage.append(layers[i : i + n])
            i += n

        costs: list[LayerCost] = []
        engine_ok = True
        cache: dict[tuple[Layer, object], tuple[LayerCost, bool]] = {}
        stage_times: list[float] = []
        input_norm, output_norm = self._outer_norms(plan, state)
        for s, stage in enumerate(by_stage):
            total = input_norm if s == 0 else 0.0
            for layer in stage:
                # Layers with the same structure and the same placement cost the same.
                lp = plan.layer_placement.get(layer.index)
                key = (self._layer_key(layer, state), _freeze(lp))
                if key not in cache:
                    cache[key] = self._layer_cost(layer, plan, state, hal)
                c, cold_not_ok = cache[key]
                costs.append(
                    LayerCost(
                        layer.index, c.t_read, c.t_comp, c.t_sync, c.t_cold, c.t_layer, c.bottleneck
                    )
                )
                engine_ok &= not cold_not_ok
                total += c.t_layer
            if s == len(by_stage) - 1:
                total += output_norm
                total += self._head_time(plan, state, sampled_rows)
                if sampled_rows is not None:
                    total += self._vocab_sync(plan, state, sampled_rows)
            stage_times.append(total)

        # Speculative drafts (§5): k_s sequential passes of the drafter.
        t_draft = self.draft_time(plan, state, hal)
        stage_times[-1] += t_draft
        t_encoder = self._encoder_time(plan, state)
        stage_times[0] += t_encoder

        # Pipeline (§5).
        g = plan.groups_in_flight
        t_cpu = self.calib.c0_s + self.calib.c1_s * state.batch
        hop = 0.0
        if plan.pp > 1:
            a, b = self.mv.level_for(2 * plan.tp * plan.dp)
            tokens, _ = self._tokens(state, plan)
            hop = a + max(tokens) * self.model.hidden * fmt_bytes(plan.act_format) / b
        loop = (
            sum(stage_times)
            + (plan.pp - 1) * (hop + self.stage_overhead(plan, hal))
            + (hop if plan.pp > 1 else 0.0)
            + t_cpu
        )
        cycle = max(g * (max(stage_times) + self.stage_overhead(plan, hal)), g * t_cpu, loop)
        tps = state.tokens_per_step()
        used, limit = self._capacity(
            plan, state, by_stage, plan.act_format if sampled_rows is not None else None
        )
        feasible = all(used[t] <= limit[t] * (1 + 1e-9) for t in used)
        notes = []
        if not feasible:
            notes.append(
                "capacity exceeded: "
                + ", ".join(
                    f"{t} {used[t]:.3e} > {limit[t]:.3e}"
                    for t in used
                    if used[t] > limit[t] * (1 + 1e-9)
                )
            )
        if not engine_ok:
            notes.append("cold-expert tiering is realisable only in HAL mode")
        return StepResult(
            feasible=feasible,
            tokens_per_step=tps,
            t_cpu=t_cpu,
            stage_times=stage_times,
            cycle=cycle,
            tpot=cycle / tps,
            throughput=g * state.batch * tps / cycle,
            t_draft=t_draft,
            layers=costs,
            capacity_used=used,
            capacity_limit=limit,
            realisable_engine=engine_ok,
            notes=notes,
            t_encoder=t_encoder,
        )


def _freeze(placement: Mapping[str, Mapping[str, float]] | None) -> object:
    """Hashable form of one layer's placement."""
    if placement is None:
        return None
    return tuple(sorted((c, tuple(sorted(f.items()))) for c, f in placement.items()))


def _has_attention(layer: Layer) -> bool:
    """The layer has a token mixer: KV, recurrent state or attention projections."""
    return (
        layer.kv_elements_per_token > 0
        or layer.ssm_state > 0
        or any(t.cls in ("attn_qkv", "attn_out") for t in layer.tensors)
    )


def _has_ffn(layer: Layer) -> bool:
    """The layer has feed-forward work: a dense MLP or experts."""
    return layer.moe is not None or any(
        t.cls in ("mlp", "expert", "shared_expert") for t in layer.tensors
    )


# Time growth to 8 MiB in microseconds and sustained payload GB/s above that.
_REDUCTIONS = {
    "nvlink4": {2: (41.2, 300), 4: (48.6, 224), 8: (46.1, 240)},
    "nvlink5": {2: (38.8, 550), 4: (36.4, 392), 8: (31.4, 357)},
}


def _allreduce(nbytes: float, n: int, alpha: float, beta: float) -> float:
    """Best of ring and one-shot all-reduce for n devices (§6)."""
    ring = 2 * (n - 1) * alpha + 2 * (n - 1) / n * nbytes / beta
    one_shot = alpha + (n - 1) * nbytes / beta
    return min(ring, one_shot)


def fill_fastest_first(
    model: ModelLayers,
    machine: Mapping[str, Any],
    plan: Plan,
    state: State,
    calib: Calib | None = None,
) -> Plan:
    """Baseline placement (B1/B2): weights fill tiers fastest first, then KV, by capacity.

    Returns ``plan`` with a ``default_placement`` for weights and a ``kv`` placement.
    """
    cm = CostModel(model, machine, calib)
    probe = dataclasses.replace(plan, placement={}, default_placement=None, expert_tiers=None)
    used, limit = cm._capacity(probe, State(contexts=np.zeros(0)), _stage_split(model, probe))
    first = cm.mv.tier_order[0]
    weights = used[first]
    used_all, _ = cm._capacity(probe, state, _stage_split(model, probe))
    kv = used_all[first] - weights
    remaining = dict(limit)

    def spread(total: float) -> dict[str, float]:
        out: dict[str, float] = {}
        left = total
        for t in cm.mv.tier_order:
            if left <= 0:
                break
            take = min(left, max(remaining[t], 0.0))
            if take > 0:
                out[t] = take
                remaining[t] -= take
                left -= take
        if left > 0:  # does not fit: put the rest in the last tier (capacity check will fail)
            last = cm.mv.tier_order[-1]
            out[last] = out.get(last, 0.0) + left
        s = sum(out.values()) or 1.0
        return {t: b / s for t, b in out.items()}

    wfrac = spread(weights) if weights > 0 else {first: 1.0}
    kfrac = spread(kv) if kv > 0 else {first: 1.0}
    return dataclasses.replace(
        plan, default_placement=wfrac, placement={**plan.placement, "kv": kfrac}
    )


def _stage_split(model: ModelLayers, plan: Plan) -> list[list[Layer]]:
    layers = list(model.layers)
    out, i = [], 0
    for n in plan.stages(len(layers)):
        out.append(layers[i : i + n])
        i += n
    return out


__all__ = [
    "Calib", "CostModel", "LayerCost", "Plan", "State", "StepResult", "Tensor",
    "expected_max_normal", "fill_fastest_first", "fmt_bytes", "touched_probability",
]  # fmt: skip
