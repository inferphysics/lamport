"""Piecewise cost surface for one colocated public-calibration measurement.

Use two probes of Rust for prefill compute. Read time is affine in inverse
bandwidth. Each transformer layer contributes the larger of read and compute,
plus its collective. Only the one-level, HBM-only model is handled here.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from lamport import public
from serving_trace import Trace

# The widely spaced probes avoid subtracting nearly identical compute times.
_PROBE = 2048.0
_BYTES = {"bf16": 2.0, "fp8": 1.0, "mxfp4": 4.25 / 8, "nvfp4": 4.5 / 8}


@dataclass
class Surface:
    """One row per state, with one or more repeated layer types per state."""

    tp: int
    layers: int
    latency: float
    head_read: float
    fixed: np.ndarray
    per_link: np.ndarray
    head_flops_s: np.ndarray
    layer: np.ndarray

    def cycle(self, values: dict[str, float]) -> np.ndarray:
        index, compute, slope, read, count = self.layer.T
        h = values["hop"]
        b = values["bw"]
        n = self.tp
        ring = 2 * (n - 1) * (h + self.per_link / n)
        one_shot = h + (n - 1) * self.per_link
        sync = 2 * self.layers * np.minimum(ring, one_shot)
        head = np.maximum(self.head_read / b, self.head_flops_s)
        times = np.maximum(
            compute + slope * (1 / values["prefill"] - 1), self.latency + (read - self.latency) / b
        )
        body = np.bincount(index.astype(int), weights=count * times, minlength=len(self.fixed))
        return self.fixed + body + head + sync + values["c0"]

    def aggregate(self, weights: np.ndarray) -> dict[str, np.ndarray]:
        """For a mean TPOT, coalesce identical layer and collective terms."""
        groups: Counter[tuple[float, float, float]] = Counter()
        for j, comp, slope, read, count in self.layer:
            if weights[int(j)] > 0:
                groups[comp, slope, read] += count * weights[int(j)]
        tab = np.asarray([(*k, w) for k, w in groups.items()])
        return dict(
            base=np.array(
                [self.tp, self.layers, self.latency, self.head_read, weights @ self.fixed]
            ),
            tab=tab,
            extra=np.array([weights, self.per_link, self.head_flops_s]),
        )

    def paths(self, ticks: Trace) -> dict[str, np.ndarray]:
        """Keep only states on a path to a first token and remap the path indices."""
        selected, inv = np.unique(ticks.state, return_inverse=True)
        lookup = np.full(len(self.fixed), -1)
        lookup[selected] = np.arange(len(selected))
        rows = lookup[self.layer[:, 0].astype(int)]
        tab = self.layer[rows >= 0].copy()
        tab[:, 0] = rows[rows >= 0]
        return dict(
            base=np.array([self.tp, self.layers, self.latency, self.head_read]),
            tab=tab,
            extra=np.array([self.fixed, self.per_link, self.head_flops_s])[:, selected],
            seq=np.column_stack([ticks.request, inv]),
        )


class Probe:
    """The probes use no fitted values, only the base machine and its model."""

    def __init__(self, root: Path, base: dict[str, Any]):
        self.root = root
        self.base = base
        self.sp = public.space(base, ("hop", "c0"))
        self.start = dict(zip(self.sp.names, self.sp.start, strict=True)) | {
            "bw": 1.0,
            "prefill": 1.0,
        }
        self.fast = public.Predictor(root, base, public.space(base, (), self.start))
        self.slow = public.Predictor(
            root, base, public.space(base, (), self.start | {"prefill": 1 / _PROBE})
        )

    def surface(self, p: public.Point, states: list[str], *, sampled: bool = False) -> Surface:
        base = self.base
        plan = public._plan(p, self.sp.tier)
        cm = self.fast._cm(p.model, self.fast.sp.start)
        slow = self.slow._cm(p.model, self.slow.sp.start)
        cfg = json.loads((self.root / "models" / p.model / "config.json").read_bytes())
        device = base["device"]
        (path,) = [a for a in device["paths"] if a["id"] == "hbm"]
        n = p.tp
        if (
            path.get("via")
            or p.expert_parallel
            or p.dp != 1
            or p.pp != 1
            or json.loads(plan)["act_format"] != "bf16"
            or n < 1
        ):
            raise ValueError("requires one colocated tensor-parallel group on HBM")
        (topology,) = base["topology"]
        total = topology["bytes_per_s"]
        link = min(total, (n - 1) * topology.get("link_bytes_per_s", total)) if n > 1 else 1.0
        fmt = "bf16" if sampled else p.weight_format
        compute = device["compute"]
        peak = compute["peak_flops_per_s"]["fp4" if fmt.endswith("fp4") else fmt]
        latency = path["latency_ns"] * 1e-9
        width = cfg["hidden_size"]
        layers = cfg["num_hidden_layers"]
        elements = cfg["vocab_size"] * width / n
        head_read = _BYTES[fmt] * elements / self.sp.nominal_bw
        head_time = 2 * elements / (peak * compute["efficiency"]["decode"])
        tokens = []
        table = []
        other = []
        for index, payload in enumerate(states):
            state = json.loads(payload)
            prompt = state.get("prefill_tokens", 0)
            tokens.append(len(state["contexts"]) + prompt)
            if sampled:
                a = json.loads(cm.sampled_step(plan, payload, int(prompt > 0)))
                b = json.loads(slow.sampled_step(plan, payload, 1)) if prompt else a
            else:
                a = json.loads(cm.step(plan, payload))
                b = json.loads(slow.step(plan, payload)) if prompt else a
            if not a["feasible"] or not b["feasible"] or len(a["layers"]) != layers or a["t_draft"]:
                raise ValueError("unsupported step")
            group = Counter(
                (x["t_comp"], y["t_comp"], x["t_read"])
                for x, y in zip(a["layers"], b["layers"], strict=True)
            )
            body = 0.0
            for (lo, hi, read), count in group.items():
                if read < latency or (hi > lo) != bool(prompt):
                    raise ValueError("unexpected layer terms")
                table.append((index, lo, (hi - lo) / (_PROBE - 1), read, count))
                body += count * max(lo, read)
            other.append(a["cycle"] - body)
        per = np.array(tokens) * width * 2 / link
        head = (
            np.full(len(tokens), p.concurrency * head_time)
            if sampled
            else np.array(tokens) * head_time
        )
        h = self.start["hop"]
        sync = 2 * layers * np.minimum(2 * (n - 1) * (h + per / n), h + (n - 1) * per)
        fixed = np.array(other) - (sync + np.maximum(head, head_read) + self.start["c0"])
        if fixed.min() < 0:
            raise ArithmeticError("unaccounted device cost")
        return Surface(n, layers, latency, head_read, fixed, per, head, np.asarray(table))

    def analytical(self, p: public.Point) -> dict[str, np.ndarray] | None:
        """The existing public predictor uses the sampled head and up to one prompt."""
        if not public._samples_last_position(p) or p.concurrency > p.osl or p.single_batch:
            raise ValueError("requires sampled mean TPOT with at most one mixed prompt")
        try:
            self.fast.predict(p, self.fast.sp.start)
        except ValueError as exc:
            if "does not fit" in str(exc):
                return None
            raise
        pop = public._expert_popularity(self.root, self.base, p)
        c = p.concurrency
        fraction = (c - 1) / p.osl
        weights = np.array([1 - fraction, fraction]) if fraction else np.ones(1)
        states = []
        for i in range(len(weights)):
            state: dict[str, Any] = dict(
                contexts=[p.isl + p.osl / 2] * (c - i), prefill_tokens=i * p.isl, prefill_context=0
            )
            if pop is not None:
                state["expert_popularity"] = list(pop)
            states.append(json.dumps(state))
        return self.surface(p, states, sampled=True).aggregate(weights)
