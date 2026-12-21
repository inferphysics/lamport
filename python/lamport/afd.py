"""``lamport afd``: attention-FFN disaggregation against colocated decode on the same devices.

Attention-FFN disaggregation (AFD, as in MegaScale-Infer and Step-3) runs each layer's
attention on ``r`` attention instances and its feed-forward network (dense MLP or experts) on
one FFN instance. Activations cross between them twice per layer. The FFN instance sees the
tokens of every attention instance, so expert weights are read once for a larger batch.
Splitting each instance's requests into ``m`` micro-batches overlaps attention, transfer and
FFN (ping-pong).

Both halves are costed by Lamport's own model, unchanged (``CostModel.part``): the attention
half keeps the attention projections, norms, KV cache, recurrent state and the embedding and
LM head; the FFN half keeps the MLP, shared and routed experts and the router. Each half gets
the exact split and placement search on its devices:

* attention instance: ``a`` devices, holding the KV of ``ceil(B / r)`` requests (the
  placement is planned for that), timed on a micro-batch of ``ceil(B / (r·m))``;
* FFN instance: ``f`` devices, timed on a micro-batch of ``ceil(B / m)`` tokens (the experts'
  load statistics follow from that token count);
* transfer, per layer and micro-batch: the micro-batch's activations to the FFN instance and
  back, ``2·(latency + tokens·hidden·2 B / (bandwidth·k))``, in parallel over
  ``k = min(r·a, f)`` devices. On one machine, the latency and per-device bandwidth are those
  of its slowest topology level; across two (``ffn_machine``), the link the caller states.

A step advances all ``B`` requests by one token. Per layer it takes
``max(m · max(T_attn, T_ffn, T_xfer), T_attn + T_xfer + T_ffn)``: the slowest stage once per
micro-batch, but never less than one micro-batch's full path. On top come the attention
instance's head and host time (from its plan at the full ``ceil(B / r)``). The FFN
instance's host time is assumed to overlap. TPOT is the step time; the throughput is
``B / TPOT``.

Every ``(r, a, f, m)`` with ``r·a + f`` devices fitting the machine and ``a``, ``f`` dividing
the device count is evaluated (exact over that space). The answer is compared with the best
colocated plan for the same ``B`` requests on the machine's devices.

**Two machines** (``ffn_machine``): attention instances on the first machine file and the FFN
instance on the second, e.g. attention, which reads the KV cache, on a memory-centric
accelerator and the experts on GPUs. Then ``r·a`` fits the first machine and ``f`` the second,
and the colocated baseline is each machine alone. Comparing them fairly needs their costs,
which the caller weighs: the report gives devices per machine. The ratio closed form of
arXiv 2601.21351 is not used: it assumes linear latency and geometric output lengths,
neither of which holds here, and enumerating ``r`` costs a few plans per value.

Neither vLLM nor SGLang runs AFD out of the box, so Lamport writes no launch settings for it.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lamport import _core, machine, planner

TIE_BAND = 0.10
ACT_BYTES = 2.0  # BF16 activations, as engines send them


@dataclass(frozen=True)
class Side:
    """One half's plan: devices, split, per-layer times on a micro-batch (seconds)."""

    devices: int
    split: dict[str, Any]
    layer_s: list[float]
    extra_s: float  # head, encoder and host time outside the layers (attention side)


@dataclass(frozen=True)
class AfdCandidate:
    """One disaggregated layout and its decode step."""

    attention_instances: int
    attention_devices: int
    ffn_devices: int
    microbatches: int
    tpot_s: float
    throughput_tok_s: float
    attention_s: float  # sums over layers, one micro-batch
    ffn_s: float
    transfer_s: float
    bound: str  # what sets the step: attention | ffn | transfer | latency (one micro-batch path)
    attention_split: dict[str, Any]
    ffn_split: dict[str, Any]

    @property
    def devices(self) -> int:
        return self.attention_instances * self.attention_devices + self.ffn_devices


def _split(best: dict[str, Any]) -> dict[str, Any]:
    p = best["plan"]
    return {k: p[k] for k in ("tp", "dp", "pp", "expert_parallel", "groups_in_flight")}


class AfdPlanner:
    """Enumerates AFD layouts for ``B`` concurrent requests at one context length."""

    def __init__(self, model: str | Path, machine_path: str | Path, *, concurrency: int,
                 context: float, formats: dict[str, Any] | None = None,
                 microbatches: tuple[int, ...] = (1, 2, 3, 4),
                 ffn_machine: str | Path | None = None,
                 link: tuple[float, float] | None = None,
                 calibration: str | Path | None = None,
                 ffn_calibration: str | Path | None = None) -> None:  # fmt: skip
        """``link``: ``(latency_s, bytes_per_s per device)`` between the two machines; needed
        with ``ffn_machine``, ignored without it. ``calibration`` calibrates ``machine_path``
        (and the FFN side when it shares the machine); ``ffn_calibration`` calibrates
        ``ffn_machine``."""
        if ffn_calibration is not None and ffn_machine is None:
            raise ValueError("--ffn-calibration goes with --ffn-machine")
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if formats and formats.get("lora"):
            raise ValueError("attention-FFN disaggregation is not costed with LoRA adapters")
        if ffn_machine is not None and (link is None or not link[1] > 0 or link[0] < 0):
            raise ValueError("two machines need the link between them: latency >= 0 and "
                             "bandwidth > 0")  # fmt: skip
        config = str(planner._config_path(model))
        cal = None if calibration is None else str(calibration)
        self.cm = _core.CostModel(config, str(machine_path), "{}", cal)
        self.cm_ffn = (
            self.cm
            if ffn_machine is None
            else _core.CostModel(
                config,
                str(ffn_machine),
                "{}",
                None if ffn_calibration is None else str(ffn_calibration),
            )
        )
        self.attn, self.ffn = self.cm.part("attention"), self.cm_ffn.part("ffn")
        self.base = json.dumps(formats or {"weight_format": "bf16", "kv_format": "bf16"})
        self.b, self.context = concurrency, float(context)
        self.microbatches = tuple(sorted(set(microbatches)))
        m = machine.load(machine_path).data
        self.machines = [str(m["name"])]
        self.machine_paths = [str(machine_path)] + ([] if ffn_machine is None
                                                    else [str(ffn_machine)])  # fmt: skip
        self.n = int(m["device_count"])
        self.n_ffn = self.n
        self.shared = ffn_machine is None
        if self.shared:
            levels = [lv for lv in m["topology"] if lv["devices"] > 1]
            self.beta = min((float(lv["bytes_per_s"]) for lv in levels), default=math.inf)
            self.alpha = max((float(lv["hop_ns"]) for lv in levels), default=0.0) * 1e-9
        else:
            assert link is not None
            mf = machine.load(ffn_machine).data  # type: ignore[arg-type]
            self.machines.append(str(mf["name"]))
            self.n_ffn = int(mf["device_count"])
            self.alpha, self.beta = float(link[0]), float(link[1])
        cfg = json.loads(Path(planner._config_path(model)).read_text(encoding="utf-8"))
        hidden = cfg.get("hidden_size") or cfg.get("text_config", {}).get("hidden_size")
        if not hidden:
            raise ValueError("the model config gives no hidden_size")
        self.hidden = float(hidden)
        self.sizes = [d for d in range(1, self.n + 1) if self.n % d == 0]
        self.ffn_sizes = [d for d in range(1, self.n_ffn + 1) if self.n_ffn % d == 0]
        self._sides: dict[tuple[str, int, int, int], Side | None] = {}
        self.best: AfdCandidate | None = None

    def _state(self, requests: int) -> str:
        return json.dumps({"contexts": [self.context] * requests})

    def _side(self, which: str, devices: int, hold: int, run: int) -> Side | None:
        """The best plan of one half on ``devices`` holding ``hold`` requests, timed on
        ``run`` of them; ``None`` if it doesn't fit."""
        key = (which, devices, hold, run)
        if key not in self._sides:
            cm = self.attn if which == "attention" else self.ffn
            best = json.loads(cm.search(self.base, self._state(hold), devices, [1], "hal"))["best"]
            side = None
            if best is not None:
                plan = json.dumps(best["plan"])
                step = json.loads(cm.step(plan, self._state(run), True))
                if step["feasible"]:
                    layers = [lc["t_layer"] for lc in step["layers"]]
                    extra = sum(step["stage_times"]) - sum(layers) + step["t_cpu"]
                    side = Side(devices, _split(best), layers, extra)
            self._sides[key] = side
        return self._sides[key]

    def _transfer(self, tokens: int, k: int) -> float:
        if not math.isfinite(self.beta):
            return 0.0
        return 2.0 * (self.alpha + tokens * self.hidden * ACT_BYTES / (self.beta * k))

    def candidate(self, r: int, a: int, f: int, m: int) -> AfdCandidate | None:
        hold = math.ceil(self.b / r)
        mb = math.ceil(hold / m)
        fits = r * a + f <= self.n if self.shared else r * a <= self.n and f <= self.n_ffn
        if mb < 1 or not fits:
            return None
        at = self._side("attention", a, hold, mb)
        ff = self._side("ffn", f, math.ceil(self.b / m), math.ceil(self.b / m))
        if at is None or ff is None or len(at.layer_s) != len(ff.layer_s):
            return None
        tc = self._transfer(math.ceil(self.b / m), min(r * a, f))
        total, sums, bound_votes = (
            0.0,
            [0.0, 0.0, 0.0],
            {"attention": 0.0, "ffn": 0.0, "transfer": 0.0, "latency": 0.0},
        )
        for ta, tf in zip(at.layer_s, ff.layer_s, strict=True):
            stage = max(ta, tf, tc)
            path = ta + tc + tf
            t = max(m * stage, path)
            total += t
            sums[0] += ta
            sums[1] += tf
            sums[2] += tc
            who = "latency" if path > m * stage else "transfer"
            if path <= m * stage and stage in (ta, tf):
                who = "attention" if stage == ta else "ffn"
            bound_votes[who] += t
        tpot = total + at.extra_s
        bound = max(bound_votes, key=lambda k: bound_votes[k])
        return AfdCandidate(r, a, f, m, tpot, self.b / tpot, sums[0], sums[1], sums[2], bound,
                            at.split, ff.split)  # fmt: skip

    def colocated(self) -> list[dict[str, Any]]:
        """The best colocated plan for all ``B`` requests on each machine's devices."""
        out = []
        for name, cm, n in zip(self.machines, (self.cm, self.cm_ffn), (self.n, self.n_ffn),
                               strict=False):  # fmt: skip
            best = json.loads(cm.search(self.base, self._state(self.b), n, [1], "hal"))["best"]
            if best is None:
                continue
            t = float(best["step"]["tpot"])
            out.append({"machine": name, "tpot_s": t, "throughput_tok_s": self.b / t,
                        "devices": n, "split": _split(best)})  # fmt: skip
        return out

    def _room(self, a: int, f: int) -> int:
        """Most attention instances of ``a`` devices beside an FFN instance of ``f``."""
        return (self.n - f) // a if self.shared else self.n // a

    def run(self) -> dict[str, Any]:
        room = self._room
        cands = [c for a in self.sizes for f in self.ffn_sizes for m in self.microbatches
                 for r in range(1, room(a, f) + 1)
                 if (c := self.candidate(r, a, f, m)) is not None]  # fmt: skip
        cands.sort(key=lambda c: (c.tpot_s, c.devices))
        colos = self.colocated()
        colo = min(colos, key=lambda c: c["tpot_s"], default=None)
        best = cands[0] if cands else None
        self.best = best
        if best is None and colo is None:
            verdict = "neither fits"
        elif best is None:
            verdict = "colocate"
        elif colo is None or best.tpot_s * (1 + TIE_BAND) < colo["tpot_s"]:
            verdict = "disaggregate attention and FFN"
        else:
            verdict = "colocate"
        return {
            "schema": "afd-v1",
            "concurrency": self.b,
            "context": self.context,
            "machines": self.machines,
            "devices": self.n if self.shared else [self.n, self.n_ffn],
            "colocated": colo,
            "colocated_each": colos,
            "afd": None if best is None else _cand(best),
            "ratio": (None if best is None or colo is None
                      else colo["tpot_s"] / best.tpot_s),
            "verdict": verdict,
            "tie_band": TIE_BAND,
            "top": [_cand(c) for c in cands[:5]],
            "evaluated": len(cands),
            "transfer": {"latency_s": self.alpha, "bytes_per_s": self.beta,
                         "activation_bytes": ACT_BYTES,
                         "source": "machine topology" if self.shared else "given link"},
        }  # fmt: skip


def _cand(c: AfdCandidate) -> dict[str, Any]:
    return asdict(c) | {"devices": c.devices}


def report(r: dict[str, Any]) -> str:
    """Plain-text summary of :meth:`AfdPlanner.run`."""

    def split(s: dict[str, Any]) -> str:
        return f"tp{s['tp']} dp{s['dp']} pp{s['pp']}" + (" ep" if s["expert_parallel"] else "")

    two = len(r["machines"]) > 1
    where = (f"attention on {r['machines'][0]} ({r['devices'][0]} devices), FFN on "
             f"{r['machines'][1]} ({r['devices'][1]} devices)" if two
             else f"{r['machines'][0]} ({r['devices']} devices)")  # fmt: skip
    lines = [f"decode of {r['concurrency']} requests at context {r['context']:.0f}, {where}; "
             f"{r['evaluated']} AFD layouts evaluated:"]  # fmt: skip
    if not r["colocated_each"]:
        lines.append("  colocated: does not fit")
    for c in r["colocated_each"]:
        lines.append(f"  colocated on {c['machine']}: TPOT {c['tpot_s'] * 1e3:.3f} ms, "
                     f"{c['throughput_tok_s']:,.0f} tok/s ({split(c['split'])})")  # fmt: skip
    for i, a in enumerate(r["top"]):
        head = "  AFD best:  " if i == 0 else "  then:      "
        mb = "micro-batch" if a["microbatches"] == 1 else "micro-batches"
        lines.append(
            f"{head}{a['attention_instances']} attention x {a['attention_devices']} dev "
            f"({split(a['attention_split'])}) + FFN on {a['ffn_devices']} dev "
            f"({split(a['ffn_split'])}), {a['microbatches']} {mb}: TPOT "
            f"{a['tpot_s'] * 1e3:.3f} ms, {a['throughput_tok_s']:,.0f} tok/s, bound by "
            f"{a['bound']}"
        )
    ratio = "" if r["ratio"] is None else f" (best colocated / AFD TPOT {r['ratio']:.2f})"
    lines.append(f"verdict: {r['verdict']}{ratio}; no launch settings are written for AFD")
    if two:
        lines.append("  across two machines, weigh the devices' costs before choosing: this "
                     "compares speed only")  # fmt: skip
    return "\n".join(lines)


def deployment(p: AfdPlanner, c: AfdCandidate) -> dict[str, Any]:
    """The ``deployment-v2`` record of an AFD layout (decision 0018, #284): an ``attention``
    role of ``r`` instances and an ``ffn`` role of one instance, each half's plan, and an
    activations link each way. AFD sizes one batch, so the record gives its concurrency,
    context and step time instead of a request rate; it has no workload or targets."""
    if not math.isfinite(p.beta):
        raise ValueError("no deployment record: the halves share a device, so no link joins them")
    hold = math.ceil(p.b / c.attention_instances)
    run = math.ceil(hold / c.microbatches)
    at = p._side("attention", c.attention_devices, hold, run)
    ff = p._side("ffn", c.ffn_devices, math.ceil(p.b / c.microbatches),
                 math.ceil(p.b / c.microbatches))  # fmt: skip
    assert at is not None and ff is not None

    def ir(cm: Any, side: Side, hold: int) -> dict[str, Any]:
        """The half's plan IR, from the same search that sized it."""
        state = json.loads(p._state(hold))
        r = planner.search_state(cm, json.loads(p.base), state, side.devices, mode="hal")
        if r is None or _split(r) != side.split:
            raise ValueError("no deployment record: the half's plan could not be reproduced")
        out: dict[str, Any] = r["ir"]
        return out

    at_ir, ff_ir = ir(p.attn, at, hold), ir(p.ffn, ff, p.b)
    paths = p.machine_paths
    ids = [Path(x).stem for x in paths]
    if len(ids) == 2 and ids[0] == ids[1]:
        ids = [f"{ids[0]}-attention", f"{ids[1]}-ffn"]
    shas = []
    counts = {}
    for path, n in zip(paths, (p.n, p.n_ffn), strict=False):
        _, sha = _core.load_machine(path)
        shas.append(sha)
        counts[sha] = n
    pools = [{"id": ids[i], "machine_path": paths[i], "machine_sha256": shas[i], "count": 1}
             for i in range(len(paths))]  # fmt: skip
    ffn_pool = ids[-1]
    first_ffn = c.attention_instances * c.attention_devices if p.shared else 0

    roles = [
        {"name": "attention", "kind": "attention", "machine_path": paths[0], "pool": ids[0],
         "machine": 0, "instances": c.attention_instances, "devices_per_instance": at.devices,
         "first_device": 0, "batch": hold, "plan": at_ir},
        {"name": "ffn", "kind": "ffn", "machine_path": paths[-1], "pool": ffn_pool,
         "machine": 0, "instances": 1, "devices_per_instance": ff.devices,
         "first_device": first_ffn, "batch": p.b, "plan": ff_ir},
    ]  # fmt: skip
    src = "machine_topology" if p.shared else "given"
    links = [{"id": f"{a}-{b}", "from": a, "to": b, "carries": "activations",
              "bytes_per_s": p.beta, "latency_s": p.alpha, "source": src}
             for a, b in (("attention", "ffn"), ("ffn", "attention"))]  # fmt: skip
    prediction: dict[str, Any] = {
        "binding_role": "ffn" if c.bound == "ffn" else "attention",
        "concurrency": p.b, "context_tokens": p.context, "tpot_s": c.tpot_s,
    }  # fmt: skip
    if c.bound in ("transfer", "latency"):
        prediction["binding_link"] = "attention-ffn"
    rec = {
        "schema": "deployment-v2",
        "lamport_version": at_ir["provenance"]["lamport_version"],
        "kind": "afd",
        "pools": pools,
        "roles": roles,
        "links": links,
        "prediction": prediction,
    }
    out: dict[str, Any] = json.loads(_core.validate_deployment(json.dumps(rec), json.dumps(counts)))
    return out
