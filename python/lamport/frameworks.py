"""Shardy (JAX) and DTensor (PyTorch) exports of a plan (requirement P12).

A plan's split becomes a device mesh and one sharding per weight, named as in Hugging Face
transformers (version 5, which stores each layer's routed experts as stacked ``[experts, ...]``
tensors). Both exports are ``sharding-v1`` JSON documents (``schemas/sharding-v1.json``) built
from one rule set:

* **Mesh.** Devices ``0..pp·dp·tp`` in the plan IR's order, as a ``(pp, dp, tp)`` grid. Each
  pipeline stage is its own ``(dp, tp)`` mesh over its devices; a weight lives on its stage's
  mesh only.
* **Shardings**, over the stage mesh's axes ``dp`` and ``tp``:
  * attention projections and the MLP are Megatron-style: column-parallel in (``q``/``k``/``v``,
    ``gate``/``up``, MLA's ``q_b``/``kv_b``), row-parallel out (``o``, ``down``);
  * attention data parallelism replicates over ``dp``;
  * routed experts under expert parallelism are split along the expert dimension over
    ``(dp, tp)`` (the EP group is the stage's ``tp·dp`` devices);
  * the embedding and LM head are vocabulary-parallel.
* **Memory.** JAX's ``memory_kind`` from the tier that holds each weight: ``pinned_host`` for
  host memory, ``device`` for any device tier.

What a format can't express is listed in the document's ``notes``, as the engine mapping lists
what an engine rounds or drops; nothing is dropped silently. Loaders that build the framework
objects are :func:`jax_shardings`, :func:`torch_tp_plan` and :func:`torch_placements`; they import
JAX or PyTorch only when called.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

SCHEMA = "sharding-v1"
FRAMEWORKS = ("jax-shardy", "torch-dtensor")

Axis = str | tuple[str, ...] | None
"""A tensor dimension's mesh axes: none (replicated), one, or several (major to minor)."""

_ATTN, _OUT, _MLP, _EXPERT, _SHARED, _ROUTER = (
    "attn_qkv", "attn_out", "mlp", "expert", "shared_expert", "router",
)  # fmt: skip
_COL: tuple[Axis, ...] = ("tp", None)
_ROW: tuple[Axis, ...] = (None, "tp")
_REP: tuple[Axis, ...] = (None, None)

# Fused expert layouts in transformers 5: (gate_up dims, gate_up halves interleaved?).
# "out_in": gate_up [E, 2I, h] and down [E, h, I]; "in_out": gate_up [E, h, 2I], down [E, I, h].
_EXPERT_LAYOUT = {
    "qwen3_moe": ("out_in", False), "mixtral": ("out_in", False),
    "deepseek_v2": ("out_in", False), "deepseek_v3": ("out_in", False),
    "deepseek_v32": ("out_in", False), "kimi_k2": ("out_in", False),
    "glm4_moe": ("out_in", False), "glm4_moe_lite": ("out_in", False),
    "gpt_oss": ("in_out", True), "llama4": ("in_out", False), "ernie4_5_moe": ("out_in", False),
}  # fmt: skip
_SUPPORTED = (
    "llama", "mistral", "mistral3", "ministral3", "granite", "phi3", "qwen2", "qwen3", "smollm3",
    "gemma2", "gemma3_text", "gemma3",
    *_EXPERT_LAYOUT, "llama4_text", "opt",
)  # fmt: skip


class ExportError(ValueError):
    """The plan can't be exported to this format (with the reason)."""


@dataclass(frozen=True)
class Param:
    """One weight (``{i}`` in ``name`` is the layer index, over ``layers``)."""

    name: str
    spec: tuple[Axis, ...]
    cls: str
    layers: tuple[int, int] | None = None
    module: str | None = None  # the module a DTensor ParallelStyle applies to
    style: str | None = None  # colwise | rowwise | vocab | output


@dataclass
class _Ctx:
    tp: int
    dp: int
    ep: bool
    mt: str
    redundant: bool = False
    torch: bool = False
    notes: list[str] = field(default_factory=list)

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    @property
    def decoder(self) -> str:
        return "model.decoder" if self.mt == "opt" else "model"

    @property
    def ep_axis(self) -> Axis:
        return ("dp", "tp") if self.dp > 1 else "tp"


def _linear(
    base: str, cls: str, style: str, *, bias: bool = False, layers: tuple[int, int] | None
) -> list[Param]:
    spec = _COL if style == "colwise" else _ROW if style == "rowwise" else _REP
    out = [
        Param(f"{base}.weight", spec, cls, layers, base, style if style != "replicate" else None)
    ]
    if bias:
        out.append(Param(f"{base}.bias", (spec[0],), cls, layers))
    return out


def _attention(att: Mapping[str, Any], c: _Ctx, layers: tuple[int, int]) -> list[Param]:
    a = f"{c.decoder}.layers.{{i}}.self_attn"
    kind = att["kind"]
    if kind == "mla":
        q = (
            _linear(f"{a}.q_a_proj", _ATTN, "replicate", layers=layers)
            + _linear(f"{a}.q_b_proj", _ATTN, "colwise", layers=layers)
            if att.get("q_lora_rank")
            else _linear(f"{a}.q_proj", _ATTN, "colwise", layers=layers)
        )
        out = q + _linear(f"{a}.kv_a_proj_with_mqa", _ATTN, "replicate", layers=layers)
        out += _linear(f"{a}.kv_b_proj", _ATTN, "colwise", layers=layers)
        if att.get("indexer"):
            for t in ("wq_b", "wk", "weights_proj"):
                out += _linear(f"{a}.indexer.{t}", _ATTN, "replicate", layers=layers)
        _check_div(att["heads"], c.tp, "attention heads", c)
        return out + _linear(f"{a}.o_proj", _OUT, "rowwise", layers=layers)
    if kind != "gqa":
        raise ExportError(f"{kind} attention has no sharding rules yet")
    heads, kv = att["heads"], att["kv_heads"]
    _check_div(heads, c.tp, "attention heads", c)
    kv_style = "colwise"
    if kv % c.tp:
        kv_style = "replicate"
        c.note(f"k_proj/v_proj are replicated over tp: {kv} KV heads don't divide tp={c.tp} "
               "(vLLM and SGLang replicate KV heads the same way)")  # fmt: skip
    bias = bool(att.get("qkv_bias"))
    if c.mt == "phi3":
        # Phi-3 fuses Q/K/V into one qkv_proj whose rows are the Q block then the smaller K
        # and V blocks; one contiguous tp split would hand ranks uneven mixes of the three,
        # so it is listed replicated (engines split each block) and o_proj shards as usual.
        c.note("self_attn.qkv_proj is replicated: its Q, K and V row blocks are concatenated, "
               "so one contiguous split would separate them unevenly (engines split each "
               "block); split the tensor in three to shard it")  # fmt: skip
        out = _linear(f"{a}.qkv_proj", _ATTN, "replicate", layers=layers)
        return out + _linear(f"{a}.o_proj", _OUT, "rowwise", layers=layers)
    out = _linear(f"{a}.q_proj", _ATTN, "colwise", bias=bias, layers=layers)
    out += _linear(f"{a}.k_proj", _ATTN, kv_style, bias=bias, layers=layers)
    out += _linear(f"{a}.v_proj", _ATTN, kv_style, bias=bias, layers=layers)
    proj = "out_proj" if c.mt == "opt" else "o_proj"
    out += _linear(f"{a}.{proj}", _OUT, "rowwise", bias=bool(att.get("out_bias")), layers=layers)
    if att.get("sinks"):
        out.append(Param(f"{a}.sinks", ("tp",), "norm", layers))
        if c.torch:
            c.note("self_attn.sinks (one logit per head) is split by head; DTensor has no "
                   "ParallelStyle for it, so it is in params only")  # fmt: skip
    return out


def _check_div(n: int, tp: int, what: str, c: _Ctx) -> None:
    if n % tp:
        c.note(f"{n} {what} don't divide tp={tp}: shards are uneven")


def _dense(c: _Ctx, layers: tuple[int, int], prefix: str) -> list[Param]:
    m = f"model.layers.{{i}}.{prefix}"
    if c.mt == "phi3":
        # As qkv_proj: gate and up are concatenated halves of gate_up_proj.
        c.note("mlp.gate_up_proj is replicated: its gate and up halves are concatenated, so "
               "one contiguous split would separate them (engines split each half); split "
               "the tensor in two to shard it")  # fmt: skip
        return _linear(f"{m}.gate_up_proj", _MLP, "replicate", layers=layers) + _linear(
            f"{m}.down_proj", _MLP, "rowwise", layers=layers
        )
    return (
        _linear(f"{m}.gate_proj", _MLP, "colwise", layers=layers)
        + _linear(f"{m}.up_proj", _MLP, "colwise", layers=layers)
        + _linear(f"{m}.down_proj", _MLP, "rowwise", layers=layers)
    )


def _moe(ffn: Mapping[str, Any], c: _Ctx, layers: tuple[int, int]) -> list[Param]:
    ff = "feed_forward" if c.mt == "llama4" else "mlp"
    m = f"model.layers.{{i}}.{ff}"
    layout, interleaved = _EXPERT_LAYOUT[c.mt]
    e = f"{m}.experts"
    experts = int(ffn["experts"])
    if c.ep:
        ax = c.ep_axis
        if experts % (c.tp * c.dp):
            c.note(f"{experts} experts don't divide the EP group of {c.tp * c.dp}: uneven shards")
        out = [Param(f"{e}.gate_up_proj", (ax, None, None), _EXPERT, layers),
               Param(f"{e}.down_proj", (ax, None, None), _EXPERT, layers)]  # fmt: skip
        if c.mt == "gpt_oss":
            out += [Param(f"{e}.gate_up_proj_bias", (ax, None), _EXPERT, layers),
                    Param(f"{e}.down_proj_bias", (ax, None), _EXPERT, layers)]  # fmt: skip
        c.note("routed experts are split along the expert dimension over the EP group "
               "(the stage's dp x tp devices)"
               + ("; DTensor has no ParallelStyle for this, so they are in params only"
                  if c.torch else ""))  # fmt: skip
    else:
        # TP inside each expert: the intermediate dimension is split.
        inter = 1 if layout == "out_in" else 2
        gate_up: list[Axis] = [None, None, None]
        if interleaved:
            gate_up[inter] = "tp"
        else:
            c.note("routed experts' fused gate_up_proj is replicated: its gate and up halves "
                   "are concatenated, so one contiguous split would separate them (engines "
                   "split each half); split the tensor in two to shard it")  # fmt: skip
        down: list[Axis] = [None, None, None]
        down[2 if layout == "out_in" else 1] = "tp"
        out = [Param(f"{e}.gate_up_proj", tuple(gate_up), _EXPERT, layers),
               Param(f"{e}.down_proj", tuple(down), _EXPERT, layers)]  # fmt: skip
        if c.mt == "gpt_oss":
            out += [Param(f"{e}.gate_up_proj_bias", (None, "tp"), _EXPERT, layers),
                    Param(f"{e}.down_proj_bias", (None, None), _EXPERT, layers)]  # fmt: skip
    if c.redundant:
        c.note("redundant expert replicas (EPLB) aren't expressible: the export splits the "
               "experts contiguously")  # fmt: skip
    router = "router" if c.mt in ("gpt_oss", "llama4") else "gate"
    out += _linear(f"{m}.{router}", _ROUTER, "replicate", bias=c.mt == "gpt_oss", layers=layers)
    if int(ffn.get("shared_intermediate") or 0):
        shared = "shared_expert" if c.mt == "llama4" else "shared_experts"
        out += _dense(c, layers, f"{ff}.{shared}")
        out = [p if p.cls != _MLP else Param(p.name, p.spec, _SHARED, p.layers, p.module, p.style)
               for p in out]  # fmt: skip
    return out


def _model_type(spec: Mapping[str, Any]) -> str:
    mt = str(spec["source"]["model_type"])
    return {"llama4_text": "llama4", "gemma3": "gemma3_text", "kimi_k2": "deepseek_v3"}.get(mt, mt)


def _params(spec: Mapping[str, Any], c: _Ctx) -> list[Param]:
    out: list[Param] = []
    for g in spec["groups"]:
        if g["role"] != "decoder":
            c.note("MTP layers aren't exported (engines load them separately)")
            continue
        layers = (int(g["start"]), int(g["end"]))
        out += _attention(g["attention"], c, layers)
        ffn = g["ffn"]
        if ffn["kind"] == "moe":
            out += _moe(ffn, c, layers)
        elif c.mt == "opt":
            _check_div(ffn["intermediate"], c.tp, "FFN units", c)
            block = f"{c.decoder}.layers.{{i}}"
            out += _linear(f"{block}.fc1", _MLP, "colwise", bias=ffn["bias"], layers=layers)
            out += _linear(f"{block}.fc2", _MLP, "rowwise", bias=ffn["bias"], layers=layers)
        else:
            out += _dense(c, layers, "feed_forward" if c.mt == "llama4" else "mlp")
    vocab = int(spec["vocab"])
    _check_div(vocab, c.tp, "vocabulary rows", c)
    embed = f"{c.decoder}.embed_tokens"
    out.append(Param(f"{embed}.weight", _COL, "embedding", None, embed, "vocab"))
    if c.mt == "opt":
        # Single-layer ranges follow the stage and memory tier of the adjacent block.
        pos = f"{c.decoder}.embed_positions.weight"
        out.append(Param(pos, _REP, "position_embedding", (0, 1)))
        if spec["learned_embeddings"]["word_dim"] != spec["hidden"]:
            end = int(spec["groups"][-1]["end"])
            out.append(Param(f"{c.decoder}.project_in.weight", _REP, "embedding_proj", (0, 1)))
            out.append(
                Param(f"{c.decoder}.project_out.weight", _REP, "embedding_proj", (end - 1, end))
            )
    if spec.get("tied_embeddings"):
        c.note("lm_head shares the embedding's weight (tied): it takes the embedding's sharding")
    else:
        out.append(Param("lm_head.weight", _COL, "lm_head", None, "lm_head", "output"))
    c.note("parameters not listed (norms and other per-channel vectors) are replicated")
    if spec.get("vision"):
        c.note("the vision encoder and projector aren't exported (only the language model)")
    return out


def _coalesce(params: list[Param]) -> list[Param]:
    """Merge entries that differ only by adjacent layer ranges (groups that split on windows or
    FFN kind keep one entry per weight)."""
    out: list[Param] = []
    index: dict[tuple[Any, ...], int] = {}
    for p in params:
        key = (p.name, p.spec, p.cls, p.module, p.style)
        i = index.get(key)
        if i is not None and p.layers is not None:
            prev = out[i]
            if prev.layers is not None and prev.layers[1] == p.layers[0]:
                out[i] = Param(p.name, p.spec, p.cls, (prev.layers[0], p.layers[1]), p.module,
                               p.style)  # fmt: skip
                continue
        index[key] = len(out)
        out.append(p)
    return out


# ------------------------------------------------------------------------------- memory


def _memory_kind(fractions: Mapping[str, float], kinds: Mapping[str, str], c: _Ctx) -> str:
    if not fractions:
        return "device"
    whole = [t for t, f in fractions.items() if f >= 1 - 1e-9]
    if not whole:
        c.note("fractional tier placement (HAL mode) isn't expressible: such weights are "
               "marked device; use an engine-mode plan for whole-tensor placement")  # fmt: skip
        return "device"
    kind = kinds.get(whole[0], "")
    if kind == "host":
        return "pinned_host"
    if kind in ("nvme", "remote_store"):
        c.note(f"tier {whole[0]} ({kind}) has no JAX memory kind: marked device")
        return "device"
    if len([k for k in kinds.values() if k not in ("host", "nvme", "remote_store")]) > 1:
        c.note("several device-side tiers (e.g. SRAM and LPDDR) all map to JAX memory kind "
               "'device'; per-tier placement inside the device isn't expressible")  # fmt: skip
    return "device"


def _placement_at(ir: Mapping[str, Any], cls: str, layer: int) -> Mapping[str, float]:
    for g in ir["placement"]:
        if g["layers"]["start"] <= layer < g["layers"]["end"]:
            fr: Mapping[str, float] = g["classes"].get(cls) or {}
            return fr
    return {}


def _split_ranges(
    p: Param, ir: Mapping[str, Any], kinds: Mapping[str, str], c: _Ctx
) -> Iterator[tuple[Param, int, str]]:
    """``p`` cut by pipeline stage and by memory kind: (param, stage, memory kind)."""
    stages = ir["split"]["stages"]
    if p.layers is None:
        fr = ir["embedding"] if p.cls == "embedding" else ir["lm_head"]
        stage = 0 if p.cls == "embedding" else len(stages) - 1
        yield p, stage, _memory_kind(fr, kinds, c)
        return
    lo, hi = p.layers
    for s, st in enumerate(stages):
        a, b = max(lo, st["layers"]["start"]), min(hi, st["layers"]["end"])
        start = a
        while start < b:
            kind = _memory_kind(_placement_at(ir, p.cls, start), kinds, c)
            end = start + 1
            while end < b and _memory_kind(_placement_at(ir, p.cls, end), kinds, c) == kind:
                end += 1
            yield Param(p.name, p.spec, p.cls, (start, end), p.module, p.style), s, kind
            start = end


# ------------------------------------------------------------------------------- export


def _sdy_axes(a: Axis) -> str:
    names = () if a is None else (a,) if isinstance(a, str) else a
    return "{" + ", ".join(f'"{n}"' for n in names) + "}"


def _sdy(spec: Sequence[Axis], mesh: str) -> str:
    return f"#sdy.sharding<@{mesh}, [{', '.join(_sdy_axes(a) for a in spec)}]>"


def _placements(spec: Sequence[Axis]) -> list[str]:
    out = []
    for axis in ("dp", "tp"):
        dims = [d for d, a in enumerate(spec)
                if a == axis or (isinstance(a, tuple) and axis in a)]  # fmt: skip
        out.append(f"Shard({dims[0]})" if dims else "Replicate()")
    return out


def export(
    ir: Mapping[str, Any],
    spec: Mapping[str, Any],
    machine: Mapping[str, Any],
    framework: str,
) -> dict[str, Any]:
    """The ``sharding-v1`` document of plan ``ir`` (plan-v1) for ``framework`` (``jax-shardy``
    or ``torch-dtensor``), from the model ``spec`` and the ``machine`` document.

    Raises :class:`ExportError` for a model the rules don't cover."""
    if framework not in FRAMEWORKS:
        raise ExportError(f"framework must be one of {FRAMEWORKS}")
    if str(spec["source"]["model_type"]) not in _SUPPORTED:
        raise ExportError(
            f"{spec['source']['model_type']} has no sharding rules (supported: "
            f"{', '.join(sorted(set(_SUPPORTED)))}); linear-attention (Qwen3-Next, Qwen3.5) "
            "convolution channels aren't grouped by head, so a contiguous split would be wrong"
        )
    split = ir["split"]
    tp, dp, pp = int(split["tp"]), int(split["dp"]), int(split["pp"])
    c = _Ctx(tp, dp, bool(split["expert_parallel"]), _model_type(spec),
             bool(split.get("redundant_experts")), framework == "torch-dtensor")  # fmt: skip
    kinds = {t["name"]: t["kind"] for t in machine["device"]["tiers"]}
    stages = [{"index": s, "layers": [st["layers"]["start"], st["layers"]["end"]],
               "devices": list(range(st["devices"]["start"], st["devices"]["end"]))}
              for s, st in enumerate(split["stages"])]  # fmt: skip
    if split.get("groups_in_flight", 1) > 1:
        c.note("in-flight groups (pipeline micro-batching) are a schedule, not a sharding")
    if pp > 1:
        c.note("pipeline stages are separate meshes; the schedule between them isn't exported")
    params = []
    for p in _coalesce(_params(spec, c)):
        for q, s, kind in _split_ranges(p, ir, kinds, c):
            entry: dict[str, Any] = {"name": q.name, "stage": s, "class": q.cls}
            if q.layers is not None and "{i}" in q.name:
                entry["layers"] = list(q.layers)
            if framework == "jax-shardy":
                entry["partition_spec"] = [list(a) if isinstance(a, tuple) else a for a in q.spec]
                entry["memory_kind"] = kind
                entry["sdy"] = _sdy(q.spec, f"stage{s}")
            else:
                entry["placements"] = _placements(q.spec)
                if q.style:
                    entry["module"], entry["style"] = q.module, q.style
                if kind != "device":
                    c.note("DTensor has no memory placement: weights the plan offloads to host "
                           "memory are listed as on device (use the engine's offload)")  # fmt: skip
            params.append(entry)
    c.note("KV cache placement is the serving engine's; only weights are exported")
    mesh: dict[str, Any] = {"axes": ["pp", "dp", "tp"], "shape": [pp, dp, tp]}
    if framework == "jax-shardy":
        mesh["sdy"] = [f'sdy.mesh @stage{s} = <["dp"={dp}, "tp"={tp}]>' for s in range(pp)]
    return {
        "schema": SCHEMA,
        "framework": framework,
        "provenance": ir["provenance"],
        "names": "transformers>=5 parameter names of the text model (prefix 'model.')",
        "mesh": mesh,
        "stages": stages,
        "params": params,
        "notes": c.notes,
    }


# ------------------------------------------------------------------------------- loaders


def expand(entry: Mapping[str, Any], text_model: str = "model") -> Iterator[str]:
    """The concrete parameter names of one ``params`` entry. ``text_model`` replaces the leading
    ``model`` (e.g. ``model.language_model`` for Gemma 3, Llama 4 or Mistral 3 multimodal
    checkpoints)."""
    name = str(entry["name"])
    if name.startswith("model."):
        name = text_model + name[len("model") :]
    if "layers" not in entry:
        yield name
        return
    lo, hi = entry["layers"]
    for i in range(lo, hi):
        yield name.replace("{i}", str(i))


def jax_shardings(
    doc: Mapping[str, Any], devices: Sequence[Any] | None = None, text_model: str = "model"
) -> dict[str, Any]:
    """``{parameter name: jax.sharding.NamedSharding}`` from a ``jax-shardy`` document."""
    import jax  # noqa: PLC0415 - optional dependency
    import numpy as np  # noqa: PLC0415
    from jax.sharding import Mesh, NamedSharding, PartitionSpec  # noqa: PLC0415

    if doc.get("framework") != "jax-shardy":
        raise ExportError("not a jax-shardy document")
    devs = list(devices if devices is not None else jax.devices())
    _, dp, tp = doc["mesh"]["shape"]
    if len(devs) < math.prod(doc["mesh"]["shape"]):
        raise ExportError(f"the plan needs {math.prod(doc['mesh']['shape'])} devices")
    meshes = [Mesh(np.array([devs[d] for d in st["devices"]]).reshape(dp, tp), ("dp", "tp"))
              for st in doc["stages"]]  # fmt: skip
    out = {}
    for e in doc["params"]:
        spec = PartitionSpec(*[tuple(a) if isinstance(a, list) else a
                               for a in e["partition_spec"]])  # fmt: skip
        sharding = NamedSharding(meshes[e["stage"]], spec, memory_kind=e["memory_kind"])
        for name in expand(e, text_model):
            out[name] = sharding
    return out


def _stage_entries(doc: Mapping[str, Any], stage: int) -> Iterator[Mapping[str, Any]]:
    if doc.get("framework") != "torch-dtensor":
        raise ExportError("not a torch-dtensor document")
    return (e for e in doc["params"] if e["stage"] == stage)


def torch_tp_plan(
    doc: Mapping[str, Any], stage: int = 0, text_model: str = "model"
) -> dict[str, Any]:
    """``{module name: ParallelStyle}`` for ``torch.distributed.tensor.parallel.parallelize_module``
    over the stage's ``tp`` mesh dimension, from a ``torch-dtensor`` document. Expert-parallel
    and per-parameter placements are in :func:`torch_placements`."""
    from torch.distributed.tensor import Replicate  # noqa: PLC0415 - optional dependency
    from torch.distributed.tensor.parallel import (  # noqa: PLC0415
        ColwiseParallel,
        RowwiseParallel,
    )

    styles = {
        "colwise": ColwiseParallel,
        "rowwise": RowwiseParallel,
        "vocab": lambda: RowwiseParallel(input_layouts=Replicate()),
        "output": lambda: ColwiseParallel(output_layouts=Replicate()),
    }
    out = {}
    for e in _stage_entries(doc, stage):
        if "style" not in e:
            continue
        module = {**e, "name": e["module"]}
        for name in expand(module, text_model):
            out[name] = styles[e["style"]]()
    return out


def torch_placements(
    doc: Mapping[str, Any], stage: int = 0, text_model: str = "model"
) -> dict[str, list[Any]]:
    """``{parameter name: [placement on dp, placement on tp]}`` for ``distribute_tensor`` over
    the stage's ``(dp, tp)`` mesh, from a ``torch-dtensor`` document."""
    from torch.distributed.tensor import Replicate, Shard  # noqa: PLC0415 - optional dependency

    def one(text: str) -> Any:
        if text == "Replicate()":
            return Replicate()
        return Shard(int(text.removeprefix("Shard(").removesuffix(")")))

    out = {}
    for e in _stage_entries(doc, stage):
        placements = [one(p) for p in e["placements"]]
        for name in expand(e, text_model):
            out[name] = placements
    return out
