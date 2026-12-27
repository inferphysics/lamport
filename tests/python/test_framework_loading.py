"""The Shardy and DTensor exports load in JAX and PyTorch, and name and fit the real Hugging Face
parameters (P12, #14).

Needs ``jax``, ``torch`` and ``transformers`` (the ``frameworks`` CI job installs CPU builds).
Without them these tests skip, unless ``LAMPORT_REQUIRE_FRAMEWORKS=1``, which makes a missing
package a failure. Models are built on PyTorch's ``meta`` device (no weights) with at most four
decoder layers; the export's names for those layers must all exist with compatible shapes.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
from types import ModuleType
from typing import Any

import pytest

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

from lamport import frameworks
from test_frameworks import ROOT, ir, mach, spec


def _need(name: str) -> ModuleType:
    if os.environ.get("LAMPORT_REQUIRE_FRAMEWORKS") == "1":
        return importlib.import_module(name)
    mod: ModuleType = pytest.importorskip(name)
    return mod


LAYERS = 4
CASES = [  # model, plan IR, transformers model kwargs
    # The tied 49,155-row embedding cannot be evenly partitioned across eight JAX ranks.
    ("granite-3.1-8b-instruct", ir(1, dp=8, layers=40)),
    ("smollm3-3b", ir(8, layers=36)),
    ("llama-3.1-8b", ir(8, layers=32)),
    ("gpt-neox-20b", ir(8, layers=44)),
    ("pythia-2.8b", ir(8, layers=32)),
    ("llama-3.1-8b", ir(4, pp=2, layers=32)),
    ("qwen3-30b-a3b", ir(4, dp=2, ep=True, layers=48)),
    ("qwen3-30b-a3b", ir(8, layers=48)),
    ("gpt-oss-20b", ir(4, layers=24)),
    ("deepseek-v3", ir(8, ep=True, layers=61)),
    ("llama-4-scout", ir(4, dp=2, ep=True, layers=48)),
    ("gemma-3-27b", ir(4, layers=62)),
    ("gemma-2-9b", ir(8, layers=42)),
]
IDS = [f"{m}-tp{p['split']['tp']}dp{p['split']['dp']}pp{p['split']['pp']}" for m, p in CASES]


def _hf_model(name: str) -> Any:
    """The text model, on the meta device, with at most LAYERS decoder layers."""
    torch = _need("torch")
    transformers = _need("transformers")
    cfg = json.loads((ROOT / "models" / name / "config.json").read_text(encoding="utf-8"))
    if cfg["model_type"] in ("llama4", "gemma3"):
        cfg = {
            **cfg["text_config"],
            "model_type": {"llama4": "llama4_text", "gemma3": "gemma3_text"}[cfg["model_type"]],
        }
    config = transformers.AutoConfig.for_model(**cfg)
    config.num_hidden_layers = LAYERS
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:LAYERS]
    with torch.device("meta"):
        return transformers.AutoModelForCausalLM.from_config(config)


def _shapes(model: Any) -> dict[str, tuple[int, ...]]:
    return {k: tuple(v.shape) for k, v in model.named_parameters()}


def _names(doc: dict[str, Any], stage: int | None = None) -> dict[str, dict[str, Any]]:
    """Concrete names of the export within the first LAYERS layers -> entry."""
    out = {}
    for e in doc["params"]:
        if stage is not None and e["stage"] != stage:
            continue
        for n in frameworks.expand(e):
            m = re.search(r"\.layers\.(\d+)\.", n)
            if m is None or int(m.group(1)) < LAYERS:
                out[n] = e
    return out


def _axes(a: Any) -> tuple[str, ...]:
    return () if a is None else (a,) if isinstance(a, str) else tuple(a)


@pytest.mark.parametrize(("name", "plan"), CASES, ids=IDS)
def test_jax_and_shardy_load(name: str, plan: dict[str, Any]) -> None:
    jax = _need("jax")
    doc = frameworks.export(plan, spec(name), mach("h100x8-nvlink"), "jax-shardy")
    shapes = _shapes(_hf_model(name))
    names = _names(doc)
    assert set(names) <= set(shapes), sorted(set(names) - set(shapes))[:5]
    shardings = frameworks.jax_shardings(doc)
    mesh = dict(zip(doc["mesh"]["axes"], doc["mesh"]["shape"], strict=True))
    for n, e in names.items():
        shard = shardings[n].shard_shape(shapes[n])
        want = tuple(
            d // math.prod(mesh[a] for a in _axes(axis))
            for d, axis in zip(shapes[n], e["partition_spec"], strict=True)
        )
        assert shard == want, (n, shard, want)
    # Shardy: every mesh and sharding attribute parses and verifies in JAX's MLIR context,
    # attached to function arguments of the real shapes.
    from jax._src.interpreters import mlir  # noqa: PLC0415
    from jax._src.lib.mlir import ir as mir  # noqa: PLC0415

    args = []
    for i, (n, e) in enumerate(sorted(names.items())):
        dims = "x".join(str(d) for d in shapes[n])
        args.append(f"%a{i}: tensor<{dims}xbf16> {{sdy.sharding = {e['sdy']}}}")
    text = "\n".join(doc["mesh"]["sdy"]) + (
        f"\nfunc.func @plan({', '.join(args)}) {{\n  return\n}}"
    )
    with mlir.make_ir_context(), mir.Location.unknown():
        module = mir.Module.parse(text)
        assert module.operation.verify()
    del jax


def test_jax_memory_kinds_on_device() -> None:
    jax = _need("jax")
    np = _need("numpy")
    plan = ir(2, layers=32)
    plan["placement"] = [{"layers": {"start": 0, "end": 32},
                          "classes": {"mlp": {"host": 1.0}, "attn_qkv": {"hbm": 1.0}}}]  # fmt: skip
    doc = frameworks.export(plan, spec("llama-3.1-8b"), mach("h100x8-nvlink"), "jax-shardy")
    s = frameworks.jax_shardings(doc)
    up, q = s["model.layers.0.mlp.up_proj.weight"], s["model.layers.0.self_attn.q_proj.weight"]
    assert (up.memory_kind, q.memory_kind) == ("pinned_host", "device")
    x = jax.device_put(np.zeros((8, 4), np.float32), up)  # placed for real
    assert x.sharding.memory_kind == "pinned_host"


@pytest.mark.parametrize(("name", "plan"), CASES, ids=IDS)
def test_dtensor_loads(name: str, plan: dict[str, Any]) -> None:
    torch = _need("torch")
    dist = importlib.import_module("torch.distributed")
    fake = importlib.import_module("torch.testing._internal.distributed.fake_pg")
    dm = importlib.import_module("torch.distributed.device_mesh")
    dt = importlib.import_module("torch.distributed.tensor")
    tp_mod = importlib.import_module("torch.distributed.tensor.parallel")

    doc = frameworks.export(plan, spec(name), mach("h100x8-nvlink"), "torch-dtensor")
    pp, dp, tp = doc["mesh"]["shape"]
    if not dist.is_initialized():
        dist.init_process_group("fake", store=fake.FakeStore(), rank=0, world_size=8)
    mesh = dm.init_device_mesh("cpu", (pp, dp, tp), mesh_dim_names=("pp", "dp", "tp"))
    stage_mesh = mesh["dp", "tp"]  # this rank (0) is in stage 0
    model = _hf_model(name)
    shapes = _shapes(model)
    names = _names(doc, stage=0)
    assert set(names) <= set(shapes), sorted(set(names) - set(shapes))[:5]
    modules = dict(model.named_modules())
    styles = {k: v for k, v in frameworks.torch_tp_plan(doc).items() if k in modules}
    want_modules = {m for e in doc["params"] if e["stage"] == 0 and "module" in e
                    for m in frameworks.expand({**e, "name": e["module"]})}  # fmt: skip
    assert {m for m in want_modules if re.search(r"layers\.(\d+)\.", m) is None
            or int(re.search(r"layers\.(\d+)\.", m).group(1)) < LAYERS} <= set(modules)  # type: ignore[union-attr]  # fmt: skip
    tp_mod.parallelize_module(model, stage_mesh["tp"], styles)
    params = dict(model.named_parameters())
    for n, placements in frameworks.torch_placements(doc).items():
        if n not in names:
            continue
        if names[n].get("style"):  # applied by the TP plan over the tp dimension
            p = params[n]
            assert isinstance(p, dt.DTensor), n
            assert list(p.placements) == placements[1:], (n, p.placements)
        else:  # placed directly over (dp, tp)
            t = dt.distribute_tensor(torch.empty(shapes[n], device="meta"), stage_mesh,
                                     placements)  # fmt: skip
            local = list(shapes[n])
            for size, pl in zip((dp, tp), placements, strict=True):
                if isinstance(pl, dt.Shard):
                    local[pl.dim] = math.ceil(local[pl.dim] / size)
            assert tuple(t.to_local().shape) == tuple(local), n
