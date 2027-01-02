"""Shardy and DTensor exports (P12): mesh, shardings, memory kinds, stages and notes, checked
against the plan. Loading them in JAX and PyTorch is test_framework_loading.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from lamport import frameworks, machine, planner
from lamport import model as lmodel
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "schemas" / "sharding-v1.json").read_text(encoding="utf-8"))


def spec(name: str) -> dict[str, Any]:
    out: dict[str, Any] = lmodel.from_hf_config(ROOT / "models" / name / "config.json").spec
    return out


def mach(name: str) -> dict[str, Any]:
    return machine.load(ROOT / "machines" / f"{name}.yaml").data


def ir(tp: int, dp: int = 1, pp: int = 1, ep: bool = False, layers: int = 0) -> dict[str, Any]:
    """A plan IR with this split and every weight on the first tier (cuts layers evenly)."""
    per = layers // pp
    stages = [{"layers": {"start": s * per, "end": layers if s == pp - 1 else (s + 1) * per},
               "devices": {"start": s * tp * dp, "end": (s + 1) * tp * dp}}
              for s in range(pp)]  # fmt: skip
    split = {"tp": tp, "dp": dp, "pp": pp, "expert_parallel": ep, "groups_in_flight": 1,
             "stages": stages}  # fmt: skip
    return {"split": split, "placement": [], "lm_head": {}, "embedding": {},
            "provenance": {"model": "x"}}  # fmt: skip


def export(
    plan: dict[str, Any], model: str, framework: str, machine_name: str = "h100x8-nvlink"
) -> dict[str, Any]:
    doc = frameworks.export(plan, spec(model), mach(machine_name), framework)
    jsonschema.validate(doc, SCHEMA)
    return doc


def by_name(doc: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for p in doc["params"]:
        out.setdefault(p["name"], []).append(p)
    return out


def one(doc: dict[str, Any], suffix: str) -> dict[str, Any]:
    hits: list[dict[str, Any]] = [p for p in doc["params"] if p["name"].endswith(suffix)]
    assert len(hits) == 1, (suffix, hits)
    return hits[0]


def test_expert_parallel_moe_from_a_real_plan() -> None:
    r = planner.plan(ROOT / "models" / "qwen3-30b-a3b", ROOT / "machines" / "h100x8-nvlink.yaml",
                     concurrency=64, context=4096, mode="engine")  # fmt: skip
    assert r is not None
    split = r["ir"]["split"]
    assert split["expert_parallel"] and split["dp"] > 1
    jx = export(r["ir"], "qwen3-30b-a3b", "jax-shardy")
    assert jx["mesh"]["shape"] == [split["pp"], split["dp"], split["tp"]]
    assert one(jx, "self_attn.q_proj.weight")["partition_spec"] == ["tp", None]
    assert one(jx, "self_attn.o_proj.weight")["partition_spec"] == [None, "tp"]
    gate_up = one(jx, "experts.gate_up_proj")
    assert gate_up["partition_spec"] == [["dp", "tp"], None, None]
    assert gate_up["sdy"] == '#sdy.sharding<@stage0, [{"dp", "tp"}, {}, {}]>'
    assert one(jx, "mlp.gate.weight")["partition_spec"] == [None, None]
    assert one(jx, "embed_tokens.weight")["partition_spec"] == ["tp", None]
    dt = export(r["ir"], "qwen3-30b-a3b", "torch-dtensor")
    assert one(dt, "experts.down_proj")["placements"] == ["Shard(0)", "Shard(0)"]
    q = one(dt, "self_attn.q_proj.weight")
    assert (q["placements"], q["style"]) == (["Replicate()", "Shard(0)"], "colwise")
    assert any("ParallelStyle" in n for n in dt["notes"])
    assert not any("ParallelStyle" in n for n in jx["notes"])


def test_kv_heads_below_tp_and_fused_experts_without_ep() -> None:
    doc = export(ir(8, layers=48), "qwen3-30b-a3b", "jax-shardy")  # 4 KV heads, tp=8
    assert one(doc, "k_proj.weight")["partition_spec"] == [None, None]
    assert any("4 KV heads don't divide tp=8" in n for n in doc["notes"])
    assert one(doc, "experts.gate_up_proj")["partition_spec"] == [None, None, None]
    assert one(doc, "experts.down_proj")["partition_spec"] == [None, None, "tp"]  # [E, h, I]
    assert any("concatenated" in n for n in doc["notes"])


def test_gpt_oss_interleaved_experts_split_without_ep() -> None:
    doc = export(ir(4, layers=24), "gpt-oss-20b", "jax-shardy")
    assert one(doc, "experts.gate_up_proj")["partition_spec"] == [None, None, "tp"]  # [E, h, 2I]
    assert one(doc, "experts.gate_up_proj_bias")["partition_spec"] == [None, "tp"]
    assert one(doc, "experts.down_proj")["partition_spec"] == [None, "tp", None]  # [E, I, h]
    assert one(doc, "self_attn.sinks")["partition_spec"] == ["tp"]
    assert one(doc, "q_proj.bias")["partition_spec"] == ["tp"]
    assert not any("concatenated" in n for n in doc["notes"])


def test_mla_moe_with_dense_layers_and_mtp() -> None:
    doc = export(ir(8, ep=True, layers=61), "deepseek-v3", "torch-dtensor")
    names = by_name(doc)
    assert names["model.layers.{i}.mlp.gate_proj.weight"][0]["layers"] == [0, 3]
    assert names["model.layers.{i}.mlp.experts.gate_up_proj"][0]["layers"] == [3, 61]
    assert one(doc, "q_b_proj.weight")["style"] == "colwise"
    assert one(doc, "kv_a_proj_with_mqa.weight")["placements"] == ["Replicate()", "Replicate()"]
    assert one(doc, "kv_b_proj.weight")["style"] == "colwise"
    assert one(doc, "shared_experts.down_proj.weight")["style"] == "rowwise"
    assert any("MTP layers" in n for n in doc["notes"])


def test_glm4_moe_and_lite_exports() -> None:
    doc = export(ir(8, ep=True, layers=92), "glm-4.5", "jax-shardy")
    names = by_name(doc)
    assert names["model.layers.{i}.mlp.gate_proj.weight"][0]["layers"] == [0, 3]
    assert names["model.layers.{i}.mlp.experts.gate_up_proj"][0]["layers"] == [3, 92]
    assert one(doc, "q_proj.bias")["partition_spec"] == ["tp"]
    assert "model.layers.{i}.self_attn.o_proj.bias" not in names
    assert any("MTP layers" in n for n in doc["notes"])

    flash = export(ir(4, ep=True, layers=47), "glm-4.7-flash", "torch-dtensor")
    fnames = by_name(flash)
    assert fnames["model.layers.{i}.mlp.gate_proj.weight"][0]["layers"] == [0, 1]
    assert fnames["model.layers.{i}.mlp.experts.gate_up_proj"][0]["layers"] == [1, 47]
    assert one(flash, "q_b_proj.weight")["style"] == "colwise"
    assert one(flash, "kv_a_proj_with_mqa.weight")["placements"] == ["Replicate()", "Replicate()"]


def test_granite_tied_uneven_vocabulary() -> None:
    doc = export(ir(8, layers=40), "granite-3.1-8b-instruct", "torch-dtensor")
    assert not any(p["name"] == "lm_head.weight" for p in doc["params"])
    assert any("49155 vocabulary rows" in note for note in doc["notes"])
    for proj in ("q_proj", "k_proj", "v_proj"):
        assert one(doc, f"self_attn.{proj}.weight")["placements"] == ["Replicate()", "Shard(0)"]


def test_opt_projected_vocabulary_and_positions() -> None:
    plan = ir(4, pp=2, layers=24)
    plan["placement"] = [
        {"layers": {"start": 0, "end": 1}, "classes": {"position_embedding": {"host": 1.0}}},
        {"layers": {"start": 23, "end": 24}, "classes": {"embedding_proj": {"host": 1.0}}},
    ]
    doc = export(plan, "opt-350m", "jax-shardy")
    assert one(doc, "embed_tokens.weight")["partition_spec"] == ["tp", None]
    assert "lm_head.weight" not in by_name(doc)
    for name, stage, kind in (
        ("embed_positions", 0, "pinned_host"),
        ("project_in", 0, "device"),
        ("project_out", 1, "pinned_host"),
    ):
        p = one(doc, f"model.decoder.{name}.weight")
        assert (p["stage"], p["memory_kind"]) == (stage, kind)
        assert p["partition_spec"] == [None, None]
        assert list(frameworks.expand(p)) == [p["name"]]

    full = export(ir(8, layers=40), "opt-13b", "torch-dtensor")
    assert not any(".project_" in p["name"] for p in full["params"])
    assert one(full, "self_attn.out_proj.weight")["style"] == "rowwise"
    assert one(full, "self_attn.out_proj.bias")["placements"] == ["Replicate()", "Replicate()"]
    assert one(full, "fc1.bias")["placements"] == ["Replicate()", "Shard(0)"]
    assert one(full, "fc2.weight")["placements"] == ["Replicate()", "Shard(1)"]


def test_opt_untied_head_and_no_projection_bias(tmp_path: Path) -> None:
    cfg = json.loads((ROOT / "models/opt-350m/config.json").read_bytes())
    cfg.update(enable_bias=False, tie_word_embeddings=False)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    model = lmodel.from_hf_config(path)
    doc = frameworks.export(
        ir(4, pp=2, layers=24), model.spec, mach("h100x8-nvlink"), "torch-dtensor"
    )
    assert not any(p["name"].endswith(".bias") for p in doc["params"])
    head = one(doc, "lm_head.weight")
    assert (head["stage"], head["style"]) == (1, "output")


def test_smollm3_replicates_four_kv_heads_on_eight_ranks() -> None:
    doc = export(ir(8, layers=36), "smollm3-3b", "torch-dtensor")
    assert not any(p["name"] == "lm_head.weight" for p in doc["params"])
    for proj in ("k_proj", "v_proj"):
        assert one(doc, f"self_attn.{proj}.weight")["placements"] == ["Replicate()", "Replicate()"]
    assert one(doc, "self_attn.q_proj.weight")["placements"] == ["Replicate()", "Shard(0)"]


def test_tied_gemma_has_no_lm_head() -> None:
    doc = export(ir(4, layers=62), "gemma-3-27b", "jax-shardy")
    assert not any(p["name"] == "lm_head.weight" for p in doc["params"])
    assert any("tied" in n for n in doc["notes"])
    assert any("vision encoder" in n for n in doc["notes"])


def test_ministral3_exports() -> None:
    for name, layers, tied in (("ministral-3-3b", 26, True), ("devstral-2-123b", 88, False)):
        names = by_name(export(ir(4, layers=layers), name, "jax-shardy"))
        assert names["model.layers.{i}.self_attn.q_proj.weight"][0]["layers"] == [0, layers]
        assert "model.layers.{i}.self_attn.q_proj.bias" not in names
        assert ("lm_head.weight" in names) is not tied


def test_pipeline_stages_are_separate_meshes() -> None:
    doc = export(ir(4, pp=2, layers=32), "llama-3.1-8b", "jax-shardy")
    assert doc["mesh"]["sdy"] == ['sdy.mesh @stage0 = <["dp"=1, "tp"=4]>',
                                  'sdy.mesh @stage1 = <["dp"=1, "tp"=4]>']  # fmt: skip
    assert [s["devices"] for s in doc["stages"]] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    q = by_name(doc)["model.layers.{i}.self_attn.q_proj.weight"]
    assert [(p["stage"], p["layers"]) for p in q] == [(0, [0, 16]), (1, [16, 32])]
    assert q[1]["sdy"].startswith("#sdy.sharding<@stage1,")
    assert one(doc, "embed_tokens.weight")["stage"] == 0
    assert one(doc, "lm_head.weight")["stage"] == 1
    assert any("pipeline stages" in n for n in doc["notes"])


def test_offloaded_layers_are_pinned_host() -> None:
    r = planner.plan(ROOT / "models" / "llama-4-scout", ROOT / "machines" / "h100x8-nvlink.yaml",
                     concurrency=8, context=4096, devices=2, mode="engine")  # fmt: skip
    assert r is not None
    doc = export(r["ir"], "llama-4-scout", "jax-shardy")
    ranges = by_name(doc)["model.layers.{i}.feed_forward.experts.gate_up_proj"]
    kinds = {p["memory_kind"] for p in ranges}
    assert kinds == {"device", "pinned_host"}, kinds
    covered = sorted(i for p in ranges for i in range(*p["layers"]))
    assert covered == list(range(48))  # every layer exactly once
    dt = export(r["ir"], "llama-4-scout", "torch-dtensor")
    assert any("DTensor has no memory placement" in n for n in dt["notes"])


def test_fractional_and_in_device_tiers_are_noted() -> None:
    plan = ir(2, layers=32)
    plan["placement"] = [{"layers": {"start": 0, "end": 32},
                          "classes": {"mlp": {"sram": 0.4, "lpddr": 0.6},
                                      "attn_qkv": {"sram": 1.0}}}]  # fmt: skip
    doc = export(plan, "llama-3.1-8b", "jax-shardy", "corsair-2card-bridged")
    assert {p["memory_kind"] for p in doc["params"]} == {"device"}
    assert any("fractional tier placement" in n for n in doc["notes"])
    assert any("several device-side tiers" in n for n in doc["notes"])


def test_unsupported_architecture_is_refused() -> None:
    cases = (("qwen3-next-80b-a3b", 48), ("qwen3.5-27b", 64), ("qwen3.5-397b-a17b", 60))
    for name, layers in cases:
        with pytest.raises(frameworks.ExportError, match="linear-attention"):
            frameworks.export(ir(4, layers=layers), spec(name), mach("h100x8-nvlink"), "jax-shardy")
    with pytest.raises(frameworks.ExportError, match="framework"):
        frameworks.export(ir(4, layers=32), spec("llama-3.1-8b"), mach("h100x8-nvlink"), "tf")


def test_expand_names() -> None:
    entry = {"name": "model.layers.{i}.mlp.up_proj.weight", "layers": [2, 4]}
    assert list(frameworks.expand(entry, "model.language_model")) == [
        "model.language_model.layers.2.mlp.up_proj.weight",
        "model.language_model.layers.3.mlp.up_proj.weight",
    ]
    assert list(frameworks.expand({"name": "lm_head.weight"}, "x")) == ["lm_head.weight"]


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, sdy, dt = tmp_path / "p.json", tmp_path / "p.sdy.json", tmp_path / "p.dt.json"
    assert main(["plan", "--model", str(ROOT / "models" / "llama-3.1-8b"),
                 "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"),
                 "--concurrency", "16", "--context", "2048", "-o", str(out),
                 "--export-shardy", str(sdy), "--export-dtensor", str(dt)]) == 0  # fmt: skip
    assert "jax-shardy" in capsys.readouterr().out
    for path, fw in ((sdy, "jax-shardy"), (dt, "torch-dtensor")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        jsonschema.validate(doc, SCHEMA)
        assert doc["framework"] == fw
    assert main(["plan", "--model", str(ROOT / "models" / "qwen3-next-80b-a3b"),
                 "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"),
                 "--concurrency", "4", "--context", "1024", "-o", str(out),
                 "--export-shardy", str(sdy)]) == 1  # fmt: skip


def test_ernie45_export() -> None:
    doc = export(ir(8, ep=True, layers=28), "ernie-4.5-21b-a3b", "jax-shardy")
    names = by_name(doc)
    assert names["model.layers.{i}.mlp.gate_proj.weight"][0]["layers"] == [0, 1]
    assert names["model.layers.{i}.mlp.experts.gate_up_proj"][0]["layers"] == [1, 28]
    assert names["model.layers.{i}.mlp.shared_experts.down_proj.weight"][0]["layers"] == [1, 28]
    assert "model.layers.{i}.self_attn.q_proj.bias" not in names
    assert "lm_head.weight" not in names  # tied
    assert any("MTP layers" in n for n in doc["notes"])
