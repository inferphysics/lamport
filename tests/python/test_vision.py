"""Vision encoders (C1, #8): Gemma 3's SigLIP tower and projector count toward the first stage's
memory and add encoder time to the prefill steps that encode images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, disagg, planner, simulate
from lamport import model as lmodel

ROOT = Path(__file__).resolve().parents[2]
H100 = str(ROOT / "machines" / "h100x8-nvlink.yaml")
GEMMA4B = ROOT / "models" / "gemma-3-4b" / "config.json"


def _step(config: Path, plan: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(
        _core.step(str(config), H100, json.dumps(plan), json.dumps(state), "{}", False)
    )
    return out


def _text_only(tmp_path: Path, config: Path = GEMMA4B) -> Path:
    """A Gemma 3 model's language model alone (its text_config as a gemma3_text config)."""
    cfg = json.loads(config.read_text(encoding="utf-8"))
    d = tmp_path / f"{config.parent.name}-text"
    d.mkdir(exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg["text_config"]), encoding="utf-8")
    return d / "config.json"


def test_encoder_weights_count_on_the_first_stage(tmp_path: Path) -> None:
    vision = lmodel.from_hf_config(GEMMA4B).summary["vision_params"]
    assert vision == 416_866_032 + 1152 * 2560 + 1152
    plan = {"tp": 1, "weight_format": "bf16", "kv_format": "bf16"}
    state = {"contexts": [4096.0] * 8}
    with_v = _step(GEMMA4B, plan, state)["capacity_used"]["hbm"]
    without = _step(_text_only(tmp_path), plan, state)["capacity_used"]["hbm"]
    assert with_v - without == pytest.approx(2.0 * vision, rel=1e-12)  # BF16, all on one device
    # Under TP the encoder's matmuls split; with pipeline stages it sits on the first only.
    staged = _step(GEMMA4B, {**plan, "tp": 2, "pp": 2}, state)
    text = _step(_text_only(tmp_path), {**plan, "tp": 2, "pp": 2}, state)
    assert staged["capacity_used"]["hbm"] - text["capacity_used"]["hbm"] < 2.0 * vision / 1.5


def test_encoder_time_is_added_once_on_the_first_stage() -> None:
    plan = {"tp": 2, "pp": 2, "weight_format": "bf16", "kv_format": "bf16"}
    base = {"contexts": [2048.0] * 4, "prefill_tokens": 1024, "prefill_context": 0}
    none = _step(GEMMA4B, plan, base)
    two = _step(GEMMA4B, plan, {**base, "prefill_images": 2.0})
    assert none["t_encoder"] == 0.0 and two["t_encoder"] > 0.0
    assert two["stage_times"][0] - none["stage_times"][0] == pytest.approx(two["t_encoder"])
    assert two["stage_times"][1] == pytest.approx(none["stage_times"][1])
    one = _step(GEMMA4B, plan, {**base, "prefill_images": 1.0})
    assert two["t_encoder"] == pytest.approx(2.0 * one["t_encoder"])  # compute-bound here
    text = ROOT / "models" / "gemma-3-1b" / "config.json"  # no vision tower: images cost nothing
    assert _step(text, plan, {**base, "prefill_images": 2.0})["t_encoder"] == 0.0
    with pytest.raises(ValueError, match="prefill_images"):
        _step(GEMMA4B, plan, {**base, "prefill_images": -1.0})


def _workload(tmp_path: Path, images: float | None) -> Path:
    """Assumed lengths (no public multimodal trace is pinned); prompts count image tokens."""
    text = ("schema: workload-v1\nsource: assumed\nconcurrency: 32\n"
            "prompt_tokens: {lognormal: {median: 1200, p99: 4000}}\n"
            "output_tokens: {lognormal: {median: 150, p99: 600}}\n")  # fmt: skip
    if images is not None:
        text += f"images_per_request: {images}\n"
    p = tmp_path / f"w{images}.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_vision_language_model_plans_with_its_encoder(tmp_path: Path) -> None:
    """The issue's done-criterion: Gemma 3 27B plans with its encoder counted, and a workload
    that declares images pays for encoding them in TTFT."""
    model = ROOT / "models" / "gemma-3-27b"
    r = planner.plan(model, H100, workload=_workload(tmp_path, 2), mode="engine")
    r0 = planner.plan(model, H100, workload=_workload(tmp_path, None), mode="engine")
    assert r is not None and r0 is not None
    a, a0 = r["ir"]["analysis"], r0["ir"]["analysis"]
    assert a["ttft_images"] == 2 and "ttft_images" not in a0
    assert a["ttft_unloaded_s"] > a0["ttft_unloaded_s"]
    assert r["ir"]["prediction"]["feasible"]
    # The chosen plan's memory includes the encoder: compare with the language model alone.
    vision = lmodel.from_hf_config(model / "config.json").summary["vision_params"]
    state = {"contexts": [4096.0] * 4}
    with_v = _step(model / "config.json", r["plan"], state)["capacity_used"]["hbm"]
    text = _step(_text_only(tmp_path, model / "config.json"), r["plan"], state)
    extra = with_v - text["capacity_used"]["hbm"]
    tp = r["plan"]["tp"]
    assert 2.0 * vision / tp < extra < 2.0 * vision  # matmuls split by TP, the rest replicated
    with pytest.raises(ValueError, match="images_per_request"):
        planner.plan(model, H100, workload=_workload(tmp_path, -1), mode="engine")


def test_disaggregated_prefill_and_simulation_encode_images() -> None:
    cm = _core.CostModel(str(GEMMA4B), H100, "{}", None)
    plan = {"tp": 1, "weight_format": "bf16", "kv_format": "bf16"}
    t0, n0 = disagg.prefill_time(cm, plan, 3000, 1024)
    t2, n2 = disagg.prefill_time(cm, plan, 3000, 1024, images=2.0)
    assert n0 == n2 == 3 and t2 > t0
    inst = simulate.Instance("prefill", json.dumps(plan), 8, 2048)
    a, b = simulate.Req(0.0, 3000, 10, images=2.0), simulate.Req(0.0, 500, 10, images=1.0)
    inst.queue.extend([a, b])
    state, pieces = simulate._batch(inst, 0.0)
    assert state["prefill_images"] == 2.0  # only a's first chunk fits the budget
    assert [(r is a, n) for r, n in pieces] == [(True, 2048)]
    a.prefilled = 2048
    state, _ = simulate._batch(inst, 0.0)
    assert state["prefill_images"] == 1.0  # a continues (no images again), b starts


def test_encoder_and_language_model_are_parts() -> None:
    """Decision 0018, step 4: ``part("encoder")`` is the vision encoder alone and
    ``part("text")`` everything else. Their stored bytes add up to the whole model's; the
    encoder's step is exactly the whole model's image time plus its own instance's host time;
    and each can be planned on its own machine."""
    cm = _core.CostModel(str(GEMMA4B), H100, "{}", None)
    enc, text = cm.part("encoder"), cm.part("text")
    base = json.dumps({"weight_format": "bf16", "kv_format": "bf16"})
    decode = json.dumps({"contexts": [4096.0] * 8})
    images = {"contexts": [1.0], "prefill_images": 8}

    def best(part: Any, state: str, n: int = 1) -> dict[str, Any]:
        out: dict[str, Any] = json.loads(part.search(base, state, n, [1], "hal"))["best"]
        assert out is not None
        return out

    whole, t, e = best(cm, decode), best(text, decode), best(enc, json.dumps(images))
    for tier, used in whole["step"]["capacity_used"].items():
        got = t["step"]["capacity_used"][tier] + e["step"]["capacity_used"][tier]
        assert got == pytest.approx(used, rel=1e-12, abs=1.0)
    assert e["step"]["capacity_used"]["hbm"] > 0  # the encoder's weights

    w = best(cm, json.dumps({**images, "contexts": [4096.0] * 4, "prefill_tokens": 512}), 2)
    plan = w["plan"]
    with_images = {**images, "contexts": [4096.0] * 4, "prefill_tokens": 512}
    diff = (json.loads(cm.step(json.dumps(plan), json.dumps(with_images), True))["tpot"]
            - json.loads(cm.step(json.dumps(plan), json.dumps({**with_images,
                                                                "prefill_images": 0}),
                                 True))["tpot"])  # fmt: skip
    eplan = {**best(enc, json.dumps(images), 2)["plan"], "tp": plan["tp"], "dp": plan["dp"]}
    got = json.loads(enc.step(json.dumps(eplan), json.dumps(images), True))
    assert got["tpot"] == pytest.approx(diff + got["t_cpu"], rel=1e-9)
    idle = json.loads(enc.step(json.dumps(eplan), json.dumps({**images, "prefill_images": 0}),
                               True))  # fmt: skip
    assert idle["tpot"] == pytest.approx(idle["t_cpu"])  # no images, no encoder time

    # Two machines: the encoder on an H100 node, the language model on SN40L.
    sn = _core.CostModel(str(GEMMA4B), str(ROOT / "machines" / "sn40l-8.yaml"), "{}", None)
    assert best(sn.part("text"), decode)["step"]["feasible"]
    with pytest.raises(ValueError, match="encoder"):
        cm.part("vision")
