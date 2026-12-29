"""Prefill activation traffic is a cost-model input, never a consequence of launch output."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core, disagg, machine, public, simulate, sizing
from lamport.cli import main
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import Calib, CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "machines/h100-host.yaml"
NODE = ROOT / "machines/h100x8-nvlink.yaml"
LLAMA = ROOT / "models/llama-3.1-8b"
CODE = ROOT / "tests/python/fixtures/azure-code-lognormal.yaml"
FORMATS = {"weight_format": "fp8", "kv_format": "fp8"}


def _cal(tmp: Path, tag: str, profile: str | None, *, fit: bool = False) -> Path:
    """Only the profile and presence of a fit differ. The fit equals the machine default."""
    path = tmp / f"{tag}.vllm.calib.yaml"
    doc = {
        "schema": "calib-v1",
        "machine": "h100-host",
        "data_sha256": "0" * 64,
        # Deliberately uninformative with a profile, misleading without one.
        "environment": "" if profile else "public calibration: vllm; 2 points from 1 sources",
        "tier_read_bytes_per_s": {"hbm": dict(value=2.5e12, lo=2.4e12, hi=2.6e12, n=10)},
        "efficiency": {"prefill": dict(value=0.75, lo=0.7, hi=0.8, n=10)} if fit else {},
        "alpha_s": {},
        "beta_bytes_per_s": {},
        "prefill_profile": profile,
    }
    public.write_calibration(doc, path)
    return path


def _run(tmp: Path, command: str, args: list[str]) -> dict[str, Any]:
    output = tmp / f"{command}.json"
    assert main([command, *args, "-o", str(output)]) == 0
    result: dict[str, Any] = json.loads(output.read_text())
    return result


def test_four_entry_points_charge_the_same_prompt_once(tmp_path: Path) -> None:
    prices = tmp_path / "prices.yaml"
    prices.write_text(
        "schema: prices-v1\ncurrency: relative\n"
        "per_device: {price: 1, source: {ref: test, confidence: assumed}}\n"
        "prices:\n  tier.hbm.read_bytes_per_s: {price: 1, per: 1TB/s, "
        "source: {ref: test, confidence: assumed}}\n"
    )
    rates = []
    for tag, profile, fit in (("bare", None, False), ("on", "vllm", False), ("fit", "vllm", True)):
        cal = _cal(tmp_path, tag, profile, fit=fit)
        args = ["--model", str(LLAMA), "--machine", str(HOST), "--weights", "fp8", "--kv", "fp8",
                "--concurrency", "1", "--context", "1024", "--mode", "engine",
                "--calibration", str(cal)]  # fmt: skip
        plan = _run(tmp_path, "plan", args)
        # A launch request cannot switch this cost on, off, or to another backend.
        for engine in ("vllm", "sglang"):
            launched = _run(tmp_path, "plan", [*args, "--engine", engine])
            assert launched["analysis"]["ttft_unloaded_s"] == plan["analysis"]["ttft_unloaded_s"]
            assert launched["prediction"] == plan["prediction"]
        size = _run(tmp_path, "size", [*args, "--prices", str(prices), "--jobs", "1",
                    "--tpot-target-ms", "100", "--ttft-target-ms", "1000", "--prompt", "1024",
                    "--vary", "tier.hbm.read_bytes_per_s=3.35TB/s"])  # fmt: skip
        s = disagg.Sizer(LLAMA, HOST, CODE, formats=FORMATS, calibration=cal, ttft_target_s=1)
        got = s.prefill_plan(1)
        assert got is not None
        pj = json.dumps(got[1])
        t, _ = disagg.prefill_time(s.cm, got[1], 1024, 1024)
        q = simulate.Req(0.0, 1024, 1)
        simulate.simulate(s.cm.step_time, [simulate.Instance("colocated", pj, 1, 1024)], [q])
        assert plan["analysis"]["ttft_unloaded_s"] == pytest.approx(t, rel=1e-9)
        assert size["results"][0]["best"]["ttft_s"] == pytest.approx(t, rel=1e-9)
        assert q.first_token == pytest.approx(t, rel=1e-9)
        rates.append(t)
    # One rank: 32 layers, H=4096, 32 query heads, 8 KV heads, FFN width 14336.
    assert rates[1] - rates[0] == pytest.approx(1024 * 8_273_920 / (3.35e12 * 0.54), rel=1e-9)
    assert rates[2] == rates[0]


def test_no_calibration_is_never_opted_in_by_launch_output(tmp_path: Path) -> None:
    args = ["--model", str(LLAMA), "--machine", str(HOST), "--weights", "fp8", "--kv", "fp8",
            "--concurrency", "1", "--context", "1024", "--mode", "engine"]  # fmt: skip
    base = _run(tmp_path, "plan", args)
    launched = _run(tmp_path, "plan", [*args, "--engine", "vllm"])
    assert launched["analysis"]["ttft_unloaded_s"] == base["analysis"]["ttft_unloaded_s"]
    assert launched["prediction"] == base["prediction"]


def test_cached_suffix_and_retries_only(tmp_path: Path) -> None:
    """Reject oversized trial steps before calling the production cost model."""

    def run(name: str, kind: str | None) -> float:
        cal = _cal(tmp_path, name, kind)
        cm = _core.CostModel(str(LLAMA / "config.json"), str(HOST), "{}", str(cal))
        pj = json.dumps(FORMATS)
        seen: list[int] = []

        def limited(plan: str, state: str) -> float | None:
            n = json.loads(state).get("prefill_tokens", 0)
            if n > 2:
                return None
            if n:
                seen.append(n)
            return cm.step_time(plan, state)

        q = simulate.Req(0, 8, 2)
        inst = simulate.Instance("colocated", pj, 1, 8, prefix=lambda _: 3)
        simulate.simulate(limited, [inst], [q])
        assert q.cached == 3 and seen == [2, 1, 2]
        assert q.first_token is not None
        return q.first_token

    assert run("on", "vllm") - run("off", None) == pytest.approx(5 * 8_273_920 / (3.35e12 * 0.54))


@pytest.mark.parametrize(
    "name",
    [
        "bloom-560m",
        "llama-3.1-8b",
        "gpt-oss-20b",
        "deepseek-v3",
        "deepseek-v4-flash",
        "gemma-4-26b-a4b",
        "qwen3-next-80b-a3b",
        "nemotron-3-nano-30b-a3b",
        "kimi-linear-48b-a3b-instruct",
    ],
)
def test_prefill_matches_reference_across_decoder_shapes(name: str) -> None:
    cfg = ROOT / "models" / name / "config.json"
    model = layers.from_config(name, json.loads(cfg.read_text()))
    hw = ref_machine.load(NODE)
    profile = "vllm_marlin"
    ref = CostModel(model, hw, Calib(prefill_profile="vllm_marlin"))
    core = _core.CostModel(str(cfg), str(NODE), json.dumps({"prefill_profile": profile}))
    plan: dict[str, Any] = dict(tp=2, weight_format="fp8", kv_format="fp8", expert_format="mxfp4")
    st = dict(contexts=[64.0, 512.0], prefill_tokens=97, prefill_context=63)
    spec = json.dumps(plan)
    got = json.loads(core.step(spec, json.dumps(st)))
    state = State(contexts=np.array(st["contexts"]), prefill_tokens=97, prefill_context=63)
    expected = ref.step(Plan(**plan), state)
    assert got["tpot"] == pytest.approx(expected.tpot, rel=1e-9)
    assert [v["t_layer"] for v in got["layers"]] == pytest.approx(
        [x.t_layer for x in expected.layers], rel=1e-9
    )
    default = _core.CostModel(str(cfg), str(NODE))
    pure = json.dumps({"contexts": st["contexts"]})
    assert default.step(spec, pure) == core.step(spec, pure)
    bare = json.loads(default.step(spec, json.dumps(st)))
    assert all(
        a["t_layer"] < b["t_layer"] for a, b in zip(bare["layers"], got["layers"], strict=True)
    )
    other = replace(state, source_engine="other")
    assert core.step(spec, other.to_json()) == default.step(spec, other.to_json())
    assert ref.step(Plan(**plan), other).tpot == pytest.approx(bare["tpot"], rel=1e-9)


@pytest.mark.parametrize(
    ("name", "target", "plan", "devices"),
    [
        ("qwen3-30b-a3b", HOST, {}, 1),
        ("llama-3.1-70b", NODE, {**FORMATS, "tp": 2, "pp": 2}, 4),
    ],
)
def test_inactive_profile_keeps_identical_placement_and_search(
    name: str, target: Path, plan: dict[str, Any], devices: int
) -> None:
    """The first block is special only on prefill. Keep decoder solver symmetries."""
    cfg = str(ROOT / "models" / name / "config.json")
    bare = _core.CostModel(cfg, str(target))
    active = _core.CostModel(cfg, str(target), '{"prefill_profile":"vllm_marlin"}')
    pj = json.dumps(plan)
    groups = [1, 2] if devices > 1 else [1]
    for extra in ({}, {"source_engine": "other", "prefill_tokens": 64}):
        state = json.dumps({"contexts": [4096.0] * 16, **extra})
        for mode in ("hal", "engine"):
            placed = bare.place(pj, state, mode)
            assert placed is not None
            assert active.place(pj, state, mode) == placed
            expected = bare.search(pj, state, devices, groups, mode)
            assert json.loads(expected)["best"] is not None
            assert active.search(pj, state, devices, groups, mode) == expected


def test_published_profiles_and_sizing_bounds(tmp_path: Path) -> None:
    assert not json.loads(
        _core.load_calibration(str(public.resolve("public:sglang", "h200x8-nvlink").path))[0]
    ).get("prefill_profile")
    m = machine.load(HOST).data
    for fit in (False, True):
        cal = _cal(tmp_path, "test", "vllm", fit=fit)
        for bound in ("value", "optimistic", "pessimistic"):
            raw = sizing.load_calibration(cal, m, bound)
            assert json.loads(raw.calib_json).get("prefill_profile") == (None if fit else "vllm")
        raw, _ = sizing.load_confidence(cal, m, 0.95)
        assert json.loads(raw.calib_json).get("prefill_profile") == (None if fit else "vllm")


def _measurement() -> public.Point:
    return public.Point(
        id="demo",
        source=public.Source("https://example.org", "open-benchmark", "", "raw-file"),
        engine="vllm",
        model="custom",
        machine="h100x8-nvlink",
        tp=1,
        weight_format="bf16",
        expert_format="mxfp4",
        engine_version="vllm/vllm-openai:v0.21.0",
        metric="tpot",
        statistic="mean",
        value=0.1,
        concurrency=1,
        isl=32,
        osl=4,
    )


def test_generated_profile_comes_from_structured_points() -> None:
    point = _measurement()
    assert public._prefill_profile([]) is None
    assert public._prefill_profile([point]) == "vllm_marlin"
    implicit = replace(point, weight_format="mxfp4", expert_format=None)
    assert public._prefill_profile([implicit]) == "vllm_marlin"
    assert public._prefill_profile([point, replace(implicit, engine_version="unknown")]) == "vllm"
    assert public._prefill_profile([replace(implicit, machine="b200x8-nvlink")]) == "vllm"
    assert public._prefill_profile([replace(point, engine="unknown")]) is None
    assert public._prefill_profile([point, replace(point, engine_version="unknown")]) == "vllm"
    assert public._prefill_profile([point, replace(point, engine="sglang")]) is None

    # The exporter serializes the choice. A fitted value (even the default) supersedes it.
    base = machine.load(NODE).data
    fit = public.Fit(point.machine, (), (point,), (0.1,), (0.1,), 1)
    fitted = public.Estimate("prefill", 0.75, 0.70, 0.80, 0.75, True)
    stage2 = replace(fit, estimates=(fitted,), points=(replace(point, metric="ttft"),))
    assert public.to_calibration(fit, base)["prefill_profile"] == "vllm_marlin"
    assert "prefill_profile" not in public.to_calibration(fit, base, stage2)


@pytest.mark.parametrize("fit", [False, True])
def test_transferring_a_calibration_does_not_transfer_engine_assumptions(
    tmp_path: Path, fit: bool
) -> None:
    """One cached calibration can price interleaved measurements from different engines."""
    point = replace(
        _measurement(), model=LLAMA.name, machine=HOST.stem, metric="ttft", isl=1024,
        expert_format=None, weight_format="fp8", kv_format="fp8",
    )  # fmt: skip
    base = machine.load(HOST).data
    predictor = public.Predictor(ROOT, base, public.space(base, ()))
    cfg = str(LLAMA / "config.json")
    plain = _cal(tmp_path, "plain", None, fit=fit)
    charged = _cal(tmp_path, "profile", "vllm", fit=fit)
    model = _core.CostModel(cfg, str(HOST), "{}", str(charged))
    predictor._cache[point.model, ()] = model
    x = np.zeros(0)
    before = predictor.predict(point, x)
    # The file still supplies its bandwidth and any fitted prefill on every backend.
    control = _core.CostModel(cfg, str(HOST), "{}", str(plain))
    step = control.step(public._plan(point, "hbm"), '{"contexts":[],"prefill_tokens":1024}')
    expected = json.loads(step)["cycle"]
    for engine in ("other", "", "sglang"):
        assert predictor.predict(replace(point, engine=engine), x) == expected
    assert predictor.predict(point, x) == before
    assert predictor._cache[point.model, ()] is model
    delta = 0.0 if fit else 1024 * 8_273_920 / (3.35e12 * 0.54)
    assert before - expected == pytest.approx(delta, rel=1e-9)


def test_pd_cli_uses_the_step_without_an_additional_tariff(tmp_path: Path) -> None:
    args = ["--model", str(LLAMA), "--workload", str(CODE), "--machine", str(NODE),
            "--weights", "fp8", "--kv", "fp8", "--ttft-target-ms", "300",
            "--tpot-target-ms", "8", "--simulate", "32"]  # fmt: skip
    path = public.resolve("public:vllm", NODE.stem).path
    baseline = json.loads(_core.load_calibration(str(path))[0])
    assert baseline.pop("prefill_profile") == "vllm_marlin"
    off = tmp_path / "same-weights.vllm.calib.yaml"
    public.write_calibration(baseline, off)
    bare = _run(tmp_path, "pd", [*args, "--calibration", str(off)])
    launch = _run(tmp_path, "pd", [*args, "--calibration", str(off), "--engine", "vllm"])
    priced = _run(tmp_path, "pd", [*args, "--calibration", "public:vllm"])
    assert bare["simulation"] == launch["simulation"]
    for kind in ("colocated", "disaggregated"):
        first, second = (r["simulation"][kind] for r in (priced, bare))
        assert first["analytic_requests_per_s"] < second["analytic_requests_per_s"]
        assert first["simulated_requests_per_s"] < second["simulated_requests_per_s"]


def test_profile_exclusions_and_explicit_switch(tmp_path: Path) -> None:
    path = _cal(tmp_path, "invalid", "unsupported")
    with pytest.raises(ValueError):
        _core.load_calibration(str(path))
    # A dataflow execution and a device with only shared LPDDR are outside the rate model.
    for name in ("sn40l-8", "m4-pro-20-bf16"):
        target = str(ROOT / "machines" / f"{name}.yaml")
        cfg = str(LLAMA / "config.json")
        cmd = json.dumps({"contexts": [1.0], "prefill_tokens": 128})
        active = _core.CostModel(cfg, target, '{"prefill_profile":"vllm"}')
        assert active.step("{}", cmd) == _core.CostModel(cfg, target).step("{}", cmd)


def test_tp_replication_and_block_scales(tmp_path: Path) -> None:
    """Two KV heads on four ranks still need one whole KV head per rank."""
    cfg = json.loads((LLAMA / "config.json").read_text())
    cfg.update(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    cm = _core.CostModel(str(path), str(NODE), '{"prefill_profile":"vllm"}')
    bare = _core.CostModel(str(path), str(NODE))
    state = json.dumps({"contexts": [1.0], "prefill_tokens": 128})

    def volume(tp: int, weights: str = "fp8", kv: str = "bf16") -> float:
        pj = json.dumps({"weight_format": weights, "kv_format": kv, "tp": tp})
        a, b = cm.step_time(pj, state), bare.step_time(pj, state)
        assert a and b
        return (a - b) * (3.35e12 * 0.54) / 128

    assert volume(1) == pytest.approx(13312)
    assert volume(4) == pytest.approx(8128)
    assert volume(4, kv="fp8") == pytest.approx(8128 - 64)
    for name, block in (("nvfp4", 16), ("mxfp4", 32)):
        assert volume(4, weights=name) == pytest.approx(8128 - 2 * (176 - 352 / block))
