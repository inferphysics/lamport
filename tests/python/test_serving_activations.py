"""Check per-rank vLLM activation traffic and where it enters the serving timeline."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from lamport import _core, activation, disagg, graph, machine, public
from lamport import simulate as sim
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "serving_activations", ROOT / "experiments" / "public_calibration" / "serving.py"
)
assert SPEC and SPEC.loader
serving = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serving)

POINT = public.Point(
    id="synthetic",
    source=public.Source("https://example.org", "open-benchmark", "", "raw-file"),
    engine="vllm",
    model="llama-3.1-70b",
    machine="h100x8-nvlink",
    tp=4,
    weight_format="fp8",
    metric="tpot",
    statistic="mean",
    value=1.0,
    concurrency=2,
    isl=32,
    osl=4,
)
SHAPE: dict[str, Any] = {
    "model_type": "llama",
    "hidden_act": "silu",
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "intermediate_size": 256,
    "hidden_size": 128,
}


def test_dense_traffic_and_replicated_kv() -> None:
    # TP4: two KV heads replicated onto four ranks, one per rank. Per-token totals
    # are 4608 norm bytes plus twice (192 rotary + 128 scatter + 384 gate + 1056 FP8).
    assert serving._activation_bytes(POINT, SHAPE) == 8128
    assert serving._activation_bytes(POINT, dict(SHAPE, head_dim=None)) == 8128
    assert serving._activation_bytes(replace(POINT, tp=1), SHAPE) == 13312
    assert serving._activation_bytes(replace(POINT, kv_format="fp8"), SHAPE) == 8128 - 64
    # Per layer, 352 input channels in the four projection kernels. Each block of
    # 16 (NVFP4) or 32 (MXFP4) channels carries one additional scale byte.
    for fmt, group in (("nvfp4", 16), ("mxfp4", 32)):
        p = replace(POINT, weight_format=fmt)
        assert serving._activation_bytes(p, SHAPE) == 8128 - 2 * (176 - 352 // group)


def test_moe_traffic_depends_on_backend_and_head_width() -> None:
    cfg = dict(SHAPE, model_type="gpt_oss", head_dim=24, num_experts_per_tok=2)
    p = replace(
        POINT,
        weight_format="bf16",
        expert_format="mxfp4",
        model="gpt-oss-120b",
        engine_version="vllm/vllm-openai:v0.22.0",
    )
    # 4608 norm bytes plus twice (288 rotary + 192 scatter). Marlin also
    # reads/writes 2*3*64 gated elements and (2+1)*128 reduction elements per layer.
    assert serving._activation_bytes(replace(p, engine_version="unknown"), cfg) == 5568
    assert serving._activation_bytes(p, cfg) == 8640


def test_unmodelled_layouts_do_not_pay() -> None:
    for p in (
        replace(POINT, engine="sglang"),
        replace(POINT, expert_parallel=True),
        replace(POINT, pp=2),
        replace(POINT, dp=2),
        replace(POINT, weight_format="bf16"),
        replace(POINT, kv_format="unknown"),
    ):
        assert serving._activation_bytes(p, SHAPE) == 0.0
    assert serving._activation_bytes(POINT, {"model_type": "other"}) == 0.0


def test_replay_respects_an_explicit_prefill_fit(tmp_path: Path) -> None:
    p = POINT
    base = machine.load(ROOT / "machines" / f"{p.machine}.yaml").data
    cfg = json.loads((ROOT / "models" / p.model / "config.json").read_text())
    expected = serving._activation_bytes(p, cfg) / (public.space(base, ()).nominal_bw * 0.54)
    assert expected > 0
    path = ROOT / "calibrations" / "public" / f"{p.machine}.vllm.calib.yaml"
    doc = json.loads(_core.load_calibration(str(path))[0])
    doc["efficiency"].pop("prefill", None)
    default = tmp_path / "default.yaml"
    public.write_calibration(doc, default)
    doc["efficiency"]["prefill"] = dict(value=0.5, lo=0.4, hi=0.6, n=10)
    fitted = tmp_path / "fit.yaml"
    public.write_calibration(doc, fitted)
    for calibration, want in ((None, expected), (default, expected), (fitted, 0.0)):
        with patch.object(serving.sim, "simulate", wraps=sim.simulate) as run:
            serving.replay(p, calibration)
        assert run.call_args.args[1][0].prefill_token_s == pytest.approx(want)


def test_activation_time_holds_up_the_whole_batch() -> None:
    # Two tokens of each prompt in the first step. The remaining three of
    # the second delay the first request's last decode in the second step.
    inst = sim.Instance("colocated", "{}", 2, 4, prefill_token_s=0.25)
    a, b = sim.Req(0, 2, 2), sim.Req(0, 5, 1)
    sim.simulate(lambda *_: 1.0, [inst], [a, b], concurrency=2)
    assert a.first_token == 2.0
    assert a.finish == b.first_token == b.finish == 3.75


def test_failed_admissions_and_cached_tokens_are_free() -> None:
    def limited(plan: str, state: str) -> float | None:
        return None if json.loads(state).get("prefill_tokens", 0) > 2 else 1.0

    inst = sim.Instance("colocated", "{}", 1, 8, prefix=lambda _: 3, prefill_token_s=0.125)
    r = sim.Req(0, 8, 2)
    sim.simulate(limited, [inst], [r])
    # Retries divide five uncached tokens into 2, 1, 2. The last decode pays no extra.
    assert r.cached == 3
    assert r.first_token == 3.625
    assert r.finish == 4.625


@pytest.mark.parametrize("price", [-1.0, float("nan"), float("inf")])
def test_invalid_activation_times(price: float) -> None:
    with pytest.raises(ValueError, match="prefill_token_s"):
        sim.Instance("colocated", "{}", 1, 8, prefill_token_s=price)


LLAMA = ROOT / "models" / "llama-3.1-8b"
H100 = ROOT / "machines" / "h100x8-nvlink.yaml"
CODE = ROOT / "tests" / "python" / "fixtures" / "azure-code-lognormal.yaml"
FORMATS = {"weight_format": "fp8", "kv_format": "fp8"}


def test_pd_prices_the_actual_split_and_only_the_uncached_suffix() -> None:
    s = disagg.Sizer(LLAMA, H100, CODE, formats=FORMATS, engines=["vllm"], ttft_target_s=0.3)
    for devices in (1, 2):
        got = s.prefill_plan(devices)
        assert got is not None
        plan = got[1]
        p = replace(POINT, model=LLAMA.name, tp=plan["tp"], kv_format="fp8", weight_format="fp8")
        expected = serving._prefill_token_s(p, LLAMA / "config.json", None, public.space(s.m, ()))
        assert expected > 0
        assert s.prefill_token_s(plan) == pytest.approx(expected)
        bare, _ = disagg.prefill_time(s.cm, plan, 700, 128, cached=400)
        priced, chunks = s.prefill_time(plan, 700, 128, cached=400)
        assert chunks == 3
        assert priced - bare == pytest.approx(300 * expected)
        for change in ({"pp": 2}, {"dp": 2}, {"expert_parallel": True}, {"act_format": "fp8"}):
            assert s.prefill_token_s({**plan, **change}) == 0

    for layout in (s.colocated(1), s.disaggregated(1, 1)):
        assert layout is not None
        instances, _ = disagg._instances(s, layout)
        for inst in instances:
            price = s.prefill_token_s(json.loads(inst.plan_json))
            assert price > 0
            assert inst.prefill_token_s == (0.0 if inst.kind == "decode" else price)


def test_pd_engine_and_calibration_guards(tmp_path: Path) -> None:
    path = ROOT / "calibrations" / "public" / "h100x8-nvlink.vllm.calib.yaml"
    assert activation.enabled([], path)
    assert activation.enabled(["vllm"], None)
    assert not activation.enabled([], None)
    assert not activation.enabled(["sglang"], path)
    assert not activation.enabled(["vllm", "sglang"], path)
    assert not activation.enabled(["vllm"], path.with_name("h200x8-nvlink.sglang.calib.yaml"))
    # A filename cannot identify the engine. A measured prefill wins even with --engine.
    custom = tmp_path / path.name
    doc = json.loads(_core.load_calibration(str(path))[0])
    doc["environment"] = "custom fit"
    public.write_calibration(doc, custom)
    assert not activation.enabled([], custom)
    assert activation.enabled(["vllm"], custom)
    doc["efficiency"]["prefill"] = dict(value=0.5, lo=0.4, hi=0.6, n=10)
    public.write_calibration(doc, custom)
    assert not activation.enabled(["vllm"], custom)


def test_pd_cli_uses_the_estimate_for_sizing_and_simulation(tmp_path: Path) -> None:
    # Supplying the very same prefill efficiency as an explicit fit should suppress
    # the fallback. This keeps all Rust step costs identical between the two calls.
    path = ROOT / "calibrations" / "public" / "h100x8-nvlink.vllm.calib.yaml"
    doc = json.loads(_core.load_calibration(str(path))[0])
    assert "prefill" not in doc["efficiency"]
    eff = machine.load(H100).data["device"]["compute"]["efficiency"]["prefill"]
    doc["efficiency"]["prefill"] = dict(value=eff, lo=eff, hi=eff, n=1)
    fitted = tmp_path / "fit.yaml"
    public.write_calibration(doc, fitted)

    def run(calibration: str) -> dict[str, Any]:
        out = tmp_path / "pd.json"
        args = ["pd", "--model", str(LLAMA), "--machine", str(H100), "--workload", str(CODE),
                "--weights", "fp8", "--kv", "fp8", "--ttft-target-ms", "300",
                "--tpot-target-ms", "8", "--calibration", calibration, "--simulate", "32",
                "-o", str(out)]  # fmt: skip
        assert main(args) == 0
        data: dict[str, Any] = json.loads(out.read_text())
        return data

    estimated, measured = run("public:vllm"), run(str(fitted))
    for role in ("colocated", "disaggregated"):
        first, second = (r["simulation"][role] for r in (estimated, measured))
        assert first["analytic_requests_per_s"] < second["analytic_requests_per_s"]
        assert first["simulated_requests_per_s"] < second["simulated_requests_per_s"]
    assert (estimated["disaggregated"]["pools"]["decode"]
            == measured["disaggregated"]["pools"]["decode"])  # fmt: skip


def test_engine_scope_follows_the_prefill_pool(tmp_path: Path) -> None:
    # The decode machine's engine must not enable or suppress the prefill charge.
    hs = disagg.HeteroSizer(
        LLAMA,
        H100,
        H100,
        CODE,
        link=(10e-6, 50e9),
        ttft_target_s=0.3,
        tpot_target_s=0.02,
        formats=FORMATS,
        prefill_engines=["vllm"],
        decode_engines=["sglang"],
    )
    lay = hs.paired(1, 1)
    assert lay is not None
    insts, _ = disagg.paired_instances(hs, lay)
    price = insts[0].prefill_token_s
    assert price > 0
    assert all(i.prefill_token_s == (price if i.kind == "prefill" else 0) for i in insts)
    assert hs.decode.prefill_token_s(json.loads(insts[0].plan_json)) == 0

    # Graph files may override the default per pool. Check the actual graph instances.
    path = tmp_path / "graph.yaml"
    path.write_text(
        json.dumps(
            {
                "schema": graph.SCHEMA,
                "pools": [
                    {
                        "id": "pre",
                        "machine": str(H100),
                        "count": 1,
                        "serves": ["prefill"],
                        "engines": ["vllm"],
                    },
                    {"id": "dec", "machine": str(H100), "count": 1, "serves": ["decode"]},
                ],
                "links": [
                    {"between": ["pre", "dec"], "device_bytes_per_s": 50e9, "latency_us": 10}
                ],
            }
        )
    )
    gs = graph.GraphSizer(
        path,
        LLAMA,
        CODE,
        formats=FORMATS,
        engines=("sglang",),
        workers=1,
        ttft_target_s=0.3,
        tpot_target_s=0.02,
    )
    options = gs.options()
    target = next(k for k, o in enumerate(options) if o.kind == "decode" and o.devices == 1)
    source = next(k for k, o in enumerate(options) if o.to == target and o.devices == 1)
    chosen = [{"config": k, "instances": 1, "machines": 1} for k in (target, source)]
    decoder, prefill = gs.instances({"chosen": chosen})
    assert decoder.prefill_token_s == 0
    assert prefill.prefill_token_s == price
