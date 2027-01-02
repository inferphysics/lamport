"""Version-aware software-dequantised compute rates for non-native narrow weights."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from lamport import _core, public
from lamport import simulate as sim
from lamport.reference import bounds, layers, machine, search
from lamport.reference.costmodel import CostModel, Plan, State
from lamport.reference.placement import layer_terms

ROOT = Path(__file__).resolve().parents[2]
GPTOSS = ROOT / "models/gpt-oss-120b/config.json"
LLAMA8 = ROOT / "models/llama-3.1-8b/config.json"
H100 = ROOT / "machines/h100x8-nvlink.yaml"
B200 = ROOT / "machines/b200x8-nvlink.yaml"
MI300X = ROOT / "machines/mi300x8-xgmi.yaml"
MI355X = ROOT / "machines/mi355x8-xgmi.yaml"


def _ref(model_path: Path, machine_dict: dict[str, object]) -> CostModel:
    cfg = json.loads(model_path.read_text(encoding="utf-8"))
    return CostModel(layers.from_config(model_path.parent.name, cfg), machine_dict)


def _point(
    *,
    machine_name: str = "h200x8-nvlink",
    engine: str = "vllm",
    engine_version: str = "vllm/vllm-openai:v0.22.0",
    weight_format: str = "bf16",
    expert_format: str | None = "mxfp4",
) -> public.Point:
    return public.Point(
        id="p",
        source=public.Source("https://example.com", "open-benchmark", "2026-05-30", "raw-file"),
        engine=engine,
        engine_version=engine_version,
        model="gpt-oss-120b",
        machine=machine_name,
        tp=4,
        metric="ttft",
        statistic="median",
        value=0.1,
        concurrency=4,
        isl=1024,
        osl=1024,
        weight_format=weight_format,
        kv_format="bf16",
        expert_format=expert_format,
    )


@pytest.mark.parametrize(
    ("mach_path", "factor"),
    [(H100, 0.48), (MI300X, 0.38)],
)
@pytest.mark.parametrize("ep", [False, True])
def test_expert_software_dequant_rust_reference_parity(
    mach_path: Path, factor: float, ep: bool
) -> None:
    """Routed-expert GEMMs on non-native 4-bit GPUs apply Plan.software_dequant identically."""
    m = machine.load(mach_path)
    plan_with = Plan(
        tp=4,
        expert_parallel=ep,
        weight_format="bf16",
        expert_format="mxfp4",
        kv_format="bf16",
        act_format="bf16",
        software_dequant=factor,
    )
    plan_without = replace(plan_with, software_dequant=None)
    state = State(contexts=np.full(4, 1024.0), prefill_tokens=7373, prefill_context=0)

    ref = _ref(GPTOSS, m)
    rs = _core.CostModel.from_machine_json(str(GPTOSS), json.dumps(m), "{}")

    py_w = ref.step(plan_with, state)
    py_wo = ref.step(plan_without, state)
    nat_w = json.loads(rs.step(plan_with.to_json(), state.to_json()))
    nat_wo = json.loads(rs.step(plan_without.to_json(), state.to_json()))

    assert py_w.cycle > py_wo.cycle
    assert nat_w["cycle"] == pytest.approx(py_w.cycle, rel=1e-9)
    assert nat_wo["cycle"] == pytest.approx(py_wo.cycle, rel=1e-9)
    for py_l, rs_l in zip(py_w.layers, nat_w["layers"], strict=True):
        assert rs_l["t_comp"] == pytest.approx(py_l.t_comp, rel=1e-9)
        assert rs_l["t_read"] == pytest.approx(py_l.t_read, rel=1e-9)

    lt = layer_terms(ref, ref.model.layers[0], plan_with, state)
    assert lt.t_comp == pytest.approx(nat_w["layers"][0]["t_comp"], rel=1e-9)


def test_dense_mxfp4_applies_software_dequant_and_matches_reference() -> None:
    """Dense narrow weights absent from peak_flops_per_s use software_dequant on layers and head."""
    m = machine.load(H100)
    plan = Plan(
        tp=2, weight_format="mxfp4", kv_format="bf16", act_format="bf16", software_dequant=0.48
    )
    plan_no = replace(plan, software_dequant=None)
    state = State(contexts=np.full(4, 1024.0), prefill_tokens=4096, prefill_context=0)

    ref = _ref(LLAMA8, m)
    rs = _core.CostModel.from_machine_json(str(LLAMA8), json.dumps(m), "{}")
    py = ref.step(plan, state)
    py_no = ref.step(plan_no, state)
    nat = json.loads(rs.step(plan.to_json(), state.to_json()))
    assert py.cycle > py_no.cycle
    assert nat["cycle"] == pytest.approx(py.cycle, rel=1e-9)


def test_native_formats_and_explicit_compute_format_unaffected() -> None:
    """Native FP8/BF16/FP4 and explicit compute_format are unaffected by software_dequant."""
    m_h100 = machine.load(H100)
    rs_llama = _core.CostModel.from_machine_json(str(LLAMA8), json.dumps(m_h100), "{}")
    rs_gptoss = _core.CostModel.from_machine_json(str(GPTOSS), json.dumps(m_h100), "{}")
    state = State(contexts=np.full(4, 1024.0), prefill_tokens=4096, prefill_context=0)

    # Native FP8 on H100: identical with and without software_dequant.
    fp8_with = Plan(
        tp=2, weight_format="fp8", kv_format="fp8", act_format="bf16", software_dequant=0.48
    )
    fp8_no = replace(fp8_with, software_dequant=None)
    a = json.loads(rs_llama.step(fp8_with.to_json(), state.to_json()))
    b = json.loads(rs_llama.step(fp8_no.to_json(), state.to_json()))
    assert a["cycle"] == pytest.approx(b["cycle"], rel=1e-12)

    # Explicit compute_format override bypasses software_dequant.
    ov_with = Plan(
        tp=2,
        weight_format="bf16",
        expert_format="mxfp4",
        compute_format="bf16",
        act_format="bf16",
        software_dequant=0.48,
    )
    ov_no = replace(ov_with, software_dequant=None)
    c = json.loads(rs_gptoss.step(ov_with.to_json(), state.to_json()))
    d = json.loads(rs_gptoss.step(ov_no.to_json(), state.to_json()))
    assert c["cycle"] == pytest.approx(d["cycle"], rel=1e-12)

    # Native FP4 machines (B200, MI355X) ignore software_dequant and cap W4A16 at act_format.
    for mach_path in (B200, MI355X):
        m_nat = machine.load(mach_path)
        nat_with = Plan(
            tp=2,
            weight_format="bf16",
            expert_format="mxfp4",
            act_format="bf16",
            software_dequant=0.38,
        )
        nat_no = replace(nat_with, software_dequant=None)
        ref_nat = _ref(GPTOSS, m_nat)
        rs_nat = _core.CostModel.from_machine_json(str(GPTOSS), json.dumps(m_nat), "{}")
        py_w = ref_nat.step(nat_with, state)
        py_wo = ref_nat.step(nat_no, state)
        rs_w = json.loads(rs_nat.step(nat_with.to_json(), state.to_json()))
        assert py_w.cycle == pytest.approx(py_wo.cycle, rel=1e-12)
        assert rs_w["cycle"] == pytest.approx(py_w.cycle, rel=1e-9)


@pytest.mark.parametrize(
    ("name", "tag"), [("mi300x8-xgmi", "v0.17.0"), ("mi325x8-xgmi", "v0.22.0")]
)
def test_gfx942_reference_is_local_to_the_kernel(name: str, tag: str) -> None:
    base = machine.load(ROOT / "machines" / f"{name}.yaml")
    p = _point(machine_name=name, engine_version=f"vllm/vllm-openai-rocm:{tag}")
    sp = public.space(base, public.DECODE_PARAMS, engine="vllm")
    predictor = public.Predictor(ROOT, base, sp)

    def fixed(q: public.Point, rate: float) -> float:
        held = public.space(base, sp.names, {"prefill": rate}, engine="vllm")
        return public.Predictor(ROOT, base, held).predict(q, sp.start)

    # Share the model name and parameter vector in both orders. The cost-model cache
    # must not leak the reference to another image or reuse the other image's rate.
    unknown = replace(p, engine_version="vllm/vllm-openai-rocm:v0.34.0")
    assert predictor.predict(unknown, sp.start) == fixed(unknown, 0.75)
    for q in (p, replace(p, metric="tpot", statistic="mean")):
        got = predictor.predict(q, sp.start)
        assert got == fixed(q, round(575.9 / 1307.4, 2))
        assert got > fixed(q, 0.75)
    median = replace(p, metric="tpot", statistic="median")
    assert predictor.predict(median, sp.start) == fixed(median, 0.75)
    for control in (
        unknown,
        replace(p, engine="sglang"),
        replace(p, engine_version=f"other:{tag}"),
        replace(p, weight_format="fp8"),
        replace(p, expert_format=None),
        replace(p, expert_parallel=True),
        replace(p, machine="mi355x8-xgmi"),
        replace(p, machine="h200x8-nvlink", engine_version="vllm/vllm-openai:v0.22.0"),
    ):
        assert predictor.predict(control, sp.start) == fixed(control, 0.75)
    assert base["device"]["compute"]["efficiency"]["prefill"] == 0.75


@pytest.mark.parametrize("rate", [0.31, 0.75, 0.82])
def test_gfx942_prefill_estimate_respects_calibration(rate: float) -> None:
    """Both the fixed and fitted paths must use the supplied efficiency verbatim."""
    base = machine.load(MI300X)
    p = _point(machine_name="mi300x8-xgmi", engine_version="vllm/vllm-openai-rocm:v0.17.0")
    fixed = public.space(base, (), {"prefill": rate})
    fitted = public.space(base, ("prefill",))
    expected = public.Predictor(ROOT, base, fixed).predict(p, fixed.start)
    assert public.Predictor(ROOT, base, fitted).predict(p, np.array([rate])) == expected
    prior = public.space(base, ())
    assert public.Predictor(ROOT, base, prior).predict(p, prior.start) != expected
    if rate != 0.75:
        base["device"]["compute"]["efficiency"]["prefill"] = rate
        assert public.Predictor(ROOT, base, prior).predict(p, prior.start) == expected


def test_gfx942_reference_preserves_the_file_loader() -> None:
    """A file-backed prediction must still resolve the user's chosen calibration."""
    p = _point(machine_name="mi300x8-xgmi", engine_version="vllm/vllm-openai-rocm:v0.17.0")
    base = machine.load(MI300X)
    sp = public.space(base, ())
    path = ROOT / "calibrations/public/mi300x8-xgmi.vllm.calib.yaml"

    class FromFile(public.Predictor):
        def _cm(self, model: str, x: np.ndarray) -> _core.CostModel:
            return _core.CostModel(str(GPTOSS), str(MI300X), "{}", str(path))

    cm = _core.CostModel(str(GPTOSS), str(MI300X), "{}", str(path))
    state = json.dumps(
        {"contexts": [p.isl + p.osl / 2] * (p.concurrency - 1), "prefill_tokens": p.isl}
    )
    direct = json.loads(cm.step(public._plan(p, sp.tier), state))["cycle"]
    assert FromFile(ROOT, base, sp).predict(p, sp.start) == pytest.approx(direct, rel=1e-12)


@pytest.mark.parametrize("bad_factor", [0.0, -0.5, 1.05, math.nan, math.inf, True])
def test_invalid_software_dequant_rejected(bad_factor: object) -> None:
    """Both Python reference Plan and Rust CostModel reject software_dequant outside (0, 1]."""
    with pytest.raises(ValueError, match="software_dequant"):
        Plan(software_dequant=bad_factor)  # type: ignore[arg-type]

    if isinstance(bad_factor, float) and math.isfinite(bad_factor):
        rs = _core.CostModel(str(LLAMA8), str(H100), "{}")
        st = State(contexts=np.zeros(1)).to_json()
        with pytest.raises(ValueError, match="software_dequant"):
            rs.step(json.dumps({"software_dequant": bad_factor}), st)


def test_public_plan_version_aware_software_dequant() -> None:
    """public._plan sets software_dequant strictly by verified engine version and GPU family."""
    # Hopper vLLM Marlin (InferenceMAX v0.18.0 / v0.21.0 / v0.22.0) -> 0.48
    for mach in ("h100x8-nvlink", "h200x8-nvlink"):
        for tag in ("v0.18.0", "v0.21.0", "v0.22.0"):
            p = _point(machine_name=mach, engine="vllm", engine_version=f"vllm/vllm-openai:{tag}")
            assert json.loads(public._plan(p, "hbm"))["software_dequant"] == 0.48

    # Newer vLLM (>= v0.32.0) prioritises Humming on SM90 (near BF16 speed) -> omitted (1.0)
    for tag in ("v0.32.0", "v0.34.0"):
        p = _point(
            machine_name="h200x8-nvlink", engine="vllm", engine_version=f"vllm/vllm-openai:{tag}"
        )
        assert "software_dequant" not in json.loads(public._plan(p, "hbm"))

    # CDNA3 vLLM ROCm Triton MXFP4 MoE (InferenceMAX v0.17.0 / v0.22.0) -> 0.38
    for mach in ("mi300x8-xgmi", "mi325x8-xgmi"):
        for tag in ("v0.17.0", "v0.22.0"):
            p = _point(
                machine_name=mach, engine="vllm", engine_version=f"vllm/vllm-openai-rocm:{tag}"
            )
            plan_doc = json.loads(public._plan(p, "hbm"))
            assert plan_doc["software_dequant"] == 0.38
            assert plan_doc["expert_alignment"] == (128 if tag == "v0.17.0" else 256)

    # Native FP4 GPUs, SGLang, TRT-LLM, FP8, and unknown/empty versions keep default (1.0)
    for p in (
        _point(machine_name="b200x8-nvlink", engine_version="vllm/vllm-openai:v0.22.0"),
        _point(machine_name="mi355x8-xgmi", engine_version="vllm/vllm-openai-rocm:v0.22.0"),
        _point(machine_name="h100x8-nvlink", engine="sglang", engine_version="0.5.1.post3"),
        _point(machine_name="h200x8-nvlink", engine="sglang", engine_version="1.0.0"),
        _point(machine_name="h200x8-nvlink", engine="trtllm", engine_version="1.3.0rc14"),
        _point(machine_name="h200x8-nvlink", engine="vllm", engine_version=""),
        _point(
            machine_name="h200x8-nvlink",
            engine="vllm",
            engine_version="vllm/vllm-openai:v0.22.0",
            weight_format="fp8",
            expert_format=None,
        ),
    ):
        assert "software_dequant" not in json.loads(public._plan(p, "hbm"))
    assert "software_dequant" not in json.loads(Plan().to_json())


def test_simulate_multi_piece_prefill_uses_weighted_context() -> None:
    """Multi-piece prefill steps pass token-weighted mean context, not the first piece alone."""
    r1 = sim.Req(arrival=0.0, prompt=7100, output=10, prefilled=7000)  # 100 tokens left at ctx 7000
    r2 = sim.Req(arrival=0.0, prompt=4000, output=10, prefilled=0)  # 1900 tokens at ctx 0
    inst = sim.Instance("colocated", "{}", max_batch=4, budget=2000)
    inst.running = [r1, r2]
    state, pieces = sim._batch(inst, now=0.0)
    assert pieces == [(r1, 100), (r2, 1900)]
    assert state["prefill_tokens"] == 2000
    assert state["prefill_context"] == round((100 * 7000 + 1900 * 0) / 2000)


def test_software_dequant_decode_prefill_consistency_and_bounds() -> None:
    """software_dequant scales both decode and prefill GEMM compute and keeps §10/§13 bounds."""
    m = machine.load(H100)
    ref = _ref(GPTOSS, m)
    rs = _core.CostModel.from_machine_json(str(GPTOSS), json.dumps(m), "{}")

    plan = Plan(
        tp=2,
        weight_format="bf16",
        expert_format="mxfp4",
        kv_format="bf16",
        act_format="bf16",
        software_dequant=0.48,
    )
    plan_no = replace(plan, software_dequant=None)
    # Pure high-batch decode (compute-bound) and pure prefill both scale by software_dequant.
    st_dec = State(contexts=np.full(512, 1024.0))
    st_pre = State(contexts=np.full(1, 1024.0), prefill_tokens=4096, prefill_context=0)
    for st in (st_dec, st_pre):
        with_dq = ref.step(plan, st)
        no_dq = ref.step(plan_no, st)
        assert with_dq.layers[0].t_comp > no_dq.layers[0].t_comp
        nat = json.loads(rs.step(plan.to_json(), st.to_json()))
        assert nat["cycle"] == pytest.approx(with_dq.cycle, rel=1e-9)
        assert search.split_bound(ref, plan, st) <= with_dq.tpot * (1.0 + 1e-6)

    # Dense lower bounds remain valid lower/upper bounds with software_dequant active.
    dense_ref = _ref(LLAMA8, m)
    dense_plan = Plan(
        tp=1, weight_format="mxfp4", kv_format="bf16", act_format="bf16", software_dequant=0.48
    )
    st_b = State(contexts=np.full(32, 1024.0))
    step_b = dense_ref.step(dense_plan, st_b)
    fmts = bounds.Formats(weight="mxfp4", kv="bf16", compute="bf16")
    assert bounds.latency_bound(dense_ref.model, m, 32, 1024, fmts=fmts).seconds_per_token <= (
        step_b.tpot * (1.0 + 1e-6)
    )
    assert step_b.throughput <= bounds.throughput_bound(
        dense_ref.model, m, 1024, fmts=fmts
    ).tokens_per_s * (1.0 + 1e-6)


@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("skewed", [False, True])
def test_expert_row_padding_marlin_rust_reference_parity(ep: bool, skewed: bool) -> None:
    """Marlin M-dimension row padding matches between Rust and Python reference within 1e-9."""
    m = machine.load(H100)
    plan_with = Plan(
        tp=4,
        expert_parallel=ep,
        weight_format="bf16",
        expert_format="mxfp4",
        kv_format="bf16",
        act_format="bf16",
        software_dequant=0.48,
        expert_row_padding="marlin",
    )
    plan_without = replace(plan_with, expert_row_padding=None)
    pop = public.default_expert_popularity(ROOT, "gpt-oss-120b") if skewed else None
    state = State(
        contexts=np.full(4, 1024.0),
        prefill_tokens=1024,
        prefill_context=0,
        expert_popularity=None if pop is None else np.array(pop, dtype=np.float64),
    )

    ref = _ref(GPTOSS, m)
    rs = _core.CostModel.from_machine_json(str(GPTOSS), json.dumps(m), "{}")

    py_w = ref.step(plan_with, state)
    py_wo = ref.step(plan_without, state)
    nat_w = json.loads(rs.step(plan_with.to_json(), state.to_json()))
    nat_wo = json.loads(rs.step(plan_without.to_json(), state.to_json()))

    assert py_w.layers[0].t_comp > py_wo.layers[0].t_comp
    assert nat_w["cycle"] == pytest.approx(py_w.cycle, rel=1e-9)
    assert nat_wo["cycle"] == pytest.approx(py_wo.cycle, rel=1e-9)
    assert nat_w["layers"][0]["t_comp"] == pytest.approx(py_w.layers[0].t_comp, rel=1e-9)


def test_invalid_expert_row_padding_rejected() -> None:
    with pytest.raises(ValueError, match="expert_row_padding"):
        Plan(expert_row_padding="bogus")
    rs = _core.CostModel(str(LLAMA8), str(H100), "{}")
    st = State(contexts=np.zeros(1)).to_json()
    with pytest.raises(ValueError):
        rs.step(json.dumps({"expert_row_padding": "bogus"}), st)


def test_public_plan_marlin_padding() -> None:
    """Marlin M-dimension row padding is gated on device capabilities (non-native-FP4 CUDA GPU)."""
    for mach in ("h100x8-nvlink", "h100x8-pcie", "h200x8-nvlink"):
        p = _point(machine_name=mach, engine="vllm", engine_version="vllm/vllm-openai:v0.22.0")
        assert json.loads(public._plan(p, "hbm"))["expert_row_padding"] == "marlin"

    # An unseen Hopper machine file (e.g. H20: FP8 peak, no native FP4) gets Marlin padding too.
    h20_base = {
        "name": "h20x8-nvlink",
        "cost_kind": "layerwise",
        "device": {
            "compute": {"peak_flops_per_s": {"bf16": 148e12, "fp16": 148e12, "fp8": 296e12}}
        },
    }
    p_h20 = _point(
        machine_name="h20x8-nvlink", engine="vllm", engine_version="vllm/vllm-openai:v0.22.0"
    )
    assert json.loads(public._plan(p_h20, "hbm", h20_base))["expert_row_padding"] == "marlin"

    # CDNA3 (ROCm), native FP4 GPUs, dataflow, newer Humming vLLM, and other engines omit it.
    dataflow_base = {**h20_base, "cost_kind": "dataflow"}
    assert "expert_row_padding" not in json.loads(public._plan(p_h20, "hbm", dataflow_base))
    for p in (
        _point(machine_name="mi300x8-xgmi", engine_version="vllm/vllm-openai-rocm:v0.22.0"),
        _point(machine_name="b200x8-nvlink", engine_version="vllm/vllm-openai:v0.22.0"),
        _point(machine_name="h200x8-nvlink", engine_version="vllm/vllm-openai:v0.32.0"),
        _point(machine_name="h200x8-nvlink", engine="sglang", engine_version="1.0.0"),
    ):
        assert "expert_row_padding" not in json.loads(public._plan(p, "hbm"))


def test_ogs_decode_dispatch() -> None:
    p = _point(machine_name="mi325x8-xgmi", engine_version="vllm/vllm-openai-rocm:v0.22.0")
    option = "expert_decode_penalty"
    for gpu in (p.machine, "mi300x8-xgmi"):
        assert json.loads(public._plan(replace(p, machine=gpu), "hbm"))[option] == "gfx942_ogs"
    for q in (
        replace(p, engine_version="vllm/vllm-openai-rocm:v0.17.0"),
        replace(p, engine_version="vllm/vllm-openai-rocm:v0.23.0"),
        replace(p, engine_version="other:v0.22.0"),
        replace(p, engine="sglang"),
        replace(p, machine="mi355x8-xgmi"),
        replace(p, expert_parallel=True),
        replace(p, weight_format="fp8"),
        replace(p, expert_format=None),
    ):
        assert option not in json.loads(public._plan(q, "hbm"))
    assert option not in json.loads(Plan().to_json())
    with pytest.raises(ValueError, match=option):
        Plan(expert_decode_penalty="unknown")
    rs = _core.CostModel(str(GPTOSS), str(MI300X), "{}")
    with pytest.raises(ValueError, match="unknown"):
        rs.step(json.dumps({option: "unknown"}), '{"contexts":[1]}')


@pytest.mark.parametrize(("tp", "shard"), [(1, 3072), (2, 1536), (4, 768), (8, 512)])
def test_ogs_decode_reduction_lengths(tp: int, shard: int) -> None:
    """Gate/up reduces over H, down reduces over the padded shard width."""
    p = _point(machine_name="mi325x8-xgmi", engine_version="vllm/vllm-openai-rocm:v0.22.0")
    plan = Plan(**json.loads(public._plan(replace(p, tp=tp), "hbm")))
    m = machine.load(ROOT / "machines" / f"{p.machine}.yaml")
    ref = _ref(GPTOSS, m)
    rs = _core.CostModel.from_machine_json(str(GPTOSS), json.dumps(m), "{}")
    base = replace(plan, expert_decode_penalty=None)
    seconds = (94.9 * 3072 / 2880 + 50 * shard / 1440) * 1e-6
    for batch, prompt in [(1, 0), (32, 0), (0, 4096), (3, 512)]:
        state = State(contexts=np.full(batch, 1024.0), prefill_tokens=prompt)
        before = json.loads(rs.step(base.to_json(), state.to_json()))
        after = json.loads(rs.step(plan.to_json(), state.to_json()))
        py = ref.step(plan, state)
        assert after["cycle"] == pytest.approx(py.cycle, rel=1e-9)
        assert search.split_bound(ref, plan, state) <= py.tpot * (1.0 + 1e-6)
        delay = 0.0 if prompt else seconds
        assert after["cycle"] - before["cycle"] == pytest.approx(36 * delay, abs=1e-12)
        first = ref.model.layers[0]
        added = (
            layer_terms(ref, first, plan, state).t_const
            - layer_terms(ref, first, base, state).t_const
        )
        assert added == pytest.approx(delay, abs=1e-12)
        for a, b in zip(after["layers"], before["layers"], strict=True):
            assert a["t_layer"] - b["t_layer"] == pytest.approx(delay, abs=1e-12)
            for term in ("t_read", "t_comp", "t_sync"):
                assert a[term] == b[term]


def test_ogs_decode_inactive_paths() -> None:
    plan = Plan(tp=2, expert_decode_penalty="gfx942_ogs", expert_format="mxfp4")
    for gpu, cfg, p in (
        (B200, GPTOSS, plan),
        (MI300X, LLAMA8, plan),
        (MI300X, GPTOSS, replace(plan, expert_parallel=True)),
        (MI300X, GPTOSS, replace(plan, compute_format="bf16")),
        (MI300X, GPTOSS, replace(plan, expert_format="bf16")),
        (MI300X, GPTOSS, replace(plan, act_format="fp8")),
    ):
        rs = _core.CostModel(str(cfg), str(gpu), "{}")
        state = State(contexts=np.full(4, 1024.0)).to_json()
        base = replace(p, expert_decode_penalty=None)
        assert rs.step(p.to_json(), state) == rs.step(base.to_json(), state)
