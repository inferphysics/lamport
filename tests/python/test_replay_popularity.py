"""The calibration predictor and replay must charge the same expert reads."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from lamport import _core, machine, public
from lamport import simulate as sim

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments/public_calibration/serving.py"
SPEC = importlib.util.spec_from_file_location("serving", SCRIPT)
assert SPEC and SPEC.loader
serving = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serving)


@pytest.mark.parametrize("gpu", ["b200x8-nvlink", "mi355x8-xgmi", "h100x8-nvlink", "mi300x8-xgmi"])
@pytest.mark.parametrize("calibrated", [False, True])
def test_replay_matches_explicit_expert_reads(gpu: str, calibrated: bool) -> None:
    model = "gpt-oss-120b"
    p = public.Point(
        id="replay",
        source=public.Source("https://example.org", "open-benchmark", "", "raw-file"),
        engine="vllm",
        model=model,
        machine=gpu,
        tp=2,
        weight_format="bf16",
        expert_format="mxfp4",
        metric="tpot",
        statistic="mean",
        value=1.0,
        concurrency=4,
        isl=64,
        osl=8,
    )
    cfg = ROOT / "machines" / f"{gpu}.yaml"
    cal = ROOT / "calibrations/public" / f"{gpu}.vllm.calib.yaml" if calibrated else None
    cm = _core.CostModel(
        str(ROOT / "models" / model / "config.json"), str(cfg), "{}", str(cal) if cal else None
    )
    pop = public.default_expert_popularity(ROOT, model)
    assert pop is not None
    native = gpu in ("b200x8-nvlink", "mi355x8-xgmi")
    assert public._expert_popularity(ROOT, machine.load(cfg).data, p) == (pop if native else None)
    states = set()
    original = sim.cached

    def inspect(step: sim.StepTime) -> sim.StepTime:
        def check(plan: str, state: str) -> float | None:
            st = json.loads(state)
            # In this workload every decode context already contains a full prompt.
            decoding = any(n > 1 for n in st["contexts"])
            states.add((decoding, bool(st.get("prefill_tokens"))))
            if native:
                st["expert_popularity"] = pop
            expected = cm.step_time(plan, json.dumps(st))
            assert step(plan, state) == expected
            return expected

        return original(check)

    with patch.object(sim, "cached", inspect):
        serving.replay(p, cal)
    assert {(True, False), (False, True), (True, True)} <= states


def test_explicit_state_takes_precedence_and_dense_is_unchanged() -> None:
    def step(plan: str, state: str) -> float:
        assert json.loads(state)["expert_popularity"] == [1.0, 0.0]
        return 1.0

    assert public.default_expert_popularity(ROOT, "llama-3.1-70b") is None
    assert serving._with_popularity(step, None) is step
    routed = serving._with_popularity(step, (0.5, 0.5))
    assert routed("{}", '{"expert_popularity": [1.0, 0.0]}') == 1.0
