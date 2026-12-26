"""Dense models are searched with independent replicas (decision 0012, issue #81).

On 4x H100 SXM the cost model must choose the configuration that won on real hardware:
DP4 for Gemma-3-1B (measured 1.70x faster than TP4) and TP4 for Llama-3.1-8B (measured 1.15x
faster than DP4).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]


def _plan(tmp_path: Path, model: str) -> tuple[dict[str, object], dict[str, object]]:
    out = tmp_path / f"{model}.json"
    rc = main(
        [
            "plan",
            "--model", str(ROOT / "models" / model),
            "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"),
            "--devices", "4",
            "--workload", str(ROOT / "workloads" / "azure-conv-2023.yaml"),
            "--calibration", "public",
            "--engine", "vllm",
            "-o", str(out),
        ]
    )  # fmt: skip
    assert rc == 0
    plan = json.loads(out.read_text(encoding="utf-8"))
    launch = json.loads(out.with_suffix(".vllm.json").read_text(encoding="utf-8"))
    return plan, launch


@pytest.mark.parametrize(
    ("model", "tp", "dp", "replicas"),
    [("gemma-3-1b", 1, 4, 4), ("llama-3.1-8b", 4, 1, 1)],
)
def test_dense_split_matches_the_measured_winner(
    tmp_path: Path, model: str, tp: int, dp: int, replicas: int
) -> None:
    plan, launch = _plan(tmp_path, model)
    split = plan["split"]
    assert isinstance(split, dict)
    assert (split["tp"], split["dp"], split["pp"]) == (tp, dp, 1)
    assert launch["replicas"] == replicas
    assert launch["devices_per_replica"] == tp


def test_reference_search_enumerates_dense_replicas() -> None:
    from lamport.reference import layers  # noqa: PLC0415
    from lamport.reference import machine as ref_machine  # noqa: PLC0415
    from lamport.reference.costmodel import CostModel, Plan  # noqa: PLC0415
    from lamport.reference.search import SplitSpace, candidates  # noqa: PLC0415

    cfg = json.loads((ROOT / "models" / "gemma-3-1b" / "config.json").read_text(encoding="utf-8"))
    machine = ref_machine.load(ROOT / "machines" / "h100x8-nvlink.yaml")
    cm = CostModel(layers.from_config("gemma-3-1b", cfg), machine)
    splits = {(p.tp, p.dp, p.pp) for p in candidates(cm, Plan(), SplitSpace(4), 64)}
    assert {(1, 4, 1), (1, 2, 2), (4, 1, 1), (1, 1, 4)} <= splits


def test_pipeline_stages_pay_the_engine_step_overhead() -> None:
    """Decision 0013: measured on 4x H100 SXM, Gemma-3-1B PP2 and PP4 were slower than every TP and
    DP option (PP4 12.4 ms, PP2 7.4 ms, TP4 5.15 ms, DP4 3.0 ms). The model must order them so,
    and the overhead applies in engine mode only."""
    from lamport import _core  # noqa: PLC0415

    cm = _core.CostModel(
        str(ROOT / "models" / "gemma-3-1b" / "config.json"),
        str(ROOT / "machines" / "h100x8-nvlink.yaml"),
        "{}",
        str(ROOT / "calibrations" / "public" / "h100x8-nvlink.vllm.calib.yaml"),
    )
    state = json.dumps({"contexts": [1356.7] * 64, "prefill_tokens": 0, "prefill_context": 0})
    base = {"weight_format": "bf16", "kv_format": "bf16", "act_format": "bf16",
            "default_placement": {"hbm": 1.0}}  # fmt: skip

    def tpot(tp: int, pp: int, dp: int, layers: list[int] | None = None) -> float:
        plan = {**base, "tp": tp, "pp": pp, "dp": dp}
        if layers:
            plan["stage_layers"] = layers
        return float(json.loads(cm.step(json.dumps(plan), state))["tpot"])

    dp4, tp4, tp2 = tpot(1, 1, 4), tpot(4, 1, 1), tpot(2, 1, 1)
    pp2, pp4 = tpot(1, 2, 1, [13, 13]), tpot(1, 4, 1, [7, 7, 6, 6])
    assert dp4 < tp4 < pp2 < pp4
    assert tp2 < pp2
    # Each extra stage adds at least c0 (~0.97 ms calibrated on H100) beyond the stages' own work.
    assert pp4 - pp2 > 2 * 0.9e-3
