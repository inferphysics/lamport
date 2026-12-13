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
