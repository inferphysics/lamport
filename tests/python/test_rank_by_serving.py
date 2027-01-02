"""``plan --rank-by serving``: splits ranked by decode steps plus prompt reading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core, planner
from lamport.cli import main
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import CostModel, Plan, State
from lamport.reference.search import serving_tpot

ROOT = Path(__file__).resolve().parents[2]
MODEL, MACHINE = ROOT / "models" / "qwen3-4b", ROOT / "machines" / "l40sx2-pcie.yaml"


def _workload(tmp_path: Path, prompt: int, output: int = 256, users: int = 128,
              **more: Any) -> Path:  # fmt: skip
    path = tmp_path / f"w{prompt}-{users}.json"
    path.write_text(json.dumps({
        "schema": "workload-v1", "concurrency": users, "prompt_tokens": {"fixed": prompt},
        "output_tokens": {"fixed": output}, **more,
    }), encoding="utf-8")  # fmt: skip
    return path


def _plan(workload: Path, rank_by: planner.RankBy, **kw: Any) -> dict[str, Any]:
    args: dict[str, Any] = {"mode": "engine", "engines": ("vllm",), **kw}
    r = planner.plan(args.pop("model", MODEL), args.pop("machine", MACHINE), workload=workload,
                     rank_by=rank_by, **args)  # fmt: skip
    assert r is not None
    return r


def _split(r: dict[str, Any]) -> tuple[int, int]:
    return r["ir"]["split"]["tp"], r["ir"]["split"]["dp"]


def test_long_prompts_change_the_split_and_short_ones_do_not(tmp_path: Path) -> None:
    """Measured on two L40S (experiments/two_gpu_split): at 128 users two replicas are 1.26x as
    fast with 1,024-token prompts, and 0.89x with 64-token ones."""
    long, short = _workload(tmp_path, 1024), _workload(tmp_path, 64)
    assert _split(_plan(long, "tpot")) == (2, 1)
    served = _plan(long, "serving")
    assert _split(served) == (1, 2)
    assert (served["serving"]["decode_choice"]["tp"], served["launch"]["vllm"]["replicas"]) == (
        2, 2)  # fmt: skip
    assert _split(_plan(short, "serving")) == (2, 1)


def test_the_default_is_unchanged(tmp_path: Path) -> None:
    w = _workload(tmp_path, 1024)
    default = planner.plan(MODEL, MACHINE, workload=w, mode="engine", engines=("vllm",))
    assert default == _plan(w, "tpot")
    assert default is not None and "serving" not in default
    assert all("serving_tpot_s" not in t for t in default["ties"]["plans"])


def _by_hand(r: dict[str, Any], model: Path, machine: Path, workload: Path, n: int) -> float:
    cm = _core.CostModel(str(model / "config.json"), str(machine), "{}", None)
    state = json.loads(cm.workload_state(str(workload), None))["state"]
    s, plan = r["serving"], json.dumps(r["plan"])
    mixed = {**state, "prefill_tokens": s["prompt_tokens"], "prefill_context": 0}
    read = cm.cycle(plan, json.dumps(mixed)) - cm.cycle(plan, json.dumps(state))
    assert s["read_s"] == pytest.approx(read, rel=1e-9)
    return float(r["ir"]["prediction"]["tpot_s"]) + n * read / float(s["output_tokens"])


def test_dense_replicas_wait_only_for_their_own_prompts(tmp_path: Path) -> None:
    w = _workload(tmp_path, 1024)
    r = _plan(w, "serving")
    want = _by_hand(r, MODEL, MACHINE, w, 64)
    assert r["serving"]["tpot_s"] == pytest.approx(want, rel=1e-9)
    assert r["serving"]["throughput_tok_s"] == pytest.approx(128 / want, rel=1e-9)


def test_moe_ranks_wait_for_every_prompt(tmp_path: Path) -> None:
    """vLLM aligns the forward passes of an MoE model's DP ranks, so they are one server."""
    model, machine = ROOT / "models" / "gpt-oss-20b", ROOT / "machines" / "rtx4090x4.yaml"
    w = _workload(tmp_path, 1900)
    r = _plan(w, "serving", model=model, machine=machine, expert_format="mxfp4")
    assert _split(r)[1] > 1
    want = _by_hand(r, model, machine, w, 128)
    assert r["serving"]["tpot_s"] == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize(
    ("model", "machine", "prompt", "users", "groups", "fmt"),
    [
        ("qwen3-4b", "l40sx2-pcie", 1024, 128, (1,), "bf16"),
        ("llama-3.1-8b", "h100x8-nvlink", 5000, 64, (1, 2), "bf16"),
        ("llama-3.1-8b", "corsair-2card-bridged", 5000, 8, (1, 2), "bf16"),
        ("qwen3-30b-a3b", "h100x8-nvlink", 3000, 64, (1, 2), "fp8"),
        ("gpt-oss-20b", "rtx4090x4", 3840, 128, (1,), "bf16"),
    ],
)
def test_rust_equals_reference(
    tmp_path: Path, model: str, machine: str, prompt: int, users: int, groups: tuple[int, ...],
    fmt: str,
) -> None:  # fmt: skip
    """The best plan is scored as the NumPy reference scores it, and no tie beats it."""
    path = ROOT / "machines" / f"{machine}.yaml"
    w = _workload(tmp_path, prompt, output=200, users=users)
    r = _plan(w, "serving", model=ROOT / "models" / model, machine=path, engines=(),
              groups=groups, weight_format=fmt)  # fmt: skip
    cfg = json.loads((ROOT / "models" / model / "config.json").read_text(encoding="utf-8"))
    cm = CostModel(layers.from_config(model, cfg), ref_machine.load(path))
    rust = _core.CostModel(str(ROOT / "models" / model / "config.json"), str(path), "{}", None)
    contexts = json.loads(rust.workload_state(str(w), None))["state"]["contexts"]
    known = Plan.__dataclass_fields__
    fields = {k: v for k, v in r["plan"].items() if k in known and v is not None}
    fields["layer_placement"] = {int(k): v for k, v in fields.get("layer_placement", {}).items()}
    got = serving_tpot(cm, Plan(**fields), State(contexts=np.array(contexts)), prompt, 200.0)
    assert r["serving"]["tpot_s"] == pytest.approx(got, rel=1e-9)
    assert all(t["serving_tpot_s"] >= r["serving"]["tpot_s"] for t in r["ties"]["plans"])


def test_refuses_what_it_cannot_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs a workload"):
        planner.plan(MODEL, MACHINE, concurrency=8, context=1024, rank_by="serving")
    cached = _workload(tmp_path, 512, prefix_cache={"hit_rate": 0.5})
    with pytest.raises(ValueError, match="prefix cache"):
        _plan(cached, "serving")


def test_cli_says_what_decode_alone_would_choose(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["plan", "--model", str(MODEL), "--machine", str(MACHINE), "--workload",
            str(_workload(tmp_path, 1024)), "--sim-requests", "0", "--rank-by", "serving",
            "-o", str(tmp_path / "plan.json"), "--engine", "vllm"]  # fmt: skip
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "split: tp=1 dp=2" in printed
    assert "ranked with prompt reading (1024 prompt, 256 output tokens)" in printed
    assert "a decode step alone would rank tp=2 dp=1" in printed
    ir = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert ir["provenance"]["split_space"].endswith("ranked by decode plus prompt reading")
    assert main([*args, "--engine", "sglang", "--calibration", "public"]) == 2
    assert "one --engine at a time" in capsys.readouterr().err
