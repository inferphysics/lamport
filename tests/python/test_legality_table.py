"""The vLLM legality regression table (engine profiles, rollout step R0.5).

``tests/fixtures/legality/vllm-0.34.0.json`` is written by ``tools/legality_oracle.py`` from
vLLM's source rules, independently of Lamport. The Python reference must refuse exactly the
splits a ``unit`` rule refuses (its search applies no engine rules), and its ``tp_units`` must
equal the Rust inventory's.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from lamport import _core
from lamport.reference import layers, machine
from lamport.reference.costmodel import CostModel, Plan
from lamport.reference.search import SplitSpace, candidates

ROOT = Path(__file__).resolve().parents[2]
TABLE = json.loads((ROOT / "tests/fixtures/legality/vllm-0.34.0.json").read_text(encoding="utf-8"))
CLASS = {k: v["class"] for k, v in TABLE["rules"].items()}
MACHINE = ROOT / "machines/h100x8-nvlink.yaml"


def _domain(n_layers: int, moe: bool, n: int) -> set[str]:
    out = set()
    for tp in (d for d in range(1, n + 1) if n % d == 0):
        rest = n // tp
        for dp in (d for d in range(1, rest + 1) if rest % d == 0):
            pp = rest // dp
            if pp > n_layers:
                continue
            out.add(f"{tp},{dp},{pp},0")
            if moe and tp * dp > 1:
                out.add(f"{tp},{dp},{pp},1")
    return out


def _config(model: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (ROOT / "models" / model / "config.json").read_text(encoding="utf-8")
    )
    return data


@pytest.mark.parametrize("model", sorted(TABLE["models"]))
def test_reference_refuses_exactly_the_unit_rules(model: str) -> None:
    unit_refused = {
        k
        for reasons, keys in TABLE["models"][model].items()
        if any(CLASS[r] == "unit" for r in reasons.split("+"))
        for k in keys
    }
    cm = CostModel(layers.from_config(model, _config(model)), machine.load(MACHINE))
    moe = any(layer.moe is not None for layer in cm.model.layers)
    for n in range(1, TABLE["max_devices"] + 1):
        got = {
            f"{p.tp},{p.dp},{p.pp},{int(p.expert_parallel)}"
            for p in candidates(cm, Plan(), SplitSpace(n), 64)
        }
        want = _domain(len(cm.model.layers), moe, n) - unit_refused
        assert got == want, (model, n, sorted(got ^ want)[:8])


@pytest.mark.parametrize("model", sorted(TABLE["models"]))
def test_tp_units_parity(model: str) -> None:
    native = _core.CostModel(str(ROOT / "models" / model / "config.json"), str(MACHINE))
    rust = [tuple(u) for u in json.loads(native.tp_units())]
    assert rust == list(layers.from_config(model, _config(model)).tp_units)


def test_oracle_reproduces_the_table() -> None:
    r = subprocess.run(
        [sys.executable, "-I", str(ROOT / "tools/legality_oracle.py"), "--check"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr


def test_no_known_open_left() -> None:
    """Since R2b the vLLM profile drives the search, so no refusal is left open."""
    assert not [r for r, c in CLASS.items() if c == "known_open"]
