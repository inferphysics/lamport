"""Robust pick for the fleet solve (#361): scenarios, shortfalls and ``pd --robust-pick``."""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import pytest
import yaml
from lamport import graph, robust
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
CODE = ROOT / "tests" / "python" / "fixtures" / "azure-code-lognormal.yaml"
FACTORS = (0.76, 0.91, 1.0, 1.12, 1.6)


def test_shipped_scenarios_are_sorted_and_bracket_nominal() -> None:
    sc = robust.load()
    assert list(sc.factors) == sorted(sc.factors)
    assert sc.factors[0] < 1 < sc.factors[-1]
    assert len(sc.factors) == len(sc.quantiles)
    ev = sc.evidence
    assert ev["missed_robust"] < ev["missed_nominal"]


def test_bad_scenario_files_are_refused(tmp_path: Path) -> None:
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"schema": "nope", "tpot_factors": [1.0], "quantiles": [0.5]}))
    with pytest.raises(ValueError, match="robust-scenarios-v1"):
        robust.load(p)
    p.write_text(json.dumps({"schema": robust.SCHEMA, "tpot_factors": [0.0], "quantiles": [0.5]}))
    with pytest.raises(ValueError, match="positive"):
        robust.load(p)


def test_pick_trades_a_little_rate_for_headroom() -> None:
    """The nominal plan sits at the target; a plan 10% slower meets it up to 1.7x slower steps.
    The nominal one misses in the slow scenarios (shortfall 1), so the robust pick is the other."""
    edge = robust.Candidate(10.0, 1.0, 1.0)
    safe = robust.Candidate(9.0, 1.7, 1.6)
    s = robust.shortfalls([edge, safe], FACTORS)
    assert s[0] == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert s[1] == pytest.approx([0.1, 0.1, 0.1, 0.0, 0.0])
    best, worst = robust.pick([edge, safe], FACTORS)  # type: ignore[misc]
    assert best == 1 and worst == pytest.approx([1.0, 0.1])


def test_pick_keeps_the_nominal_plan_when_it_has_headroom() -> None:
    roomy = robust.Candidate(10.0, 2.0, 1.0)
    other = robust.Candidate(8.0, 2.5, 1.6)
    assert robust.pick([roomy, other], FACTORS)[0] == 0  # type: ignore[index]


def test_a_scenario_nothing_meets_cannot_rank() -> None:
    s = robust.shortfalls([robust.Candidate(10.0, 1.05, 1.0)], FACTORS)
    assert s[0][-1] is None and s[0][-2] is None
    assert robust.pick([], FACTORS) is None


def test_headroom_and_value() -> None:
    sol = {"requests_per_s": 4.0, "cost": 2.0,
           "runs": [{"tpot_s": 0.02}, {"tpot_s": 0.025}, {"tpot_s": None}]}  # fmt: skip
    assert robust.headroom(sol, 0.03) == pytest.approx(1.2)
    assert robust.headroom({"runs": [{"tpot_s": None}]}, 0.03) == math.inf
    assert robust.value(sol, None) == 4.0 and robust.value(sol, 3.0) == 0.5


def _one_pool(tmp: Path) -> Path:
    p = tmp / "graph.yaml"
    p.write_text(yaml.safe_dump({"schema": graph.SCHEMA, "links": [], "pools": [
        {"id": "h100", "machine": str(H100X8), "count": 1, "serves": ["colocated"]}]}),
        encoding="utf-8")  # fmt: skip
    return p


def test_run_scores_every_scenario(tmp_path: Path) -> None:
    path = _one_pool(tmp_path)

    @functools.cache
    def make(tpot: float) -> graph.GraphSizer:
        return graph.GraphSizer(path, LLAMA8, CODE, ttft_target_s=1.0, tpot_target_s=tpot)

    gs = make(0.02)
    r = graph.run(gs, robust_pick=(robust.load(), make))
    rb = r["robust"]["highest"]
    assert rb["objective"] == "highest rate" and rb["pick"] is not None
    nominal = rb["candidates"][rb["nominal"]]
    assert nominal["solved_for_factor"] == 1.0
    assert nominal["solution"]["requests_per_s"] == pytest.approx(r["highest"]["requests_per_s"])
    for c in rb["candidates"]:
        assert c["headroom"] >= c["solved_for_factor"] * (1 - 1e-9)
        assert len(c["shortfall"]) == len(rb["scenarios"]["tpot_factors"])
    pick = rb["candidates"][rb["pick"]]
    assert pick["worst_shortfall"] == min(c["worst_shortfall"] for c in rb["candidates"])
    assert all(run["tpot_s"] <= 0.02 * (1 + 1e-9) for run in r["highest"]["runs"])
    assert "robust pick over" in graph.report({**r, "robust": {"highest": rb}})


def test_cli_refuses_robust_pick_with_tail_or_simulate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = ["pd", "--deployment-graph", str(_one_pool(tmp_path)), "--model", str(LLAMA8),
            "--workload", str(CODE), "--tpot-target-ms", "20", "--robust-pick"]  # fmt: skip
    for extra in (["--tail"], ["--simulate", "200"]):
        assert main([*base, *extra]) == 2
        assert "--robust-pick with --tail or --simulate" in capsys.readouterr().err
