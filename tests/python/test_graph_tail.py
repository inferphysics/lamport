"""Deployment graphs in the simulator (decision 0018, step 7, #310): a solution's instances, each
on its own pool's cost model, prefill handing off over its pool pair's queued link; a two-pool
graph simulates as ``pd --decode-machine`` does; a graph link's ``bytes_per_s`` is a fabric that
every prefill configuration crossing it shares; and ``pd --deployment-graph --tail``."""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path
from typing import Any

import pytest
from lamport import disagg, graph, tail
from lamport import simulate as sim
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
SN40L8 = ROOT / "machines" / "sn40l-8.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"
SMALL: dict[str, Any] = {"replications": 2, "requests": 80, "iterations": 2}


@functools.cache
def _gs() -> tuple[disagg.HeteroSizer, graph.GraphSizer]:
    hs = disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, CODE, link=(10e-6, 50e9),
                            ttft_target_s=0.3, tpot_target_s=0.02)  # fmt: skip
    return hs, graph.GraphSizer.from_hetero(hs, counts={"prefill": 1, "decode": 1})


def _paired_solution(gs: graph.GraphSizer, lay: disagg.Layout) -> dict[str, Any]:
    """The raw solution running ``lay``: its decode and prefill configurations."""
    opts = gs.options()
    pre, dec = lay.pools["prefill"], lay.pools["decode"]
    kd = next(k for k, o in enumerate(opts)
              if o.kind == "decode" and o.devices == dec.devices)  # fmt: skip
    kp = next(k for k, o in enumerate(opts)
              if o.kind == "prefill" and o.devices == pre.devices and o.to == kd)  # fmt: skip
    return {"chosen": [
        {"config": kd, "instances": lay.instances["decode"], "machines": 1},
        {"config": kp, "instances": lay.instances["prefill"], "machines": 1},
    ]}  # fmt: skip


def test_two_pool_graph_simulates_as_the_pairing() -> None:
    """The same layout, as a graph solution and as ``paired_instances``: every request's KV
    arrival and finish agree."""
    hs, gs = _gs()
    lay = hs.paired(2, 2)
    assert lay is not None
    runs = []
    for insts in (gs.instances(_paired_solution(gs, lay)), disagg.paired_instances(hs, lay)[0]):
        reqs = sim.arrivals(str(CODE), 0.8 * lay.requests_per_s, 200, seed=5)
        sim.simulate(hs.prefill.cm.step_time, insts, reqs)
        runs.append(reqs)
        assert [i.kind for i in insts].count("prefill") == lay.instances["prefill"]
    for a, b in zip(*runs, strict=True):
        assert a.kv_arrival == pytest.approx(b.kv_arrival, rel=1e-12)
        assert a.finish == pytest.approx(b.finish, rel=1e-12)


def test_a_graph_link_is_one_fabric() -> None:
    """Prefill configurations crossing one graph link share its fabric; narrowing it slows the
    hand-offs at the same load."""
    hs, gs = _gs()
    lay = hs.paired(2, 2)
    assert lay is not None
    sol = _paired_solution(gs, lay)
    p99 = []
    for cap in (None, 2e9):
        g = dataclasses.replace(gs.links[0], bytes_per_s=cap)
        gs.links = [g]
        insts = gs.instances(sol)
        fabrics = {id(i.link.fabric) for i in insts if i.link is not None}
        assert len(fabrics) == 1
        reqs = sim.arrivals(str(CODE), 0.5 * lay.requests_per_s, 200, seed=5)
        res = sim.simulate(hs.prefill.cm.step_time, insts, reqs)
        assert res.handoff is not None
        p99.append(res.handoff["p99"])
    gs.links = [dataclasses.replace(gs.links[0], bytes_per_s=None)]
    assert p99[1] > 3 * p99[0]


def test_graph_tail_certifies_the_solves_answer() -> None:
    """The pairing alone (H100 prefill, SN40L decode) certifies. Four replications: with two,
    the Student t bound has one degree of freedom and P99s of 128 and 171 ms bound at
    421 ms, above the 300 ms target."""
    hs, _ = _gs()
    gs = graph.GraphSizer.from_hetero(hs, counts={"prefill": 1, "decode": 1})
    gs.pools = [dataclasses.replace(p, serves=(p.id,)) for p in gs.pools]
    gs._options = None
    r = tail.GraphTailPlanner(gs, **{**SMALL, "replications": 4}).run()
    assert r["schema"] == "pd-graph-tail-v1"
    assert r["candidates"][0]["candidate"] == "the solve's answer"
    assert r["analytic"] is not None and r["picked"] is not None
    a = r["analytic"]["requests_per_s"]
    assert 0 < r["certified_requests_per_s"] <= 2 * a
    assert r["certified_requests_per_s"] == max(c["certified_requests_per_s"]
                                                for c in r["candidates"])  # fmt: skip
    assert r["check"]["accepted"]
    assert "pick:" in tail.graph_report(r)


def test_graph_tail_certifies_re_solves_beside_the_answer() -> None:
    """#322: beside the answer (H100 colocated, SN40L running its own prefill and decode),
    re-solves without each pool are certified and reported; the pick is the highest
    certified rate. SN40L alone certifies at no rate (its 1-device prefill misses the
    300 ms P99 TTFT), and the report says so."""
    _, gs = _gs()
    r = tail.GraphTailPlanner(gs, **{**SMALL, "replications": 4, "candidates": 2}).run()
    first, *rest = r["candidates"]
    assert first["candidate"] == "the solve's answer"
    assert [c["candidate"] for c in rest] == ["without the decode pool", "without the prefill pool"]
    best = max(r["candidates"], key=lambda c: c["certified_requests_per_s"])
    assert r["picked"] == best["candidate"]
    assert r["certified_requests_per_s"] == best["certified_requests_per_s"] > 0
    alone = rest[1]
    assert alone["certified_requests_per_s"] == 0.0 and alone["check"] is None
    text = tail.graph_report(r)
    assert "without the prefill pool" in text and "not accepted down to" in text


def test_a_re_solve_leaves_configurations_out() -> None:
    """``raw(drop=...)`` solves without the dropped configurations, and without the prefill
    configurations pinned to them; the solution still indexes every configuration."""
    _, gs = _gs()
    opts, full = gs.options(), gs.raw()
    alone = gs.raw(drop=lambda o: o.to is not None)
    assert full is not None and alone is not None
    assert all(opts[c["config"]].to is None for c in alone["chosen"])
    assert alone["requests_per_s"] <= full["requests_per_s"] * (1 + 1e-9)
    no_decode = gs.raw(drop=lambda o: o.kind == "decode")
    assert no_decode is not None
    assert {opts[c["config"]].kind for c in no_decode["chosen"]} <= {"colocated", "disaggregated"}


@pytest.mark.parametrize("flags", [["--target-rps", "10"], ["--deployment", "x.json"]])
def test_cli_refuses_tail_with_sizing_or_records(
    flags: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["pd", "--deployment-graph", str(ROOT / "graphs" / "h100-a100-sn40l.yaml"),
               "--model", str(LLAMA8), "--workload", str(CODE), "--ttft-target-ms", "300",
               "--tail", *flags])  # fmt: skip
    assert rc == 2
    assert "--tail with --deployment-graph" in capsys.readouterr().err


def test_graph_simulation_checks_the_solves_answer() -> None:
    """``pd --deployment-graph --simulate`` (#321): the solve's deployment simulated at its rate
    and bisected for the highest rate meeting the mean targets."""
    _, gs = _gs()
    sol = gs.raw()
    assert sol is not None
    sim_ = graph.simulate_solution(gs, sol, requests=150, iterations=3)
    assert sim_["analytic_requests_per_s"] == pytest.approx(sol["requests_per_s"])
    assert 0 < sim_["simulated_requests_per_s"] <= 2 * sol["requests_per_s"]
    assert sim_["at_analytic_rate"]["completed"] > 0
    text = graph.report({"graph": "g", "pools": [], "links": [], "highest": None,
                         "simulation": sim_})  # fmt: skip
    assert "simulated (150 requests, KV links queued)" in text


def test_cli_refuses_tail_with_simulate(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["pd", "--deployment-graph", str(ROOT / "graphs" / "h100-a100-sn40l.yaml"),
               "--model", str(LLAMA8), "--workload", str(CODE), "--ttft-target-ms", "300",
               "--tail", "--simulate", "100"])  # fmt: skip
    assert rc == 2
    assert "--tail simulates already" in capsys.readouterr().err


def test_graph_record_launches_fill_every_machine() -> None:
    """``pd --deployment-graph --engine`` (#321): every role carries launch settings, one launch
    per machine; a role on several machines fills each of them, and the record validates."""
    hs, _ = _gs()
    gs = graph.GraphSizer.from_hetero(hs, counts={"prefill": 2, "decode": 2})
    plain = gs.deployment()
    gs.engines = ("vllm",)
    rec = gs.deployment()
    assert plain is not None and rec is not None
    assert not any(r.get("launch") for r in plain["roles"])
    spans = 0
    for r, p in zip(rec["roles"], plain["roles"], strict=True):
        launch = r["launch"]["vllm"]
        per = r.get("per_machine", r["instances"])
        if r["instances"] > per:
            spans += 1
            assert r["instances"] % per == 0
            assert r["instances"] >= p["instances"]
            assert launch["replicas"] == per
        else:
            assert launch["replicas"] == r["instances"] == p["instances"]
        assert launch.get("first_device", 0) == r["first_device"]  # omitted when 0
    assert spans > 0


def test_graph_file_engines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    machine = ROOT / "machines" / "h100x8-nvlink.yaml"
    f = tmp_path / "g.yaml"
    pool = f"{{id: a, machine: {machine.as_posix()}, count: 1, engines: [sglang]}}"
    f.write_text(f"schema: deployment-graph-v1\npools:\n  - {pool}\n", encoding="utf-8")
    pools, _ = graph.load(f)
    assert pools[0].engines == ("sglang",)
    f.write_text(f.read_text(encoding="utf-8").replace("[sglang]", "[trt]"), encoding="utf-8")
    with pytest.raises(ValueError, match="engines must list"):
        graph.load(f)
    rc = main(["pd", "--deployment-graph", str(ROOT / "graphs" / "h100-a100-sn40l.yaml"),
               "--model", str(LLAMA8), "--workload", str(CODE), "--ttft-target-ms", "300",
               "--engine", "vllm"])  # fmt: skip
    assert rc == 2
    assert "add --deployment FILE" in capsys.readouterr().err


def test_graph_tail_prefix_cache_uses_trial_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """#494: GraphTailPlanner scales each option rate to the trial rate so higher trial
    rates see fewer prefix hits."""
    mooncake = ROOT / "workloads" / "mooncake-conversation.yaml"
    hs = disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, mooncake, link=(10e-6, 50e9),
                            ttft_target_s=1.0, tpot_target_s=0.05)  # fmt: skip
    from types import SimpleNamespace  # noqa: PLC0415

    lay = hs.paired(2, 2)
    assert lay is not None
    gs = graph.GraphSizer.from_hetero(hs, counts={"prefill": 1, "decode": 1})
    sol = {**_paired_solution(gs, lay), "requests_per_s": lay.requests_per_s}
    planner = tail.GraphTailPlanner(gs, **SMALL)
    prompt = round(hs.prefill.len.prompt_mean)
    seen: dict[float, int] = {}

    def fake_sim(step_time, insts, reqs, **kw):  # type: ignore[no-untyped-def]
        fns = [i.prefix for i in insts if i.prefix is not None]
        assert fns
        seen[current_rate] = fns[0](prompt)
        for r in reqs:
            r.first_token = r.arrival + 0.01
            r.finish = r.arrival + 0.05
        return SimpleNamespace(stable=True, rejected=0)

    monkeypatch.setattr(sim, "simulate", fake_sim)
    solved = tail._Solved(sol["requests_per_s"], sol)
    r_an, r_hi = solved.requests_per_s, 4.0 * solved.requests_per_s
    for current_rate in (r_an, r_hi):
        planner.check(solved, current_rate)
    assert seen[r_hi] < seen[r_an], seen
