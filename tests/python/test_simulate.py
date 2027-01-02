"""Trace-driven simulation (issues #10, #11): request and token accounting, load behaviour,
the prefill -> decode path, the step-time cache's error, arrivals, and the plan/pd reports."""

from __future__ import annotations

import itertools
import json
import statistics
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, disagg, planner
from lamport import simulate as sim
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CONV = str(ROOT / "workloads" / "azure-conv-2023.yaml")


@pytest.fixture(scope="module")
def setup() -> tuple[Any, str]:
    cm = _core.CostModel(str(LLAMA8 / "config.json"), str(H100X8), "{}", None)
    r = planner.search_state(cm, {"weight_format": "bf16", "kv_format": "bf16"},
                             {"contexts": [2048.0] * 64}, 1)  # fmt: skip
    assert r is not None
    return cm, json.dumps(r["plan"])


def _run(setup: tuple[Any, str], rate: float, n: int = 300, **kw: Any) -> sim.SimResult:
    cm, pj = setup
    reqs = sim.arrivals(CONV, rate, n, seed=3)
    return sim.simulate(cm.step_time, [sim.Instance("colocated", pj, 64, 2048)], reqs, **kw)


def test_every_request_completes_with_its_tokens(setup: tuple[Any, str]) -> None:
    cm, pj = setup
    reqs = sim.arrivals(CONV, 5.0, 200, seed=1)
    r = sim.simulate(cm.step_time, [sim.Instance("colocated", pj, 64, 2048)], reqs)
    assert r.completed == r.requests == 200 and r.stable
    for q in reqs:
        assert q.prefilled == q.prompt and q.generated == q.output
        assert q.arrival <= q.first_token <= q.finish  # type: ignore[operator]


def test_load_raises_ttft_and_saturation_is_flagged(setup: tuple[Any, str]) -> None:
    light, busy, over = _run(setup, 5.0), _run(setup, 15.0), _run(setup, 60.0)
    assert light.ttft["p50"] < busy.ttft["p50"] < over.ttft["p50"]
    assert light.stable and busy.stable and not over.stable
    assert over.requests_per_s < 40  # throughput saturates well below the offered load
    met = _run(setup, 5.0, ttft_target_s=0.5, tpot_target_s=0.05).met
    assert met is not None and met > 0.95


def test_prefill_to_decode_pays_the_transfer(setup: tuple[Any, str]) -> None:
    cm, pj = setup
    reqs = sim.arrivals(CONV, 5.0, 150, seed=2)
    insts = [sim.Instance("prefill", pj, 1, 8192), sim.Instance("decode", pj, 64, 0)]
    r = sim.simulate(cm.step_time, insts, reqs, transfer_s=lambda prompt: 0.050)
    assert r.completed == 150
    assert min(q.first_token - q.arrival for q in reqs) >= 0.050  # type: ignore[operator]
    assert insts[0].steps > 0 and insts[1].steps > 0


def test_step_time_cache_error_is_small(setup: tuple[Any, str]) -> None:
    cm, pj = setup
    out = []
    for q in (0, 128):
        reqs = sim.arrivals(CONV, 12.0, 300, seed=4)
        out.append(sim.simulate(sim.cached(cm.step_time, q),
                                [sim.Instance("colocated", pj, 64, 2048)], reqs))  # fmt: skip
    exact, fast = out
    for k in ("p50", "p99"):
        assert fast.ttft[k] == pytest.approx(exact.ttft[k], rel=0.02)
    assert fast.tpot["mean"] == pytest.approx(exact.tpot["mean"], rel=0.01)


def test_arrivals_rate_and_burstiness() -> None:
    poisson = sim.arrivals(CONV, 10.0, 4000, seed=5)
    gaps = [b.arrival - a.arrival for a, b in itertools.pairwise(poisson)]
    assert statistics.mean(gaps) == pytest.approx(0.1, rel=0.05)
    assert statistics.stdev(gaps) / statistics.mean(gaps) == pytest.approx(1.0, rel=0.1)
    bursty = sim.arrivals(CONV, 10.0, 4000, seed=5, cv=3.0)
    gb = [b.arrival - a.arrival for a, b in itertools.pairwise(bursty)]
    assert statistics.stdev(gb) / statistics.mean(gb) == pytest.approx(3.0, rel=0.15)


def test_under_load_finds_a_rate_below_decode_alone(setup: tuple[Any, str]) -> None:
    cm, pj = setup
    out = sim.under_load(cm.step_time, json.loads(pj), CONV, concurrency=64, tpot_s=0.009,
                         requests=300, iterations=4)  # fmt: skip
    assert 0 < out["max_rate"] < out["decode_only_rate"]
    assert out["ttft_s"]["p99"] >= out["ttft_s"]["p50"] > 0


def test_prefill_shrinks_to_the_kv_room(setup: tuple[Any, str]) -> None:
    """A packed prefill step whose KV doesn't fit is retried with fewer prompt tokens, as the
    engines' schedulers admit only what they have KV blocks for; a step that can't fit even
    without prefill still fails."""
    cm, pj = setup
    reqs = sim.arrivals(CONV, 20.0, 150, seed=2)
    room = max(q.prompt for q in reqs) + 256
    seen: list[int] = []

    def limited(plan_json: str, state_json: str) -> float | None:
        st = json.loads(state_json)
        kv = st.get("prefill_context", 0) + st.get("prefill_tokens", 0)
        seen.append(kv)
        return None if kv > room else cm.step_time(plan_json, state_json)

    insts = [sim.Instance("prefill", pj, 1, 8192), sim.Instance("decode", pj, 64, 0)]
    r = sim.simulate(limited, insts, reqs)
    assert r.completed == 150
    assert max(seen) > room  # some packed steps didn't fit and were shrunk
    assert all(q.prefilled == q.prompt for q in reqs)

    def never(plan_json: str, state_json: str) -> float | None:
        return None

    # A request that can't fit even alone is rejected, not run: nothing completes or raises.
    five = sim.arrivals(CONV, 5.0, 5)
    r = sim.simulate(never, [sim.Instance("colocated", pj, 64, 2048)], five)
    assert r.completed == 0 and r.rejected == 5
    assert all(q.first_token is None for q in five)


def test_decode_admission_waits_for_kv_room() -> None:
    """Issue #270: a decode instance whose KV holds 3000 tokens receives four requests of 1000
    prompt and 10 output tokens at once (batch limit 8). Two fit together (2020 <= 3000), a third
    doesn't (3030): it waits in the queue and starts when the first two finish, rather than the
    step failing. Every step takes 1 s."""
    cap = 3000

    def kv(plan_json: str, state_json: str) -> float | None:
        st = json.loads(state_json)
        return None if sum(st["contexts"]) > cap else 1.0

    reqs = [sim.Req(0.0, 1000, 10) for _ in range(4)]
    batches: list[int] = []

    def seen(plan_json: str, state_json: str) -> float | None:
        t = kv(plan_json, state_json)
        if t is not None and "prefill_tokens" not in json.loads(state_json):
            batches.append(len(json.loads(state_json)["contexts"]))
        return t

    insts = [sim.Instance("prefill", "{}", 1, 8192), sim.Instance("decode", "{}", 8, 0)]
    r = sim.simulate(seen, insts, reqs)
    assert r.completed == 4
    firsts = sorted(q.first_token for q in reqs if q.first_token is not None)
    finishes = sorted(q.finish for q in reqs if q.finish is not None)
    # Never more than two decode together; the later pair starts only after the first pair ends.
    assert max(batches) == 2
    assert firsts[2] > finishes[1] - 1e-9
    # A request too long for the instance even alone is rejected, not run.
    big = [sim.Req(0.0, 4000, 10)]
    pd = [sim.Instance("prefill", "{}", 1, 8192), sim.Instance("decode", "{}", 8, 0)]
    r = sim.simulate(kv, pd, big)
    assert r.completed == 0 and big[0].first_token is None

    # A prompt a prefill instance can't hold is rejected on arrival; the others still run.
    def prefill_kv(plan_json: str, state_json: str) -> float | None:
        st = json.loads(state_json)
        return None if st.get("prefill_context", 0) + st.get("prefill_tokens", 0) > cap else 1.0

    mixed = [sim.Req(0.0, 5000, 10), sim.Req(0.0, 500, 10)]
    r = sim.simulate(prefill_kv, [sim.Instance("prefill", "{}", 1, 8192),
                                  sim.Instance("decode", "{}", 8, 0)], mixed)  # fmt: skip
    assert r.completed == 1 and mixed[0].first_token is None and mixed[1].finish is not None


def test_admission_changes_nothing_below_the_kv_limit(
    setup: tuple[Any, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no batch reaches the KV limit, KV-aware admission gives exactly the simulation that
    admitting by count alone (the plan's batch size) gives."""
    cm, pj = setup

    def run() -> list[tuple[float | None, float | None]]:
        reqs = sim.arrivals(CONV, 8.0, 200, seed=5)
        sim.simulate(cm.step_time, [sim.Instance("colocated", pj, 64, 2048)], reqs)
        return [(q.first_token, q.finish) for q in reqs]

    kv_aware = run()
    monkeypatch.setattr(sim, "_fits", lambda *_: True)
    assert run() == kv_aware
    assert all(f is not None for _, f in kv_aware)


def test_pd_simulation_checks_the_analytic_layouts() -> None:
    s = disagg.Sizer(LLAMA8, H100X8, ROOT / "workloads" / "azure-code-2023.yaml",
                     ttft_target_s=0.3, tpot_target_s=0.008)  # fmt: skip
    r = s.run()
    lay = r["disaggregated"]
    layout = disagg.Layout(**{**lay, "pools": {k: disagg.Pool(**v)
                                               for k, v in lay["pools"].items()}})  # fmt: skip
    v = disagg.simulate_layout(s, layout, requests=300, iterations=4)
    assert 0.5 < v["ratio"] < 1.5  # the analytic rate is within 2x of the simulated one
    assert v["at_analytic_rate"]["completed"] == 300


def test_cli_reports_load(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["plan", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", CONV,
                 "--sim-requests", "200", "-o", str(tmp_path / "p.json")])  # fmt: skip
    assert code == 0
    assert "under load (simulated, Poisson): keeps up to" in capsys.readouterr().out
    load = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    assert "load" not in load  # the plan file is the IR; the load result is printed


def test_closed_loop_matches_hand_computation() -> None:
    """Every step takes 1 s. Two clients, four requests of 10 prompt and 3 output tokens: the
    first two prefill together (token 1 at t=1), decode tokens 2 and 3 (t=2, t=3) and finish;
    their clients issue the next two at t=3, which finish at t=6."""
    reqs = [sim.Req(99.0, 10, 3) for _ in range(4)]  # arrival times are ignored
    r = sim.simulate(lambda _p, _s: 1.0, [sim.Instance("colocated", "{}", 8, 4096)], reqs,
                     concurrency=2)  # fmt: skip
    assert r.completed == 4
    assert [q.arrival for q in reqs] == [0.0, 0.0, 3.0, 3.0]
    assert [q.first_token for q in reqs] == [1.0, 1.0, 4.0, 4.0]
    assert [q.finish for q in reqs] == [3.0, 3.0, 6.0, 6.0]
    assert r.ttft["p50"] == 1.0
    warm = sim.simulate(lambda _p, _s: 1.0, [sim.Instance("colocated", "{}", 8, 4096)],
                        [sim.Req(0.0, 10, 3) for _ in range(4)], concurrency=2,
                        measure=slice(2, None))  # fmt: skip
    assert warm.completed == 2


def test_closed_loop_never_exceeds_its_concurrency(setup: tuple[Any, str]) -> None:
    cm, pj = setup
    reqs = sim.arrivals(CONV, 1.0, 40, seed=3)
    sim.simulate(cm.step_time, [sim.Instance("colocated", pj, 64, 2048)], reqs, concurrency=5)
    events = sorted([(q.arrival, 1) for q in reqs] + [(q.finish, -1) for q in reqs
                                                       if q.finish is not None])  # fmt: skip
    live, peak = 0, 0
    for _, d in events:  # finishes sort before arrivals at the same instant (-1 < 1)
        live += d
        peak = max(peak, live)
    assert peak <= 5 and all(q.finish is not None for q in reqs)


def _sessions(n: int, turns: int, think: float, gap: float) -> list[sim.Req]:
    """``n`` sessions of ``turns`` turns, started ``gap`` apart; each turn extends the
    session's own prefix by one block."""
    out = []
    for s in range(n):
        for k in range(turns):
            blocks = tuple(s * 1000 + j for j in range(k + 2))
            out.append(sim.Req(arrival=s * gap, prompt=16 * len(blocks), output=8,
                               blocks=blocks, session=s, think_s=think))  # fmt: skip
    return out


def test_a_session_sends_its_next_turn_after_the_last_one_finishes(
    setup: tuple[Any, str],
) -> None:
    cm, pj = setup
    reqs = _sessions(4, 3, think=0.5, gap=0.1)
    inst = sim.Instance("colocated", pj, 64, 2048, cache=sim.BlockCache(1000, 16))
    r = sim.simulate(cm.step_time, [inst], reqs)
    assert r.completed == r.requests == 12
    by: dict[int, list[sim.Req]] = {}
    for q in reqs:
        by.setdefault(q.session or 0, []).append(q)
    for s, turns in by.items():
        assert turns[0].arrival == pytest.approx(s * 0.1)
        for a, b in itertools.pairwise(turns):
            assert a.finish is not None
            assert b.arrival == pytest.approx(a.finish + 0.5)
            # A later turn finds the session's earlier blocks in the cache.
            assert b.cached >= 16 * len(a.blocks or ()) - 16


def test_a_slow_queue_delays_the_rest_of_a_session(setup: tuple[Any, str]) -> None:
    """The feedback of decision 0025: with fewer slots every turn waits longer, so the
    session's later turns are sent later too."""
    cm, pj = setup

    def last_arrival(slots: int) -> float:
        reqs = _sessions(32, 4, think=0.2, gap=0.0)
        inst = sim.Instance("colocated", pj, slots, 2048, cache=sim.BlockCache(10_000, 16))
        sim.simulate(cm.step_time, [inst], reqs)
        return max(q.arrival for q in reqs)

    assert last_arrival(2) > last_arrival(64)


def test_sessions_and_concurrency_are_refused_together(setup: tuple[Any, str]) -> None:
    cm, pj = setup
    with pytest.raises(ValueError, match="concurrency and sessions"):
        sim.simulate(cm.step_time, [sim.Instance("colocated", pj, 64, 2048)],
                     _sessions(2, 2, 0.1, 0.0), concurrency=1)  # fmt: skip
