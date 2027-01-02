"""``lamport pd --tail``: P99 acceptance by replicated simulation, trace replay."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest
from lamport import disagg, tail, tdist
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"


def _sizer(ttft: float = 0.3, tpot: float | None = 0.008) -> disagg.Sizer:
    return disagg.Sizer(LLAMA8, H100X8, CODE, ttft_target_s=ttft, tpot_target_s=tpot)


def test_upper_confidence_bound() -> None:
    xs = [0.10, 0.12, 0.11, 0.13, 0.09]
    want = statistics.fmean(xs) + tdist.quantile(0.95, 4) * statistics.stdev(xs) / math.sqrt(5)
    assert tail.ucb(xs, 0.95) == pytest.approx(want)
    assert tail.ucb([1.0, 1.0], 0.99) == 1.0
    with pytest.raises(ValueError, match="two replications"):
        tail.ucb([1.0], 0.95)


def test_trace_formats(tmp_path: Path) -> None:
    """BurstGPT and Azure CSV, Mooncake JSON lines (ms) and the generic form all load to the
    same requests; empty prompts are dropped and outputs are at least one token."""
    burst = tmp_path / "burst.csv"
    burst.write_text("Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type\n"
                     "5,ChatGPT,100,20,120,Conversation log\n"
                     "7.5,ChatGPT,0,0,0,Conversation log\n"
                     "6,GPT-4,300,0,300,API log\n", encoding="utf-8")  # fmt: skip
    azure = tmp_path / "azure.csv"
    azure.write_text("TIMESTAMP,ContextTokens,GeneratedTokens\n"
                     "2023-11-16 18:15:46.0000000,100,20\n"
                     "2023-11-16 18:15:47.0000000,300,1\n", encoding="utf-8")  # fmt: skip
    moon = tmp_path / "moon.jsonl"
    moon.write_text('{"timestamp": 0, "input_length": 100, "output_length": 20, "hash_ids": []}\n'
                    '{"timestamp": 1000, "input_length": 300, "output_length": 1}\n',
                    encoding="utf-8")  # fmt: skip
    generic = tmp_path / "g.jsonl"
    generic.write_text('{"arrival_s": 3, "prompt_tokens": 300, "output_tokens": 1}\n'
                       '{"arrival_s": 2, "prompt_tokens": 100, "output_tokens": 20}\n',
                       encoding="utf-8")  # fmt: skip
    want = [tail.TraceRequest(0.0, 100, 20), tail.TraceRequest(1.0, 300, 1)]
    for f in (burst, azure, moon, generic):
        assert tail.load_trace(f) == want, f.name
    assert tail.trace_rate(want) == pytest.approx(1.0)
    bad = tmp_path / "bad.csv"
    bad.write_text("when,prompt_tokens,output_tokens\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no arrival column"):
        tail.load_trace(bad)


def test_replications_share_random_numbers_across_rates(tmp_path: Path) -> None:
    """Workload arrivals: the same lengths at every rate, times scaled by the rate ratio, and a
    different stream per replication. Trace windows: consecutive, scaled to the rate."""
    tp = tail.TailPlanner(_sizer(), replications=3, requests=50)
    a, b = tp._runs(2.0), tp._runs(4.0)
    for ra, rb in zip(a, b, strict=True):
        assert [(r.prompt, r.output) for r in ra] == [(r.prompt, r.output) for r in rb]
        assert all(x.arrival == pytest.approx(2 * y.arrival) for x, y in zip(ra, rb, strict=True))
    assert [r.prompt for r in a[0]] != [r.prompt for r in a[1]]
    # 2 req/s for the first 100 requests, then 4 req/s: each window is scaled to the rate.
    trace = [tail.TraceRequest(0.5 * i if i < 100 else 50 + 0.25 * (i - 100), 100 + i, 10)
             for i in range(200)]  # fmt: skip
    tt = tail.TailPlanner(_sizer(), replications=3, requests=50, trace=trace)
    runs = tt._runs(8.0)
    assert [r.prompt for r in runs[1]] == [100 + i for i in range(50, 100)]
    for run in runs:
        assert run[0].arrival == 0.0 and run[-1].arrival == pytest.approx(49 / 8.0)
    with pytest.raises(ValueError, match="windows of"):
        tail.TailPlanner(_sizer(), replications=5, requests=50, trace=trace)


def test_acceptance_rule() -> None:
    """A light load is accepted and an overload rejected; acceptance is exactly the rule on the
    replications' P99s."""
    s = _sizer()
    colo, dis = s.layouts()
    lay = max(dis, key=lambda x: x.requests_per_s)
    tp = tail.TailPlanner(s, replications=3, requests=200)
    for rate in (0.1 * lay.requests_per_s, 3.0 * lay.requests_per_s):
        c = tp.check(lay, rate)
        level = 1 - 0.05 / 2
        want = (c.stable and tail.ucb(c.p99_ttft_s, level) <= s.ttft
                and tail.ucb(c.p99_tpot_s, level) <= 0.008)  # fmt: skip
        assert c.accepted == want
        assert c.ttft_ucb_s >= max(statistics.fmean(c.p99_ttft_s), 0)
    assert tp.check(lay, 0.1 * lay.requests_per_s).accepted
    assert not tp.check(lay, 3.0 * lay.requests_per_s).accepted
    assert colo  # the screen found colocated layouts too


def test_tail_planning_separates_mean_from_p99() -> None:
    """With a tight TPOT target, colocated instances meet it on the mean (the analytic screen)
    but miss it at P99 well below that rate, because prefill chunks interleave with decodes;
    disaggregated pools keep most of their analytic rate. Each certified rate was accepted."""
    r = tail.TailPlanner(_sizer(), replications=3, requests=300, iterations=4,
                         candidates=1).run()  # fmt: skip
    c, d = r["colocated"], r["disaggregated"]
    assert c["certified_requests_per_s"] < 0.5 * c["analytic_requests_per_s"]
    assert d["certified_requests_per_s"] > 0.5 * d["analytic_requests_per_s"]
    assert r["verdict"] == "disaggregate"
    for x in (c, d):
        if x["check"] is not None:
            assert x["check"]["accepted"]
            assert x["check"]["rate"] == x["certified_requests_per_s"]
            assert x["check"]["ttft_ucb_s"] <= 0.3 and x["check"]["tpot_ucb_s"] <= 0.008
    assert r["method"]["simulations"] > 0 and r["schema"] == "pd-tail-v1"
    assert "certified" in tail.report(r)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace = tmp_path / "t.jsonl"
    lines = [json.dumps({"arrival_s": i * 0.01, "prompt_tokens": 500 + (i * 37) % 1500,
                         "output_tokens": 20 + (i * 13) % 200}) for i in range(600)]  # fmt: skip
    trace.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "pd.json"
    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(CODE),
            "--ttft-target-ms", "300", "--tpot-target-ms", "8"]  # fmt: skip
    assert main([*base, "--tail", "--replications", "2", "--requests", "300",
                 "--iterations", "2", "--candidates", "1", "--trace", str(trace),
                 "-o", str(out)]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "P99 targets" in text and "arrivals: trace" in text and "verdict" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == "pd-tail-v1" and data["method"]["replications"] == 2
    assert main([*base, "--trace", str(trace)]) == 2
    assert "--trace goes with --tail" in capsys.readouterr().err
    assert main([*base, "--tail", "--simulate", "100"]) == 2
    assert "drop --simulate" in capsys.readouterr().err


def test_rejected_requests_are_misses_not_failures() -> None:
    """Issue #270: a request too long for an instance's KV is rejected. In the P99 it counts as
    one infinite miss: 9 in 1000 leave the interpolated P99 finite, 11 make it infinite. A
    request admitted but never finished still fails the run."""
    from lamport import simulate  # noqa: PLC0415

    tp = tail.TailPlanner(_sizer(), replications=2, requests=1000, warmup=0.0)

    def reqs(rejected: int, unfinished: int = 0) -> list[simulate.Req]:
        out = []
        for i in range(1000):
            r = simulate.Req(float(i), 100, 11, first_token=i + 0.2, finish=i + 1.2)
            if i < rejected:
                r.rejected, r.first_token, r.finish = True, None, None
            elif i < rejected + unfinished:
                r.finish = None
            out.append(r)
        return out

    ttft, tpot = tp._p99s(reqs(0))
    assert ttft == pytest.approx(0.2) and tpot == pytest.approx(0.1)
    ttft, tpot = tp._p99s(reqs(9))
    assert ttft == pytest.approx(0.2) and tpot == pytest.approx(0.1)
    assert tp._p99s(reqs(11)) == (math.inf, math.inf)  # the P99 reaches a miss (not NaN)
    assert tp._p99s(reqs(0, unfinished=1)) == (math.inf, math.inf)
    assert tail._p99([0.1] * 990 + [math.inf] * 10) == math.inf  # interpolates into the misses
    assert tail._p99([0.1] * 991 + [math.inf] * 9) == pytest.approx(0.1)


def test_screen_skips_layouts_that_cannot_pass_at_any_rate() -> None:
    """A layout rejected at the floor rate (certify's lowest try, queues empty) certifies at
    zero, so the screen skips it and the next layout by analytic rate takes its place (#340)."""
    from types import SimpleNamespace  # noqa: PLC0415

    tp = tail.TailPlanner.__new__(tail.TailPlanner)
    tp.candidates, tp.halvings, tp.iterations, tp.floor_skipped = 2, 12, 6, 0
    tried: list[tuple[float, float]] = []

    def check(lay: SimpleNamespace, rate: float) -> SimpleNamespace:
        tried.append((lay.requests_per_s, rate))
        return SimpleNamespace(accepted=lay.floor_ok and rate <= lay.p99_rate)

    tp.check = check  # type: ignore[method-assign,assignment]
    lays = [SimpleNamespace(requests_per_s=r, floor_ok=ok, p99_rate=0.5 * r)
            for r, ok in ((10.0, False), (6.0, True), (8.0, True), (4.0, True))]  # fmt: skip
    got = tp.screen(lays)  # type: ignore[arg-type]
    assert [x.requests_per_s for x in got] == [8.0, 6.0]
    assert tp.floor_skipped == 1
    assert tried[0] == (10.0, 1.5 * 10.0 / 2**12)  # the exact rate certify tries last
    assert all(r != 4.0 for r, _ in tried)  # stops once it has enough
    assert tp.certify(lays[0])[0] == 0.0  # type: ignore[arg-type]  # skipped: certifies at zero
    assert tp.certify(lays[2])[0] > 0.0  # type: ignore[arg-type]


def test_tail_prefix_cache_uses_trial_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """#494: certifying above the analytic rate gives fewer prefix hits than at it."""
    from types import SimpleNamespace  # noqa: PLC0415

    from lamport import simulate as sim  # noqa: PLC0415

    mooncake = ROOT / "workloads" / "mooncake-conversation.yaml"
    s = disagg.Sizer(LLAMA8, H100X8, mooncake, ttft_target_s=1.0, tpot_target_s=0.05)
    lays = [x for x in (s.colocated(1), s.disaggregated(1, 1)) if x is not None]
    assert lays
    tp = tail.TailPlanner(s, replications=2, requests=20, iterations=1)
    prompt = round(s.len.prompt_mean)
    hits: list[int] = []

    def fake_sim(step_time, insts, reqs, **kw):  # type: ignore[no-untyped-def]
        fns = [i.prefix for i in insts if i.prefix is not None]
        assert fns
        hits.append(fns[0](prompt))
        for r in reqs:
            r.first_token = r.arrival + 0.01
            r.finish = r.arrival + 0.05
        return SimpleNamespace(stable=True, rejected=0)

    monkeypatch.setattr(sim, "simulate", fake_sim)
    for lay in lays:
        seen: dict[float, int] = {}
        for mult in (0.5, 1.0, 4.0):
            hits.clear()
            rate = mult * lay.requests_per_s
            tp.check(lay, rate)
            seen[rate] = hits[-1]
        r_lo, r_an, r_hi = (
            0.5 * lay.requests_per_s,
            lay.requests_per_s,
            4.0 * lay.requests_per_s,
        )
        assert seen[r_hi] < seen[r_an], (lay.kind, seen)
        assert seen[r_lo] >= seen[r_an], (lay.kind, seen)


def test_tail_session_curve_resolves_wait_at_trial_rate(tmp_path: Path) -> None:
    """#494 / decision 0025: with a session curve, each trial rate reads the hit share at
    the queue wait that trial rate gives, not the wait settled at the analytic rate."""
    import yaml  # noqa: PLC0415

    data = yaml.safe_load(CODE.read_text(encoding="utf-8"))
    # Flat in cache size so any change in hits comes solely from re-solving the queue wait.
    base = [[0.6] * 4, [0.6] * 4]
    delays = [0.5, 1.0, 2.0]
    grids = [[[round(max(0.0, v * (1 - 0.35 * d)), 6) for v in row] for row in base]
             for d in delays]  # fmt: skip
    data["prefix_cache"] = {
        "block_tokens": 512,
        "cache_s": [1.0, 64.0],
        "hit": base,
        "sessions": True,
        "delay_s": delays,
        "hit_delayed": grids,
    }
    w = tmp_path / "session.yaml"
    w.write_text(yaml.safe_dump(data), encoding="utf-8")
    s = disagg.Sizer(LLAMA8, H100X8, w, ttft_target_s=2.0, tpot_target_s=0.05)
    pre_lay = s.disaggregated(1, 1)
    col_lay = s.colocated(1)
    assert pre_lay is not None and col_lay is not None
    tp = tail.TailPlanner(s, replications=2, requests=20, iterations=1)
    prompt = round(s.len.prompt_mean)
    for lay in (pre_lay, col_lay):
        r = lay.requests_per_s
        lo = next(i.prefix(prompt) for i in tp._instances(lay, 0.4 * r)[0] if i.prefix is not None)
        an = next(i.prefix(prompt) for i in tp._instances(lay, r)[0] if i.prefix is not None)
        hi = next(i.prefix(prompt) for i in tp._instances(lay, 1.5 * r)[0] if i.prefix is not None)
        assert lo > an > hi, (lay.kind, lo, an, hi)
