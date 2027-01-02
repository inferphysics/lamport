"""Burst recovery by session replay (#485): a plan whose cache holds its sessions comes back
after a burst; one that relies on hits its cache can't keep once the queue grows does not."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, burst, disagg, planner
from lamport import simulate as sim
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
H100 = ROOT / "machines" / "h100x8-nvlink.yaml"
AGENT = ROOT / "workloads" / "mooncake-toolagent.yaml"

# One template: ten turns, each prompt the session's growing prefix (256 blocks of 16 tokens,
# four more per turn), a second's think time between turns.
TEMPLATE = [[burst.Turn(prompt=16 * (256 + 4 * k), output=16, blocks=tuple(range(256 + 4 * k)),
                        think_s=1.0) for k in range(10)]]  # fmt: skip
KW: dict[str, Any] = {"burst": 40, "burst_at_s": 60.0, "horizon_s": 240.0, "window_s": 10.0,
                      "tau_s": 60.0, "seeds": (0, 1), "warmup_s": 20.0}  # fmt: skip


@pytest.fixture(scope="module")
def plan() -> tuple[sim.StepTime, str]:
    cm = _core.CostModel(str(ROOT / "models" / "llama-3.1-8b" / "config.json"),
                         str(ROOT / "machines" / "h100x8-nvlink.yaml"), "{}", None)  # fmt: skip
    r = planner.search_state(cm, {"weight_format": "bf16", "kv_format": "bf16"},
                             {"contexts": [4096.0] * 16}, 1)  # fmt: skip
    assert r is not None
    return sim.cached(cm.step_time), json.dumps(r["plan"])


def _make(pj: str, blocks: int) -> Callable[[], list[sim.Instance]]:
    return lambda: [sim.Instance("colocated", pj, 16, 2048, cache=sim.BlockCache(blocks, 16))]


def test_a_cache_that_holds_the_sessions_recovers(plan: tuple[sim.StepTime, str]) -> None:
    step, pj = plan
    out = burst.recovery(step, _make(pj, 20_000), TEMPLATE, rate=1.0, **KW)
    assert out["recovered_within_tau"] == 1.0
    assert all(t is not None and t <= 60.0 for t in out["recovery_s"])
    assert out["median_s"] is not None and out["range_s"] is not None


def test_a_plan_relying_on_hits_it_loses_does_not(plan: tuple[sim.StepTime, str]) -> None:
    """A smaller cache: before the burst it holds the sessions in flight; after, the queue
    stretches every session's turns, the cache holds fewer, and the queue doesn't drain."""
    step, pj = plan
    out = burst.recovery(step, _make(pj, 3_000), TEMPLATE, rate=1.0, **KW)
    assert out["recovery_s"] == [None, None]
    assert out["recovered_within_tau"] == 0.0 and out["median_s"] is None


def test_sessions_are_copies_with_their_own_blocks() -> None:
    reqs = burst.sessions(TEMPLATE, 0.5, 100.0, seed=3, burst=5, burst_at_s=50.0)
    by: dict[int, list[sim.Req]] = {}
    for r in reqs:
        by.setdefault(r.session or 0, []).append(r)
    assert all(len(v) == 10 for v in by.values())
    firsts = [v[0] for v in by.values()]
    assert sum(1 for r in firsts if r.arrival == 50.0) >= 5
    blocks = [set(v[-1].blocks or ()) for v in by.values()]
    assert all(a.isdisjoint(b) for i, a in enumerate(blocks) for b in blocks[i + 1 :])


def test_bad_inputs_are_refused(plan: tuple[sim.StepTime, str]) -> None:
    step, pj = plan
    with pytest.raises(ValueError, match="burst_at_s"):
        burst.recovery(step, _make(pj, 100), TEMPLATE, rate=1.0,
                       **{**KW, "burst_at_s": 300.0})  # fmt: skip
    with pytest.raises(ValueError, match="start the burst later"):
        burst.recovery(step, _make(pj, 100), TEMPLATE, rate=1.0,
                       **{**KW, "burst_at_s": 15.0})  # fmt: skip
    with pytest.raises(ValueError, match="template"):
        burst.sessions([], 1.0, 10.0, seed=0)


def _trace(sessions: int, turns: int, *, gap_s: float = 1.0) -> list[dict[str, Any]]:
    """Sessions of ``turns`` turns, each prompt its session's growing prefix (16-token
    hashes), one session a second, each turn ``gap_s`` after the last one completes."""
    out, hid = [], 1
    for s in range(sessions):
        start, base = float(s), list[int]()
        for k in range(turns):
            prompt = 4096 + 512 * k
            while len(base) < prompt // 16:
                base.append(hid)
                hid += 1
            out.append({"start_s": start, "complete_s": start + 2.0, "session": s,
                        "input_length": prompt, "output_length": 64,
                        "hash_ids": base[: prompt // 16]})  # fmt: skip
            start += 2.0 + gap_s
    return out


def test_templates_from_a_session_trace() -> None:
    trace = _trace(2, 3, gap_s=1.5)
    trace.append({"start_s": 9.0, "complete_s": 9.5, "session": None, "input_length": 512,
                  "output_length": 0, "hash_ids": list(range(900, 932))})  # fmt: skip
    tpl = burst.templates(list(reversed(trace)), block_tokens=512)
    assert sorted(len(t) for t in tpl) == [1, 3, 3]
    three = next(t for t in tpl if len(t) == 3 and t[0].blocks[0] == 32)  # session 0
    assert [t.think_s for t in three] == [0.0, 1.5, 1.5]
    assert [t.prompt for t in three] == [4096, 4608, 5120]
    # A 512-token block is named by the last of its 32 hashes, and each turn extends the last.
    assert three[0].blocks == tuple(trace[0]["hash_ids"][31::32])
    assert three[1].blocks[: len(three[0].blocks)] == three[0].blocks
    one = next(t for t in tpl if len(t) == 1)
    assert one[0].output == 1 and one[0].blocks == (931,)


def test_load_sessions_names_missing_fields(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    p.write_text('{"start_s": 0, "complete_s": 1, "session": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no input_length, output_length, hash_ids"):
        burst.load_sessions(p)


@pytest.fixture(scope="module")
def sized() -> tuple[disagg.Sizer, disagg.Layout]:
    sizer = disagg.Sizer(LLAMA8, H100, AGENT, ttft_target_s=2.0, tpot_target_s=0.05)
    lay = sizer.colocated(1)
    assert lay is not None
    return sizer, lay


def test_block_instances_hold_the_solved_cache(sized: tuple[disagg.Sizer, disagg.Layout]) -> None:
    sizer, lay = sized
    insts, _ = disagg.block_instances(sizer, lay, 512)
    pool = lay.pools["colocated"]
    cap, _ = sizer.cache[("colocated", pool.devices, pool.batch or 0)]
    assert len(insts) == lay.instances["colocated"]
    for i in insts:
        assert i.prefix is None and i.cache is not None
        assert i.cache.capacity == int(cap // 512) > 0 and i.cache.block_tokens == 512


def test_layout_recovery_replays_the_layout(sized: tuple[disagg.Sizer, disagg.Layout]) -> None:
    sizer, lay = sized
    out = burst.layout_recovery(sizer, lay, _trace(40, 6), burst=10, tau_s=60.0,
                                horizon_s=180.0, seeds=(0, 1))  # fmt: skip
    assert out["layout"] == "colocated" and out["block_tokens"] == 512
    assert out["turns_per_session"] == 6.0
    assert out["sessions_per_s"] == pytest.approx(lay.requests_per_s / 6)
    assert out["burst_at_s"] == 60.0 and len(out["recovery_s"]) == 2
    assert "not a guarantee" in burst.report(out)


def test_cli_burst_flags_are_checked(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100), "--workload", str(AGENT),
            "--ttft-target-ms", "2000", "--tpot-target-ms", "50"]  # fmt: skip
    assert main([*base, "--burst", "5"]) == 2
    assert "go together" in capsys.readouterr().err
    t = tmp_path / "t.jsonl"
    t.write_text("\n", encoding="utf-8")
    assert main([*base, "--burst-trace", str(t), "--burst", "5", "--tail"]) == 2
    assert "--tail: not yet" in capsys.readouterr().err
    assert main([*base, "--burst-trace", str(t), "--burst", "5",
                 "--decode-machine", str(H100)]) == 2  # fmt: skip
    assert "one --machine" in capsys.readouterr().err
