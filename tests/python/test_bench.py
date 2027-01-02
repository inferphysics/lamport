"""``lamport bench``: seeded requests from workload files, the streaming client against a mock
OpenAI-compatible engine, bootstrap comparisons, the vendor-rule baseline and the full A/B run
with engine processes."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import socket
import statistics
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import pytest
from lamport import bench, serve
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
WORKLOAD = ROOT / "workloads" / "azure-conv-2023.yaml"
MOCK = Path(__file__).parent / "fixtures" / "mock_engine.py"

_spec = importlib.util.spec_from_file_location("mock_engine", MOCK)
assert _spec is not None and _spec.loader is not None
mock = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mock)

LAUNCH: dict[str, Any] = {
    "schema": "engine-launch-v1",
    "engine": "vllm",
    "verified_against": "vLLM v0.34.0",
    "replicas": 2,
    "devices_per_replica": 4,
    "args": ["--tensor-parallel-size", "2", "--pipeline-parallel-size", "2",
             "--max-num-seqs", "16", "--max-model-len", "8192", "--dtype", "bfloat16",
             "--kv-cache-dtype", "fp8_e4m3", "--enable-expert-parallel"],
    "env": {"VLLM_PP_LAYER_PARTITION": "15,17"},
    "realisable": True,
    "approximations": [],
    "unrealised": [],
    "provenance": {},
}  # fmt: skip


@pytest.fixture
def endpoint() -> Iterator[str]:
    srv = mock.server()
    mock.Handler.tpot_s, mock.Handler.ttft_s = 0.002, 0.005
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_requests_are_seeded_and_fit_the_context_limit() -> None:
    a, info = bench.requests_from(2000, 7, workload=WORKLOAD, max_model_len=4096)
    b, _ = bench.requests_from(2000, 7, workload=WORKLOAD, max_model_len=4096)
    assert a == b and info["concurrency"] == 64 and len(info["sha256"]) == 64
    assert all(r.prompt_tokens + r.output_tokens <= 4096 for r in a)
    # Lognormal medians come through (the 4096 limit trims only the far tail).
    assert statistics.median(r.prompt_tokens for r in a) == pytest.approx(1020, rel=0.08)
    assert statistics.median(r.output_tokens for r in a) == pytest.approx(129, rel=0.08)
    fixed, _ = bench.requests_from(3, 0, prompt_tokens=10, output_tokens=4)
    assert fixed == [bench.Request(10, 4)] * 3
    with pytest.raises(bench.BenchError, match="not both"):
        bench.requests_from(1, 0, workload=WORKLOAD, prompt_tokens=10)
    with pytest.raises(bench.BenchError, match="within"):
        bench.requests_from(1, 0, prompt_tokens=10, output_tokens=4, max_model_len=8)


def test_measure_streams_and_times_each_request(endpoint: str) -> None:
    reqs = [bench.Request(16, 6)] * 24
    r = bench.measure([endpoint], "m", reqs, concurrency=4)
    s = r["summary"]
    assert r["warmup"] == 4 and s["requests"] == 20 and s["errors"] == 0
    assert s["ended_short"] == 0 and all(x["generated"] == 6 for x in r["records"])
    # Ranges check the units and the mechanics, not the speed: a loaded parallel run has
    # measured a 0.17 s mock TTFT, so the ceilings leave room for that and still catch a unit slip.
    assert 0.002 <= s["tpot_s"]["p50"] < 0.5
    assert 0.005 <= s["ttft_s"]["p50"] < 1.0
    assert s["output_tok_s"] > 0


def test_failures_and_short_outputs_are_reported(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOCK_SHORT", "2")
    short = bench.measure([endpoint], "m", [bench.Request(4, 6)] * 6, 2, warmup=0)
    assert short["summary"]["ended_short"] == 6
    dead = bench.measure(["http://127.0.0.1:9"], "m", [bench.Request(4, 2)], 1, warmup=0)
    assert dead["summary"]["errors"] == 1
    cmp = bench.compare(short, dead)
    assert any("ended before" in w for w in cmp["warnings"])
    assert any("failed" in w for w in cmp["warnings"])
    with pytest.raises(bench.BenchError, match="URL"):
        bench.measure(["ftp://x"], "m", [], 1)


def _result(tpot: float, n: int, seed: int, slots: int = 8) -> dict[str, Any]:
    """A closed loop of ``slots`` clients: each request starts when the previous one ends."""
    rng, recs, free = random.Random(seed), [], [0.0] * slots
    for i in range(n):
        t = free[i % slots]
        end = t + 0.05 + 49 * tpot * rng.uniform(0.8, 1.2)
        recs.append(bench.Record(100, 50, t, t + 0.05, end, 50))
        free[i % slots] = end
    return {"records": [r.__dict__ for r in recs], "summary": bench.summarise(recs)}


def test_compare_needs_the_interval_to_exclude_no_change() -> None:
    base, fast, same = _result(0.02, 300, 1), _result(0.01, 300, 2), _result(0.02, 300, 3)
    better = bench.compare(base, fast)["metrics"]
    assert better["tpot_mean_s"]["verdict"] == "better"
    assert better["tpot_mean_s"]["ratio"] == pytest.approx(0.5, rel=0.03)
    lo, hi = better["tpot_mean_s"]["ci95"]
    assert lo < better["tpot_mean_s"]["ratio"] < hi
    assert better["output_tok_s"]["verdict"] == "better"
    assert bench.compare(fast, base)["metrics"]["tpot_mean_s"]["verdict"] == "worse"
    tie = bench.compare(base, same)["metrics"]
    assert tie["tpot_mean_s"]["verdict"] == "no significant difference"
    assert tie["ttft_p50_s"]["verdict"] == "no significant difference"  # identical TTFTs
    text = bench.report(bench.compare(base, fast))
    assert "mean TPOT" in text and "better" in text


def _shifted(res: dict[str, Any], ttft_scale: float) -> dict[str, Any]:
    """``res`` with every request's TTFT scaled, the rest of its timeline kept."""
    recs = []
    for r in res["records"]:
        first = r["start_s"] + (r["first_s"] - r["start_s"]) * ttft_scale
        recs.append(bench.Record(**{**r, "first_s": first}))
    return {"records": [r.__dict__ for r in recs], "summary": bench.summarise(recs)}


def test_a_change_below_the_minimum_effect_earns_no_verdict() -> None:
    """A deterministic replay resolves tiny changes: restarting the same engine moved median
    TTFT by 0.1-0.4% (#489's controls). Those are "within 1%", not "worse"; a 5% change with
    the same spread still is."""
    base = _result(0.02, 300, 1)
    small = bench.compare(base, _shifted(base, 1.004))["metrics"]["ttft_p50_s"]
    assert small["ci95"][0] > 1  # the interval excludes no change
    assert small["verdict"] == "within 1%"
    big = bench.compare(base, _shifted(base, 1.05))["metrics"]["ttft_p50_s"]
    assert big["verdict"] == "worse"
    assert bench.compare(base, _shifted(base, 0.95))["metrics"]["ttft_p50_s"]["verdict"] == "better"


def test_baseline_is_tensor_parallel_over_all_devices_with_the_plans_formats() -> None:
    b = bench.baseline_launch(LAUNCH)
    assert b["replicas"] == 1 and b["devices_per_replica"] == 8 and b["env"] == {}
    assert b["args"] == ["--tensor-parallel-size", "8", "--max-model-len", "8192",
                         "--dtype", "bfloat16", "--kv-cache-dtype", "fp8_e4m3"]  # fmt: skip
    serve.validate(b)
    sg = bench.baseline_launch({**LAUNCH, "engine": "sglang", "env": {},
                                "args": ["--tp-size", "4", "--attn-dp-size", "2",
                                         "--context-length", "4096"]})  # fmt: skip
    assert sg["args"] == ["--tp-size", "8", "--context-length", "4096"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


def test_ab_starts_each_arm_and_compares(tmp_path: Path) -> None:
    """Baseline and plan run as real processes (the mock engine); the plan's flags make the
    mock decode faster, so the plan must come out better on TPOT and throughput. The gap (2 ms
    against 20 ms a token) is wide so process and client overhead under a loaded parallel run
    can't hide it: at 2 against 8 ms the plan once measured only 1.12x faster."""
    started: list[list[str]] = []

    def start(cmd: serve.Command, log: IO[bytes]) -> subprocess.Popen[bytes]:
        started.append(cmd.argv)
        fast = "--max-num-seqs" in cmd.argv
        env = {**os.environ, **cmd.env, "MOCK_TPOT_MS": "2" if fast else "20"}
        return subprocess.Popen([sys.executable, str(MOCK), *cmd.argv[1:]], env=env,
                                stdout=log, stderr=log)  # fmt: skip

    launch = {**LAUNCH, "replicas": 1, "devices_per_replica": 4}
    reqs, _ = bench.requests_from(44, 0, prompt_tokens=32, output_tokens=12)
    r = bench.ab(launch, "m", reqs, 4, out_prefix=tmp_path / "ab", port=_free_port(),
                 startup_timeout=60, start=start)  # fmt: skip
    assert [a[3] for a in started] == ["--tensor-parallel-size"] * 2
    assert started[0][4] == "4" and "--max-num-seqs" in started[1]
    m = r["comparison"]["metrics"]
    assert m["tpot_mean_s"]["verdict"] == "better", m
    assert m["output_tok_s"]["verdict"] == "better", m
    assert r["baseline"]["summary"]["errors"] == r["plan"]["summary"]["errors"] == 0
    assert (tmp_path / "ab.plan.0.log").exists()


def test_ab_reports_an_engine_that_dies(tmp_path: Path) -> None:
    def start(cmd: serve.Command, log: IO[bytes]) -> subprocess.Popen[bytes]:
        return subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"], stdout=log)

    launch = {**LAUNCH, "replicas": 1, "devices_per_replica": 4}
    with pytest.raises(bench.BenchError, match="status 3"):
        bench.ab(launch, "m", [bench.Request(4, 2)] * 4, 1, out_prefix=tmp_path / "x",
                 port=_free_port(), startup_timeout=30, start=start)  # fmt: skip


def test_cli_run_and_compare(
    endpoint: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    common = ["--model", "m", "--prompt-tokens", "8", "--output-tokens", "4",
              "--concurrency", "2", "--requests", "10"]  # fmt: skip
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert main(["bench", "run", "--url", endpoint, *common, "-o", str(a)]) == 0
    assert main(["bench", "run", "--url", endpoint, *common, "--seed", "1", "-o", str(b)]) == 0
    assert "output tok/s" in capsys.readouterr().out
    assert json.loads(a.read_text(encoding="utf-8"))["summary"]["requests"] == 10
    assert main(["bench", "compare", str(a), str(b)]) == 0
    assert "verdict" in capsys.readouterr().out
    assert main(["bench", "compare", str(a)]) == 2
    assert main(["bench", "run", *common]) == 2  # no --url
