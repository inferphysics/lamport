"""Check the published workload, arm order and throughput without a GPU or extra packages."""

import hashlib
import json
from pathlib import Path

import pytest
from lamport import bench

HERE = Path(__file__).resolve().parents[2] / "experiments" / "rtx4090_admission"
ORDERS = ("DP", "PD", "DD", "PD", "DP", "PD", "DP", "DD", "DP", "PD")
DEFAULT = [
    "--tensor-parallel-size",
    "1",
    "--max-model-len",
    "1024",
    "--dtype",
    "bfloat16",
    "--kv-cache-dtype",
    "bfloat16",
]
PLAN = [*DEFAULT[:2], "--max-num-seqs", "8", *DEFAULT[2:]]


def test_short_arrival_evidence() -> None:
    seen = set()
    for line in (HERE / "observations.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ")
        assert name not in seen and Path(name).name == name
        seen.add(name)
        assert hashlib.sha256((HERE / "observations" / name).read_bytes()).hexdigest() == digest
    assert seen == {f"run-{i:02}-{slot}.jsonl" for i in range(1, 11) for slot in (1, 2)}
    for i, order in enumerate(ORDERS, 1):
        for slot, arm in enumerate(order, 1):
            raw = HERE / "observations" / f"run-{i:02}-{slot}.jsonl"
            host, closed, *trials = map(json.loads, raw.read_bytes().splitlines())
            assert host["returncode"] == 0
            run = closed["bench"]
            assert run["seed"] == 280100 + i
            assert run["launch"]["args"] == (DEFAULT if arm == "D" else PLAN)
            assert run["concurrency"] == run["warmup"] == 8
            assert len(run["records"]) == 96
            assert run["summary"]["errors"] == run["summary"]["ended_short"] == 0
            assert len(trials) == len({(r["cell"], r["arrival"]) for r in trials}) == 16
            assert sum(r["arrival"] for r in trials) == 8
            for r in trials:
                counters = r["audit"]["delta"]
                assert counters["generation_tokens"] == sum(s["generated"] for s in r["streams"])
                assert counters["request_success"] == len(r["streams"])


def test_short_arrival_score() -> None:
    ab = json.loads((HERE / "ab.json").read_bytes())
    for slot, arm in enumerate(("baseline", "plan"), 1):
        rows = (HERE / "observations" / f"run-01-{slot}.jsonl").read_bytes().splitlines()
        assert ab[arm] == json.loads(rows[1])["bench"]
    for name in ("ab.json", "direct.json"):
        obj = json.loads((HERE / name).read_bytes())
        assert obj["baseline"]["launch"]["args"] == DEFAULT
        assert obj["plan"]["launch"]["args"] == PLAN
        assert obj["baseline"]["seed"] == obj["plan"]["seed"] == 280101
        raw = bench.compare(obj["baseline"], obj["plan"])
        assert raw["warnings"] == obj["comparison"]["warnings"] == []
        for key, actual in raw["metrics"].items():
            claimed = obj["comparison"]["metrics"][key]
            assert actual["verdict"] == claimed["verdict"]
            assert actual["ratio"] == pytest.approx(claimed["ratio"], rel=1e-11, abs=1e-12)
            assert actual["ci95"] == pytest.approx(claimed["ci95"], rel=1e-11, abs=1e-12)
