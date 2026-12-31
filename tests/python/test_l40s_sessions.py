"""Offline provenance and selection checks, independent of the optional raw replay."""

from __future__ import annotations

import json
import runpy
from collections import Counter
from datetime import timezone
from pathlib import Path

import pytest
import yaml
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/l40s_sessions"
EX = runpy.run_path(str(HERE / "extract.py"))
CLIENT = runpy.run_path(str(HERE / "client.py"))
AUDIT = runpy.run_path(str(HERE / "score.py"))
BASE = ROOT / "calibrations/public"
PTS = public.load_corpus(BASE / "corpus/l40s-sessions.yaml")
NAME = "l40sx2-pcie"


def tick(used: int, c: int = 1, sec: int = 2, rate: int = 100, q: int = 0) -> str:
    return (
        f"[1970-01-01 00:00:{sec:02d} TP0] Decode batch, #running-req: {c}, #token: {used}, "
        f"token usage: 0.03, cuda graph: True, gen throughput (token/s): {rate}.00, "
        f"#queue-req: {q}"
    )


def test_cycle_uses_ending_counter_and_entry_pool() -> None:
    counts: Counter[str] = Counter()
    log = tick(2400, 2, rate=13) + "\n" + tick(2480, 2, rate=250)
    collect = EX["collect"]
    args = (log, timezone.utc, {"U=1434": (1.9, 3.1)})
    assert collect(*args, False, counts) == []
    assert counts["shared"] == 1
    (sample,) = collect(*args, True, counts)
    assert (sample.batch, sample.context, sample.ms) == (2, 1200, 8)


@pytest.mark.parametrize(
    "log",
    [
        [tick(100), "Prefill batch, #new-seq: 1", tick(140)],
        [tick(100), "malformed Decode batch", tick(140)],
        [tick(100), "WARNING retract", tick(140)],
        [tick(100), tick(140, q=1)],
        [tick(100), tick(180, c=2)],
        [tick(100), tick(141)],
        [tick(100), tick(140, rate=0)],
        [tick(100), tick(140, sec=6)],
        [tick(100, sec=1), tick(140)],
        [tick(100), tick(140, sec=3)],
    ],
)
def test_breaks_and_partial_seconds(log: list[str]) -> None:
    assert EX["collect"]("\n".join(log), timezone.utc, {"level": (1.1, 3.9)}, True, Counter()) == []


def test_crossing_distinct_levels_is_not_a_decode_window() -> None:
    text = "\n".join([tick(100), tick(140, sec=3)])
    assert not EX["collect"](text, timezone.utc, {"a": (2, 3), "b": (3, 4)}, True, Counter())


def test_one_long_response_cannot_make_a_cell() -> None:
    sample = EX["Sample"]
    xs = [sample(1, 1024, 5, j // 2) for j in range(10)]
    assert not EX["cells"](xs[:9])
    assert not EX["cells"]([xs[0]] * 20)
    assert list(EX["cells"](xs)) == [(1, "medium")]


def test_ineligible_long_request_still_blocks_and_probe_censors() -> None:
    def row(t: int, end: int, length: int) -> dict[str, object]:
        return {
            "t_send": t,
            "token_times": [t + 0.1] * length + [end],
            "in_tok": 512,
            "out_tok": length,
        }

    isolated = CLIENT["isolated"]
    rows = [
        row(1, 2, 2),
        row(12, 29, 2),
        row(13, 14, 2),
        row(20, 21, 16),
        row(30, 31, 32),
        row(45, 46, 1),
    ]
    ok = isolated(rows, [])
    assert len(ok) == 1 and ok[0][:2] == (512, 32)
    assert isolated(rows, [(26, 33)]) == []


def test_source_groups_configuration_and_calibration() -> None:
    m = machine.load(ROOT / f"machines/{NAME}.yaml").data
    assert m["device_count"] == 2 and m["topology"][0]["level"] == "pcie"
    assert m["device"]["tiers"][0]["capacity_bytes"] == 46068 * 2**20
    assert m["device"]["tiers"][0]["kv_page_tokens"] == 1
    assert Counter(p.model for p in PTS) == {"qwen3-4b": 21, "qwen3-30b-a3b": 7}
    assert {p.tp for p in PTS} == {1, 2}
    assert len({p.source.url for p in PTS}) == 9
    for p in PTS:
        assert p.source.url.startswith(EX["URL"]) and p.source.evidence == "raw-file"
        assert (p.machine, p.engine, p.weight_format, p.kv_format) == (NAME, "sglang", "fp8", "fp8")
        assert (p.metric, p.statistic, p.osl, p.single_batch) == ("itl", "median", 40, True)
        assert p.concurrency == 1 or "radix off" in p.notes
    for name in ("40i", "44b"):
        group = [p for p in PTS if f"session{name}_" in p.source.url]
        assert len({p.source.url for p in group}) == 1
        assert len({p.notes.split(",")[0] for p in group}) == 2
    entry = json.loads((BASE / "index.json").read_bytes())[NAME + ".sglang"]
    assert entry["points"] == 28 and entry["sources"] == 9 and entry["ttft"] is None
    assert "ITL median error" in public.resolve("public:sglang", NAME).describe()
    assert entry["held_out_model"] < entry["uncalibrated"]
    assert entry["held_out_run"] < entry["uncalibrated"]
    doc = yaml.safe_load((BASE / f"{NAME}.sglang.calib.yaml").read_bytes())
    assert doc["data_sha256"] == public.corpus_sha256(PTS)
    assert doc["machine"] == NAME


def test_client_checks_have_corresponding_holdouts_but_no_training_ids() -> None:
    clients = AUDIT["controls"](PTS, "tpot_ms")
    assert len(clients) == 109
    assert {p.source.url for p in clients} <= {p.source.url for p in PTS}
    assert not {p.id for p in clients}.intersection(p.id for p in PTS)
    assert all(p.metric == "tpot" and p.concurrency == 1 and p.osl >= 16 for p in clients)
