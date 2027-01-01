"""The saved pairs replay, and replay.check rejects altered ones. No GPU, engine or network."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest
import replay
from lamport import bench
from publish import COLUMNS, arms, columns


@pytest.mark.parametrize("name", list(replay.PAIRS))
def test_saved_pair(name: str) -> None:
    replay.check(name, *replay.load(name))


def test_plans_name_the_shipped_inputs() -> None:
    machine = hashlib.sha256((replay.HERE / "host.yaml").read_bytes()).hexdigest()
    workload = hashlib.sha256((replay.HERE / "workload.yaml").read_bytes()).hexdigest()
    for arm, slots in (("plan", "43"), ("q99", "37"), ("full", "18")):
        doc = json.loads((replay.HERE / f"{arm}.vllm.json").read_text(encoding="utf-8"))
        assert doc["provenance"]["machine_sha256"] == machine
        assert doc["args"][doc["args"].index("--max-num-seqs") + 1] == slots
    pair, _ = replay.load("1-dp")
    assert pair["requests_from"]["sha256"] == workload


def test_arms_differ_only_in_the_cap() -> None:
    args = {a: json.loads((replay.HERE / f"{a}.vllm.json").read_text(encoding="utf-8"))["args"]
            for a in ("default", "plan", "q99", "full")}  # fmt: skip
    assert "--max-num-seqs" not in args["default"]
    for arm in ("plan", "q99", "full"):
        i = args[arm].index("--max-num-seqs")
        assert args[arm][:i] + args[arm][i + 2 :] == args["default"]


def shorten(pair: dict, _: dict) -> None:
    pair["plan"]["records"][0]["generated"] -= 1


def resummarised(pair: dict, _: dict) -> None:
    arm = pair["plan"]
    arm["records"][0]["output_tokens"] = arm["records"][0]["generated"] = 64
    arm["summary"] = bench.summarise([bench.Record(**r) for r in arm["records"]])


def faster(pair: dict, _: dict) -> None:
    pair["plan"]["summary"]["output_tok_s"] *= 1.1


def better_score(pair: dict, _: dict) -> None:
    pair["comparison"]["metrics"]["output_tok_s"]["ratio"] = 1.5


def swapped(pair: dict, _: dict) -> None:
    pair["baseline"], pair["plan"] = pair["plan"], pair["baseline"]


def no_cache(_: dict, watch: dict) -> None:
    watch["extra"] = replay.OFF


def more_memory(_: dict, watch: dict) -> None:
    watch["kv_tokens"][1] += 4096


@pytest.mark.parametrize(
    ("change", "message"),
    [(shorten, "short"), (resummarised, "requests"), (faster, "summary"),
     (better_score, "comparison"), (swapped, "launch"), (no_cache, "arguments"),
     (more_memory, "KV cache")],
)  # fmt: skip
def test_altered_pair_is_rejected(change, message: str) -> None:
    pair, watch = copy.deepcopy(replay.load("1-dp"))
    change(pair, watch)
    with pytest.raises(ValueError, match=message):
        replay.check("1-dp", pair, watch)


def test_samples_split_at_a_new_server() -> None:
    sample = dict.fromkeys(["t", *COLUMNS.values()], 0.0)
    rows = [{**sample, "t": float(i), "generation_tokens_total": g} for i, g in
            enumerate((0.0, 50.0, 90.0, 0.0, 40.0))]  # fmt: skip
    first, second = arms(rows)
    assert columns(first, 0.0)["generated_tokens"] == [0, 50, 90]
    assert columns(second, 3.0)["t"] == [0.0, 1.0]


def test_ratio_is_plan_over_default_in_either_order() -> None:
    table = {"1-dp": [("default", {"tok_s": 10.0}), ("plan", {"tok_s": 11.0})],
             "2-pd": [("plan", {"tok_s": 11.0}), ("default", {"tok_s": 10.0})]}  # fmt: skip
    for name in table:
        assert replay.over(name, "plan", "default", "tok_s", table) == pytest.approx(1.1)


@pytest.mark.parametrize(
    ("ratios", "answer"),
    [([1.03, 1.02], True), ([0.97, 0.98], True), ([1.03, 0.99], False), ([1.001, 1.002], False)],
)
def test_difference_rule(ratios: list[float], answer: bool) -> None:
    assert replay.differs(ratios, aa=0.003) is answer
