"""Resident plan with an admission queue against weight offload (#376)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lamport import planner

ROOT = Path(__file__).resolve().parents[2]
QWEN = ROOT / "models" / "qwen3-0.6b-base"
LAPTOP = ROOT / "experiments" / "rtx4060_laptop_ab" / "machines" / "rtx4060-laptop-1-host.yaml"


def _plan(model: Path, concurrency: int, context: int = 2048) -> dict[str, Any] | None:
    return planner.plan(model, LAPTOP, concurrency=concurrency, context=context,
                        engines=("vllm",), mode="engine")  # fmt: skip


def test_the_355_case_stays_resident_and_queues() -> None:
    """#355: 28 clients at 2,048 tokens on an 8 GB laptop. Offloading to admit all 28 measured
    10x slower than vLLM's resident default; the planner now picks resident too."""
    r = _plan(QWEN, 28)
    assert r is not None
    adm = r["admission"]
    assert adm["chosen"] == "resident" and adm["clients"] == 28
    slots = adm["resident"]["slots"]
    assert 1 <= slots < 28 and adm["resident"]["offloaded_weight_bytes"] == 0
    assert adm["offload"]["offloaded_weight_bytes"] > 0
    assert adm["resident"]["throughput_tok_s"] > adm["offload"]["throughput_tok_s"]
    args = r["launch"]["vllm"]["args"]
    assert "--cpu-offload-gb" not in args
    assert args[args.index("--max-num-seqs") + 1] == str(slots)
    # The largest resident batch: for one more client, the all-in plan offloads and the
    # resident choice is the same number of slots.
    more = _plan(QWEN, slots + 1)
    assert more is not None
    assert more["admission"]["offload"]["offloaded_weight_bytes"] > 0
    assert more["admission"]["resident"]["slots"] == slots


def test_no_admission_record_when_nothing_offloads() -> None:
    r = _plan(QWEN, 8)
    assert r is not None and "admission" not in r and planner._offloaded(r) == 0


def _fake(tpot: dict[int, float], offloads: set[int]) -> Any:
    def at(b: int) -> dict[str, Any]:
        pred = {"tpot_s": tpot[b], "throughput_tok_s": b / tpot[b]}
        off = 1.0 if b in offloads else 0.0
        return {"ir": {"prediction": pred, "analysis": {"offloaded_weight_bytes": off}}}

    return at


def _adm(*args: Any) -> dict[str, Any]:
    got = planner._resident_or_offload(*args)
    assert got is not None
    adm: dict[str, Any] = got["admission"]
    return adm


def test_choice_by_goodput_and_largest_resident_batch() -> None:
    tpot = {b: 0.010 + 0.001 * b for b in range(1, 11)}
    at = _fake(tpot, offloads={8, 9, 10})
    off = {"ir": {"prediction": {"tpot_s": 0.05, "throughput_tok_s": 10 / 0.05},
                  "analysis": {"offloaded_weight_bytes": 1.0}}}  # fmt: skip
    adm = _adm(off, at, 10, None)
    assert adm["resident"]["slots"] == 7  # bisection: 8 and up offload
    assert adm["chosen"] == "resident"
    # Resident has the higher throughput but misses the TPOT target; offload meets it: on
    # goodput, offload wins.
    meets = {"ir": {"prediction": {"tpot_s": 0.015, "throughput_tok_s": 100.0},
                    "analysis": {"offloaded_weight_bytes": 1.0}}}  # fmt: skip
    assert _adm(meets, at, 10, None)["chosen"] == "resident"
    adm = _adm(meets, at, 10, 0.016)
    assert adm["chosen"] == "offload" and adm["compared_on"] == "goodput"
    # Nothing fits without offload.
    adm = _adm(off, _fake(tpot, set(range(1, 11))), 10, None)
    assert adm["resident"] is None and adm["chosen"] == "offload"
