"""Chance-constrained KV capacity (``--kv-probability``): coverage against the workload's own
sampler, and its effect on plans."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest
from lamport import _core, bench, planner
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "machines" / "h100-host.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
KV_PER_TOKEN = 32 * 8 * 128 * 2 * 2  # Llama-3.1-8B in BF16: layers x KV heads x dim x K,V x 2 B
PLAN = json.dumps({"weight_format": "bf16", "kv_format": "bf16", "tp": 1})


def _stored_tokens(cm: _core.CostModel, workload: Path, p: float | None) -> float:
    """Tokens of KV the plan holds: the batch's, or the quantile with a probability."""
    base = json.loads(cm.workload_state(str(workload)))["state"]
    st = json.loads(cm.workload_state(str(workload), p))["state"]

    def used(s: dict[str, object]) -> float:
        return float(sum(json.loads(cm.step(PLAN, json.dumps(s), True))["capacity_used"].values()))

    return float(sum(base["contexts"])) + (used(st) - used(base)) / KV_PER_TOKEN


@pytest.mark.parametrize(("name", "n"), [("azure-code-2023", 64), ("mooncake-conversation", 64),
                                         ("mooncake-conversation", 4)])  # fmt: skip
def test_quantile_covers_independent_batches(tmp_path: Path, name: str, n: int) -> None:
    """Known truth from the workload's own sampler, independent of the planner's arithmetic:
    requests drawn by output length (a request holds its slot while it decodes), each at a
    uniform point of its decode, summed over ``n``. The planner's 99% quantile must cover
    about 99% of those sums, and its 90% quantile about 90%."""
    src = (ROOT / "workloads" / f"{name}.yaml").read_text(encoding="utf-8")
    w = tmp_path / "w.yaml"
    w.write_text(re.sub(r"concurrency: \d+", f"concurrency: {n}", src), encoding="utf-8")
    reqs, _ = bench.requests_from(50000, 7, workload=w)
    pool = [(r.prompt_tokens, r.output_tokens) for r in reqs if r.output_tokens > 0]
    weights = [o for _, o in pool]
    rng = random.Random(1)
    sums = [sum(max(1.0, p + rng.random() * o) for p, o in rng.choices(pool, weights, k=n))
            for _ in range(3000)]  # fmt: skip
    cm = _core.CostModel(str(LLAMA8 / "config.json"), str(HOST))
    for prob, lo, hi in ((0.99, 0.985, 1.0), (0.9, 0.87, 0.93)):
        q = _stored_tokens(cm, w, prob)
        cover = sum(s <= q for s in sums) / len(sums)
        assert lo <= cover <= hi, (name, n, prob, cover)


def test_reserve_only_raises_capacity_and_tracks_the_probability() -> None:
    cm = _core.CostModel(str(LLAMA8 / "config.json"), str(HOST))
    w = ROOT / "workloads" / "mooncake-conversation.yaml"
    mean = _stored_tokens(cm, w, None)
    held = [_stored_tokens(cm, w, p) for p in (0.9, 0.99, 0.999)]
    assert mean < held[0] < held[1] < held[2]
    assert held[1] / mean > 1.3  # a heavy-tailed workload needs far more than its mean
    # Time is unchanged: the reserve is capacity, not reads.
    base = json.loads(cm.workload_state(str(w)))["state"]
    st = json.loads(cm.workload_state(str(w), 0.99))["state"]
    a = json.loads(cm.step(PLAN, json.dumps(base), True))
    b = json.loads(cm.step(PLAN, json.dumps(st), True))
    assert [lc["t_read"] for lc in a["layers"]] == [lc["t_read"] for lc in b["layers"]]
    with pytest.raises(ValueError, match="KV probability"):
        cm.workload_state(str(w), 0.3)


def test_plans_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """On one H100 the heavy-tailed workload's reserve leaves room for fewer requests, so the
    plan serves no more: fewer resident slots and no more throughput (since #376, a plan that
    would offload weights for all 64 clients stays resident with fewer slots and queues the
    rest, so its step can be faster while it serves less). The flag needs a workload."""
    w = ROOT / "workloads" / "mooncake-conversation.yaml"
    plain = planner.plan(LLAMA8, HOST, workload=w)
    held = planner.plan(LLAMA8, HOST, workload=w, kv_probability=0.99)
    assert plain is not None and held is not None
    tok = [float(r["ir"]["prediction"]["throughput_tok_s"]) for r in (held, plain)]
    assert tok[0] <= tok[1]
    slots = [r["ir"]["provenance"]["workload"]["concurrency"] for r in (held, plain)]
    assert slots[0] <= slots[1]
    with pytest.raises(ValueError, match="needs a workload"):
        planner.plan(LLAMA8, HOST, concurrency=4, context=1000.0, kv_probability=0.99)
    out = tmp_path / "p.json"
    assert main(["plan", "--model", str(LLAMA8), "--machine", str(HOST), "--workload", str(w),
                 "--kv-probability", "0.99", "-o", str(out)]) == 0  # fmt: skip
    assert out.exists()
    capsys.readouterr()
