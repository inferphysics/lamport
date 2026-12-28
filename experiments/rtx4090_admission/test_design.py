"""Fast checks of the workload and process restrictions. No accelerator needed."""

from unittest.mock import patch

import pytest
from closed_loop import HERE, counters, measure
from design import CELLS, ORDERS, stock, training, trials
from lamport import bench, serve
from server import DEFAULT, PLANNED, command


def test_balanced_and_disjoint():
    seen = set()
    train = set()
    for p, o, c, n, seed in training():
        assert n == 6 * c and seed not in seen
        seen.add(seed)
        train.add((p, o, c))
    assert len(train) == 9
    first = []
    assert ORDERS.count("DP") == ORDERS.count("PD") == 4
    assert ORDERS.count("DD") == 2
    for pair, order in enumerate(ORDERS, 1):
        p, o, c, n, seed = stock(pair)
        assert (p, o, c) not in train and n - c == 96 and seed not in seen
        seen.add(seed)
        cases = list(trials(pair))
        assert len(cases) == 2 * len(CELLS)
        if order != "DD":
            first.append(cases[0][0])
        assert {(k, a) for k, a, s in cases} == {(k, a) for k in CELLS for a in (True, False)}
        for k, _a, s in cases:
            assert s not in seen
            seen.add(s)
            lengths = k.outputs(pair)
            assert len(lengths) == k.n and sum(lengths) == 192 * k.n
            assert min(lengths) > k.trigger
            if k.n == 8 and k.staggered:
                assert min(lengths) - k.trigger == 48
    assert set(first) == set(CELLS)


def test_arms():
    plan = serve.load(HERE / "uncalibrated.vllm.json")
    for launch, args in ((plan, PLANNED), (bench.baseline_launch(plan), DEFAULT)):
        cmd = command(launch, 9231)
        assert cmd.argv[3 : 3 + len(args)] == args
        assert cmd.argv.count("--host") == 1
        assert cmd.argv[cmd.argv.index("--host") + 1] == "127.0.0.1"
    with pytest.raises(ValueError, match="unexpected launch"):
        command({**plan, "args": [*PLANNED[:3], "7", *PLANNED[4:]]}, 9231)


def test_counters():
    lines = [
        'request_success_total{finished_reason="length"} 9.0',
        'request_success_total{finished_reason="stop"} 1.0',
        "generation_tokens_total{} 2e3",
        "prompt_tokens_total 1024.0",
        "prefix_cache_hits_total 0.0",
        "num_preemptions_total 0.0",
        "prompt_tokens_total_created 7.0",
    ]
    raw = "".join(f"vllm:{line}\n" for line in lines).encode()
    with patch("closed_loop.get", return_value=(200, raw)):
        result = counters(0, "")
        assert result["request_success"] == 10
        assert result["generation_tokens"] == 2000
        assert result["prompt_tokens"] == 1024
    with (
        patch("closed_loop.get", return_value=(200, b"")),
        pytest.raises(ValueError, match="missing"),
    ):
        counters(0, "")


def test_reject_cut_short():
    fake = {"records": [{"generated": 15, "error": None}], "warmup": 1}
    with (
        patch("closed_loop.counters", return_value={}),
        patch.object(bench, "measure", return_value=fake),
        pytest.raises(ValueError, match="closed-loop response"),
    ):
        measure(0, "", {}, 64, 16, 1, 2, 1)
