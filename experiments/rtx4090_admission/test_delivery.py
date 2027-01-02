"""Synthetic traces with known event times and malformed counterparts."""

from copy import deepcopy

import pytest
from delivery import decode, trial
from design import Cell


def stream(sent, prompt, n, cadence=1000):
    return {
        "gaps": [sent + cadence] + [cadence] * (n - 1),
        "multi": [],
        "sent": sent,
        "text": sent + cadence,
        "end": sent + cadence * n + 500,
        "generated": n,
        "prompt": prompt,
        "cached": 0,
        "server_ms": [0.25, 0.5, (n - 1) * 1.0, 1.0],
    }


def example(sent):
    return {
        "cell": "8-split",
        "arrival": True,
        "seed": 1,
        "trigger_us": 32000,
        "audit": {
            "input_offered": 1088,
            "delta": {
                "request_success": 9,
                "generation_tokens": 1552,
                "prompt_tokens": 1088,
                "prefix_cache_hits": 0,
                "num_preemptions": 0,
            },
        },
        "streams": [
            stream(0, 128, 80),
            *[stream(0, 128, 208) for _ in range(7)],
            stream(sent, 64, 16),
        ],
    }


def test_trigger_residual_and_arrival():
    cell = Cell(8, 32, True)
    t = trial(example(32123), 1, cell, True, 1)
    assert t["active"] == 8 and t["lag"] == 0.123 and t["residual"] == 47.877
    assert t["stall"] == 1 and t["drain"] == 176
    assert t["ttft"] == 1 and t["queue"] == 0.25 and t["finish"] == 16.5
    assert t["min_progress"] == t["max_progress"] == 32
    late = trial(example(81000), 1, cell, True, 1)
    assert late["active"] == 7 and late["residual"] == 0
    with pytest.raises(ValueError, match="early send"):
        trial(example(31999), 1, cell, True, 1)


@pytest.mark.parametrize(
    ("field", "value"), [("trigger_us", 32001), ("seed", 0), ("cell", "8-early")]
)
def test_detect_wrong_trial(field, value):
    with pytest.raises(ValueError):
        trial({**example(32123), field: value}, 1, Cell(8, 32, True), True, 1)


def test_coalesced():
    r = stream(0, 128, 80)
    r["gaps"].pop()
    r["multi"] = [[5, 2]]
    ids, _ = decode(r, 128, 80)
    assert ids[5] == ids[6] == 6000 and len(ids) == 80
    broken = deepcopy(r)
    broken["multi"].append([5, 2])
    with pytest.raises(ValueError, match="multi-ID"):
        decode(broken, 128, 80)
    with pytest.raises(ValueError, match="server timing"):
        decode({**r, "server_ms": [float("nan"), 0, 79, 1]}, 128, 80)
