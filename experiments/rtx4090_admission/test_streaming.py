"""Simulate a coalesced message and a generated ID with no visible text."""

import json

import pytest
from design import Cell
from streaming import METRICS, Gate, events


def event(choices, **kwargs):
    return b"data: " + json.dumps({"choices": choices, **kwargs}).encode() + b"\n"


def test_release_once():
    gate = Gate(Cell(2, 3))
    gate.observe(0, 3, 12)
    gate.observe(0, 4, 14)
    gate.observe(1, 2, 15)
    assert not gate.ready.is_set()
    gate.observe(1, 4, 17)
    assert gate.ready.is_set()
    assert gate.crossed == {0: 12, 1: 17}


def test_first_text_and_ids():
    times = iter([7, 13, 17, 19])
    sent = []
    output = [
        event([{"text": "", "token_ids": [1200]}]),
        event([{"text": "a", "token_ids": [1500, 1201]}]),
        event(
            [],
            usage={
                "completion_tokens": 3,
                "prompt_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            metrics=dict.fromkeys(METRICS, 0.5),
        ),
        b"data: [DONE]\n",
    ]
    row = events(output, lambda: next(times), lambda n, t: sent.append((n, t)))
    assert row["gaps"] == [7, 6] and row["multi"] == [[1, 2]]
    assert row["text"] == 13 and row["end"] == 19 and sent == [(1, 7), (3, 13)]
    assert "token_ids" not in row
    with pytest.raises(ValueError, match="interrupted"):
        events(output[:-1], lambda: 0, lambda *_: None)


def test_missing_usage():
    with pytest.raises(ValueError, match="stream usage"):
        events([b"data: [DONE]\n"], lambda: 0, lambda *_: None)
