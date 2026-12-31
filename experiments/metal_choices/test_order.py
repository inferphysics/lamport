"""No server, GPU or model files needed."""

import itertools
import json
from collections import Counter
from statistics import mean

import order_collect
import pytest
from choices_design import HERE, OUTPUT, PROMPT
from order_design import LAUNCHES, NAMES, PICKS, STAIR_MS, clocks, forecast, requests, schedule
from order_replay import gaps, old_steps, reduce_wave


def test_positions_labels_and_workload():
    for phase in (LAUNCHES[:6], LAUNCHES[6:]):
        assert sorted(phase) == ["".join(p) for p in itertools.permutations("DRS")]
    for b in range(1, 13):
        rows = [[name for r, name in schedule(b) if r == i] for i in range(4)]
        for col in zip(*rows, strict=True):
            assert set(col) == set(NAMES)
        assert Counter(p for row in rows for p in itertools.pairwise(row)) == Counter(
            itertools.permutations(NAMES, 2)
        )
        leads = []
        for rep in range(4):
            first = requests(b, rep, "single")
            assert len({x[3] for x in first}) == 16
            assert len({tuple(x[2]) for x in first}) == 4
            leads.append(first[0][0])
            for name in NAMES[1:]:
                assert sorted(first) == sorted(requests(b, rep, name))
        assert sorted(leads) == list(range(4))


def test_decision_rule_at_the_batch_lower_bound():
    assert old_steps(HERE) == STAIR_MS
    for block in range(1, 13):
        for rep in range(4):
            estim = {}
            for name in NAMES:
                pred = forecast(requests(block, rep, name))
                for k, t in pred.items():
                    bound = mean(STAIR_MS[(j * k - 1) // 4] for j in range(1, 5))
                    assert t >= bound
                    if name == PICKS[k]:
                        assert t == bound
                    estim[name, k] = t
            assert len(gaps(estim)) == 6
            assert min(gaps(estim).values()) == pytest.approx(350.787)
    assert clocks([0, 1, 2, 3] * 4, list(range(16, 0, -1))) == {1: 2.5, 2: 6.5, 4: 14.5}


def test_writer_and_audit(monkeypatch):
    sent = []
    closed = []

    class Reply(list):
        status = 200

    class Connection:
        def __init__(self, *args, **kwargs):
            self.payload = None

        def connect(self):
            pass

        def request(self, method, route, body, headers):
            assert method == "POST" and route == "/v1/completions"
            self.payload = json.loads(body)
            sent.append(self.payload)

        def getresponse(self):
            assert self.payload["n"] == 1
            chunk = {
                "choices": [{"index": 0, "token_ids": [15] * OUTPUT, "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": PROMPT,
                    "completion_tokens": OUTPUT,
                    "total_tokens": PROMPT + OUTPUT,
                },
            }
            return Reply([b"data: " + json.dumps(chunk).encode(), b"data: [DONE]"])

        def close(self):
            closed.append(self)

    monkeypatch.setattr(order_collect.http.client, "HTTPConnection", Connection)
    batch = requests(3, 1, "pair")
    rows = order_collect.wave("http://127.0.0.1:9999", batch)
    assert len(sent) == len(closed) == len({item["cache_salt"] for item in sent}) == 16
    assert [(j["prompt"], j["seed"]) for j in sent] == [(x[2], x[3]) for x in batch]
    assert len(reduce_wave(rows, batch)["outputs"]) == 16
    for index in (2, 4, 8, 10):
        changed = [list(row) for row in rows]
        changed[5][index] = -1
        with pytest.raises(AssertionError):
            reduce_wave(changed, batch)
    with pytest.raises(AssertionError):
        reduce_wave(list(reversed(rows)), batch)
    with pytest.raises(ValueError):
        reduce_wave(rows[:-1], batch)
