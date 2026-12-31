"""Small CPU checks. No model, Apple driver or held-out timings needed."""

from collections import Counter
from datetime import datetime, timezone

import pytest
from delivery import BATCHES, BLOCKS, LIVE, WIDTH, cells, order, prompts
from delivery_replay import DIGEST, HOST, RAW, corpus, fingerprint, native, read, validate_block
from delivery_report import contrast, summarize


@pytest.mark.parametrize("split", ["fit", "test"])
def test_order(split):
    batches = BATCHES[split]
    n = len(batches)
    positions = Counter()
    for i in range(BLOCKS):
        grid = order(split, i)
        pairs = grid[: 2 * n]
        assert grid[2 * n :] == [(1, b, p) for _, b, p in reversed(pairs)]
        assert {(b, p) for _, b, p in pairs} == {(b, p) for b in batches for p in "SP"}
        for j in range(n):
            (rep, b, p), (_, b2, p2) = pairs[2 * j : 2 * j + 2]
            assert rep == 0 and b == b2 and p != p2
            positions[j, b, p] += 1
    assert len(positions) == 2 * n * n and set(positions.values()) == {BLOCKS // (2 * n)}
    assert all(live + WIDTH <= 256 for _, live in cells(split))
    assert not set(cells("fit")) & set(cells("test"))


def fake():
    streams = [
        dict(
            rep=r,
            batch=b,
            policy=p,
            prompt=fingerprint(prompts("test", 0, r, b)),
            windows=[
                [live, WIDTH * (4 if p == "S" else 3) * 10**6, "a" * 64] for live in LIVE["test"]
            ],
        )
        for r, b, p in order("test", 0)
    ]
    state = dict(free_pct=36, Swapins=0, Swapouts=0)
    return dict(
        split="test",
        block=0,
        host=HOST,
        model_sha256=DIGEST,
        peak_bytes=1000,
        pre=state,
        post=state,
        start="2026-12-31T00:00:01+00:00",
        measuring="2026-12-31T00:00:02+00:00",
        end="2026-12-31T00:00:12+00:00",
        streams=streams,
    )


def test_block_and_sign():
    launch = fake()
    validate_block(launch, "test", 0, datetime(2026, 12, 31, tzinfo=timezone.utc))
    assert contrast(launch, 6) == (1, 1)
    assert summarize([(1, 1)] * 20 + [(0, 0)] * 10)[:2] == (True, 20)
    assert not summarize([(1, 1)] * 19 + [(0, 0)] * 11)[0]
    assert not summarize([(2, -1)] * 30)[0]


@pytest.mark.parametrize(
    "corrupt", ["short", "repeat", "tokens", "prompt", "seconds", "capacity", "clock", "host"]
)
def test_invalid_launch(corrupt):
    launch = fake()
    streams = launch["streams"]
    window = streams[0]["windows"][0]
    if corrupt == "short":
        streams.pop()
    elif corrupt == "repeat":
        streams[-1] = streams[-2]
    elif corrupt == "tokens":
        window[-1] = "f" * 64
    elif corrupt == "prompt":
        streams[0]["prompt"] = "e" * 64
    elif corrupt == "seconds":
        window[1] = -1
    elif corrupt == "capacity":
        window[0] = 256
    elif corrupt == "clock":
        window[1] = 10**12
    else:
        launch["host"] = {**HOST, "mlx": "unknown"}
    with pytest.raises((AssertionError, ValueError)):
        validate_block(launch, "test", 0, datetime(2026, 12, 31, tzinfo=timezone.utc))


def test_units_and_summaries():
    ns = [WIDTH * 2 * 10**6, WIDTH * 4 * 10**6] * BLOCKS
    values = {(b, t, "P"): ns for b, t in cells("test")}
    result = corpus("test", values, "P", "a" * 40, "2026-12-31")
    assert len(result["points"]) == 10
    assert all(
        p["value"] == pytest.approx(0.003) and p["single_batch"] and p["statistic"] == "mean"
        for p in result["points"]
    )
    doc = native()["bandwidth"]
    assert len(doc) == 336 and doc[0]["bytes"] == 128 << 20
    assert doc[0]["seconds"] == pytest.approx(123792e-9)


def test_off_grid_pilot():
    pilot = read(RAW / "pilot.json")
    assert pilot["hash"] == DIGEST and pilot["l"] > 256 and len(pilot["blocks"]) == 18
    assert all(
        sorted(c["policy"] for c in pair) == list("EPS") and len({c["digest"] for c in pair}) == 1
        for pair in pilot["blocks"]
    )
