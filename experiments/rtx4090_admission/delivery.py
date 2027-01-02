"""Rebuild stream delivery times and verify every trigger against the raw record."""

import math
from bisect import bisect_right
from itertools import accumulate, pairwise

from corpus import check_counts
from server import check
from streaming import METRICS


def decode(row, prompt, requested):
    check(row["prompt"] == prompt and 0 <= row["cached"] <= prompt, "input length")
    check(row["generated"] == requested, "output length")
    gaps = row["gaps"]
    check(gaps and all(isinstance(d, int) and d >= 0 for d in gaps), "monotonic times")
    ticks = list(accumulate(gaps))
    multiplicity = dict(row["multi"])
    check(
        len(multiplicity) == len(row["multi"])
        and all(
            isinstance(i, int) and 0 <= i < len(ticks) and isinstance(n, int) and n >= 2
            for i, n in multiplicity.items()
        ),
        "multi-ID event",
    )
    ids = [t for i, t in enumerate(ticks) for _ in range(multiplicity.get(i, 1))]
    check(len(ids) == requested, "ID count")
    check(
        0 <= row["sent"] <= ticks[0] <= ticks[-1] <= row["end"]
        and row["sent"] <= row["text"] <= row["end"],
        "stream timing",
    )
    server = dict(zip(METRICS, row["server_ms"], strict=True))
    check(all(math.isfinite(x) and x >= 0 for x in server.values()), "server timing")
    check(
        math.isclose(
            server["generation_time_ms"], (requested - 1) * server["mean_itl_ms"], abs_tol=1e-6
        ),
        "decode interval",
    )
    return ids, server


def trial(row, pair, cell, arrival, seed):
    check((row["cell"], row["arrival"], row["seed"]) == (cell.label, arrival, seed), "trial order")
    lengths = cell.outputs(pair)
    count = cell.n + int(arrival)
    streams = row["streams"]
    check(len(streams) == count, "stream count")
    check_counts(row["audit"], count, 128 * cell.n + 64 * arrival, sum(lengths) + 16 * arrival)
    incumbents = streams[: cell.n]
    timeline = [decode(r, 128, n)[0] for r, n in zip(incumbents, lengths, strict=True)]
    trigger = max(ids[cell.trigger - 1] for ids in timeline)
    check(trigger == row["trigger_us"], "incorrect trigger")
    sent = streams[-1]["sent"] if arrival else trigger
    check(sent >= trigger, "early send")
    progress = [bisect_right(ids, sent) for ids in timeline]
    result = {
        "active": sum(ids[-1] > sent for ids in timeline),
        "min_progress": min(progress),
        "max_progress": max(progress),
        "cached": sum(r["cached"] for r in streams),
        "lag": (sent - trigger) / 1000,
        "drain": (max(ids[-1] for ids in timeline) - trigger) / 1000,
        "residual": max(0, min(ids[-1] for ids in timeline) - sent) / 1000,
        "stall": max(
            (b - a for ids in timeline for a, b in pairwise(ids) if b > trigger),
            default=0,
        )
        / 1000,
    }
    if arrival:
        short = streams[-1]
        ids, timing = decode(short, 64, 16)
        result.update(
            ttft=(short["text"] - sent) / 1000,
            first=(ids[0] - sent) / 1000,
            finish=(short["end"] - sent) / 1000,
            queue=timing["queue_time_ms"],
            service=timing["time_to_first_token_ms"],
        )
    return result
