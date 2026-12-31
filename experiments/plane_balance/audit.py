"""Independent lifetime and single-port checks for staggered queue accesses."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from experiments.plane_balance.layout import LOGITS, PORTS, TABLE
from experiments.plane_balance.timeline import Window, Work


class Queue(NamedTuple):
    accesses: int
    overlaps: int
    collisions: int
    min_age: int
    free_before_wrap: int
    staged: int


def check_issue(trace: Window) -> None:
    """Place command strobes on a 2 ns clock. Reject a read outside its group."""
    w = trace.work
    previous = trace.origin - 2
    closed = trace.origin
    selected = None
    for i, first in enumerate(trace.new_group):
        stripe = trace.location(i)
        plane, pair, row = w.site.address(stripe)
        group = plane, pair // 16, row
        start = trace.fills[i] - 24
        if first:
            act = start - (w.opening - 4)
            assert act % 2 == 0 and act >= closed + 4 and act > previous
            assert selected is None
            selected = group
            previous = act
        assert selected == group and start % 2 == 0 and start > previous
        previous = start
        if i + 1 == len(trace.fills) or trace.new_group[i + 1]:
            closed = start + w.transfer
            assert closed % 2 == 0 and closed > previous
            previous = closed
            selected = None
    assert closed <= trace.running and selected is None


def inspect(trace: Window, *, late: int = 0) -> Queue:
    """Check every 16-byte word without storing one object per word.

    A port holds 16 pages. Within each page, beat b maps to bank b%2 and
    word 16 * slot + b//2 in each of eight slices. For the lifetime test
    both addresses advance in lockstep, so the 32 beats have the same slack.
    For conflicts, count actual overlapping single-clock accesses.
    """
    check_issue(trace)
    beat_count = 32
    slices = 8
    arrival = np.array(trace.fills, dtype=np.int64) + late
    assert np.all(np.diff(arrival) >= beat_count)
    end = 0
    departures = []
    for first, stop, read, until in trace.reads:
        assert first == end and read % 2 == 1
        for page in range(first, stop):
            t = read + (page - first) // PORTS * beat_count
            assert t + beat_count <= until
            departures.append(t)
        end = stop
    assert end == trace.pages == len(arrival) * PORTS
    departure = np.array(departures, dtype=np.int64).reshape((-1, PORTS))
    assert np.all(np.diff(departure, axis=0) >= beat_count)
    skew = 4 * (slices - 1)
    min_age = int((departure - arrival[:, None]).min())
    free = int((arrival[16:, None] - departure[:-16] - skew).min())
    assert min_age > 0 and free > 0
    # Same burst on every port. Recover the bank being written on each
    # clock, including independent one-tick perturbations of the fill path.
    zero = min(0, trace.origin)
    after = max(int(arrival[-1]), int(departure.max()) + skew) + beat_count
    writer = np.full(after - zero, -1, dtype=np.int8)
    ticks = np.arange(beat_count)
    writer[arrival[:, None] - zero + ticks] = ticks % 2
    overlap, same = 0, 0
    # Each read starts on an odd cycle even after slice skew. A prefix sum
    # over matching and occupied clocks counts all beats of every descriptor.
    conflict = writer == (np.arange(zero, after) - 1) % 2
    busy = np.concatenate(([0], np.cumsum(writer >= 0)))
    bad = np.concatenate(([0], np.cumsum(conflict)))
    for s in range(slices):
        start = departure + 4 * s - zero
        finish = start + beat_count
        overlap += int((busy[finish] - busy[start]).sum())
        same += int((bad[finish] - bad[start]).sum())
    assert int(departure.max()) + skew + beat_count <= trace.running
    return Queue(
        end * slices * beat_count,
        overlap,
        same,
        min_age,
        free,
        int(np.count_nonzero(arrival < 0)),
    )


def audit(work: Work, *, head: bool = False, late: int = 0) -> Queue:
    if head:
        trace = Window(work, LOGITS)
        trace.matrix(TABLE)
    else:
        trace = Window(work, 0, side=work.site.meta(0))
        trace.block()
        assert trace.origin >= min(0, work.refresh_ns + 30 - work.exchange)
        assert trace.origin >= -work.exchange
    return inspect(trace, late=late)
