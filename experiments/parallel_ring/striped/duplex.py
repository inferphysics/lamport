"""Manufacturing schedule, in ns. No inference traffic during this test.

One self-timed test on one stack. No tester price discount for parallel sites.
The isolation of the compute scan partition is a condition, not a measured fact.
"""

from __future__ import annotations

from itertools import product
from math import ceil

GROUPS = 1456 * 8  # row, half of the 32 bank pairs, arm, wafer
REFRESH = 120 * GROUPS
GAP = 4096
RATE = 0.0382 * 321.943 / 218.056  # USD per s
SITE = 16.64832
PORTS = range(16)


def code(port, bank):
    """Labels of (port, bank within half) that give balanced cuts in both axes."""
    low = port ^ bank
    return low | ((low ^ ((bank >> 1) | ((bank & 1) << 3))) << 4)


def order(port, cut, side, descending=False):
    """Select eight bank pairs per port. Enumerate, independent of the RTL."""
    pivot = cut % 4
    cells = [b for b in PORTS if code(port, b) >> cut & 1 == side]
    return sorted(cells, key=lambda b: ((b | b << 4) >> (pivot + 1)) & 7, reverse=descending)


def moves():
    """Half-passes. Cut, side, descending, write, word (0/1, grid, tag), invert, long hold."""
    for side in (0, 1):
        yield 0, side, False, True, 0, 0, False
    for cut in range(8):
        for old in (0, 1):
            for side in (old, 1 - old):
                yield cut, side, bool(old), False, 0, old, False
                yield cut, side, bool(old), True, 0, 1 - old, False
    for side in (0, 1):
        yield 7, side, False, False, 0, 0, False
    for word, invert in product((1, 2), (0, 1)):
        for write in (True, False):
            for side in (0, 1):
                yield 0, side, False, write, word, invert, word == 2 and write and side == 1


def raw(port, location, pair, beat, word, invert):
    """Bit pattern on the 1,028 physical wires, with the four checks bypassed."""
    if word == 0:
        result = 0
    elif word == 1:
        start = (port ^ location ^ (location >> 3) ^ pair ^ beat) & 1
        result = int("a" * 257, 16) >> start
    else:
        assert word == 2
        tag = (((port << 14) | location) << 9) | (pair << 5) | beat
        result = sum(tag << i for i in range(0, 1024, 32)) | ((tag & 15) << 1024)
    return result ^ (((1 << 1028) - 1) * invert)


def coverage():
    groups = list(product(PORTS, repeat=2))
    labels = [code(p, b) for p, b in groups]
    assert sorted(labels) == list(range(256))
    for k in range(8):
        rows = [order(p, k, 0) for p in PORTS]
        for p in PORTS:
            assert len(rows[p]) == 8
            assert sorted(rows[p] + order(p, k, 1)) == list(PORTS)
            assert sum(p in row for row in rows) == 8
    # Evaluate a fixed cell position in each of 256 pages. At a transition
    # of A while B is closed, damage B once. Its next operation must be
    # a read of B's expected data. Any intervening rewrite is an escape.
    steps = list(moves())
    assert len(steps) == 84
    trace = []
    for label in labels:
        acts = []
        state = None
        for t, (k, side, _, write, word, inv, _) in enumerate(steps):
            if label >> k & 1 == side:
                if write:
                    state = word, inv
                else:
                    assert state == (word, inv)
                acts.append((t, write))
        assert len(acts) == 42
        trace.append(dict(acts))
    # Index next operations by half-pass. Same-group ranks do not depend
    # on the outer row address, or on the beat within the closed page.
    next_read = []
    for actions in trace:
        read = False
        result = []
        for t in reversed(range(len(steps))):
            result.append(read)
            if t in actions:
                read = not actions[t]
        next_read.append(result[::-1])
    witnesses = 0
    worst = 8
    for a, x in enumerate(labels):
        for b, y in enumerate(labels):
            if a == b:
                continue
            hits = [0, 0]
            diff = x ^ y
            while diff:
                low = diff & -diff
                k = low.bit_length() - 1
                diff ^= low
                for old in (0, 1):
                    t = 2 + 8 * k + 4 * old + 2 * ((x >> k & 1) ^ old) + 1
                    assert trace[a][t] and t not in trace[b] and next_read[b][t]
                    hits[old] += 1
                    witnesses += 1
            worst = min(worst, *hits)
    assert worst == 1
    return dict(ordered_pairs=len(groups) * (len(groups) - 1), events=witnesses, minimum=worst)


def schedule(hit_ns=100, reopen=False):
    """Array always separates visits by close/open. Link walks need no retention."""
    # Mandatory drain after each half, even the final partial refresh batch.
    visit = 8 * hit_ns + 120 * (8 if reopen else 1)
    trains = ceil(GROUPS / GAP)
    steps = list(moves())
    half_ns = GROUPS * visit + trains * REFRESH
    holds = sum(s[-1] for s in steps)
    array = REFRESH + len(steps) * half_ns + holds * 32_000_000
    assert GAP * visit + REFRESH < 32_000_000
    # Walk one hot and one cold across all 1028 raw wires, on row zero
    # in every plane and pair. Open, write, close, open, read, compare.
    # One page contains the same pattern on all 32 beats. All ports run.
    walk = 2 * 1028 * 4 * 32 * 2 * (120 + hit_ns)
    alarms = 2 * 16 * (1028 + 2) * 9 * 2  # two directions, isolated
    # Reserve 5 ms setup plus 128 KiB of tester traffic at 20 MB/s.
    serial = 5_000_000 + ceil(131072 * 1e9 / 20e6)
    return dict(
        groups=GROUPS,
        pages=len(steps) * GROUPS * 8 * 16,
        half_passes=len(steps),
        holds=holds,
        max_gap=GAP * visit + REFRESH,
        trains=1 + trains * len(steps) + holds,
        array=array,
        walk=walk,
        alarms=alarms,
        serial=serial,
        link=walk + alarms + serial,
        eligible=array - holds * 32_000_000 - REFRESH,
    )


def partition():
    """Use the same areas as the site ledger, counting vacant logic against overlap."""
    panels = 512 * 32.832 * 25.38 + 64 * 16.416 * 51.84 + 128 * 32.832 * 2.70
    available = (16 * 678 * (1496 - 8 * 24)) / 1e6
    independent = 14 * panels / 1e6 + 1.92
    return independent / available


def cost(fraction=None, *, hit_ns=100, reopen=False, power_pause=0, traffic=0, paths=0):
    """Overlap a fraction of logic time. Only real work can hide it.

    Additional pauses, total tester bytes for logic scan and extra seconds
    spent in the path bucket can be priced without changing the other inputs.
    """
    if fraction is None:
        fraction = int(10 * partition()) / 10
    if not 0 <= fraction <= 1 or min(power_pause, traffic, paths) < 0:
        raise ValueError("invalid test budget")
    logic = SITE * 6 / 50
    cycles = schedule(hit_ns, reopen)
    memory = max(14 / 16 * logic, cycles["array"] / 1e9)
    links = max(0.108 * logic, cycles["link"] / 1e9 + paths)
    eligible = cycles["eligible"] / 1e9
    hidden = min(logic * fraction, eligible)
    # 512 MB/s is the logic traffic scenario. Control traffic is billed
    # separately at 20 MB/s. Do not extend overlap for an I/O overrun.
    elapsed = max(logic, traffic / 512e6) + memory + links - hidden + power_pause
    return dict(
        logic=logic,
        memory=memory,
        links=links,
        hidden=hidden,
        elapsed=elapsed,
        unrounded=RATE * elapsed,
        price=ceil(100 * RATE * elapsed) / 100,
    )


def threshold():
    t = cost(0)
    return {
        "credit for 18 cents": (t["elapsed"] - 0.18 / RATE) / t["logic"],
        "delay to 19 cents": 0.18 / RATE - cost()["elapsed"],
        "extra test work inside array": t["memory"] - schedule()["array"] / 1e9,
        "extra test work inside paths": t["links"] - schedule()["link"] / 1e9,
    }


if __name__ == "__main__":
    print("Scan share by area", partition())
    print(coverage())
    print(schedule())
    print(cost())
    print(threshold())
