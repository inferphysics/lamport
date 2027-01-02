"""Independent command-count, address and energy cross-check.

Use the externally specified issue order in #455. This is a count
and serialized memory busy-time bound, not a cycle or queue simulation.
See README for the distinction between service and engine projections.
"""

from __future__ import annotations

import math

PORTS = 16
ROW = 2048
BURST = PORTS * 2 * ROW
BATCH = 32
GROUP = 16
LAYERS = 80
POSITIONS = 1456 * 8
DURATION_NS = 9_627_485  # Round down the faster Lamport time.
PICOJOULES = 0.88 * 1.28
ROW_NJ = 6 * 1.28
QKV = 8192 * (1024 + 128 + 128)
K_AND_V = 2 * BATCH * 4096 * 128
OUT = 1024 * 8192
FC = 3584 * 8192
HEADER = BURST
VOCAB = 16064 * 8192
BREAK = (HEADER + QKV + K_AND_V + OUT) // BURST
READ = BREAK + 3 * FC // BURST
ADVANCE = GROUP * math.ceil((READ + 2) / GROUP)
HEAD = LAYERS * ADVANCE
TOTAL = HEAD + 2 * VOCAB // BURST + 2


def check_addresses():
    assert (BREAK, READ, ADVANCE) == (801, 2145, 2160)
    assert all(n % BURST == 0 for n in (QKV, OUT, FC, VOCAB, K_AND_V))
    # 80 append positions, two 128-byte vectors per request per position.
    # Cover sixteen 256-byte updates in each of two 64 KiB stripes.
    # A stripe holds sixteen requests at one page per port. The reserve
    # beyond the first two stripes lives in the layer's alignment slack.
    for request in range(BATCH):
        for offset in range(80):
            sector, piece = divmod(offset, 16)
            page = READ * PORTS + sector * BATCH + request
            assert page < ADVANCE * PORTS
            assert piece * 256 + 256 <= 4096
            assert divmod(page - READ * PORTS, BATCH) == (sector, request)
    tail = 80 * BATCH * 2 * 128
    assert tail == 10 * BURST
    assert READ + math.ceil(tail / BURST) <= ADVANCE
    limit = POSITIONS * GROUP * PORTS * 95 // 100
    assert TOTAL * PORTS == 2_829_088
    assert limit >= TOTAL * PORTS
    used = bytearray(POSITIONS * GROUP)
    for stripe in range(len(used)):
        block, lane = divmod(stripe, GROUP)
        row, slot = divmod(block, 8)
        plane = slot % 4
        pair = lane + (slot // 4) * GROUP
        # Pack the (physical wafer, arm, group, local pair, row) tuple
        # in a different order. Column selection is verified in layout.py.
        word = (((plane % 2) * 2 + plane // 2) * 32 + pair) * 1456 + row
        assert not used[word]
        used[word] = 1
    assert all(used)
    return limit - TOTAL * PORTS


def commands(frequent=True):
    # (wafer, opcode). Put all input traffic on the far wafer.
    for _ in range(BATCH + 2):
        yield 1, "open"
        yield 1, "burst"
    pointer = 0
    count = 49 if frequent else 37
    for layer in range(LAYERS):
        first = layer * ADVANCE
        for lo, hi in ((0, BREAK), (BREAK, READ)):
            for i in range(lo, hi):
                block, col = divmod(first + i, GROUP)
                if col == 0 or i == lo:
                    yield block % 2, "open"
                yield block % 2, "burst"
            for _ in range(count):
                yield (pointer // 2) % 2, "refresh"
                pointer = (pointer + 1) % POSITIONS
        for i in (READ, READ + 1):
            wafer = ((first + i) // GROUP) % 2
            yield wafer, "open"
            yield wafer, "burst"
    assert HEAD % GROUP == 0
    # Every full 14-panel vocabulary wave uses exactly seven opens.
    assert (14 * 64 * 8192) % (GROUP * BURST) == 0
    for i in range(HEAD, HEAD + VOCAB // BURST):
        block, col = divmod(i, GROUP)
        if not col:
            yield block % 2, "open"
        yield block % 2, "burst"


def audit(frequent=True, tick=32, opening=120):
    streams = [[0, 0, 0], [0, 0, 0]]
    for index, command in commands(frequent):
        slot = ("open", "burst", "refresh").index(command)
        streams[index][slot] += 1
    opened, data, refreshed = (sum(pair) for pair in zip(*streams, strict=True))
    assert opened == 138 * LAYERS + 126 + 34
    assert data == 2147 * LAYERS + 2008 + 34
    assert refreshed == (7840 if frequent else 5920)
    assert 2 * refreshed >= POSITIONS
    # A broadcast input uses only two rows, but budget a full stripe on
    # the bus and a full open on the array. Charge inactive rows as well.
    extra_rows = opened * 512 - (data - BATCH) * 32 - BATCH * 2
    assert extra_rows == 173696
    raw_pj = 16 * 1028 * 32 * PICOJOULES
    n = raw_pj / 1000
    per_die = [(a + r) * ROW_NJ * 512 + b * n for a, b, r in streams]
    memory = (data * n + (extra_rows + 512 * refreshed) * ROW_NJ) / DURATION_NS
    return {
        "commands": opened + data + refreshed,
        "busy_ns": data * tick + (opened + refreshed) * opening,
        "dram_w": memory,
        "charge_all_w": sum(per_die) / DURATION_NS,
        "far_fraction": per_die[1] / sum(per_die),
        "raw_B_per_ns": BURST * data / DURATION_NS,
    }


if __name__ == "__main__":
    print("Spare pages", check_addresses())
    for fast in (False, True):
        print(fast, audit(fast))
