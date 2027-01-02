"""Mask and revisit dense panel outputs while the following wave runs.

Use SRAM issue times in ns. Include steering to the panel, the clock
phases of the two rounders and a full clock to write each pair. The tests
cover the fixed inference shape. See dot/strip_test.cpp for the payload.
"""

from __future__ import annotations

import runpy
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

R = runpy.run_path(str(Path(__file__).resolve().with_name("replay.py")))
QKV, OUT, GATE, DOWN = R["DENSE"]
HEAD = R["HEAD"]
SHAPES = {QKV: "qkv", OUT: "out", GATE: "gate", DOWN: "down", HEAD: "head"}


def bank_image(skew: int = 1) -> tuple[list[dict[int, tuple[int, int]]], int]:
    """Return the per-cycle (bank -> word and mask) trace and address conflicts."""
    writes: list[dict[int, tuple[int, int]]] = [{} for _ in range(63)]
    bank = {}
    aliases = conflict = bits = 0
    for tick in range(63):
        for pair in range(32):
            r = 31 + pair - tick
            if not 0 <= r < 32:
                continue
            word = (31 - r + skew * pair) % 32
            target = pair // 8
            mask = 1 << (pair % 8)
            addr, old = writes[tick].get(target, (word, 0))
            if addr != word:
                conflict += 1
            if mask & old:
                aliases += 1
            writes[tick][target] = (addr, old | mask)
            key = (target, word, pair % 8)
            assert key not in bank
            bank[key] = (r, 2 * pair, 2 * pair + 1)
            bits += 64
    assert len(bank) == 1024 and bits == 65536 and aliases == 0
    assert all(len(m) <= 4 for m in writes)
    assert sum(len(m) for m in writes) == 156
    recovered = set()
    for addr in range(32):
        for pair in range(32):
            r, even, odd = bank[pair // 8, addr, pair % 8]
            assert r == (31 + skew * pair - addr) % 32
            recovered.add((r, even))
            recovered.add((r, odd))
    assert len(recovered) == 2048
    return writes, conflict


def transpose() -> int:
    """Visit each token once on a diagonal, then broadcast all tokens at fixed pair."""
    cells = {}
    for t in range(32):
        by_token = set()
        for pair in range(32):
            row = (31 + pair - t) % 32
            assert row not in by_token
            by_token.add(row)
            # One two-byte word per token. Put a second concurrent panel on a different slice.
            cells[row, pair] = t
        assert len(by_token) == 32
    assert len(cells) == 1024
    for pair in range(32):
        for row in range(32):
            assert cells[row, pair] == (31 - row + pair) % 32
    return len(cells) * 2


@dataclass(frozen=True)
class Report:
    # Peak B/ns including the instruction reservation; results per stack.
    peak: int
    results: int
    shared_ticks: int
    min_reuse: int
    margin: dict[str, int]


def run(panels: int = 14, *, head: bool = False, frequent: bool = False, phase: int = 0) -> Report:
    cfg = R["Config"](panels=panels, frequent=frequent)
    if panels not in (14, 15) or phase not in (0, 16) or (head and phase):
        raise ValueError("fixed program only")
    stream = R["Stream"](R["HEAD_AT"] if head else phase, cfg)
    if head:
        stream.dense(HEAD)
    else:
        stream.layer()
    masks, conflicts = bank_image()
    assert not conflicts
    traffic: Counter[int] = Counter()
    compute: Counter[int] = Counter()
    moves: set[int] = set()
    writes: set[int] = set()
    free: dict[tuple[int, int], int] = {}
    minimum = 10**9
    results = 0
    margin: dict[str, int] = {}
    # Compare the full tile postprocessing path with the actual next operand.
    # Finish the last vocab tile before round one. The 128 ns in the gather
    # budget is here, before transmission. Wave i+1 is held until round seven.
    # Head times omit those waits in the stream, giving an earlier reuse test.
    for idx, (a, b, n, shape) in enumerate(stream.waves):
        assert b - a == shape[0] // 64
        name = SHAPES[shape]
        end = stream.events[b - 1][3] + cfg.delay
        for begin, stop, t0, t1 in stream.events[a:b]:
            assert stop - begin == n and t1 - t0 == 32
            for t in range(t0, t1):
                assert t not in moves
                moves.add(t)
                traffic[t] += 64
        # First output edge is 42+30 after injection. Capture adjacent
        # columns on successive phases and present their word on tick 37.
        put = end + 37
        slot = idx % 2
        for j in range(n):
            if (slot, j) in free:
                minimum = min(minimum, put - free[slot, j])
                assert free[slot, j] <= put
        for i, m in enumerate(masks):
            t = put + i
            assert t not in writes
            writes.add(t)
            assert {word for word, _ in m.values()} == {i % 32}
            traffic[t] += 64 * n * len(m)
            results += 2 * n * sum(bits.bit_count() for _, bits in m.values())
        read = put + len(masks)
        if shape == GATE:
            width, step, depth = 2, 2, 64  # gate and up from adjacent panels
            extra, store, work = 0, 64, 5 * 64
        elif shape == QKV:
            width, step, depth = 1, 2, 64
            # Interleave the two rotary halves when laying out the weights.
            # Allow FP16 sine and cosine per pair without cross-row broadcast.
            extra, store, work = 32 * 4, 64, 4 * 64
        else:
            width, step, depth = 1, 5, 32
            extra, store, work = 0, 128, 2 * 64
        assert n % width == 0 and step * work <= 740
        done = 0
        for j in range(0, n, width):
            first = read + (j // width // step) * 32
            done = first + 32 + depth
            for t in range(first, first + 32):
                traffic[t] += 256 * width + extra
                traffic[t + depth] += store
                compute[t] += work
            for col in range(j, j + width):
                free[slot, col] = first + 32
        if idx + 1 < len(stream.waves) and stream.waves[idx + 1][3] == shape:
            # A following wave never uses this tile's results as its input.
            nxt = stream.events[b][2]
            assert nxt + cfg.delay - end >= 52
            if shape != HEAD:
                assert done < stream.events[stream.waves[idx + 1][1] - 1][3]
        if shape == HEAD:
            limit = end + 117 + 128
        elif shape == QKV:
            limit = end + 117 + 215
            # The final two pairs of panels store K and V. Q is ready
            # two read groups earlier. The first attention read can start
            # at limit - delay while final V bytes are being written.
            if b == 257:
                assert n == 10 and done - 64 <= stream.events[b][2]
                for t in range(stream.events[b][2], done):
                    traffic[t] += 256  # simultaneous first Q packet
        elif shape == GATE:
            limit = end + 117 + 215 - cfg.delay
        else:
            limit = end + 117 + 140
        margin[name] = min(margin.get(name, 10**9), limit - done)
    assert max(compute.values()) <= 740 and min(margin.values()) >= 0
    if not head:
        # First-wave normalization from normalize.py, 32-tick lead and 64-tick latency.
        firsts = {shape: 0 for shape in (QKV, GATE)}
        for a, _, _, shape in stream.waves:
            if shape in firsts and not firsts[shape]:
                firsts[shape] = stream.events[a][2]
        for t0 in firsts.values():
            for t in range(t0, t0 + 4096):
                traffic[t - 96] += 132
                traffic[t - 32] += 64
                assert t in moves and not compute[t - 96]
    peak = max(traffic.values()) + 16
    assert peak <= cfg.local
    return Report(peak, results, len(writes & moves), minimum, margin)


if __name__ == "__main__":
    print("conflicting pairs without and with skew", bank_image(0)[1], bank_image()[1])
    print("transposed FP8 elements", transpose())
    for n in (14, 15):
        for vocab in (False, True):
            print(n, "head" if vocab else "layer", run(n, head=vocab))
