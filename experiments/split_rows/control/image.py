"""Build a fixed pair of 64-bit command streams for the reference decode shape.

Paths are optional. Pipe stdout to the test program or use audit() on its own.
The application controls SRAM initialization, prompts and inter-token barriers.
"""

from __future__ import annotations

import argparse
import math
import runpy
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

R = runpy.run_path(str(Path(__file__).resolve().parents[1] / "replay.py"))


@dataclass(frozen=True, order=True)
class Command:
    time: int
    args: tuple[int, ...]

    def encode(self, widths: tuple[int, ...], last: bool) -> int:
        """Time occupies 18 bits. Pack every argument at its own fixed width."""
        assert 0 <= self.time < 0x3FFFF and sum(widths) <= 45
        word = (int(last) << 63) | (self.time << 45)
        shift = 0
        for n, bits in zip(self.args, widths, strict=True):
            assert 0 <= n < 1 << bits
            word |= n << shift
            shift += bits
        return word


WRITE = (3, 3, 11, 5, 5, 16)
READ = (9, 7, 4, 12, 7)


def gather(width: int) -> int:
    """Charge the 7 rounds on the timeline, including at the last wave."""
    cost = 7 * (75 + math.ceil(4096 * width / 172.8)) + 128
    return cost + cost % 2


def program(head: bool) -> tuple[int, list[Command], list[Command]]:
    """One layer relative to stripe zero, or one head. Each layer is aligned to 16 stripes."""
    cfg = R["Config"]()
    s = R["Stream"](R["HEAD_AT"] if head else 0, cfg)
    if head:
        s.dense(R["HEAD"])
    else:
        s.layer()
    reader, writer = [], []
    stops = list(s.restarts)
    widths = R["wave_sizes"](R["HEAD"], cfg.panels)
    costs = [gather(n) for n in widths]

    def put(at: int, op: int, index: int, target: int) -> None:
        _, plane, pair, row = R["locate"](index * 16)
        writer.append(Command(at, (op, plane, row, pair, target, 65535)))

    for k, ready in enumerate(s.fill):
        t = ready
        if head:
            t += sum(costs[: sum(x <= k for x in stops)])
        assert (t + cfg.receive) % 2 == 0
        if k % 16 == 0 or k in s.restarts:
            put(t - 100, 1, k, k % 24)
        put(t, 2, k, k % 24)

    for i, (a, b, begin, end) in enumerate(s.events):
        if head:
            extra = sum(costs[: i // 128])
            unit = 6
        else:
            extra = 0
            # Header, QKV, attention, output, gate/up, down.
            unit = sum(i >= j for j in (1, 257, 513, 673, 1697))
        assert (begin + extra) % 2 == 1
        reader.append(Command(begin + extra, (a % 384, b - a, unit, i, end - begin)))

    if head:
        span = s.clock + sum(costs)
    else:
        span = s.clock + cfg.exchange
        for at in (s.edges[2] + 140, s.clock):
            for j in range(37):
                writer.append(Command(at + j * 100, (3, 0, 0, 0, 0, 65535)))
        # Two writes to the first fresh KV stripes. Serialize them after the last exchange.
        for i in range(2):
            put(span + 16, 1, 2145 + i, i)
            put(span + 116, 4, 2145 + i, i)
            span += 164
    return span, sorted(writer), reader


def pack(cmds: list[Command], widths: tuple[int, ...]) -> list[int]:
    assert all(y.time - x.time >= 16 for x, y in pairwise(cmds))
    return [c.encode(widths, i + 1 == len(cmds)) for i, c in enumerate(cmds)]


def check_run(index: int, pr: tuple[int, list[Command], list[Command]]) -> None:
    head = index == 80
    span, writer, reader = pr
    start = index * 2160
    s = R["Stream"](start, R["Config"]())
    if head:
        s.dense(R["HEAD"])
    else:
        s.layer()
    assert start % 16 == 0
    occupied_until = 0
    fills: list[int] = []
    last_open: tuple[int, int, int] | None = None
    refresh = append = 0
    for event in writer:
        op, d, y, q, dst, mask = event.args
        assert occupied_until <= event.time < span and mask == 65535
        if op == 3:
            refresh += 1
            occupied_until = event.time + 100
            last_open = None
            continue
        assert d < 7
        turn = 7 * (q // 16) + d + ((135 * index) % 14)
        row = start // 224 + y + turn // 14
        pair = q % 16 + 16 * ((turn // 7) % 2)
        d = turn % 7
        assert row < 832
        for port in range(16):
            page = R["inverse"](port, d, pair, row)
            assert R["locate"](page) == (port, d, pair, row)
            next_stripe = start + len(fills) + append
            assert page == next_stripe * 16 + port
            if op == 4:
                assert page == R["tail"](index, append * 16 + port, 0)
        if op == 1:
            last_open = (d, row, pair // 16)
            occupied_until = event.time + 100
        else:
            assert last_open == (d, row, pair // 16)
            if op == 2:
                assert dst == len(fills) % 24
                fills.append(event.time)
            else:
                assert op == 4 and dst == append
                append += 1
            occupied_until = event.time + 32
    assert occupied_until <= span
    assert (refresh, append) == ((0, 0) if head else (74, 2))
    assert len(fills) == len(s.fill)
    release = [0] * len(fills)
    cur = until = 0
    for i, (event, original) in enumerate(zip(reader, s.events, strict=True)):
        off, n, unit, num, clocks = event.args
        a, b, t, stop = original
        assert (a, b, stop - t) == (cur, cur + n, clocks) and num == i
        assert off == cur % 384 and until <= event.time and clocks in (32, 64)
        assert n * 4096 <= clocks * 2048 and unit <= 6
        until = event.time + clocks
        for k in range(a // 16, (b - 1) // 16 + 1):
            assert fills[k] + 32 + 16 + 2 <= event.time
            release[k] = until + 18
            assert (a % 384 + (k - a // 16) * 16) // 16 % 24 == k % 24
        cur += n
    assert cur == s.cursor and until <= span and all(release)
    for k, t in enumerate(fills):
        if k >= 24:
            early = 100 if k % 16 == 0 or k in s.restarts else 0
            assert release[k - 24] <= t - early


def audit() -> tuple[list[int], list[tuple[int, int, int]]]:
    image: list[int] = []
    entry = []
    for head in (False, True):
        pr = program(head)
        span, wr, rd = pr
        wp = len(image)
        image.extend(pack(wr, WRITE))
        rp = len(image)
        image.extend(pack(rd, READ))
        entry.append((span, wp, rp))
        # Valid at all 80 row bases, plus the different vocabulary schedule.
        for i in [80] if head else range(80):
            check_run(i, pr)
    assert len(image) <= 16384
    return image, entry


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--emit", action="store_true")
    opts = p.parse_args()
    words, entries = audit()
    if opts.emit:
        print(len(words))
        for word in words:
            print(word)
        for desc in entries:
            print(*desc)
    else:
        print("words", len(words), "bytes", 8 * len(words), "entries", entries)
