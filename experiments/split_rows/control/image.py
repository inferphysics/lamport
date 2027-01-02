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


def program(
    head: bool, panels: int = 14, frequent: bool = False
) -> tuple[int, list[Command], list[Command]]:
    """One layer relative to stripe zero, or one head. Each layer is aligned to 16 stripes."""
    assert panels in (14, 15)
    cfg = R["Config"](panels=panels, frequent=frequent)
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
            put(t - cfg.gap, 1, k, k % 16)
        put(t, 2, k, k % 16)

    for i, (a, b, begin, end) in enumerate(s.events):
        if head:
            extra = sum(costs[: i // 128])
            unit = 6
        else:
            extra = 0
            # Header, QKV, attention, output, gate/up, down.
            stop = 513 + 16 * math.ceil(128 / panels)
            unit = sum(i >= j for j in (1, 257, 513, stop, stop + 1024))
        assert (begin + extra) % 2 == 1
        reader.append(Command(begin + extra, (a % 256, b - a, unit, i, end - begin)))

    if head:
        span = s.clock + sum(costs)
    else:
        second, append, span = s.writeback()
        (restart,) = s.restarts.values()
        for at in (restart - cfg.refresh_time, second):
            for j in range(cfg.refreshes):
                writer.append(Command(at + j * cfg.gap, (3, 0, 0, 0, 0, 65535)))
        # Serialize the two stripes in the otherwise idle part of the exchange.
        for i in range(2):
            at = append + i * cfg.write_ns + cfg.delay + cfg.encode
            put(at, 1, 2145 + i, i)
            put(at + cfg.gap, 4, 2145 + i, i)
    return span, sorted(writer), reader


def pack(cmds: list[Command], widths: tuple[int, ...]) -> list[int]:
    assert all(y.time - x.time >= 16 for x, y in pairwise(cmds))
    return [c.encode(widths, i + 1 == len(cmds)) for i, c in enumerate(cmds)]


def check_run(
    index: int, pr: tuple[int, list[Command], list[Command]], panels: int, frequent: bool
) -> None:
    head = index == 80
    span, writer, reader = pr
    start = index * 2160
    s = R["Stream"](start, R["Config"](panels=panels, frequent=frequent))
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
            occupied_until = event.time + s.c.gap
            last_open = None
            continue
        assert d < 4
        turn = 4 * (q // 16) + d + ((135 * index) % 8)
        row = start // 128 + y + turn // 8
        pair = q % 16 + 16 * ((turn // 4) % 2)
        d = turn % 4
        assert row < 1456
        for port in range(16):
            page = R["inverse"](port, d, pair, row)
            assert R["locate"](page) == (port, d, pair, row)
            next_stripe = start + len(fills) + append
            assert page == next_stripe * 16 + port
            if op == 4:
                assert page == R["tail"](index, append * 16 + port, 0)
        if op == 1:
            last_open = (d, row, pair // 16)
            occupied_until = event.time + s.c.gap
        else:
            assert last_open == (d, row, pair // 16)
            if op == 2:
                assert dst == len(fills) % 16
                fills.append(event.time)
            else:
                assert op == 4 and dst == append
                assert event.time - s.c.gap - s.c.delay - s.c.encode >= s.clock
                append += 1
            occupied_until = event.time + 32
    assert occupied_until <= span
    assert (refresh, append) == ((0, 0) if head else (2 * s.c.refreshes, 2))
    assert len(fills) == len(s.fill)
    release = [0] * len(fills)
    cur = until = 0
    for i, (event, original) in enumerate(zip(reader, s.events, strict=True)):
        off, n, unit, num, clocks = event.args
        a, b, t, stop = original
        assert (a, b, stop - t) == (cur, cur + n, clocks) and num == i
        assert off == cur % 256 and until <= event.time and clocks in (32, 64)
        assert n * 4096 <= clocks * 2048 and unit <= 6
        until = event.time + clocks
        for k in range(a // 16, (b - 1) // 16 + 1):
            assert fills[k] + 32 + s.c.receive + 2 <= event.time
            release[k] = until + 18
            assert (a % 256 + (k - a // 16) * 16) // 16 % 16 == k % 16
        cur += n
    assert cur == s.cursor and until <= span and all(release)
    for k, t in enumerate(fills):
        if k >= 16:
            early = s.c.gap if k % 16 == 0 or k in s.restarts else 0
            assert release[k - 16] <= t - early


def retention(panels: int, frequent: bool) -> tuple[int, int, int]:
    """Worst interval in a repeating 10 ms step. Allow at most two complete gaps."""
    cfg = R["Config"](panels=panels, frequent=frequent)
    span, wr, _ = program(False, panels, frequent)
    local = [event.time for event in wr if event.args[0] == 3]
    layer = span + 27
    extra = 10_000_000 - 80 * layer
    assert len(local) == 2 * cfg.refreshes and extra > 0
    # A command from a given slot may appear on any layer relative to step end.
    # The worst phase of the cursor has at most ceil(distance/80) long gaps.
    groups = 2 * R["ROWS"] * R["PLANES"]
    worst = 0
    for i, start in enumerate(local):
        distance, j = divmod(i + groups, len(local))
        cost = distance * layer + local[j] - start + math.ceil(distance / 80) * extra
        worst = max(worst, cost)
    return layer, len(local) * 80, worst


def audit(panels: int = 14, frequent: bool = False) -> tuple[list[int], list[tuple[int, int, int]]]:
    image: list[int] = []
    entry = []
    for head in (False, True):
        pr = program(head, panels, frequent)
        span, wr, rd = pr
        wp = len(image)
        image.extend(pack(wr, WRITE))
        rp = len(image)
        image.extend(pack(rd, READ))
        entry.append((span, wp, rp))
        # Valid at all 80 row bases, plus the different vocabulary schedule.
        for i in [80] if head else range(80):
            check_run(i, pr, panels, frequent)
    assert len(image) <= 16384
    return image, entry


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--emit", action="store_true")
    p.add_argument("--panels", type=int, default=14, choices=(14, 15))
    p.add_argument("--frequent", action="store_true", help="refresh 49 groups per barrier")
    opts = p.parse_args()
    words, entries = audit(opts.panels, opts.frequent)
    if opts.emit:
        print(len(words))
        for word in words:
            print(word)
        for desc in entries:
            print(*desc)
    else:
        print("words", len(words), "bytes", 8 * len(words), "entries", entries)
        print("layer ns, refreshes, longest gap ns", retention(opts.panels, opts.frequent))
