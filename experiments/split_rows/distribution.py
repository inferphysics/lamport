"""Check the normal queue at all eight 16-byte slices of an SRAM beat.

Times are ns at the read terminals. The service screen drains the slices
together. For inference slice s leaves 4s ticks later. Both schedules use
the same 256 by 128-bit single-port banks. Run from the design directory.
"""

from __future__ import annotations

import runpy
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

IM = runpy.run_path(str(Path(__file__).resolve().parent / "control/image.py"))
R = IM["R"]
DEPTH, PORTS, BEATS = 16, 16, 32
DELAYS = tuple(range(0, 32, 4))


@dataclass(frozen=True)
class Move:
    first: int
    pages: int
    at: int
    unit: int
    kind: int = 0  # Dense = 0, K = 1, V = 2.


def moves(head: bool, panels: int, frequent: bool) -> tuple[int, list[int], list[Move]]:
    """Find all reads, including four K and four V packets sourced locally."""
    span, writes, reads = IM["program"](head, panels, frequent)
    fill = []
    for w in writes:
        if w.args[0] == 2:
            assert w.args[4] == len(fill) % DEPTH
            fill.append(w.time + R["Config"]().receive)
    out: list[Move] = []
    next_page = 0
    start = -1
    history: list[tuple[int, int]] = []
    for read in reads:
        slot, count, unit, _, clocks = read.args
        assert slot == next_page % (DEPTH * PORTS)
        kind = 0
        if unit == 2:
            if start < 0:
                start = read.time
            tick, offset = divmod(read.time - start, 192)
            assert offset in (0, 64)
            packet = tick - 2 * (offset // 64)
            assert 0 <= packet < 128 and slot % PORTS == 0 and (count, clocks) == (32, 64)
            history.append((packet, offset // 64))
            kind = 1 + offset // 64
        else:
            assert count <= PORTS and clocks == (64 if unit == 0 else 32)
            assert unit == 0 or count <= panels
        out.append(Move(next_page, count, read.time, unit, kind))
        next_page += count
    assert next_page == PORTS * len(fill)
    if not head:
        assert history == [
            (p, k)
            for pair in R["attention_order"](True)
            for k, p in enumerate(pair)
            if p is not None and p < 128
        ]
        for p in range(128, 132):
            for k in range(2):
                t = start + (p + 2 * k) * 192 + k * 64
                out.append(Move(-1, 32, t, 2, k + 1))
    out.sort(key=lambda m: m.at)
    end = 0
    for x in out:
        assert x.at >= end
        end = x.at + BEATS * ((x.pages + PORTS - 1) // PORTS)
    assert end + max(DELAYS) + 16 < span
    return span, fill, out


def path(kind: int, lane: int) -> tuple[int, int]:
    """Lane d reaches dense panel d or a fixed input of a four-path panel."""
    if kind == 0:
        assert lane < 15
        return lane, 0
    assert kind in (1, 2)
    panel = lane % 4 + 4 * (kind - 1)
    return panel, ((lane - panel) % PORTS) // 4


def connections() -> tuple[int, int, int]:
    """Static wiring after rotation. Each destination takes just one lane."""
    driver = {}
    for kind in range(3):
        for d in range(16 if kind else 15):
            target = path(kind, d)
            assert driver.setdefault(target, d) == d
    for k in (1, 2):
        assert {path(k, d) for d in range(16)} == {
            (h + 4 * (k - 1), j) for h in range(4) for j in range(4)
        }
    loads = Counter(driver.values())
    assert len(loads) == 16 and sum(loads.values()) == 39 and max(loads.values()) == 3
    return len(loads), sum(loads.values()), max(loads.values())


def schedule(head: bool, panels: int, frequent: bool) -> tuple[int, int, int]:
    """Read, rotate, fan out and stagger. Check all routes and column delays.

    At fixed lane and slice, a whole page uses 32 subsequent ns. Its internal
    order depends only on the offset within the page. Check this permutation
    once for all 4096 offsets, then its composition with every command.
    """
    ns = R["Config"]().delay
    assert ns == 5 + 4 + 6 + 1 == 16
    offsets = set()
    for s, wait in enumerate(DELAYS):
        for beat in range(BEATS):
            for byte in range(16):
                row = 2 * beat + byte // 8
                col = 8 * s + byte % 8
                at = 2 * (beat + wait + ns) + byte // 8 + byte % 8
                assert at == 2 * ns + row + col
                offsets.add((row, col))
    assert len(offsets) == 4096
    span, fill, out = moves(head, panels, frequent)
    sources = Counter()
    started = set()
    normal = local = wraps = 0
    until = [0] * len(DELAYS)
    for m in out:
        # Unit 0 delivers a metadata stripe to its own receiver.
        if m.unit == 0:
            assert m.first == 0 and m.pages == PORTS
            assert BEATS + max(DELAYS) + ns <= 64 + ns
            assert out[1].at >= m.at + 64 + R["Config"]().norm
        base = m.first if m.first >= 0 else 0
        parts = (m.pages + PORTS - 1) // PORTS
        for s, wait in enumerate(DELAYS):
            assert m.at + wait >= until[s]
            until[s] = m.at + wait + parts * BEATS
        if m.kind:
            assert parts == 2 and base % PORTS == 0
        else:
            assert parts == 1
        for part in range(parts):
            n = min(PORTS, m.pages - part * PORTS)
            first = base + part * PORTS
            rotation = first % PORTS
            started.add(rotation)
            wraps += int(rotation + n > PORTS)
            used = set()
            for d in range(n):
                lane = d
                for bit in (8, 4, 2, 1):
                    lane = (lane + (rotation & bit)) % PORTS
                assert lane == (first + d) % PORTS
                if m.unit:
                    panel, j = path(m.kind, d)
                    assert panel < panels and (panel, j) not in used
                    used.add((panel, j))
                    if m.kind:
                        # Two paths per request. Two pages per path.
                        request = (panel % 4) * 2 + j // 2
                        assert lane == (panel + 4 * j) % PORTS
                        sources[m.at, request, j % 2, part] += 1
                    else:
                        assert (panel, j) == (d, 0)
                if m.first < 0:
                    local += 1
                else:
                    normal += 1
                    assert ((first // 16 + int(lane < rotation)) % DEPTH, lane) == (
                        ((first + d) // 16) % DEPTH,
                        (first + d) % 16,
                    )
    assert all(t + ns < span for t in until)
    assert normal == len(fill) * PORTS and local == (0 if head else 8 * 32)
    assert len(sources) == (0 if head else 132 * 2 * 32)
    assert all(t == 1 for t in sources.values())
    return normal, wraps, len(started)


def banks(
    head: bool,
    panels: int = 14,
    frequent: bool = False,
    slip: int = 0,
    delays: tuple[int, ...] = DELAYS,
) -> tuple[int, int, int, int, int]:
    """Check address ownership at fills and reads by comparing times of equal beats.

    Ordered full stripes supply one page per port. Within a slot each burst
    is consecutive, so the timestamp differences also apply to its last beat.
    The next fill to the same slot is 16 stripes later.
    """
    span, fill, out = moves(head, panels, frequent)
    fill = [t + slip for t in fill]
    times = [-1] * span
    for j, t in enumerate(fill):
        assert t >= 0 and (j == 0 or t >= fill[j - 1] + BEATS)
        for i in range(BEATS):
            assert times[t + i] == -1
            times[t + i] = i
    assert all(t % 2 == slip % 2 for t in fill)
    busy = [0]
    for w in times:
        busy.append(busy[-1] + (w >= 0))
    moved = overlap = collision = 0
    late = early = span
    for wait in delays:
        page = last = 0
        for m in out:
            t = m.at + wait
            assert last <= t
            for part in range(0, m.pages, PORTS):
                n = min(PORTS, m.pages - part)
                if m.first != -1:
                    assert m.first + part == page
                    # At most one port wrap. Check the latest writer and
                    # earliest overwrite across both stripes.
                    low, high = page // PORTS, (page + n - 1) // PORTS
                    assert low <= high <= low + 1
                    early = min(early, t - fill[high])
                    if low + DEPTH < len(fill):
                        late = min(late, fill[low + DEPTH] - t)
                    page += n
                    moved += n * BEATS
                    both = (busy[t + BEATS] - busy[t]) * n
                    overlap += both
                    if t % 2 == slip % 2:
                        collision += both
                t += BEATS
            last = t
        assert page == PORTS * len(fill)
    assert moved == len(delays) * PORTS * len(fill) * BEATS
    assert early > 0 and late > 0
    return moved, overlap, collision, early, late


def direct(head: bool, panels: int, frequent: bool, slip: int) -> tuple[int, ...]:
    """Slow check at the physical word addresses. Retain a tag in each SRAM line."""
    span, fill, out = moves(head, panels, frequent)
    write = [-1] * span
    for k, t in enumerate(fill):
        for i in range(BEATS):
            at = t + i + slip
            assert write[at] < 0
            write[at] = k * BEATS + i
    total = overlaps = errors = 0
    for offset in DELAYS:
        read = [(-1, 0)] * span
        for m in out:
            if m.first < 0:
                continue
            for j in range(0, m.pages, PORTS):
                for i in range(BEATS):
                    pos = m.at + j // PORTS * BEATS + offset + i
                    assert read[pos][0] == -1
                    read[pos] = ((m.first + j) * BEATS + i, min(m.pages - j, PORTS))
        memory = [[-1] * (DEPTH * BEATS) for _ in range(PORTS)]
        for w, (r, n) in zip(write, read, strict=True):
            if n > 0 and w >= 0:
                overlaps += n
                if r % 2 == w % 2:
                    errors += n
            if w >= 0:
                for row in memory:
                    assert row[w % len(row)] == -1
                    row[w % len(row)] = w
            if n:
                base, beat = divmod(r, BEATS)
                for p in range(base, base + n):
                    tag = p // PORTS * BEATS + beat
                    row = memory[p % PORTS]
                    assert row[tag % len(row)] == tag
                    row[tag % len(row)] = -1
                total += n
        assert all(max(row) == -1 for row in memory)
    return total, overlaps, errors


if __name__ == "__main__":
    print("lanes, endpoints, fanout", connections())
    for p in (14, 15):
        for hot in (False, True):
            for head in (False, True):
                print(p, hot, head, "routes", schedule(head, p, hot))
                for slip in (0, 1):
                    check = banks(head, p, hot, slip)
                    print(p, hot, head, slip, check, flush=True)
                    assert direct(head, p, hot, slip) == check[:3]
