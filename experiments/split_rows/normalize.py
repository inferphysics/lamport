"""Check early normalization against the actual first wave in the two programs.

Times are local ns. The producer supplies 64 FP8 values per ns after
reading one BF16 pair across the 32 requests. The consumer broadcasts
the low and high columns on consecutive half-ns edges. No vector RTL
or data-dependent stall recovery is implied.
"""

from __future__ import annotations

import math
import runpy
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "replay.py"))
E = runpy.run_path(str(HERE / "dot/attention.py"))["encode"]
REQUESTS = 32
TOKENS = 8192
WIDTH = 64
BEATS = TOKENS // 2
STAGES = 64  # Includes residual and gamma accesses, conversion and write setup.
SLOT = WIDTH // 2


@dataclass(frozen=True)
class Report:
    slack: int
    rows: int
    active_ns: int
    overlap: int
    collisions: int
    peak: int


def schedule(
    panels: int,
    frequent: bool = False,
    *,
    wait: int = SLOT,
    injection: int = STAGES,
    backed: bool = False,
) -> tuple[Report, Report]:
    """Compare first-wave packets to single-port ping-pong writes. Vary write lead for controls."""
    if panels not in (14, 15) or wait < 0 or injection < 0:
        raise ValueError
    cfg = R["Config"](panels=panels, frequent=frequent)
    stream = R["Stream"](0, cfg)
    stream.layer()
    header = stream.events[0]
    # Last metadata beat launched at +31+28, available at +75. The
    # header reserves 64 cycles in addition to the steering latency.
    assert header[:2] == (0, cfg.ports) and header[3] == header[2] + 64
    settled = header[2] + 31 + 28 + cfg.delay + 1
    boundary = stream.edges[2] + 140 + cfg.exchange
    offset = 513 + 16 * math.ceil(128 / panels)
    starts = ((1, max(header[3] + cfg.delay, settled)), (offset, boundary))
    # Every layer begins on a 16-pair boundary. Include all phases for
    # the stronger check. Packet offsets within each wave must be fixed.
    for phase in range(R["PAIRS"]):
        shifted = R["Stream"](phase, cfg)
        shifted.layer()
        for idx, _ in starts:
            first = shifted.events[idx][2]
            for j, (_, _, at, stop) in enumerate(shifted.events[idx : idx + 128]):
                assert at == first + j * SLOT and stop == at + SLOT
            assert shifted.events[idx + 128][2] >= first + BEATS
            if idx == 1:
                release = shifted.events[0][3] + cfg.delay
            else:
                release = shifted.edges[2] + 140 + cfg.exchange
            assert first - release == stream.events[idx][2] - dict(starts)[idx]
    # A half-rate FP32 budget on one vector path is enough. Gamma
    # is broadcast to all requests. Reduction finishes before entry.
    assert 2 * WIDTH <= 480 // 2
    assert cfg.local > 2 * WIDTH * 2 + 2 * 2 + 16
    residual = np.zeros((REQUESTS, TOKENS), dtype=np.float32)
    gamma = np.ones(TOKENS, dtype=np.float32)
    inv = np.ones(REQUESTS, dtype=np.float32)
    if backed:
        rng = np.random.default_rng(1141)
        residual = rng.integers(-128, 128, size=residual.shape).astype(np.float32) / 16
        gamma = rng.integers(-128, 128, size=TOKENS).astype(np.float32) / 128
        inv = 1 / np.sqrt(np.mean(residual**2, axis=1) + np.float32(1e-5))
    expected = E((residual * inv[:, None]) * gamma, -6)
    reports: list[Report] = []
    for idx, ready in starts:
        # Store all 4,096 pairs, not just two packets. Retain for replay
        # by the next wave. Different banks can be busy at the same time.
        tags = np.full((2, BEATS // 2), -1)
        payload = np.zeros((2, BEATS // 2, WIDTH), dtype=np.int64)
        source = np.empty_like(expected)
        work = sorted(
            (at + k - (0 if read else wait), read, SLOT * j + k)
            for j, (_, _, at, stop) in enumerate(stream.events[idx : idx + 128])
            for k in range(stop - at)
            for read in (False, True)
        )
        assert len(work) == 2 * BEATS
        handles: set[tuple[int, int]] = set()
        seen: set[tuple[int, bool]] = set()
        flows: Counter[int] = Counter()
        collisions = 0
        for t, rd, item in work:
            packet, local = divmod(item, SLOT)
            bank, row = packet % 2, packet // 2 * SLOT + local
            assert (t, rd) not in seen
            seen.add((t, rd))
            collisions += int((t, bank) in handles)
            handles.add((t, bank))
            flows[t] += WIDTH
            cols = slice(2 * item, 2 * item + 2)
            if rd:
                assert tags[bank, row] == item
                if backed:
                    source[:, cols] = payload[bank, row].reshape(2, REQUESTS).T
            else:
                assert tags[bank, row] < 0
                tags[bank, row] = item
                flows[t - injection] += 2 * WIDTH + 4
                if backed:
                    values = (residual[:, cols] * inv[:, None]) * gamma[cols]
                    payload[bank, row] = E(values, -6).T.ravel()
        if backed:
            assert np.array_equal(source, expected)
        assert np.array_equal(np.sort(tags.ravel()), np.arange(BEATS))
        begin, end = work[0][0] - injection, work[-1][0] + 1
        # End the producer before post-processing or the next wave.
        assert end <= stream.events[idx + 128][2]
        assert max(t for t, rd, _ in work if not rd) == end - wait - 1
        spare = begin - ready
        if wait == SLOT and injection == STAGES:
            assert spare >= 0 and not collisions
        assert max(flows.values()) + 16 <= cfg.local
        reports.append(
            Report(
                spare,
                int(tags.size),
                end - begin,
                2 * BEATS - len({t for t, _, _ in work}),
                collisions,
                max(flows.values()) + 16,
            )
        )
    return reports[0], reports[1]


if __name__ == "__main__":
    for p in (14, 15):
        for hot in (False, True):
            print("panels, frequent", p, hot, *schedule(p, hot, backed=True))
        for shift in (-1, 1):
            print("control", shift, *schedule(p, wait=SLOT + shift))
