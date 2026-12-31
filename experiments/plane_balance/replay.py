"""Independent page replay of the clean raw array stages at the quoted timings."""

from __future__ import annotations

from experiments.plane_balance.factory import ALL, BUDGET, MS, probes, program
from experiments.plane_balance.layout import Layout, triangular_site


def replay(site: Layout, *, opening: int = 104, paired_ns: int = 140) -> tuple[int, int, int, int]:
    """One bit per port per stripe, abstract address tags, no DRAM physics."""
    timing = program(site, opening=opening, paired_ns=paired_ns).array
    cold_ns = opening + 32 * 2 + 36
    # Derive the forward address order directly from the row, half and slot.
    n = site.groups * 16
    assert site.planes <= 8 and 2 * site.lines <= 2048
    by_plane: list[list[int]] = []
    for p in range(site.planes):
        order = []
        for pair in range(32):
            for row in range(2 * site.lines):
                i = 16 * ((2 * row + pair // 16) * site.planes + p) + pair % 16
                assert site.address(i) == (p, pair, row)
                order.append(i)
        by_plane.append(order)
    assert sorted(i for pages in by_plane for i in pages) == list(range(n))

    clock = last = cold = paired = sweeps = 0
    sweep = opening * site.groups

    def refresh(*, hold: bool = False) -> None:
        nonlocal last, clock, sweeps
        clock += sweep
        # A fixed sweep order gives the same interval for each wordline.
        assert clock - last <= BUDGET
        sweeps += 1
        if hold:
            start = clock - sweep
            clock += 32 * MS - sweep
            assert clock - start == 32 * MS
            clock += sweep
            sweeps += 1
        last = clock

    # Pick a representative physical tap and use opposite row parities for
    # checkerboard passes. Check the lookups on both traversal directions.
    cells = [-1] * n
    for alternate in (False, True, False, True):
        for pages in by_plane:
            for j in pages:
                cells[j] = ALL if alternate and site.address(j)[2] % 2 else 0
                clock += cold_ns
                cold += 1
            refresh()
            for phase in range(4):
                for j in pages if phase < 2 else reversed(pages):
                    # At 132 ns an entire plane of adjacent pairs no longer
                    # fits in one window. Reserve all the way through refresh.
                    if clock - last + cold_ns + paired_ns + sweep > BUDGET:
                        refresh()
                    expected = bool(phase % 2) ^ bool(alternate and site.address(j)[2] % 2)
                    assert cells[j] == (ALL if expected else 0)
                    clock += cold_ns
                    cold += 1
                    # The immediately following access inverts the very same
                    # page on all ports, with no intervening refresh.
                    cells[j] ^= ALL
                    clock += paired_ns
                    paired += 1
                refresh()
            for j in pages:
                assert cells[j] == (ALL if alternate and site.address(j)[2] % 2 else 0)
                clock += cold_ns
                cold += 1
            refresh()
    for polarity in (0, 0xFFFF_FFFF):
        for p, pages in enumerate(by_plane):
            for j in pages:
                _, pair, row = site.address(j)
                # Representative port 0, beat 0 and 64-bit slot 0.
                cells[j] = ((p << 25) | (row << 14) | (pair << 9)) ^ polarity
                cold += 1
                clock += cold_ns
            refresh(hold=p == site.planes - 1)
        assert len(set(cells)) == n
        for pages in by_plane:
            for j in pages:
                tag = cells[j] ^ polarity
                assert site.address(j) == (tag >> 25, (tag >> 9) & 31, (tag >> 14) & 2047)
                clock += cold_ns
                cold += 1
            refresh()

    for p in range(site.planes):
        for plane, j, masks in probes(site):
            if p != plane:
                continue
            for initial in (0, ALL):
                for mask in masks:
                    cells[j] = initial
                    cells[j] = (cells[j] & ~mask) | ((ALL ^ initial) & mask)
                    assert cells[j] == initial ^ mask
                    cold += 3
                    clock += 3 * cold_ns
        refresh()
    parts = timing.parts
    assert clock == timing.time - parts["load"] - parts["service"]
    assert cold + paired == timing.raw and paired == timing.row_hits
    return cold, paired, sweeps, clock


if __name__ == "__main__":
    print(
        "cold, immediate writes, sweeps, raw ns",
        replay(triangular_site(4, pitch=0.027), opening=132),
    )
    print("five-plane control", replay(triangular_site()))
