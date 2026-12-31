"""Independent page replay of the clean raw array stages at the quoted timings."""

from __future__ import annotations

from experiments.plane_balance.factory import ALL, BUDGET, MS, probes, program
from experiments.plane_balance.layout import Layout, triangular_site


def replay(site: Layout) -> tuple[int, int, int, int]:
    """One bit per port per stripe, abstract address tags, no DRAM physics."""
    timing = program(site).array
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
    sweep = 104 * site.groups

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
                clock += 204
                cold += 1
            refresh()
            for phase in range(4):
                for j in pages if phase < 2 else reversed(pages):
                    expected = bool(phase % 2) ^ bool(alternate and site.address(j)[2] % 2)
                    assert cells[j] == (ALL if expected else 0)
                    clock += 204
                    cold += 1
                    # The immediately following access inverts the very same
                    # page on all ports, with no intervening refresh.
                    cells[j] ^= ALL
                    clock += 140
                    paired += 1
                refresh()
            for j in pages:
                assert cells[j] == (ALL if alternate and site.address(j)[2] % 2 else 0)
                clock += 204
                cold += 1
            refresh()
    for polarity in (0, 0xFFFF_FFFF):
        for p, pages in enumerate(by_plane):
            for j in pages:
                _, pair, row = site.address(j)
                # Representative port 0, beat 0 and 64-bit slot 0.
                cells[j] = ((p << 25) | (row << 14) | (pair << 9)) ^ polarity
                cold += 1
                clock += 204
            refresh(hold=p == site.planes - 1)
        assert len(set(cells)) == n
        for pages in by_plane:
            for j in pages:
                tag = cells[j] ^ polarity
                assert site.address(j) == (tag >> 25, (tag >> 9) & 31, (tag >> 14) & 2047)
                clock += 204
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
                    clock += 3 * 204
        refresh()
    parts = timing.parts
    assert clock == timing.time - parts["load"] - parts["service"]
    assert cold + paired == timing.raw and paired == timing.row_hits
    return cold, paired, sweeps, clock


if __name__ == "__main__":
    print("cold, immediate writes, sweeps, raw ns", replay(triangular_site()))
