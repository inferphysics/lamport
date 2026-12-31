"""Physical row selection under a shared ACT command for four aligned ports."""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple

from experiments.plane_balance.layout import Layout


class Landing(NamedTuple):
    mat: int
    sensor: int


def landing(site: Layout, port: int, code: int, odd: int) -> Landing:
    """One half of a mat row, in the vertical slice of four ports.

    Even bitlines connect to the strip before a physical mat and odd ones
    to the strip after it. At code zero the two halves wrap to opposite
    boundaries. Adjacent ports can therefore share one physical wordline.
    """
    if port not in range(4) or code not in range(64) or odd not in (0, 1):
        raise ValueError("invalid half-row")
    base = port * 64 + port // (4 // site.domains)
    mat = base + (64 if code == 0 and not odd else code)
    sensor = port * 64 + ((code - 1 + odd) % 64)
    return Landing(mat, sensor)


def check_seams(site: Layout) -> tuple[int, int, int]:
    """Prove half-row ownership and validate every lockstep activation type.

    Use a distinct tag per half-row. Tags on the inactive side of a masked
    write must survive. A physical ACT senses and restores *both* attached
    halves, including when one of their logical ports is masked.
    """
    owners: dict[tuple[int, int], tuple[int, int]] = {}
    attached: dict[int, set[int]] = defaultdict(set)
    for port in range(4):
        for code in range(64):
            for odd in range(2):
                mat, sensor = landing(site, port, code, odd)
                assert 0 <= mat < site.vertical and sensor // 64 == port
                assert (mat, odd) not in owners
                owners[mat, odd] = (port, code)
                attached[mat].add(sensor)
    assert len(owners) == 512
    assert sum(len(v) == 1 for v in attached.values()) == 2 * site.domains
    assert len(attached) == site.vertical
    # All four combinations of bank half and upper/lower wordline block.
    writes = 0
    for phase in range(4):
        requested: dict[int, tuple[int, int]] = {}
        active = set()
        for port in range(4):
            for code in range(phase, 64, 4):
                for odd in range(2):
                    mat, sensor = landing(site, port, code, odd)
                    assert sensor not in requested
                    requested[sensor] = (mat, odd)
                    active.add(mat)
        # One side of each affected sense strip is driven. The reference
        # on the other side stays inactive, including beside a shared seam.
        actual = [sense for mat in active for sense in attached[mat]]
        assert len(actual) == len(set(actual)) == 128
        assert set(actual) == set(requested)
        for mask in range(16):
            state = {key: -1 for key in owners}
            for sensor, key in requested.items():
                if mask & (1 << (sensor // 64)):
                    state[key] = sensor
                    writes += 1
            for (mat, odd), (port, code) in owners.items():
                value = state[mat, odd]
                if code % 4 == phase and mask & (1 << port):
                    assert value == landing(site, port, code, odd).sensor
                else:
                    assert value == -1
    return len(owners), site.vertical, writes
