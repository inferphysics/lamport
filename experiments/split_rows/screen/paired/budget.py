"""Factory time and marginal price for the grouped bank controller.

The opening and all terminal gaps are cold timing. Only the gap between
two reads in the same opening can be shortened. Count 64 raw ns per burst.
The reported durations are requirements, not measurements on DRAM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SITE = 3.072 * 4.848
WIDTH = 1036
PAGES = 32 * 1456 * 4
MARCH = 14 * 2 * 5 * PAGES
WALK = 4 * 16 * 4 * WIDTH
ID = 4 * 4
GROUPS = 2 * 1456 * 4
REFRESH = GROUPS * 120
BASE = 88 * PAGES * 220
RAW_LINK = (WALK + ID) * 220 + 68 * REFRESH
RATE = 3.82 * 321.943 / 218.056


@dataclass(frozen=True)
class Result:
    requests: int
    total: int
    hits: int
    raw_ns: int
    array_ns: int
    link_ns: int
    floor_s: float
    price: int


def budget(
    *,
    read: int = 80,
    cold: bool = False,
    rate: int = 512,
    control: int = 4000,
    setup: int = 1_000_000,
    area: float = SITE,
) -> Result:
    if not 64 <= read <= 100 or min(control, setup) < 0 or min(rate, area) <= 0:
        raise ValueError("Invalid timing or site")
    # A split burst command touches eight ports. Each sweep has two
    # port groups and the selected column sets partition all addresses.
    hits = 0 if cold else MARCH // 8 * 7
    total = MARCH + (2 + 10 + 4) * PAGES + WALK + ID
    # Empty the pipeline between full-width and grouped march operations.
    requests = 2 * math.ceil(PAGES / 65536) + math.ceil(10 * PAGES / 65536)
    requests += math.ceil(MARCH / (65536 if cold else 122880))
    requests += 4 * 4 + 16 * 4 + 4
    reads = 3 * hits // 5
    writes = hits - reads
    transfer_ns = (total - WALK - ID) * 220 - reads * (220 - read) - writes * 120
    raw = transfer_ns + (WALK + ID) * 220 + requests * REFRESH + 64_000_000
    # Control and field-path checks are unchanged. The test clock must
    # continue without stalls during each program. Rate in decimal MB/s.
    trips = 4 * 2 * 4 * (1382 + 16)
    array = raw - RAW_LINK + trips * (2048 + control) + 4 * setup
    array += math.ceil((2 * 2**20 + 8192 + 64 * trips) * 1000 / rate)
    link = RAW_LINK + 4 * (1600 + setup) + math.ceil(4 * (2 * 2**20 + 512) * 1000 / rate)
    interval = area * 6 / 50
    reserve = 14 * interval / 8 * max(1.0, transfer_ns / BASE)
    charge = interval + max(reserve, array * 1e-9) + max(0.108 * interval, link * 1e-9)
    return Result(requests, total, hits, raw, array, link, reserve, math.ceil(RATE * charge))


def energy(cold: bool = False, unmasked: bool = False) -> tuple[int, int, float, float]:
    """Row activations, port beats and two raw-traffic power sensitivities.

    Use the higher data-bit charge on every raw wire in both cases.
    Count even the active rows on useful transfers, which may duplicate
    array energy already in the bit figure. Not a limit on test power.
    """
    r = budget(cold=cold)
    rows = (r.requests + 2) * GROUPS * 512
    rows += (16 * PAGES + ID) * 512 + WALK * 32
    rows += (MARCH - r.hits) * (256 if unmasked else 128)
    beats = (MARCH * 8 + (16 * PAGES + ID) * 16 + WALK) * 32
    traffic = beats * WIDTH * 0.88 * 1.28 / 1000
    return (
        rows,
        beats,
        (traffic + rows * 1.8 * 1.28) / r.raw_ns,
        (traffic + rows * 6 * 1.28) / r.raw_ns,
    )


def card(cents: int, area: float = SITE) -> float:
    r = 148 / (math.sqrt(area) + 0.0125)
    sites = math.floor(math.pi * r * (r - math.sqrt(2)))
    good = 0.99 * 0.995**4 * (1 + area * 0.09 / 1000) ** -10
    good *= 0.969 * (1 + area * 0.09 / 1000) ** -10
    wafers = 8576 + 4 * (4777.2 + 1285)
    return 8 * ((wafers / sites + cents / 100) / good + area * 0.025253)


def check() -> None:
    assert PAGES == 186368 and MARCH == 26091520
    assert 122880 * (120 + 8 * 100) // 8 + REFRESH == 15528960
    assert 65536 * 220 + REFRESH == 15815680
    assert RAW_LINK == 153398720
    for read, cold, rate in (
        (80, False, 512),
        (89, False, 512),
        (90, False, 512),
        (100, False, 512),
        (100, True, 512),
        (80, False, 20),
    ):
        r = budget(read=read, cold=cold, rate=rate)
        print(read, cold, rate, r, f"card {card(r.price):.6f}")
    for cold, unmasked in ((False, False), (False, True), (True, False)):
        print("cold", cold, "unmasked", unmasked, "energy inputs", energy(cold, unmasked))
    assert energy()[:2] == (3944587264, 8214650880)
    assert energy(True)[:2] == (7976099840, 8214650880)
    assert budget() == Result(
        332, 29338640, 22830080, 3968986560, 4099855168, 173793120, SITE * 6 / 50 * 14 / 8, 35
    )
    assert budget(read=100).raw_ns == 4242947520
    assert budget(cold=True).raw_ns == 7242540480
    assert budget(cold=True).requests == 518
    assert budget(cold=True).price == 53
    assert (
        budget(read=89).price == 35 and budget(read=90).price == 36 and budget(read=96).price == 36
    )
    assert budget(read=100).price == 36
    assert budget(rate=20).price == 38


if __name__ == "__main__":
    check()
