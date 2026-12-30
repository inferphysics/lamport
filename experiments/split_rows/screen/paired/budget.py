"""Factory time and marginal price for the grouped bank controller.

The opening and all terminal gaps are cold timing. Only the gap between
two reads in the same opening can be shortened. Count 64 raw ns per burst.
The reported durations are requirements, not measurements on DRAM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SITE = 4.476 * 4.064
WIDTH = 1036
PAGES = 32 * 976 * 6
MARCH = 14 * 2 * 5 * PAGES
WALK = 4 * 16 * 6 * WIDTH
ID = 6 * 4
GROUPS = 2 * 976 * 6
REFRESH = GROUPS * 100
BASE = 88 * PAGES * 200
RAW_LINK = (WALK + ID) * 200 + 102 * REFRESH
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
    requests += 4 * 6 + 16 * 6 + 6
    reads = 3 * hits // 5
    writes = hits - reads
    transfer_ns = (total - WALK - ID) * 200 - reads * (200 - read) - writes * 100
    raw = transfer_ns + (WALK + ID) * 200 + requests * REFRESH + 64_000_000
    # Control and field-path checks are unchanged. The test clock must
    # continue without stalls during each program. Rate in decimal MB/s.
    trips = 4 * 2 * 6 * (921 + 16)
    array = raw - RAW_LINK + trips * (2048 + control) + 6 * setup
    array += math.ceil((2 * 2**20 + 8192 + 64 * trips) * 1000 / rate)
    link = RAW_LINK + 6 * (1600 + setup) + math.ceil(6 * (2 * 2**20 + 512) * 1000 / rate)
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
    traffic = beats * WIDTH * 0.88 / 1000
    return (rows, beats, (traffic + rows * 1.8) / r.raw_ns, (traffic + rows * 6) / r.raw_ns)


def card(cents: int, area: float = SITE) -> float:
    r = 148 / (math.sqrt(area) + 0.0125)
    sites = math.floor(math.pi * r * (r - math.sqrt(2)))
    good = 0.99 * 0.995**6 * (1 + area * 0.09 / 1000) ** -10
    good *= 0.975 * (1 + area * 0.08 / 1000) ** -10
    return 8 * ((49952 / sites + cents / 100) / good + area * 0.025253)


def check() -> None:
    assert PAGES == 187392 and MARCH == 26234880
    assert 122880 * (100 + 8 * 100) // 8 + REFRESH == 14995200
    assert 65536 * 200 + REFRESH == 14278400
    assert RAW_LINK == 199032000
    for read, cold, rate in (
        (80, False, 512),
        (84, False, 512),
        (86, False, 512),
        (100, False, 512),
        (100, True, 512),
        (80, False, 20),
    ):
        r = budget(read=read, cold=cold, rate=rate)
        print(read, cold, rate, r, f"card {card(r.price):.6f}")
    for cold, unmasked in ((False, False), (False, True), (True, False)):
        print("cold", cold, "unmasked", unmasked, "energy inputs", energy(cold, unmasked))
    assert energy()[:2] == (4228313088, 8263987200)
    assert energy(True)[:2] == (8287973376, 8263987200)
    assert budget() == Result(
        375, 29631000, 22955520, 3858381760, 3947098608, 229623600, 3.81999744, 36
    )
    assert budget(read=100).raw_ns == 4133848000
    assert budget(cold=True).raw_ns == 6648414400
    assert budget(cold=True).requests == 562
    assert budget(cold=True).price == 52
    assert (
        budget(read=82).price == 37 and budget(read=94).price == 37 and budget(read=96).price == 38
    )
    assert budget(rate=20).price == 41


if __name__ == "__main__":
    check()
