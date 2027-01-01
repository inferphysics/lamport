"""Factory time and marginal price for the grouped bank controller.

The opening and all terminal gaps are cold timing. Only the gap between
two reads in the same opening can be shortened. Count 64 raw ns per burst.
The reported durations are requirements, not measurements on DRAM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SITE = 3.120 * 5.040
WIDTH = 1036
PHYSICAL = 1056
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


def extra_links(rate: int = 512, setup: int = 1_000_000) -> int:
    """Extra raw walk, signature, setup per logical plane and map transfer.

    Pull 256 bytes for the alternate setting and read the same bytes back.
    Leave 512 additional bytes for status and another millisecond to restore
    the final setting. Run the normal test on that setting.
    """
    return RAW_LINK + 5 * setup + math.ceil(1536 * 1000 / rate)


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
    # The preceding calculations charge a full sweep on the final map.
    # At the other steering limit, rerun both raw link programs.
    link += extra_links(rate, setup)
    raw += RAW_LINK
    requests += 68
    total += WALK + ID
    interval = area * 6 / 50
    reserve = 14 * interval / 8 * max(1.0, transfer_ns / BASE)
    charge = interval + max(reserve, array * 1e-9) + max(0.108 * interval, link * 1e-9)
    return Result(requests, total, hits, raw, array, link, reserve, math.ceil(RATE * charge))


def price_options(
    read: int = 80, rate: int = 512, area: float = SITE, cold: bool = False
) -> dict[str, int]:
    """Cents. Compare no spare check, the shipped test and full repeats.

    Each repeat includes another logic slot and setup time. Do not assume
    any savings for reusing the test fixture or address templates.
    """
    r = budget(read=read, rate=rate, area=area, cold=cold)
    walk = extra_links(rate)
    interval = area * 6 / 50
    front = interval + max(r.floor_s, r.array_ns * 1e-9)
    links = max(0.108 * interval, r.link_ns * 1e-9)
    normal = front + links
    single = front + max(0.108 * interval, (r.link_ns - walk) * 1e-9)
    return {
        "one map": math.ceil(RATE * single),
        "two walks": math.ceil(RATE * normal),
        "two complete maps": math.ceil(RATE * 2 * single),
        "second corner": math.ceil(RATE * 2 * normal),
        "two maps and final": math.ceil(RATE * 3 * single),
    }


def energy(cold: bool = False, unmasked: bool = False) -> tuple[int, int, float, float]:
    """Row activations, port beats and two raw-traffic power sensitivities.

    Use the higher data-bit charge on every raw wire in both cases.
    Count even the active rows on useful transfers, which may duplicate
    array energy already in the bit figure. Not a limit on test power.
    """
    r = budget(cold=cold)
    rows = (r.requests + 2) * GROUPS * 512
    rows += (16 * PAGES + 2 * ID) * 512 + 2 * WALK * 32
    rows += (MARCH - r.hits) * (256 if unmasked else 128)
    beats = (MARCH * 8 + (16 * PAGES + 2 * ID) * 16 + 2 * WALK) * 32
    traffic = beats * PHYSICAL * 0.88 * 1.28 / 1000
    return (
        rows,
        beats,
        (traffic + rows * 1.8 * 1.28) / r.raw_ns,
        (traffic + rows * 6 * 1.28) / r.raw_ns,
    )


def card(cents: int, area: float = SITE) -> float:
    r = 148 / (math.sqrt(area) + 0.0125)
    sites = math.floor(math.pi * r * (r - math.sqrt(2)))
    good = 0.99 * 0.995 * (1 + area * 0.09 / 1000) ** -10
    good *= 0.969 * (1 + area * 0.09 / 1000) ** -10
    wafers = 8576 + 7962 + 1570
    return 8 * ((wafers / sites + cents / 100) / good + area * 0.025253)


def check() -> None:
    assert PAGES == 186368 and MARCH == 26091520
    assert 122880 * (120 + 8 * 100) // 8 + REFRESH == 15528960
    assert 65536 * 220 + REFRESH == 15815680
    assert RAW_LINK == 153398720
    for read, cold, rate in (
        (80, False, 512),
        (81, False, 512),
        (90, False, 512),
        (100, False, 512),
        (100, True, 512),
        (80, False, 20),
    ):
        r = budget(read=read, cold=cold, rate=rate)
        print(read, cold, rate, r, f"card {card(r.price):.6f}")
    for cold, unmasked in ((False, False), (False, True), (True, False)):
        print("cold", cold, "unmasked", unmasked, "energy inputs", energy(cold, unmasked))
    assert energy()[:2] == (4358619136, 8223145984)
    assert energy(True)[:2] == (8390131712, 8223145984)
    assert budget() == Result(
        400, 29603872, 22830080, 4122385280, 4099855168, 332194840, SITE * 6 / 50 * 14 / 8, 36
    )
    assert budget(read=100).raw_ns == 4396346240
    assert budget(cold=True).raw_ns == 7395939200
    assert budget(cold=True).requests == 586
    assert budget(cold=True).price == 55
    assert budget(read=81).price == 36 and budget(read=90).price == 37
    assert budget(read=100).price == 38
    assert budget(rate=20).price == 40
    for name, cents in price_options().items():
        print(name, cents, f"card {card(cents):.6f}")
    assert price_options()["two walks"] == budget().price
    assert price_options()["two complete maps"] == 70
    assert price_options()["second corner"] == 72
    assert price_options()["two maps and final"] == 105


if __name__ == "__main__":
    check()
