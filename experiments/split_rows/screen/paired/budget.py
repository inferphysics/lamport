"""Factory time and marginal price for the grouped bank controller.

One opening per eight grouped transfers. All ending gaps are cold.
Send two beats on each 500 MHz tick. Limit any concurrent arithmetic
test to the grouped transfers, with guard time at each refresh.
The reported durations are requirements, not measurements on DRAM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SITE = 2.880 * 5.040
WIDTH = 1036
PHYSICAL = 1056
PAGES = 32 * 1456 * 4
MARCH = 14 * 2 * 5 * PAGES
WALK = 4 * 16 * 4 * WIDTH
ID = 4 * 4
GROUPS = 2 * 1456 * 4
REFRESH = GROUPS * 120
BASE = 88 * PAGES * 220
COLD = 120 + 32 + 36
RAW_LINK = (WALK + ID) * COLD + 68 * REFRESH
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
    window_ns: int
    concurrent_s: float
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
    read: int = 44,
    write: int = 56,
    overlap: float = 0.5,
    cold: bool = False,
    rate: int = 512,
    control: int = 4000,
    setup: int = 1_000_000,
    area: float = SITE,
) -> Result:
    if not (44 <= read <= 68 and 56 <= write <= 68 and 0 <= overlap <= 1):
        raise ValueError("Invalid internal gap or overlap")
    if min(control, setup) < 0 or min(rate, area) <= 0:
        raise ValueError("Invalid timing or site")
    # A split burst command touches eight ports. Each sweep has two
    # port groups and the selected column sets partition all addresses.
    hits = 0 if cold else MARCH // 8 * 7
    total = MARCH + (2 + 10 + 4) * PAGES + WALK + ID
    # Empty the pipeline between full-width and grouped march operations.
    requests = 2 * math.ceil(PAGES / 65536) + math.ceil(10 * PAGES / 65536)
    batches = math.ceil(MARCH / (65536 if cold else 122880))
    requests += batches
    requests += 4 * 4 + 16 * 4 + 4
    reads = 3 * hits // 5
    writes = hits - reads
    march_ns = MARCH * COLD - reads * (COLD - read) - writes * (COLD - write)
    transfer_ns = march_ns + 16 * PAGES * COLD
    raw = transfer_ns + (WALK + ID) * COLD + requests * REFRESH + 64_000_000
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
    # Exclude 1 us on either side of each interval. The last batch
    # also has many more than 2 us. No credit for the cold control.
    window = 0 if cold else march_ns - 2000 * batches
    shared = min(interval * overlap, window * 1e-9)
    charge = interval - shared + max(reserve, array * 1e-9) + max(0.108 * interval, link * 1e-9)
    return Result(
        requests, total, hits, raw, array, link, reserve, window, shared, math.ceil(RATE * charge)
    )


def price_options(
    read: int = 44,
    rate: int = 512,
    area: float = SITE,
    cold: bool = False,
    *,
    write: int = 56,
    overlap: float = 0.5,
) -> dict[str, int]:
    """Cents. Compare no spare check, the shipped test and full repeats.

    Each repeat includes another logic slot and setup time. Do not assume
    any savings for reusing the test fixture or address templates.
    """
    r = budget(read=read, rate=rate, area=area, cold=cold, write=write, overlap=overlap)
    walk = extra_links(rate)
    interval = area * 6 / 50
    front = interval - r.concurrent_s + max(r.floor_s, r.array_ns * 1e-9)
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
    wafers = 8576 + 7512 + 1570
    return 8 * ((wafers / sites + cents / 100) / good + area * 0.025253)


def check() -> None:
    assert PAGES == 186368 and MARCH == 26091520
    assert 122880 * (120 + 8 * 68) // 8 + REFRESH == 11596800
    assert 65536 * COLD + REFRESH == 13718528
    assert RAW_LINK == 144911296
    for kw in (
        {},
        {"overlap": 0},
        {"overlap": 0.3},
        {"read": 54},
        {"read": 68, "write": 68},
        {"cold": True},
        {"rate": 20},
    ):
        r = budget(**kw)
        print(kw, r, f"card {card(r.price):.6f}")
    for cold, unmasked in ((False, False), (False, True), (True, False)):
        print("cold", cold, "unmasked", unmasked, "energy inputs", energy(cold, unmasked))
    assert energy()[:2] == (4358619136, 8223145984)
    assert energy(True)[:2] == (8390131712, 8223145984)
    assert budget() == Result(
        400,
        29603872,
        22830080,
        3010684800,
        3005129536,
        315219992,
        SITE * 6 / 50 * 14 / 8,
        1726832624,
        SITE * 6 / 100,
        24,
    )
    assert budget(read=68, write=68).raw_ns == 3449022336
    assert budget(cold=True).raw_ns == 6448615296
    assert budget(cold=True).requests == 586
    assert budget(cold=True).price == 48 and budget(cold=True).concurrent_s == 0
    assert budget(read=54).price == 25 and budget(read=68, write=68).price == 27
    assert budget(overlap=0).price == 29 and budget(overlap=0.3).price == 26
    assert budget(rate=20).price == 28
    for name, cents in price_options().items():
        print(name, cents, f"card {card(cents):.6f}")
    assert price_options()["two walks"] == budget().price
    assert price_options()["two complete maps"] == 47
    assert price_options()["second corner"] == 48
    assert price_options()["two maps and final"] == 70


if __name__ == "__main__":
    check()
