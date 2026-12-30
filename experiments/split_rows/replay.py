"""Fit, address and replay the eight-stack card. All schedule times are in ns."""

from __future__ import annotations

import json
import math
import runpy
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCREEN = runpy.run_path(str(HERE / "screen/screen.py"))
PRICES = ROOT / "silicon/etched-rows.yaml"
MACHINE = HERE / "machine.yaml"
PORTS, PLANES, PAIRS, ROWS = 16, 6, 32, 976
PAGE, LAYERS, BATCH, D = 4096, 80, 32, 8192
PAGES = PORTS * PLANES * PAIRS * ROWS
LIMIT = PAGES * 95 // 100
QKV, OUT, GATE, DOWN = (8192, 1280), (1024, 8192), (8192, 7168), (3584, 8192)
HEAD = (D, 16064)
DENSE = (QKV, OUT, GATE, DOWN)
KV = BATCH * 2 * 4096 * 128 // PAGE
WEIGHTS = sum(k * n // PAGE for k, n in DENSE)
STRIPES = 1 + math.ceil((WEIGHTS + KV) / PORTS)
TABLE = math.prod(HEAD) // PAGE
STRIDE = math.ceil(STRIPES / 16) * 16
HEAD_AT = STRIDE * LAYERS
INPUT_AT = HEAD_AT + math.ceil(TABLE / PORTS)
META_AT = INPUT_AT + math.ceil(TABLE / PORTS)
END_AT = META_AT + 2
PANELS, SLICES, GROUPS = 14, 3, 16
DX, DY = 4.476, 4.064
SIDE = math.sqrt(DX * DY)  # Lamport uses the square root of die area.
PRIOR = math.sqrt(4.848 * 3.768)  # #455 at 5706156a
PEER = math.sqrt(4.388 * 4.349856)  # #474 at 8b05b3e4

# Consecutive 16-pair groups touch different planes, including at wraparound.


def locate(page: int) -> tuple[int, int, int, int]:
    """Return port, plane, lower bank and row. The other bank is 32 higher."""
    if not 0 <= page < PAGES:
        raise ValueError(page)
    stripe, port = divmod(page, PORTS)
    band, low = divmod(stripe, 16)
    row, half = divmod(band, PLANES * 2)
    plane = half % PLANES
    pair = low + 16 * (half // PLANES)
    return port, plane, pair, row


def inverse(port: int, plane: int, bank: int, row: int) -> int:
    if not (
        0 <= port < PORTS and 0 <= plane < PLANES and 0 <= bank < 2 * PAIRS and 0 <= row < ROWS
    ):
        raise ValueError((port, plane, bank, row))
    pair = bank % PAIRS
    band = row * (2 * PLANES) + plane + PLANES * (pair // 16)
    return (band * 16 + pair % 16) * PORTS + port


def walk() -> None:
    """Decode and re-encode every address using both banks."""
    for base in range(0, PAGES, PORTS):
        for address in range(base, base + PORTS):
            port, plane, bank, row = locate(address)
            assert address == inverse(port, plane, bank, row)
            assert address == inverse(port, plane, bank + PAIRS, row)


def tail(layer: int, request: int, offset: int) -> int:
    """One 4 KiB page takes 16 positions from one request with one local head each for K and V."""
    if not (0 <= layer < LAYERS and 0 <= request < BATCH and 0 <= offset < 80):
        raise ValueError((layer, request, offset))
    return (layer * STRIDE + STRIPES) * PORTS + offset // 16 * BATCH + request


def scratch(groups: int = GROUPS, panels: int = PANELS, ports: int = PORTS) -> tuple[int, int, int]:
    """Per phase, count whole 4 KiB pages. Include the current KV in SRAM."""
    # Single-page queue slots, residual, two 64 KiB peer chunks, metadata.
    common = groups * ports + 128 + 32 + 2 * ports + 32  # 128 KiB control store
    tiles = 2 * math.ceil(BATCH * 64 * panels * 4 / PAGE)
    # Dense: normalized input, partial output, SiLU input and double FP32 tiles.
    dense = 128 + 128 + 56 + tiles + 2  # Keep fresh K/V until the append.
    # Q, normalized input, numerator, stats, double QK, P and PV, new KV, output.
    attention = 16 + 128 + 32 + 4 + 16 + 8 + 16 + 2 + 16
    # Gather one local stripe from each rank. Consume then recycle before next wave.
    head = 128 + tiles + 8 * panels
    return common + dense, common + attention, common + head


def screen_seconds(side: float, planes: int, *, interface: float = 1) -> float:
    """Serial budget, retaining a separate test interval for every bond."""
    return (1 + planes * (1 + interface)) * side**2 * 6 / 50


def fee(side: float, planes: int, *, interface: float = 1) -> float:
    return (
        math.ceil(screen_seconds(side, planes, interface=interface) * 3.82 * 321.943 / 218.056)
        / 100
    )


def grouped_fee(side: float = SIDE, planes: int = PLANES, *, width: int = 8) -> float:
    """Test with independent arrays and a minimum time for all scheduled commands."""
    if planes == 6:
        # The full-rate screen does not scale with raw March parallelism.
        return SCREEN["extended_budget"](width, area=side**2)[2] / 100
    serial = {5: 0.012, 7: 0.018}.get(planes, 0.01)
    seconds = (1 + 2 * planes / width + planes * serial) * side**2 * 6 / 50
    return math.ceil(seconds * 3.82 * 321.943 / 218.056) / 100


def probe_budget(ports: int, pairs: int, planes: int, rows: int) -> tuple[int, int]:
    """Integer ns. March with two backgrounds and a link check at one boundary."""

    # Pay a cold open for every full-page read/write. Refresh at least every 15 ms.
    def elapsed(count: int) -> int:
        visits = 2 * planes * rows
        commands = 15_000_000 // 164
        return count * 164 + math.ceil(count / commands) * visits * 100

    march = elapsed(ports * pairs * rows * 20)
    walking = elapsed(ports * 1036 * 2 * 2)
    return march, walking


def card(
    side: float = SIDE,
    devices: int = 8,
    planes: int = PLANES,
    *,
    test: float | None = None,
    wafer: float = 5992,
    logic: float = 9500,
    bond: float = 0.995,
    edge: float = 3,
    street: float = 0.08,
    independent: bool = False,
) -> float:
    """Recompute a whole card independently of the engine for a fixed geometry."""
    area = side**2
    r = (150 - edge) / (side + street)
    sites = math.floor(math.pi * r * (r - math.sqrt(2)))
    gpu = (1 + area * 0.09 / 1000) ** -10
    memory = 0.975 * (1 + area * 0.08 / 1000) ** -10
    good = gpu * memory ** (planes if independent else 1) * bond**planes * 0.99
    cost = (logic + planes * (wafer + 1000)) / sites
    price = fee(side, planes) if test is None else test
    return devices * ((cost + price) / good + area * 0.025253)


def etched(
    side: float = SIDE,
    *,
    test: float | None = None,
    wafer: float = 5992,
    logic: float = 8000,
    bond: float = 0.995,
    street: float = 0.0125,
    edge: float = 2,
    independent: bool = False,
    extra: float = 0,
    loss: float = 0,
) -> float:
    """Selected process. Extra USD per wafer set, fractional loss on finished stacks."""
    if not 0 <= loss < 1:
        raise ValueError("invalid extra loss")
    base = card(
        side,
        test=grouped_fee(side) if test is None else test,
        logic=logic + extra,
        wafer=wafer,
        street=street,
        edge=edge,
        bond=bond,
        independent=independent,
    )
    package = 8 * side**2 * 0.025253
    return (base - package) / (1 - loss) + package


def headroom(other: float, loss: float = 0) -> tuple[float, float]:
    """Break-even extra wafer-set USD at this loss and extra loss at zero surcharge."""
    package = 8 * SIDE**2 * 0.025253
    cost = etched()
    room = (other - package) * (1 - loss) - (cost - package)
    return room / (etched(extra=1) - cost), (other - cost) / (other - package)


def shared(cost: float, side: float = SIDE) -> float:
    """Replace the per-device package allocation with a discard-on-failure substrate."""
    area = 8 * side**2
    stacks = (cost - area * 0.025253) * 0.99
    return (stacks + area * (4 * 0.005 * 2 + 0.005)) / 0.99**8


def comparison(
    bond: float = 0.995,
    *,
    independent: bool = False,
    logic: float = 8000,
    wafer: float = 5992,
) -> list[tuple[str, float, float, float]]:
    """Use the same rates on all three geometries. Keep each tester convention."""
    rows = []
    for planes, side, edge, street in [
        (6, SIDE, 2.0, 0.0125),
        (7, PRIOR, 2.0, 0.0125),
        (7, PEER, 2.0, 0.0125),
    ]:
        full = fee(side, planes)
        tests = (
            0.0,
            grouped_fee(side, planes, width=16),
            grouped_fee(side, planes),
            grouped_fee(side, planes, width=4),
            fee(side, planes, interface={5: 0.012, 6: 0.018, 7: 0.018}.get(planes, 0.01)),
            full,
            2 * full,
            10.0,
        )
        rows.append(
            [
                card(
                    side,
                    planes=planes,
                    edge=edge,
                    street=street,
                    test=t,
                    bond=bond,
                    independent=independent,
                    logic=logic,
                    wafer=wafer,
                )
                for t in tests
            ]
        )
    names = (
        "before test",
        "all ports",
        "eight ports",
        "four ports",
        "short",
        "full",
        "full twice",
        "flat $10",
    )
    return [
        (title, a, b, c) for title, (a, b, c) in zip(names, zip(*rows, strict=True), strict=True)
    ]


def stack_count(m: dict[str, Any], devices: int) -> tuple[float, float, float]:
    """Ideal local sharing. Merge active rectangles and keep one 24 µm outer rim."""
    if devices not in (8, 4, 2):
        raise ValueError(devices)
    replicas = 8 // devices
    width = (DX - 0.048) * min(replicas, 2) + 0.048
    height = (DY - 0.048) * max(replicas // 2, 1) + 0.048
    side = math.sqrt(width * height)
    # Keep 172.8 GB/s per ring edge and count no savings in control or scratch.
    for key, value in (
        ("level.card.devices", devices),
        ("tier.sram.capacity_bytes", 15 * 2**18 * replicas),
        ("tier.sram.read_bytes_per_s", 8192e9 * replicas),
        ("tier.stacked_dram.capacity_bytes", PAGES * PAGE * replicas),
        ("tier.stacked_dram.read_bytes_per_s", 1600e9 * replicas),
        ("peak.fp8", PANELS * 8192e9 * replicas),
    ):
        m = sizing.vary(m, key, value)
    result = step(m)
    assert result["capacity_used"]["host"] == 0
    price = card(side, devices, test=0.0, logic=8000, street=0.0125, edge=2.0)
    return width * height, price, 1000 * result["tpot"]


def prices() -> None:
    _, current, previous, peer = comparison()[2]
    print("eight ports each", current, previous, peer)
    print("#474 at sixteen ports", comparison()[1][3])
    for bond in (0.95, 0.97, 0.98, 0.99, 0.995, 1.0):
        _, new, old, _ = comparison(bond)[2]
        print(
            "max extra USD vs prior, #474",
            bond,
            old - new,
            comparison(bond)[1][3] - new,
        )
    package = 8 * SIDE**2 * 0.025253
    sites = math.floor(math.pi * (148 / (SIDE + 0.0125)) * (148 / (SIDE + 0.0125) - math.sqrt(2)))
    print(
        "perfect card yield",
        8 * ((8000 + PLANES * (5992 + 1000)) / sites + grouped_fee()) + package,
    )
    for other in (previous, peer, comparison()[1][3]):
        print("headroom", other, headroom(other), "at 1%", headroom(other, 0.01)[0])
    print("order-dependent breakdown, remove plane, grow site, reprice test")
    print(
        card(PRIOR, test=0.36, logic=8000, edge=2, street=0.0125),
        etched(test=0.36),
        current,
    )
    for rate in (0.0, 0.05, 0.10, 0.15, 0.20):
        print(
            "premium, cost without and with 1% extra loss",
            rate,
            *(etched(wafer=5992 * (1 + rate), loss=loss) for loss in (0, 0.01)),
        )
    for edge in (2, 2.25, 3, 5):
        print("edge", edge, [etched(edge=edge, street=s) for s in (0.0125, 0.015, 0.020, 0.080)])
    print("extra USD 500, 1% loss", etched(extra=500, loss=0.01))
    print("shared substrate", shared(current), shared(previous, PRIOR), shared(peer, PEER))
    for scenario in (False, True):
        for i in (1, 2):
            print("independent", scenario, comparison(independent=scenario)[i])
    print("rerun one full screen on every stack", etched(test=2 * grouped_fee()))
    print("test prices", [grouped_fee(width=n) for n in (16, 8, 4)], fee(SIDE, PLANES))
    for w, ext, speed, ns in (
        (16, False, 512, 200),
        (8, False, 512, 200),
        (8, True, 512, 200),
        (4, False, 512, 200),
        (8, False, 256, 200),
        (8, False, 20, 200),
        (8, True, 20, 200),
        (8, False, 512, 216),
        (8, True, 512, 216),
    ):
        ar, io, cents = SCREEN["extended_budget"](w, ns, extended=ext, rate=speed, area=SIDE**2)
        print("test", w, ext, speed, ns, ar, io, cents, etched(test=cents / 100))
    print("N7 quote", comparison(logic=9500)[2])
    for price in (4988, 5239, 5490, 5992, 6992):
        row = comparison(wafer=price)
        print("DRAM wafer, selected test widths", price, row[2][1], row[2][2], row[1][3])
    # Fixed blocks retained, other areas extrapolated at constant aspect ratio.
    for extra in (0.20, 0.46, 0.625, 0.8, 1.085, 2.9446476928, 4.375):
        print("mm2 added", extra, area_control(extra=extra))
    for ctrl in (0.35, 0.50):
        print("SRAM mm2/MB", ctrl, area_control(ctrl=ctrl))


def area_control(*, extra: float = 0, ctrl: float = 0.274) -> tuple[float, float]:
    """Increase the active area. Keep the old non-core area and interface budgets."""
    width, height = DX - 0.048, DY - 0.048
    # Include all 15 panels and the steering blocks in the stress case.
    occupied = 17.75386944768
    need = occupied + extra + (ctrl - 0.274) * 3.75 * 2**20 * 1e-6
    factor = max(1.0, math.sqrt(need / (width * height)))
    area = (factor * width + 0.048) * (factor * height + 0.048)
    return area, etched(math.sqrt(area))


def sites_in_disk(
    side_um: int, edge_um: int, street_um: float = 80, *, cross: bool, height_um: int | None = None
) -> int:
    """Fit full rectangular sites including half the street on each side.

    Place either a die center or the crossing of two streets at wafer center.
    Test every corner with integer squared distances. No partial sites.
    """
    radius = (150_000 - edge_um) * 1000
    pitch = int(1000 * (side_um + street_um))
    if pitch != 1000 * (side_um + street_um):
        raise ValueError("pitch must be whole nm")
    if pitch <= 0 or side_um <= 0 or street_um < 0 or not 0 <= edge_um <= 150_000:
        raise ValueError("invalid geometry")

    def far(dim: int) -> list[int]:
        if dim <= 0:
            raise ValueError("invalid die dimension")
        step = pitch + (dim - side_um) * 1000
        stop = radius // step + 2
        return [(abs(2 * i + int(cross)) + 1) * step for i in range(-stop, stop + 1)]

    xs, ys = far(side_um), far(side_um if height_um is None else height_um)
    return sum(x * x + y * y <= (2 * radius) ** 2 for x in xs for y in ys)


def footprint(
    density: float = 0.59,
    fraction: float = 0.83,
    pitch: int = 2,
    groups: int = 307,
    rim: int = 24,
    rows: int = ROWS,
) -> int:
    """Earlier square bank model, for comparison with the mat count in layout.py."""
    area = rows * 2048 * 8 * fraction * 1e6 / (density * 2**30)
    for side in range(512, 4097):
        per_row = (side // pitch - 2) // 14
        if per_row < 1:
            continue
        strip = pitch * (math.ceil(groups / per_row) + 2)
        if 2 * strip <= side and side * (side - strip) / 64 >= area:
            return 2 * rim + 4 * side
    raise ValueError("no port fits")


def step(m: dict[str, Any], context: int = 4096, packed: bool = False) -> dict[str, Any]:
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    cm = _core.CostModel.from_machine_json(model, json.dumps(m))
    state = json.dumps({"contexts": [float(context)] * 32})
    formats = {"weight_format": "fp8", "kv_format": "fp8", "compute_format": "fp8"}
    if packed:
        plan = dict(formats, tp=8, default_placement={"stacked_dram": 1.0})
        result = json.loads(cm.step(json.dumps(plan), state))
    else:
        raw = cm.search(json.dumps(formats), state, m["device_count"], [1], "engine")
        best = json.loads(raw)["best"]
        if best is None:
            raise ValueError("no feasible plan")
        result = best["step"]
    assert result["feasible"] and result["realisable_engine"]
    return dict(result)


@dataclass(frozen=True)
class Config:
    panels: int = PANELS
    slices: int = SLICES
    groups: int = GROUPS
    gap: int = 100
    overlap: int = 0
    burst: int = 32
    clock: float = 2.0
    tick: int = 192
    local: int = 4096
    norm: int = 128
    score_ops: int = 8
    limit: float = 1.0
    interleave: bool = True
    rotation: int = 2
    frequent: bool = False
    each_ns: int = 100
    self_token: bool = True
    reread: bool = False
    delay: int = 16
    receive: int = 24
    encode: int = 8
    hop: int = 75
    ports: int = PORTS
    rows: int = ROWS

    @property
    def stripes(self) -> int:
        return 1 + math.ceil((WEIGHTS + KV) / self.ports)

    @property
    def link(self) -> float:
        return 57.6 * self.slices

    @property
    def exchange(self) -> int:
        return 14 * (self.hop + math.ceil(BATCH * D * 2 / 8 / self.link)) + 96

    @property
    def refreshes(self) -> int:
        # Two barriers per layer. The alternate image covers this die in 122 layers.
        layers = min(122, LAYERS * self.rotation) if self.frequent else LAYERS * self.rotation
        return math.ceil(PLANES * self.rows / layers)

    @property
    def refresh_time(self) -> int:
        return max(self.each_ns, self.gap) * self.refreshes

    @property
    def bandwidth(self) -> float:
        # One activation and 16 page reads per 64 KiB group.
        period = 16 * self.burst + self.gap - min(self.overlap, self.gap)
        return min(100 * self.ports, self.ports * PAGE * 16 / period)

    @property
    def interval(self) -> int:
        # One vector unit for scores, one at half rate for merges and scalar work.
        return max(
            self.tick,
            2 * math.ceil(128 / self.clock),
            self.delay + math.ceil((128 + 70 + 7 + 4) / self.clock) + 32 + 16,
            math.ceil(8192 * self.score_ops / 480) + 48,
            math.ceil(16384 / 128) + 39 + math.ceil(64 * BATCH / 130),
            math.ceil(128 * 3072 / self.local) + 48,
        )


def wave_sizes(shape: tuple[int, int], panels: int) -> list[int]:
    pair = 2 if shape == GATE else 1
    units = shape[1] // (64 * pair)
    waves = math.ceil(units / (panels // pair))
    return [pair * (units // waves + int(i < units % waves)) for i in range(waves)]


def attention_order(added: bool) -> list[tuple[int | None, int | None]]:
    """QK at tick j, PV at j+2. One full tick for the last merge. Optional on-chip K and V."""
    packets = 128 + 4 * int(added)
    return [
        (
            tick if tick < packets else None,
            tick - 2 if 2 <= tick < packets + 2 else None,
        )
        for tick in range(packets + 3)
    ]


class Stream:
    """Compile the FIFO trace. Issue data to fixed banks. Stall the writer on a read conflict."""

    def __init__(self, start: int, cfg: Config) -> None:
        self.first = start
        self.c = cfg
        if cfg.groups < 4 or not 0 <= cfg.overlap <= min(cfg.gap, cfg.burst):
            raise ValueError("invalid bank count or lookahead")
        self.clock = self.cursor = self.bus = self.stalls = 0
        # Per stripe, the start of the data burst, credit return and read intervals.
        self.fill: list[int] = []
        self.free: list[int] = []
        self.restarts: dict[int, int] = {}
        self.events: list[tuple[int, int, int, int]] = []
        self.edges: list[int] = []

    def fetch(self) -> None:
        c = self.c
        k = len(self.fill)
        place = (self.first + k) % PAIRS
        cold = k == 0 or k in self.restarts or place in (0, 16)
        gap = c.gap if cold else 0
        early = min(gap, c.overlap) if k and k not in self.restarts else 0
        prior = k - c.groups
        credit = 0 if prior < 0 else self.free[prior]
        assert credit >= 0
        start = max(self.bus - early, credit) + gap
        # At the FIFO, begin fills on even ticks and reads on odd ticks.
        # Beat parity then separates the two streams in single-port memories.
        start += (-start - c.receive) % 2
        self.stalls += max(0, credit - (self.bus - early))
        self.fill.append(start)
        self.free.append(-1)
        self.bus = start + c.burst

    def issue(self, pages: int, duration: int) -> None:
        c = self.c
        end = self.cursor + pages
        first, last = self.cursor // c.ports, (end - 1) // c.ports
        assert last - first < c.groups
        while len(self.fill) <= last:
            self.fetch()
        # Wait for the last credit crossing, SRAM and the steering network.
        t = max(self.clock, self.bus + c.receive + 2 + c.delay)
        t += 1 - (t - c.delay) % 2
        self.clock = t + duration
        self.events.append((self.cursor, end, t - c.delay, self.clock - c.delay))
        for j in range(first, last + 1):
            if (j + 1) * c.ports <= end:
                self.free[j] = self.clock + 2
        self.cursor = end

    def dense(self, shape: tuple[int, int]) -> None:
        c = self.c
        for i, active in enumerate(wave_sizes(shape, c.panels)):
            if shape == HEAD and i:
                # Keep any unread suffix. End all prior bursts and reopen after
                # the wave's gather. Gather time is serialized in replay().
                self.restarts[len(self.fill)] = self.bus = self.clock
            for _ in range(shape[0] // 64):
                self.issue(active, math.ceil(64 / (c.limit * c.clock)))
            self.clock += math.ceil((94 + 7 + 4) / c.clock) + c.delay + 32 + 16
        self.edges.append(self.clock)

    def attention(self) -> None:
        c = self.c
        for pair in attention_order(c.self_token):
            ns = math.ceil(128 / c.clock)
            # Read one 32-page operand per half. Start PV and its merge one half later.
            for operand in pair:
                if operand is not None and operand < 128:
                    self.issue(32, ns)
                else:
                    self.clock += ns
            self.clock += c.interval - 2 * ns
        self.clock += math.ceil(128 / c.clock)  # final merge has the same offset
        self.clock += math.ceil(BATCH * 1024 * 6 / (c.local - 16)) + 144
        self.edges.append(self.clock)

    def layer(self) -> int:
        c = self.c
        self.issue(c.ports, 64)
        self.clock += c.norm
        self.dense(QKV)
        self.clock += 215
        self.clock += 1 - (self.clock - c.delay) % 2
        self.attention()
        self.dense(OUT)
        self.clock += 140
        if c.interleave:
            self.restarts[len(self.fill)] = self.bus = self.clock + c.refresh_time
        self.clock += c.exchange + c.norm  # residual and second norm before gate/up
        self.dense(GATE)
        self.clock += 215
        self.dense(DOWN)
        self.clock += 140
        assert self.cursor == WEIGHTS + KV + c.ports
        assert len(self.fill) == c.stripes
        return self.clock - c.exchange


@lru_cache(maxsize=1024)
def service(phase: int, cfg: Config) -> tuple[int, int]:
    s = Stream(phase, cfg)
    return s.layer(), s.stalls


def simulated(m: dict[str, Any], c: Config) -> dict[str, Any]:
    d = sizing.vary(m, "peak.fp8", c.panels * 4096 * c.clock * 1e9)
    d = sizing.vary(d, "tier.stacked_dram.read_bytes_per_s", c.bandwidth * 1e9)
    d = sizing.vary(d, "level.card.bytes_per_s", c.link * 1e9)
    d = sizing.vary(d, "tier.stacked_dram.capacity_bytes", c.ports * PLANES * PAIRS * c.rows * PAGE)
    d = sizing.vary(d, "tier.sram.read_bytes_per_s", (128 * c.ports + 2048 + c.local) * 1e9)
    d["topology"][0]["hop_ns"] = c.hop
    return step(d, packed=True)


def replay(r: dict[str, Any], c: Config) -> tuple[float, float, int, int]:
    total = float(r["tpot"]) * 1e9
    # Eleven clocks for the first commands, then equal 16-stage fanout to writer and reader.
    total += (LAYERS + 1) * (11 + 16)
    worst, blocked = 0, 0
    for i, layer in enumerate(r["layers"]):
        ns, stall = service(i * (math.ceil(c.stripes / 16) * 16) % PAIRS, c)
        floor = 1e9 * max(layer["t_comp"], layer["t_read"])
        total += max(0, ns - floor) + max(0, 2 * c.exchange - 1e9 * layer["t_sync"])
        blocked += stall
        worst = max(worst, ns)
    # Serialize even the append to the separate tail. A read-modify-write
    # stress case pays another row opening and page on every layer.
    one = c.gap + c.burst
    total += LAYERS * 2 * (one + 2 * c.delay + c.encode + int(c.reread) * (one + c.receive))
    # Embedding lookup, input exchange, two table-scale stripes and final norm.
    total += 32 * (one + c.delay + c.receive) + c.exchange + 2 * (one + c.receive) + 1024
    out = Stream(LAYERS * (math.ceil(c.stripes / 16) * 16), c)
    out.dense(HEAD)
    # Keep the larger of engine and actual local head. Charge every gather
    # in full, including drain, with the producer stopped at every boundary.
    head_bytes = D * (128256 // 8)
    hfloor = max(
        head_bytes / c.bandwidth,
        2 * BATCH * head_bytes / (c.panels * 4096 * c.clock * 0.7),
    )
    total += max(0, out.clock - hfloor)
    for n in wave_sizes(HEAD, c.panels):
        gather = 7 * (c.hop + math.ceil(BATCH * n * 64 * 2 / c.link)) + 128
        total += gather + gather % 2  # maintain launch parity in the head program
    if c.interleave:
        # First refresh uses the stream barrier. Second starts with the final exchange.
        total += LAYERS * max(0, c.refresh_time - c.exchange)
    else:
        total += 2 * LAYERS * c.refresh_time
    return float(r["tpot"]) * 1000, total / 1e6, worst, blocked


def control(s: Stream) -> tuple[int, int, int]:
    """Peak issue demand at 1 GHz. A common counter drives all ports.

    A reader instruction covers the whole packet including its active mask.
    The writer slot has independent row-command and burst-enable bits.
    Both slots use the same tick. Each endpoint has a local counter.
    """
    c = s.c
    opens, bursts = [], []
    for k, t in enumerate(s.fill):
        if not k or k in s.restarts or (s.first + k) % PAIRS in (0, 16):
            opens.append(t - c.gap)
        bursts.append(t)
    # Layer barriers refresh all ports. Head barriers only send logits.
    if s.cursor == WEIGHTS + KV + c.ports and c.interleave:
        (end,) = s.restarts.values()
        period = max(c.each_ns, c.gap)
        opens.extend(range(end - c.refresh_time, end, period))
    reads = [begin for _, _, begin, _ in s.events]
    writes = set(opens).union(bursts)
    assert len(set(opens)) == len(opens) and min(opens) >= 0
    assert len(set(bursts)) == len(bursts) and min(bursts) >= 0
    assert len(set(reads)) == len(reads)
    return len(reads), len(writes), len(set(reads).intersection(writes))


def surplus(steps: int = 2) -> int:
    """Count unused refresh command slots in one full period.

    Run a periodic schedule. Always issue the same number of commands per
    exchange, repeating the first few addresses at the end of the period.
    """
    blocks = PLANES * ROWS * 2
    batch = math.ceil(blocks / (2 * LAYERS * steps))
    return batch * 2 * LAYERS * steps - blocks


def temperature(
    power: float,
    *,
    cooler: float = 3.8,
    hotspot: float = 10.0,
    inlet: float = 17.0,
    silicon: float = 75,
    interface: float = 0.82,
) -> float:
    return inlet + hotspot + (cooler + PLANES * interface + silicon / 130) * power / SIDE**2


def main() -> None:
    walk()
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    p = book.breakdown(m)["power_w"]
    opt = step(m)
    prices()
    for devices in (8, 4, 2):
        print("stacks, mm2, USD before test, engine ms", devices, *stack_count(m, devices))
    print("card USD, peak W, C", book.cost(m), p, temperature(p))
    for label, args in [
        ("warm water", {"inlet": 25.0}),
        ("1.2 interfaces", {"interface": 1.2}),
        ("0.90 interfaces", {"interface": 0.90}),
        ("thick stack", {"silicon": 350.0}),
        ("warmer plate", {"cooler": 7.1}),
    ]:
        print(label, temperature(p, **args))
    print("engine ms and placement", 1e3 * opt["tpot"], opt["capacity_used"])
    print("extra refresh commands", surplus())
    print("stack and scratch pages", END_AT * PORTS, scratch())
    print("wave widths", [wave_sizes(s, PANELS) for s in (*DENSE, HEAD)])
    print("case: engine ms, schedule ms, longest body ns, credit wait ns")
    base = Config()
    counts = []
    for phase in range(PAIRS):
        trace = Stream(phase, base)
        trace.layer()
        counts.append(control(trace))
    print(
        "reader, writer and simultaneous issue",
        [(min(x), max(x)) for x in zip(*counts, strict=True)],
    )
    for title, cfg in (
        ("selected", base),
        ("13 panels", replace(base, panels=13)),
        ("short retention", replace(base, frequent=True)),
        ("short retention, 15 panels", replace(base, panels=15, frequent=True)),
        ("15 panels", replace(base, panels=15)),
        ("2 slices per side", replace(base, slices=2)),
        ("90 ns hop", replace(base, hop=90)),
        ("150 ns hop", replace(base, hop=150)),
        ("100 ns hop", replace(base, hop=100)),
        ("200 ns hop", replace(base, hop=200)),
        ("85 ns hop", replace(base, hop=85)),
        ("200 ns, 16 panels", replace(base, panels=16, hop=200)),
        ("15 panels, slower access", replace(base, panels=15, gap=120)),
        ("15 panels, slower burst", replace(base, panels=15, burst=34)),
        ("15 panels, 1.90 GHz", replace(base, panels=15, clock=1.90)),
        ("15 panels, 100 ns", replace(base, panels=15, hop=100)),
        ("15 panels, 150 ns", replace(base, panels=15, hop=150)),
        ("15 panels, 200 ns", replace(base, panels=15, hop=200)),
        ("15 panels, RMW", replace(base, panels=15, reread=True)),
        ("15 panels, combined", replace(base, panels=15, gap=120, hop=100, reread=True)),
        (
            "15 panels, combined plus burst",
            replace(base, panels=15, gap=120, hop=100, reread=True, burst=34),
        ),
        ("14 groups", replace(base, groups=14)),
        ("longer access", replace(base, gap=120)),
        ("longer return", replace(base, receive=32)),
        ("separate refresh", replace(base, interleave=False)),
        ("append RMW", replace(base, reread=True)),
        ("194 ns ticks", replace(base, tick=194)),
        ("196 ns ticks", replace(base, tick=196)),
        ("208 ns ticks", replace(base, tick=208)),
        ("10 ops", replace(base, score_ops=10)),
        ("95% active issue", replace(base, limit=0.95)),
        ("34 ns bursts", replace(base, burst=34)),
        ("36 ns bursts", replace(base, burst=36)),
        ("40 ns bursts", replace(base, burst=40)),
        ("1.90 GHz", replace(base, clock=1.9)),
    ):
        a, b, w, lost = replay(simulated(m, cfg), cfg)
        print(f"{title}: {a:.6f} {b:.6f} {w} {lost}")
    for bond in (0.94, 0.95, 0.97, 0.995):
        print("SF7 USD, this layout / previous / #474. Bond", bond)
        for title, a, b, c in comparison(bond):
            print(f"{title}: {a:.6f} {b:.6f} {c:.6f}")


if __name__ == "__main__":
    main()
