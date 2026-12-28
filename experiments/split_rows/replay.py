"""Fit, address and replay the two-stack card. All schedule times are in ns."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRICES = ROOT / "silicon/n7-split-rows.yaml"
MACHINE = HERE / "machine.yaml"
PORTS, PLANES, PAIRS, ROWS = 96, 4, 25, 1240
PAGE, LAYERS, BATCH, D = 4096, 80, 32, 8192
PAGES = PORTS * PLANES * PAIRS * ROWS
LIMIT = PAGES * 95 // 100
QKV, OUT, GATE, DOWN = (8192, 5120), (4096, 8192), (8192, 28672), (14336, 8192)
HEAD = (D, 64128)
DENSE = (QKV, OUT, GATE, DOWN)
KV = 32 * 4 * 2 * 4096 * 128 // PAGE
WEIGHTS = sum(k * n // PAGE for k, n in DENSE)
STRIPES = 1 + math.ceil((WEIGHTS + KV) / PORTS)
TABLE = math.prod(HEAD) // PAGE
HEAD_AT = STRIPES * LAYERS
INPUT_AT = HEAD_AT + TABLE // PORTS
META_AT = INPUT_AT + TABLE // PORTS
TAIL_AT = META_AT + 2
PANELS, SLICES, GROUPS = 51, 6, 8
SIDE = 11.568
# First twelve pairs of one plane, last thirteen of another. No adjacent
# groups use the same plane, including at a change of physical row.
LOWER, UPPER = (0, 1, 2, 3), (2, 3, 0, 1)


def locate(page: int) -> tuple[int, int, int, int]:
    """Return port, plane, lower bank and row. The other bank is 25 higher."""
    if not 0 <= page < PAGES:
        raise ValueError(page)
    stripe, port = divmod(page, PORTS)
    band, pair = divmod(stripe, PAIRS)
    row, index = divmod(band, PLANES)
    plane = (LOWER if pair < 12 else UPPER)[index]
    return port, plane, pair, row


def inverse(port: int, plane: int, bank: int, row: int) -> int:
    if not (0 <= port < PORTS and 0 <= plane < PLANES and 0 <= bank < 50 and 0 <= row < ROWS):
        raise ValueError((port, plane, bank, row))
    pair = bank % PAIRS
    index = (LOWER if pair < 12 else UPPER).index(plane)
    return ((row * PLANES + index) * PAIRS + pair) * PORTS + port


def walk() -> None:
    """Decode and re-encode every address using both banks."""
    for base in range(0, PAGES, PORTS):
        for address in range(base, base + PORTS):
            port, plane, bank, row = locate(address)
            assert address == inverse(port, plane, bank, row)
            assert address == inverse(port, plane, bank + PAIRS, row)


def tail(layer: int, request: int, offset: int) -> int:
    """One 4 KiB page takes four positions from one request, eight local heads counting K and V."""
    if not (0 <= layer < LAYERS and 0 <= request < BATCH and 0 <= offset < 96):
        raise ValueError((layer, request, offset))
    return TAIL_AT * PORTS + (layer * 24 + offset // 4) * BATCH + request


def card(
    area: float,
    *,
    share: bool = True,
    test: float = 10,
    stacks: int = 2,
    dies: int = 4,
    bond: float = 0.95,
    wafer: float = 5992,
    street: float = 0.08,
) -> float:
    r = 145 / (math.sqrt(area) + street)
    sites = math.floor(math.pi * (r * r - math.sqrt(2) * r))
    logic = (1 + 0.09 * area / 1000) ** -10
    dram = 0.975 * (1 + 0.08 * area / 1000) ** -10
    good = logic * dram ** (1 if share else dies) * bond**dies * 0.99
    raw = (9500 + dies * (wafer + 1000)) / sites + test
    return stacks * (raw / good + area * 0.025253)


def footprint(
    density: float = 0.59,
    fraction: float = 0.83,
    pitch: int = 3,
    site_groups: int = 288,
    *,
    rim: int = 24,
    tight: bool = False,
) -> int:
    """Square side in um. Keep 16 by 6 ports. Bound the aspect ratio at two."""
    area = 1e6 * 2048 * 8 * ROWS * fraction / (2**30 * density)
    sizes = []
    for w in range(math.floor(math.sqrt(area / 2)), math.ceil(math.sqrt(2 * area)) + 1):
        h = math.ceil(area / w)
        if max(w, h) > 2 * min(w, h):
            continue
        width = math.ceil(5 * w / pitch)
        rows = math.ceil(site_groups / ((width - 2) // 13)) + 2
        height = math.ceil(10 * h / pitch) + rows
        sizes.append(2 * rim + pitch * max(16 * width, 6 * height))
    return min(sizes) if tight else max(round(SIDE * 1000), min(sizes))


def scratch(groups: int = GROUPS, panels: int = PANELS) -> tuple[int, int, int]:
    """Capacity by phase, in 4 KiB pages. Include separate routing and state storage."""
    # Two rows of stripe pages per group, residual, steering, norms and scales.
    common = 2 * PORTS * groups + 128 + 64 + 48
    tiles = 2 * math.ceil(BATCH * 64 * panels * 4 / PAGE)
    # The O and down exchange can stream in chunks. No full logits buffer.
    dense = 128 + 224 + tiles + 64
    # Q, FP32 recurrence, statistics, double QK, probability and PV, append tile, BF16 output
    attention = 64 + 128 + 4 + 64 + 32 + 64 + 8 + 64
    head = 128 + tiles + 2 * panels + 2 * 32
    # A second 512 KiB region is reserved for normalized activations and fanout.
    return common + dense + 128, common + attention, common + head


def step(m: dict[str, Any], context: int = 4096, packed: bool = False) -> dict[str, Any]:
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    cm = _core.CostModel.from_machine_json(model, json.dumps(m))
    state = json.dumps({"contexts": [float(context)] * 32})
    formats = {"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"}
    if packed:
        plan = dict(formats, tp=2, default_placement={"stacked_dram": 1.0})
        result = json.loads(cm.step(json.dumps(plan), state))
    else:
        raw = cm.search(json.dumps(formats), state, m["device_count"], [1], "engine")
        result = json.loads(raw)["best"]["step"]
    assert result["feasible"] and result["realisable_engine"]
    return dict(result)


@dataclass(frozen=True)
class Config:
    panels: int = PANELS
    slices: int = SLICES
    groups: int = GROUPS
    gap: int = 100
    overlap: int = 64
    burst: int = 64
    clock: float = 2.0
    tick: int = 176
    local: int = 8192
    score_ops: int = 7
    limit: float = 1.0
    interleave: bool = True
    rotation: int = 2
    each_ns: int = 100
    self_token: bool = True
    reread: bool = False
    delay: int = 12
    line: int = 1

    @property
    def link(self) -> float:
        return 28.8 * self.slices

    @property
    def exchange(self) -> int:
        return 200 + math.ceil(BATCH * D * 2 / self.link) + 96

    @property
    def refresh_time(self) -> int:
        # Half at each of two barriers per layer. Cover reserved rows as well.
        steps = 2 * LAYERS * self.rotation
        return max(self.each_ns, self.gap) * math.ceil(2 * PLANES * ROWS / steps)

    @property
    def bandwidth(self) -> float:
        # 100 pages across eight activations. One shared vertical bus per port.
        period = 100 * self.burst + 8 * (self.gap - min(self.overlap, self.gap))
        return min(5760, PORTS * PAGE * 100 / period)

    @property
    def interval(self) -> int:
        # The score stage has four vector units. Hold the merger to half rate on two more.
        return max(
            self.tick,
            self.delay + math.ceil(256 / self.clock) + math.ceil(70 / self.clock),
            math.ceil(32768 * self.score_ops / 1920) + 48,
            math.ceil(65536 / 480) + 39,
            math.ceil(128 * 7680 / self.local) + 48,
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
        (tick if tick < packets else None, tick - 2 if 2 <= tick < packets + 2 else None)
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
        self.read: list[list[tuple[int, int]]] = []
        self.events: list[tuple[int, int, int, int]] = []
        self.edges: list[int] = []

    def fetch(self) -> None:
        c = self.c
        k = len(self.fill)
        place = (self.first + k) % PAIRS
        cold = k == 0 or k in self.restarts or place in (0, 12)
        gap = c.gap if cold else 0
        early = min(gap, c.overlap) if k and k not in self.restarts else 0
        prior = k - 2 * c.groups
        credit = 0 if prior < 0 else self.free[prior]
        assert credit >= 0
        start = max(self.bus - early, credit) + gap
        earliest = start
        # Stripe k-B uses the opposite half of the same banks. Its consumer
        # is already scheduled: a packet can touch at most four stripes.
        if k >= c.groups:
            assert self.free[k - c.groups] >= 0
            for left, right in self.read[k - c.groups]:
                if start < right + c.line and left - c.line < start + c.burst:
                    start = right + c.line
        self.stalls += start - earliest
        self.fill.append(start)
        self.read.append([])
        self.free.append(-1)
        self.bus = start + c.burst

    def issue(self, pages: int, duration: int) -> None:
        c = self.c
        end = self.cursor + pages
        first, last = self.cursor // PORTS, (end - 1) // PORTS
        assert last - first < c.groups
        while len(self.fill) <= last:
            self.fetch()
        # Wait for the last credit crossing, SRAM and the steering network.
        t = max(self.clock, self.bus + 2 + c.delay)
        self.clock = t + duration
        self.events.append((self.cursor, end, t - c.delay, self.clock - c.delay))
        for j in range(first, last + 1):
            self.read[j].append((t - c.delay, self.clock - c.delay))
            if (j + 1) * PORTS <= end:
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
            self.clock += math.ceil(94 / c.clock) + c.delay
        self.edges.append(self.clock)

    def attention(self) -> None:
        c = self.c
        for pair in attention_order(c.self_token):
            read = sum(x is not None and x < 128 for x in pair)
            ns = math.ceil(256 / c.clock)
            if read:
                self.issue(128 * read, ns)
            else:
                self.clock += ns
            self.clock += c.interval - ns
        self.clock += math.ceil(BATCH * 4096 * 6 / c.local) + 64
        self.edges.append(self.clock)

    def layer(self) -> int:
        c = self.c
        self.issue(PORTS, 96)
        self.clock += 192
        self.dense(QKV)
        self.clock += 224
        self.attention()
        self.dense(OUT)
        self.clock += 208
        if c.interleave:
            self.restarts[len(self.fill)] = self.bus = self.clock + c.refresh_time
        self.clock += c.exchange + 192  # residual and second norm before gate/up
        self.dense(GATE)
        self.clock += 224
        self.dense(DOWN)
        self.clock += 208
        assert self.cursor == WEIGHTS + KV + PORTS
        assert len(self.fill) == STRIPES
        return self.clock - c.exchange


@lru_cache(maxsize=1024)
def service(phase: int, cfg: Config) -> tuple[int, int]:
    s = Stream(phase, cfg)
    return s.layer(), s.stalls


def simulated(m: dict[str, Any], c: Config) -> dict[str, Any]:
    d = sizing.vary(m, "peak.bf16", c.panels * 4096 * c.clock * 1e9)
    d = sizing.vary(d, "tier.stacked_dram.read_bytes_per_s", c.bandwidth * 1e9)
    d = sizing.vary(d, "level.card.bytes_per_s", c.link * 1e9)
    return step(d, packed=True)


def replay(r: dict[str, Any], c: Config) -> tuple[float, float, int, int]:
    total = float(r["tpot"]) * 1e9
    worst, blocked = 0, 0
    for i, layer in enumerate(r["layers"]):
        ns, stall = service(i * STRIPES % PAIRS, c)
        floor = 1e9 * max(layer["t_comp"], layer["t_read"])
        total += max(0, ns - floor) + max(0, 2 * c.exchange - 1e9 * layer["t_sync"])
        blocked += stall
        worst = max(worst, ns)
    # Serialize even the append to the separate tail. A read-modify-write
    # stress case pays another row opening and page on every layer.
    one = c.gap + c.burst
    total += LAYERS * ((1 + int(c.reread)) * one + 2 * c.delay)
    # Embedding lookup, input exchange, two table-scale stripes and final norm.
    total += 32 * (one + c.delay) + c.exchange + 2 * one + 512
    out = Stream(HEAD_AT, c)
    out.dense(HEAD)
    # Keep the larger of engine and actual local head. Charge every gather
    # in full, including drain, with the producer stopped at every boundary.
    hfloor = 2 * BATCH * math.prod(HEAD) / (c.panels * 4096 * c.clock * 0.7)
    total += max(0, out.clock - hfloor)
    for n in wave_sizes(HEAD, c.panels):
        total += 200 + math.ceil(BATCH * n * 64 * 2 / c.link) + 128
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
        if not k or k in s.restarts or (s.first + k) % PAIRS in (0, 12):
            opens.append(t - c.gap)
        bursts.append(t)
    # Layer barriers refresh all ports. Head barriers only send logits.
    if s.cursor == WEIGHTS + KV + PORTS and c.interleave:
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


def temperature(power: float, *, cooler: float = 27.0, hotspot: float = 10.0) -> float:
    return 25 + hotspot + (cooler + 4 * 1.2 + 300 / 130) * power / SIDE**2


def main() -> None:
    walk()
    m = machine.load(MACHINE).data
    book = load_silicon(PRICES)
    p = book.breakdown(m)["power_w"]
    opt = step(m)
    print("card USD, peak W, C", book.cost(m), p, temperature(p))
    print("engine ms and placement", 1e3 * opt["tpot"], opt["capacity_used"])
    print("extra refresh commands", surplus())
    print("stack and scratch pages", TAIL_AT * PORTS + 80 * 24 * 32, scratch())
    print("wave widths", [wave_sizes(s, PANELS) for s in (*DENSE, HEAD)])
    print("case: engine ms, schedule ms, longest body ns, bank stalls ns")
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
        ("50 panels", replace(base, panels=50)),
        ("52 panels", replace(base, panels=52)),
        ("5 slices", replace(base, slices=5)),
        ("7 slices", replace(base, slices=7)),
        ("8 slices", replace(base, slices=8)),
        ("3-step refresh", replace(base, rotation=3)),
        ("separate refresh", replace(base, interleave=False)),
        ("150 ns refresh", replace(base, each_ns=150)),
        ("200 ns refresh", replace(base, each_ns=200)),
        ("48 ns lookahead", replace(base, overlap=48)),
        ("32 ns lookahead", replace(base, overlap=32)),
        ("48 ns + RMW + 15 ns steering", replace(base, overlap=48, reread=True, delay=15)),
        ("serial ACT", replace(base, overlap=0)),
        ("110 ns opening", replace(base, gap=110)),
        ("120 ns opening", replace(base, gap=120)),
        ("125 ns opening", replace(base, gap=125)),
        ("1.90 GHz", replace(base, clock=1.9)),
        ("6 buffer groups", replace(base, groups=6)),
        ("5 buffer groups", replace(base, groups=5)),
        ("8 ops/score", replace(base, score_ops=8)),
        ("9 ops/score", replace(base, score_ops=9)),
        ("delay 25", replace(base, delay=25)),
        ("tail RMW", replace(base, reread=True)),
        ("33 ns panels", replace(base, limit=32 / 33)),
        ("34 ns panels", replace(base, limit=32 / 34)),
        ("70% waves", replace(base, limit=0.7)),
        ("66 ns burst", replace(base, burst=66)),
        ("70 ns burst", replace(base, burst=70)),
    ):
        engine, finite, worst, stalls = replay(simulated(m, cfg), cfg)
        print(f"{title}: {engine:.6f} {finite:.6f} {worst} {stalls}")
    for side in (
        footprint(),
        footprint(0.58),
        footprint(0.57),
        footprint(16 * 1.30 / 37.47),
        footprint(fraction=1.0),
        footprint(pitch=4),
        footprint(site_groups=576),
        footprint(rim=50),
    ):
        print(side, round(card((side / 1000) ** 2), 3))


if __name__ == "__main__":
    main()
