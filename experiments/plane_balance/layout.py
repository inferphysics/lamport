"""Integer geometry for Llama 3.1 70B on eight stacks. Units: µm, pages and ns."""

from __future__ import annotations

import math
from dataclasses import dataclass

# One stripe is a 4 KiB page on each of 16 memory ports. One activation group
# covers 16 stripes, hence 1 MiB per stack. Two banks supply each page.
PORTS = 16
STRIPES = 16
LAYERS = 80
PAGE = 4096
# Matrices are (input, output) on one rank. GQA has one local KV head.
QKV = (8192, 1280)
OUT = (1024, 8192)
GATE_UP = (8192, 7168)
DOWN = (3584, 8192)
TABLE = (8192, 16064)  # 16,032 vocabulary rows rounded up to 64
MATRICES = (QKV, OUT, GATE_UP, DOWN)
BLOCK = (sum(k * n for k, n in MATRICES) + 2 * 4096 * 128 * 32) // (PAGE * PORTS)
TABLE_STRIPES = math.prod(TABLE) // (PAGE * PORTS)
LOGITS = LAYERS * BLOCK
EMBED = LOGITS + TABLE_STRIPES
SIDE = EMBED + TABLE_STRIPES
# Data and check bits on both sides of one port, with repair and dummy wires.
WIRES = 1024 + 12
SITE = 2  # contact pitch
RIM = 24
LEGACY_WIDTH = 1085
CELL = 0.0008
LOCAL_FILL = 71 / 83
ROW_ALLOWANCE = 0.70  # refresh, partly useful activations and rewrite headroom
WORD_PITCH = math.sqrt(CELL * 33.1 / 37.9)
PRIOR_SENSE = (1004 - 65 * 500 * WORD_PITCH) / 64


def div_up(n: int, d: int) -> int:
    return (n + d - 1) // d


@dataclass(frozen=True)
class Layout:
    planes: int
    append: int = 80
    target: float = LOCAL_FILL
    cell: float = CELL
    domains: int = 1  # contiguous array segments in a vertical set of four ports
    sense: float = 2.0
    triangular: bool = False
    spares: int = 32
    common: bool = False
    row_spares: int = 8

    def __post_init__(self) -> None:
        if self.planes <= 0 or self.append < 0 or self.domains not in (1, 2, 4):
            raise ValueError("invalid geometry")
        if not 0 < self.target <= LOCAL_FILL or self.cell <= 0 or self.sense <= 0:
            raise ValueError("invalid cells or density target")

        if self.row_spares not in (4, 8):
            raise ValueError("one or two spare wordline quartets")
        if self.spares not in (16, 32):
            raise ValueError("one or two spare mux groups per mat")

    @property
    def bitlines(self) -> int:
        return 2 * 16 * WIRES + 32 * (self.spares + 4)

    @property
    def bit_pitch(self) -> float:
        ratio = 2 / math.sqrt(3) if self.triangular else 37.9 / 33.1
        return math.sqrt(self.cell * ratio)

    @property
    def array_x(self) -> int:
        if self.triangular:
            # Retain at least 1.416 um per driver band across both spare budgets.
            return math.ceil(self.bit_pitch * self.bitlines + 33 * 1.416)
        return LEGACY_WIDTH

    @property
    def driver(self) -> float:
        return (self.array_x - self.bit_pitch * self.bitlines) / 33

    @property
    def tail_pairs(self) -> int:
        return div_up(self.append, 16)

    def meta(self, layer: int) -> int:
        """One stripe of scales and affine weights per block, then interleaved KV."""
        return SIDE + layer * (1 + 2 * self.tail_pairs)

    def append_page(self, layer: int, request: int, token: int) -> int:
        if not (0 <= layer < LAYERS and 0 <= request < 32 and 0 <= token < self.append):
            raise ValueError((layer, request, token))
        return (self.meta(layer) + 1) * PORTS + (token // 16) * 32 + request

    @property
    def used(self) -> int:
        """Whole groups including two stripes of vocabulary scales and final RMSNorm."""
        return div_up(self.meta(LAYERS) + 2, STRIPES)

    @property
    def lines(self) -> int:
        # Charge four dummies and the row spares separately. Each logical
        # wordline adds four groups per plane. Round the depth up in fours.
        return 4 * div_up(100 * self.used, 95 * self.planes * 16)

    @property
    def groups(self) -> int:
        return self.lines * 4 * self.planes

    @property
    def capacity(self) -> int:
        return self.groups * STRIPES * PORTS * PAGE

    def address(self, stripe: int) -> tuple[int, int, int]:
        """Map one all-port stripe to (plane, bank pair, row)."""
        if not 0 <= stripe < self.groups * STRIPES:
            raise ValueError(stripe)
        turn, offset = divmod(stripe, STRIPES)
        band, plane = divmod(turn, self.planes)
        row, half = divmod(band, 2)
        return plane, 16 * half + offset, row

    @property
    def vertical(self) -> int:
        # A segment of m ports needs 64m + 1 rows of mats. Only its two
        # ends lose half the bitlines. Internal seams use both polarities.
        return 4 * 64 + self.domains

    @property
    def physical_lines(self) -> int:
        return self.lines + self.row_spares + 4

    @property
    def cells(self) -> int:
        """Average physical cells per port, including repairs and partly used ends."""
        return self.bitlines * self.vertical * self.physical_lines // 4

    @property
    def row_depth(self) -> float:
        return self.vertical * self.physical_lines * (self.cell / self.bit_pitch)

    @property
    def height(self) -> int:
        # Fit four aligned ports under two simultaneous constraints. Keep
        # the physical bitline pitch inside the budget for this geometry.
        if self.driver <= 0:
            raise ValueError("bitlines exceed the fixed array width")
        fill = self.cells * self.cell / (self.array_x * self.target)
        bands = (self.row_depth + 256 * self.sense) / 4
        return SITE * math.ceil(max(fill, bands) / SITE)

    @property
    def band(self) -> float:
        return (4 * self.height - self.row_depth) / 256

    @property
    def nets(self) -> int:
        if self.common:
            # Same address and strobes, a separate select and three sideband pins per plane.
            return WIRES + 32 + 4 * self.planes
        return WIRES + 32 * self.planes

    @property
    def strip(self) -> int:
        # Two signal paths per net and six rails per four nets. Pack full
        # columns first, then fold the last tiles across the end of the strip.
        if self.common:
            return SITE * div_up(div_up(self.nets, 4), self.height // (14 * SITE))
        return SITE * div_up(14 * div_up(self.nets, 4), self.height // SITE)

    @property
    def width(self) -> int:
        return self.array_x + self.strip

    @property
    def dimensions_mm(self) -> tuple[float, float]:
        return ((4 * self.width + 2 * RIM) / 1000, (4 * self.height + 2 * RIM) / 1000)

    @property
    def area(self) -> float:
        return math.prod(self.dimensions_mm)

    @property
    def fixed(self) -> float:
        """Logic other than panels, scratch, links and the memory interface, in mm²."""
        active = 16 * self.width * self.height / 1e6
        seal = self.area - active
        contacts = 16 * self.strip * self.height / 1e6
        uncore = active * (1 - 16 * 45.43 / 800)
        # #455 plus two controller-sized blocks to hold and select side addresses.
        controllers = (6 + 16 + 2) * 35.424 * 35.64 / 1e6
        control = 2 * 0.23 + controllers + 1.25 + 0.67 + 0.06 + 0.04
        protection = 16 * 114.048 * 113.940 / 1e6
        return uncore + seal + contacts + control + protection + 0.39483293184

    def logic(self, panels: int) -> float:
        return self.fixed + 3932160 * 0.274 / 1e6 + panels * 8.192 * 0.07008606 + 0.875 + 2.10

    @property
    def static(self) -> float:
        # Include 2 additional sequencers at the fast-corner controller estimate.
        idle = math.ceil(100 * (55 * self.area / 400 + 0.73 + 0.38 + 0.20 + 2 * 0.48)) / 100
        steering = 4.444335 + 1.027139
        protection = 1.077402 + 0.16896 + 0.62309608 + 3 * 0.00101505 + 0.004437
        return math.ceil(100 * (idle + steering + protection + ROW_ALLOWANCE)) / 100

    def power(self, panels: int) -> float:
        memory = 8 * (1.6 * 0.77 + 8.192 * 0.143 + 0.1848 * 1.22)
        return self.static + panels * 8.192 * 0.54 + memory


def triangular_site(
    planes: int = 5,
    *,
    append: int = 64,
    spares: int = 16,
    sense: float = 1.8,
    pitch: float = 0.030,
    common: bool = True,
    row_spares: int = 4,
) -> Layout:
    """Same page and ECC width. Capacitor centres on staggered rows at the TEL pitch."""
    if pitch <= 0:
        raise ValueError("capacitor pitch must be positive")
    cell = pitch**2 * (math.sqrt(3) / 2)
    return Layout(
        planes,
        append,
        cell=cell,
        triangular=True,
        spares=spares,
        sense=sense,
        common=common,
        row_spares=row_spares,
    )
