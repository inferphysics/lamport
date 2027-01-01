# One sensing layer for two decks

[Card](README.md) · [Map](layout.py) · [Array budgets](square.py) · [Charge and distributed lines](coupling.py) · [I/O](columns/README.md) · [Power](rails.py)

Use the CMOS under the lower array for both decks. Only one
plane per port can be open. This preserves the 120 ns command
interface but adds a second local strap and a vertical load
even for a lower-deck access. The main risks are fitting the
periphery, making continuous posts and getting enough cell
charge at temperature.

## Counting cells

Start with the amorphous oxide semiconductor (AOS) case in
[K. Lee et al., Figs. 1, 3, 5, 6 and 9](https://arxiv.org/pdf/2603.12461).
One cell holds one bit on a capacitor behind an access transistor
(1T1C). A vertical bitline (BL) touches one cell on either side
on every level. The wordline (WL) selects a level and side. Take
the IWO device with 40 nm gate, 70 nm channel width, 238 nm per
side, 100 nm transverse pitch, 80 nm per level and 4 fF reference
storage. The paper models 87 AOS levels with eight BLs per strap
and an overlying CMOS wafer. The following changes are projections.

* Use 128 levels following the bank simulation of [Hsu et al.,
  IMW 2025](https://doi.org/10.1109/IMW61990.2025.11026931).
  Apply [their dual-deck concept](https://doi.org/10.1109/TED.2026.3719267).
  Both decks are sequential on one wafer. Keep one bit per
  cell. Drive a WL from one end. See also the [imec comparison
  of one- and two-sided drive](https://imec-publications.be/entities/publication/af149917-fc8a-4176-a8bc-f0a632802e04).
  These are separate inputs. None demonstrates the combined layout.
* Repeat a 768 × 1,248 µm port four times in each direction inside
  a 24 µm rim. Each port has eight bands. In each 156 µm band
  put package vias at y = 6, [paired bond contacts](README.md#two-paths-per-signal)
  at y = 13, 15 and 17, then start the 138 µm array region at y = 18.
  The two via fields have different functions.
* Along X put 64 sense pairs, each with two arms of twelve BL
  columns. Add a 288 nm strip per arm to pass a local strap
  through the lower deck. Width = 64 × 2 × (12 × 0.476 + 0.288)
  = 768 µm. Along Y each column has 1,064 BLs in 106.4 µm. Leave
  the last eight as guards. The 66 groups of 16 usable positions
  hold 64 data groups, one check group and one shift spare. Four
  mats use the check position for the spare and leave the last
  wire idle.
* Each BL has 256 cells. Use 122 levels for up to 244 rows.
  The sixth block uses only 236. Keep six levels spare in
  every block. The [row repair](control/README.md#replacing-damaged-groups)
  uses capacity from the separate 5% service reserve. No payload
  or repaired yield is credited for the extra levels or tail.

~~~text
Per port on both decks
physical bits = 2 × 8 × 64 × 2 × 12 × 1064 × 256 = 6,694,109,184
primary bits with checks = 4 × 32 × 1456 × 32 × 1036 = 6,178,471,936
payload bytes = 4 × 64 × 1456 × 2048 = 763,363,328
per stack = 16 × 763,363,328 = 12,213,813,248 bytes
~~~

## Open bitlines

For one full opening choose plane p, row r and one half of
the 32 pairs. A logical page identifies pair b in that half
and has 32 beats t. Each beat is 1,024 data bits plus twelve
checks. Use fixed wiring **before** the static shift. Swap
payload indices 0 and 4. For 512 through 1,023 exchange offsets
0 and 1 in each group of 32 with 12 and 13 respectively. This
preserves mat number. Use the inverse wiring on reads.

~~~text
upper, local = divmod(permuted index, 512)
i, group = divmod(local, 32)
group += 32 × upper
For a check bit instead, i = check index (0…11), group = 64.

g = group + (1 if group ≥ skip[i] else 0)
B = b XOR (g AND 15) in service, b in raw mode
T = t XOR (g AND 16)
m = i + 16 floor(T/16)
deck d = p mod 2                       arm a = floor(p/2)
band s = floor(i/2)                    block = floor(r/244)
sense x = 4 (B mod 16) + 2 floor(m/16) + (m mod 2)
column k = 2 block + floor(B/16)       level z = floor((r mod 244)/2)
side = (r XOR z XOR m) mod 2
BL column index along X = 24 x + 12 a + k
tap along Y = 16 g + t mod 16
~~~

Connect the other arm at the same k to the reference input,
with its WL off. Swap polarity for a = 1. The other deck's
local BL switches stay off. The two strap loads stay attached.
Close the previous group on the next opening, including refresh
or a repeated plane. Within an opening, the [group gates](columns/pick.v)
choose one driver per differential pair. A page uses all sixteen
physical tiles and both physical banks. The [controller](control/README.md)
still counts logical bank and column numbers.

One [static skip](columns/README.md) per port and i applies to
all four planes. Skip 65 is the unshifted setting. With the
permutation after the skip, any steering setting gives the same
spacing rule. Every physical group sees the same 16 open pairs
and the same two 16-beat halves, each in its own order. Both
XORs are inverses. A shift changes the cells, so reload after
changing the steering.

For partial factory masks we bypass just the pair XOR. A test
command for pair q selects tile q mod 16 on all its wires.
The service endpoint for (b,t,g) is therefore tested by the
raw command (b XOR (g AND 15), t, g). Every pair is covered
on each partition and its complement. The checkerboard works
because all swaps stay within one mat and shifts preserve the
low beat bit. These are [separate tests](screen/paired/README.md)
from the service-rate programs.

| Check in layout.py | Count or result |
| --- | ---: |
| BL columns excluding Y | 24,576 |
| Opening cases including partial masks | 720 |
| Enabled sense positions across those masks | 196,608 |
| Wire × beat round trips on the end page | 33,152 |
| Mat selections across bank halves, arms and blocks | 24,576 |
| Wire × steering settings | 68,376 |
| Live tap checks across the settings | 1,094,016 |
| Direct raw vs service comparisons on all planes and two boundary rows | 547,008 |
| Pair, beat and physical group combinations | 67,584 |
| Enabled tile and group checks under partial masks | 7,392 |
| Row, mat parity and beat parity patterns | 46,592 |

**Line damage.** Fix a column through one band. Two bits of
one protected beat on it must have equal physical group indices
modulo 16 (same tile), then modulo 32 (same bank half of the
pair). Their Y separation must be at least 32 × 16 = **512**
positions. Conversely a repeat is possible at distance 512.
Data bits 7 and 519 are one example. Enumerating all 1,560
starts and both halves with every spare present also covers a
seam between bands. The 512-position windows have no repeats.
At length 513 there are 1,088 candidate repeats. The full band
can contribute up to three bits, and the [modified SECDED code](ecc/README.md#physical-line-errors)
detects each possible double or triple on that line. This extends
the 64-tap comparison in [#460](https://github.com/inferphysics/lamport/pull/460).

For a **fixed band**, at one physical Y and one beat, the arm
and BL index are fixed by the plane, row and bank half. Distinct
X positions for that beat differ by at least 24 BL columns.
The 512 claim does not cover a rectangle spanning multiple X
positions, a failed amplifier shared across lines or a broken
bus. A repair setting is static and outside the code.

## Circuits under the cells

[US20260031132A1, Figs. 1E–H](https://patents.google.com/patent/US20260031132A1/en)
describes vertical memory above a multiplexer. [Stratum,
§6.1.1](https://arxiv.org/pdf/2510.05245#page=10) puts high-voltage
circuits below memory at 32 nm and low-voltage circuits on a
separate 7 nm die. [IMW 2026](https://doi.org/10.1109/IMW68301.2026.11532889)
studies the pitch trade-off from sub-bitline selection.
Here local BL selection has to precede the vertical post. Put
a selector film at the base of **each** deck. One of twelve
switches connects its BL to a horizontal strap under that arm.
A post joins the two deck straps to the input of a sense amplifier.
Use a second post for the reference arm. Each switch gets one 476 × 100 nm
BL position. Use the 70 × 50 nm IGO selector in Lee Fig. 6 as
a footprint and resistance proxy. See [US11017843B2](https://patents.google.com/patent/US11017843B2/en)
for the local-to-global vertical TFT selection idea. Adapting
the selection layer to DRAM, contact alignment, thermal budget
and compatibility with the lower CMOS are open process problems.

[The area check](square.py) adapts dimensions from DreamRAM
([parameters](https://github.com/harvard-acc/DreamRAM/blob/5ba234cbe2c8b1460694917c7ae347d6c02a13ca/tech.py#L19-L74),
[scaling methods](https://github.com/harvard-acc/DreamRAM/blob/5ba234cbe2c8b1460694917c7ae347d6c02a13ca/tech.py#L149-L176),
[bank geometry](https://github.com/harvard-acc/DreamRAM/blob/5ba234cbe2c8b1460694917c7ae347d6c02a13ca/hbm.py#L162-L227)).
Use the row and column strip allowances of 165 and 150 µm at
26 nm, scaled by (14/26)^0.9. Share decoding across the port
and charge its area across 8 × 16 tiles. The 14 nm feature is
a peripheral design requirement. Using Stratum's 32 nm directly
would not fit. Lee Fig. 3 gives 0.44 and 0.17 µm² for a D1b
sense amplifier and sub-wordline driver. Its AOS layout gives
0.76 µm² of space for a sense amplifier. Budget 0.50 for each
shared latch, 0.17 per driver and 0.76 plus four driver
equivalents per local differential I/O. These are custom circuit
area targets. The peripheral feature refers to the memory wafer.
The bonded compute die has its own [area budget](README.md#logic-area).

The [tile](square.py) contains four sense pairs under 48 × 138 µm.
Leave 0.8 µm at the contact end. The body has 106.4 µm of length.
The single remaining end has 30.8 µm. Distribute 7.5 × 106.4 µm²
of the port control under the body. Keep the balance at the end.

| Allocation | Calculation | µm² |
| --- | --- | ---: |
| Shared control total | (165 × 1248 + 150 × 768) × (14/26)^0.9 / 128 | 1,437.132 |
| Drivers at end | 2 × 16 × (128 + 12 + 6) × 0.17 | 794.240 |
| **Free at end** | 48 × 30.8 − drivers − control + 798 | **45.028** |
| Sense amplifiers | 4 × 1064 × 0.50 | 2,128.000 |
| I/O and staggered precharge | 528 × (0.76 + 4 × 0.17 + 0.88/4) | 876.480 |
| Nine burst registers | 9 × ((5.05926 + 2 × 0.4374) × 4 / 0.40 + 4 × 1.44) | 585.905 |
| [Phase and page selection](columns/README.md) | 528 ANDs, 48 buffers, 24 registered decode terms | 640.354 |
| **Free in body** | 48 × 106.4 − 798 − sense − I/O − registers − selection | **78.461** |

Each 1.6 µm slice needs four sets of sixteen sense circuits,
eight local I/Os and two precharge taps. That leaves 12.2 µm
of width after the control strip. Nine 11.6 µm slots fit.
One register and a ninth of the selection budget leave 5.269 µm²
per slot. Increasing the I/O to 0.98 µm² or adding one driver
per I/O breaks this local fit. A 15 nm peripheral target misses
the end by 47.04 µm². With 0.76 per sense amplifier the body
misses by 1,028.10 µm². These are area and track cuts. Placement
of the actual transistors, mixed rails and local wiring is open.

### Wordline exits and etch limits

At each deck use one staircase with 128 treads of 180 nm.
Group the 4 pairs × 2 arms × 12 BLs into 16 sets of six.
With twelve independently selected WLs per set, a tile has
192 lines per level per deck and 49,152 contact positions in
all. Share one drive per level in each set behind the twelve
WL selectors. Also bring out six BL selects. In the 7.76 µm
beyond the stairs, a 240 nm grid gives 200 × 31 sites after
reserving one row. Assign 12 columns per set and 13 rows per
deck. [assignment()](square.py) checks 4,672 distinct feeds
and 49,152 distinct ends. At 300 nm there are too few feeds.

A 3 µm wide set carries 146 leads per deck. At 100 nm pitch
and two edge tracks reserved on each of six planes there are
168 tracks. Five planes give 140. Use separate local planes
on each deck and put the corresponding BL selects in their
own underlying film. For RC allow a full 24 µm post, one
33.8 µm lead at the [M6 proxy](columns/README.md), five
160 nm square landings and the equivalent of an additional
BL strap. A 110 nm bore gives 70 nm step relief and 93.1:1
over 10.24 µm. This requires breaking long feeds into sections.
The six planes in the cut have to fit in the allocated wiring
stack. Simultaneous stair access and landing enclosure still
need a detailed layout.

**Posts between decks.** Alternate X positions at 72 and 216 nm
in the 288 nm strip. Put centers at 50 + 100i nm along Y.
The nearest neighboring center is 175.32 nm away. For a 40 nm
bore allow 10 nm lateral shift. The available outer radius is
62 nm with 42 nm left around the conductor. Coaxial capacitance
to a grounded shell of that radius and the entire 12 µm path at
relative permittivity 3.9 give 2.3012 fF. Count both faces of
four 90 nm landings with 20 nm dielectric and double for fringe.
Use 0.8 fF in place of the resulting 0.224 fF. Adapt the 40 nm
[W film data](https://doi.org/10.1063/1.360379) (19.3–23.4 µΩ cm)
at the midpoint and double it. At 42.7 µΩ cm the 12 µm post adds
4.078 kΩ. Allow 8.128 kΩ and 4.751 fF total including the second
strap. Voids, taper, barriers, contacts and process integration
can use up this allowance.

A single 12 µm post of this width would require 300:1.
Allow three intermediate lands for four 3 µm sections at 75:1.
A 90 nm square can fit the 144 nm X separation on adjacent rows
and the 200 nm Y separation on aligned rows. The 90 nm landing
around a 40 nm conductor leaves 15 nm after the assumed shift.
Section joins have to stay within the strip and the 1.76 µm
height beyond the cell films. The word feed uses the same
sectioning principle with five landings. No extra bonded wafer
is used for joining these sections.

The smaller holes in the array are harder. [Tokyo Electron](https://www.tel.com/blog/all/20241021_001.html)
discusses 100:1 contact holes and stacked etches. Its
[10 µm channel example](https://www.tel.com/news/product/2023/20230609_001.html)
is for NAND. [Applied Materials, pp. 19–21](https://ir.appliedmaterials.com/static-files/e8307fb9-c40b-4fee-abf9-3209c76ab08d#page=19)
describes different conductor etches and integrity problems in
3D DRAM. Lee Fig. 1 assumes line-type isolation and a silicon
mold with a channel-last flow. [Hong et al., §IV-C](https://lirias.kuleuven.be/retrieve/ccb0d35a-18e2-465f-8c30-c357dea3127f#page=5)
give about 150 nm minimum BL pitch in a different process with
a 90 nm top cavity. Our 100 nm transverse pitch requires the
tighter process. No allowance for simply importing that cavity.

Use 40, 60 and 80 nm openings as tests, with 40 coming from the
two 20 nm half-width reservations in the cell geometry. Depth
is 10.24 µm. The aspect ratios for a single etch are 256, 171
and 128. A 40 nm opening in three sections of at most 43 levels
has ratio 86 and leaves 30 nm of one-dimensional overlap after
10 nm shift. A 60 nm opening in two sections gives 85.3 and
50 nm overlap. Both need alignment and electrical continuity
at the seams. This estimate includes no hard mask or liner.

The scored site requires 128 level pitches with all six reserve
levels retained. For example, losing a pitch per internal seam
at fixed height leaves 126 usable levels in the three-section
case. That **adds a seventh block** under the same reserve rule.
[replay.py](replay.py) extends both arms by two BL columns per
block at constant Y and retains the entire end budget. These
controls change area only. Extra wiring, via length, yield
and test consequences could make them worse.

| Available levels | Blocks per bank | Die mm² | USD/card |
| ---: | ---: | ---: | ---: |
| 87 or 96 | 9 | 23.0947 | 64.56 |
| 112, 120, 126 or 127 | 7 | 18.1814 | 50.43 |
| 128 | 6 | 15.7248 | 43.60 |

## Cell charge and row time

**Storage.** Use a horizontal rectangular cup, 79 × 59 × 140 nm.
Along a 238 nm half-column, allow 20 for half a BL, 40 for the
gate and 15 twice for the transitions. The remainder after the
electrode is 8 nm. Use 5.5 nm total wall thickness, the midpoint
of the 3.5–7.5 nm TiN example in [US20250374567A1, Fig. 11D](https://patents.justia.com/patent/20250374567).
This is a mechanical allowance. The dielectric needs appropriate
electrodes. A [rutile integration review](https://doi.org/10.1021/acsaelm.5c02598)
discusses that difficulty. A [Ru-on-TiN study](https://www.sciencedirect.com/science/article/pii/S0042207X23011247)
is motivation for trying a composite wall. Both active faces
would need a compatible interface within that thickness.

Use Mg-doped TiO₂ from [Song et al.](https://doi.org/10.1039/d6tc01369d)
at 7.5 nm thickness and 0.37 nm equivalent oxide thickness.
Two films in a 21 nm gap leave 6 nm for plate and tolerances.
The shortest internal dimension after coating is 33 nm.
The study reports leakage below 10⁻⁷ A/cm². For stress use
2 × 10⁻⁷ A/cm², also a comparison with a different film
at 0.8 V from [Seo et al.](https://doi.org/10.1021/cm1010289).
[An 8.7 nm alternative](https://doi.org/10.1021/am506677e)
at the same EOT leaves just 3.6 nm. The 6.5 nm, 0.41 nm EOT
case in square.py leaves 8 nm with less charge. Neither paper
validates a horizontal conformal capacitor here.

Ignore the end caps for charge. Reduce the inner perimeter by
eight film thicknesses and allow 90% coverage. For leakage use
the full inner perimeter and the outer perimeter including the
film. With lengths in nm and ε₀ = 8.85419 × 10⁻⁶ fF/nm,

~~~text
C = 3.9 ε₀ × 0.90 × (276 + 232 − 60) × 140 / 0.37 = 5.26817 fF
leakage area = (276 + 232 + 60) × 140 × 10⁻¹⁴ = 7.952 × 10⁻¹⁰ cm²
I = 0.02 + 0.15904 = 0.17904 fA
~~~

The transistor term uses Lee Fig. 1. A sensitivity uses 1 fA at
85 °C as in [IEDM 2023](https://doi.org/10.1109/IEDM45741.2023.10413772).
That demonstration and the capacitor reference are on different
devices. Temperature, disturb, bias, process variation and actual
cup capacitance must be measured together.

**Sharing charge.** Lee Fig. 3 shows 6.6 fF including 1.1 fF
routing for its AOS selector case at 128 cells per BL. Extrapolate
using the full 0.128 fF/level figure from Fig. 1 for every level.
This exceeds an extrapolation from the smaller total. Scale the routing to
twelve BLs. Add a second allowance using the 1.4 fF AOS core
multiplexer routing figure scaled by height. This charges both
penalties, which may overlap. Use 1.04 V after a 60 mV drop from
the 1.1 V cell supply. Use 2 mV loss following the 123 to 121 mV
AOS example in Lee Fig. 9. Use a 40.4 mV offset from the
[half-shield reference, Table 5](https://doi.org/10.1109/JXCDC.2026.3704358)
and repeat with twice that offset. The latter is a stress test,
with no assumption about the tail of the offset distribution.

~~~text
BL in fF = 0.128 × 128 + 1.1 × 12/8 + 1.4 × 128/87 + 4.75122 = 24.84499
ideal margin in mV = (520 × C − I × 32) / (C + BL) − 2 − offset
~~~

At 32 ms this gives 48.38 and 7.98 mV at 40.4 and 80.8 mV
offset respectively. The 4 fF reference would give −10.89 mV
at double offset. Using just the outside (3.246 fF) gives
−22.92 mV at unchanged leakage.

The [stricter check](coupling.py) also removes the charge of 511
idle devices on the two active BLs and 46 off selectors on their
two joined straps for the entire 120 ns. Allow 0.5 fA per selector,
from 50 µA divided by 10¹¹ as a scale in Lee Fig. 6. This is a
proxy at unspecified field bias. Count all currents against the
signal and take only 99% of the resulting charge. Keep the double
offset and 2 mV loss.

| Stress relative to that check | Additional margin, mV |
| --- | ---: |
| Base, 32 ms | 7.074 |
| Selector off current 5 pA each | 6.166 |
| 1.00 V cell supply | 3.610 |
| 2 fF added BL load | 1.476 |
| 4% less cell C, 0.5 fF more BL, 1 fA device leakage | 1.627 |
| Same three changes, 16 ms | 2.231 |
| 5% less cell C, 1 fF more BL, 1 fA device leakage | −0.476 |
| 10% less cell C | −0.493 |

Alone, 9.36% loss of C or 2.57 fF additional load exhausts
the reserve. There is no yield distribution behind this test.
Temperature, coupling, plate continuity, half-select disturb,
trapping and retention under actual bias need measurement.
The [test holds](screen/README.md#holding-both-values) are longer
than the [service refresh interval](control/README.md#refresh-interval).

**Opening and closing.** Use Lee Figs. 1, 3 and 6–9. Model an
IGO selector at 2 V and 50 µA as 40 kΩ and an IWO device at
1.1 V and 10.4 µA as 105.77 kΩ. Use 6 kΩ drive at the source.
There is no timing credit for access from the second end.

~~~text
R_WL = 6 + 1.480 + 40 + 19.9 × 1064/1024 kΩ
C_WL = 16.381 + (94.4 + 33.2) × 1064/1024 fF
R_BL = 0.0167 × 128 + 2.7 × 12/8 + 8.128 + 40 kΩ
WL transition = ln(100) × 0.001 × R_WL × C_WL = 46.757 ns
~~~

In [square.py](square.py) lump the BL load behind that entire
resistance. Use charge sharing through the access device, then
the exact two-pole step to restore the cell with 1% residual.
Add twice the 1.1 ns amplifier and 1.8 ns precharge terms scaled
by BL / (0.128 × 87 + 1.1). Opening including restore takes
63.866 ns, closing takes 54.066 ns, total 117.932. This model
has only 2.068 ns for additional delay. At one quarter access
current it misses the 120 ns target at 129.627 ns.

[The distributed estimate](coupling.py) places the two straps,
off-deck stub, posts, selector and BL in a branched network of
π sections. For charge sharing put a unit of charge on the far
cell, float the source and observe the amplifier. For the driven
steps observe the far cell or WL tip. Sum the absolute transient
terms in the capacitance-normalized eigenbasis to bound settling
within 1% of the final change. Include two WL transitions and
the same amplifier and precharge terms as before.

| Distributed model | WL ns | Share ns | Restore ns | Total ns |
| --- | ---: | ---: | ---: | ---: |
| Lower deck | 33.90 | 2.65 | 6.52 | 88.74 |
| Upper deck | 33.90 | 2.68 | 6.92 | 89.18 |
| Upper, quarter access current | 33.90 | 8.90 | 13.28 | 101.75 |
| Above with R ×1.25, selector ×1.10, WL C ×1.10, +1 fF | 41.55 | 9.07 | 13.71 | 118.13 |
| Quarter current, R ×1.50, selector ×1.25, WL C ×1.20, +2 fF | 51.43 | 9.28 | 14.31 | 139.16 |
| Upper, twice selector resistance alone | 58.26 | 3.46 | 10.78 | 142.54 |

R means wire resistance. Doubling the nominal section count from
eight to sixteen changes the cycle by under 0.02 ns. These linear
models share the same uncertain inputs. They cannot establish
timing with a nonlinear access current, decoder load and noise.
Use 1.6 V local VPP, −0.6 V inactive WL and selects up to 2.5 V
as in Lee Fig. 7. Charge pumps and device reliability at these
biases still need circuit work.

## Queue banks

Give each of 16 ports 16 whole-page slots. Split each 128-byte
beat into eight independently addressed 16-byte slices. Write
all eight together. For beat b select bank b mod 2 in each slice
and word 16 × slot + floor(b/2). The queue occupies
16 × 2 × 8 × 256 × 16 = 1,048,576 bytes using single-port banks.

With the 24 ns receive delay each fill starts on an even local tick.
A read descriptor starts on an odd tick t. In slice s, read beat b of
part p at t + 32p + b + 4s ns. Parts 0 and 1 are consecutive stripes
for attention. A dense product uses only part 0 and can wrap into
the next slot. Fills and reads keep opposite bank parity because
the eight slice offsets are even. Preserve parity at the vocabulary
gathers, including one clock of padding where necessary.

[distribution.py](distribution.py) checks the page, port, slot,
word and time of every read. The first check compares the times
of matching words, using the fact that both sides advance by
one beat per ns. A second, slower check keeps a live tag at
each physical address. The overlap columns count simultaneous
reads and writes on one port and slice. The table uses the standard
refresh program. Both refresh settings now give the same
counts. Earlier refresh moves the barrier into the drain.

| Program | 16-byte reads | Overlap | Same bank | Same bank with writes one clock late |
| --- | ---: | ---: | ---: | ---: |
| 14 panels, layer | 8,785,920 | 6,142,647 | 0 | 6,142,688 |
| 14 panels, vocabulary | 8,224,768 | 6,568,052 | 0 | 6,577,200 |
| 15 panels, layer | 8,785,920 | 6,268,934 | 0 | 6,269,796 |
| 15 panels, vocabulary | 8,224,768 | 6,822,896 | 0 | 6,837,952 |

A read is at least 35 ns after the same word's fill. The schedule
can release a page credit before the final slice leaves. Even so,
the next fill of a word is at least 47 ns after its last read in
the layer and at least 401 or 417 ns later in the two vocabulary
programs. The columns at 4s replace most of the long register
chains for the [arithmetic panels](dot/README.md#operand-delivery).
Metadata also leaves in slices. Its last read starts at t + 59
and can settle at t + 75 before the first vector input read at t + 96. For the full-rate
test drain all slices at once and keep the odd start.
[layout.py](layout.py) retains the undelayed control.
A one-clock error in burst arrival puts every overlap on the same
bank. Unplanned stalls require a halt and restart.

The queue needs up to 2,048 B/ns in each direction. Keep the
4,096 B/ns local allowance in addition. [An earlier version of #474](https://github.com/sdwous/lamport/blob/8b05b3e434afe819e4ac1a5bfdd100085acb7176/experiments/sf7_split_rows/README.md)
uses 4,096 GB/s for the SRAM term based on peak local traffic.
At that total across all three paths, a 14-panel drain of
3,584 B/ns plus a 2,048 B/ns fill would exceed it even without
an outgoing read. Our 8,192 GB/s includes all three. The rest of
the 3.75 MiB scratch budget after the queue is 704 pages before
reserve. Two 8 KiB FP32 tiles per panel consume 56 pages
at 14 panels and 60 pages at 15. Each writing panel needs 256 bytes per tick at peak. Four
32 × 512-bit slices per tile can take one such word on each tick.
Bank width, muxes and write masks for staggered drains require
implementation. This is only a throughput bound for non-queue
storage.

[Yokoyama, Table 10](https://www-vlsi.es.kit.ac.jp/thesis/doctor/pdf/yokoyama.pdf#page=111)
reports a 7 nm 4096 × 64 SRAM, 512 rows by 512 columns,
0.82 ns access and 29.2 Mbit/mm². Write energy is 9.1 pJ per
64 bits, higher than the 5.8 pJ read. Apply the write value
to all traffic. Our banks are wider and shallower. At 1 GHz,
cycle time including recovery must fit 1 ns. The publication
does not demonstrate that for these shapes. At 0.35 instead of
0.274 mm² per decimal MB, 14 panels still fit at $43.60.
At 0.50 the price rises to $44.97.
Restoring 0.219 pJ/bit adds 4.98 W.

## Row energy

Use [the subchannel study, p. 8](https://www.cs.utexas.edu/~skeckler/pubs/HPCA_2017_Subchannels.pdf#page=8)
for a 1.8 nJ estimate per 2 KiB row through restoration and
precharge. It also cites 5–6 nJ. The base DRAM pJ/bit value
includes array access on transferred bits. Charge additional
rows separately as a stress case.

Each of 5,920 refresh commands per token restores 32 banks
across 16 ports, or 3,031,040 bank rows total. Read and write
opens use the same grouping. Count 138 opens per layer, including
the two appended stripes, plus 126 in the head and 34 for input
and scales. Subtract two rows per transferred page. Count only
one useful page per embedding lookup even on a full broadcast.

~~~text
unused = 512 × (138 × 80 + 126 + 34)
       − 32 × (2147 × 80 + 2008 + 2) − 2 × 32 = 173,696 rows
~~~

The [price file](../../silicon/etched-rows.yaml) raises the
[ATLAS §2.2](https://arxiv.org/pdf/2604.08044) midpoint of
0.77 pJ/bit by 28%, retaining the longer-line sensitivity from
[Ha §4.8.2](https://www-vlsi.stanford.edu/people/alum/pdf/1810_Ha_DRAMEnergy.pdf#page=75).
The proposed bitline has fewer cells than either LPDDR4 case
in that comparison. Use this as an allowance for internal buses
and the different selection scheme. A full charge on one
differential leg of 166.590 fF plus 55.608 fF for the serial
line at 0.77 V is 0.132 pJ. The increment is 0.2156 pJ.
The serial estimate allows two parallel tracks each 156 µm,
four terminal loads and the two contacts. At 14 fF per array
tap the energy is 0.227 pJ. This exceeds the increment. Charging
both legs per operation can exceed it as well. The estimate
needs activity and rail-by-rail measurement. Prefetch registers
and redundant contacts are also charged separately.

For stress, replace 1,600 GB/s × 0.9856 pJ/bit by the raw rate
2,048 GB/s × 1.1264 pJ/bit, times eight bits per byte. Use
[opens](layout.py) for each program. Frequent refresh gives
4,014,080 rows per step. The 15-panel head opens 136 groups,
giving 178,816 unused rows. Divide by the shorter engine times
of 9.627485 and 9.211137 ms, rounded down. Hold other loads at
their priced values, including full compute and the prefetch
registers. Multiply extra rows by the same 1.28 factor as payload.

| Panels | Refresh | nJ per row | Refresh W | Unused W | Total W |
| ---: | --- | ---: | ---: | ---: | ---: |
| 14 | Standard | 2.304 | 0.725 | 0.042 | 97.01 |
| 14 | Standard | 7.680 | 2.418 | 0.139 | 98.80 |
| 14 | Frequent | 2.304 | 0.961 | 0.042 | 97.24 |
| 14 | Frequent | 7.680 | 3.202 | 0.139 | 99.58 |
| 15 | Frequent | 7.680 | 3.347 | 0.149 | 103.42 |

**Where does the heat go?** [film_energy](coupling.py) charges
both bitlines and the selected cell at 1.1 V with 1 fF extra
per line. Allow 16 × 24 WL loads per bank at 2.2 V and both
selected arms at 0.25 fF per gate plus their leads. Charge CV²
for a full excursion in each case. The split per activated
bank is 1.173 nJ on BLs, 0.277 nJ on WLs and 0.064 nJ on
selection. For the adverse case use 3 fF extra, 3.3 V WL
and 1 fF gates. The sum rises from 1.514 to 2.301 nJ.

Apply that to all 19,040 group openings on the compressed
8,795,919 ns trace, 512 banks each. Add one reversal on every
physical write bit. This gives 1.68 or 2.55 W (7.70% or
11.70% of the stressed array allowance). The rest could include
the sense circuits, decoder, I/O, refresh and margins. This
only locates switched capacitance. Heat from leakage, pumps
and short-circuit current could change it substantially. Check
up to 75% of array energy in those films and show the 100%
failure below.

## External connections

Use [the 12 nm ODSA design target, p. 3](https://146a55aca6f00848c565-a7635525d40ac1c70300198708936b4e.ssl.cf1.rackcdn.com/images/ea3d176e1913e1d255f9d13ab88ec9a7f80cd58b.pdf#page=3)
of 9 Tb/s/mm² and 0.5 Tb/s/mm along the edge. A unidirectional 256 Gb/s
slice requires 0.02845 mm² and 0.512 mm. Round the area up to
0.03 mm² and allocate that much again for translation, clocks,
control and growth. Place a 0.10 × 0.60 mm rectangle per slice
in the [thermal map](spreading.py). The reference describes a
tape-out in progress. It does not give a routed 7 nm macro.

Use the [BlueLynx release](https://www.prnewswire.com/news-releases/blue-cheetah-demonstrates-industry-leading-silicon-proven-die-to-die-interconnect-solution-for-chiplets-301831103.html)
for the separate comparisons at 0.15 mm² per slice, 0.5 pJ/bit,
2 ns PHY latency, 25 mm organic reach and 16 Gb/s per wire.
No combination of these limits is assured. The [BoW convention,
§§8.5–8.7](https://opencomputeproject.github.io/ODSA-BoW/bow_specification.html)
gives separate TX and RX. Reserve AUX and FEC positions. Take
no credit for error correction on the link.

~~~text
6 TX + 6 RX for peers, 1 TX + 1 RX for host
area = 14 × 0.06 = 0.84 mm²
energy = 14 × 16 × 16 × 0.5 / (184.8 × 8) = 1.2121 pJ per accounted bit
~~~

Round up to 1.22. Returning to 0.15 mm² per slice grows
the estimate to $46.08. Using 0.7 pJ per physical bit instead
of 0.5 adds 0.717 W before rounding.

The [staggered map](layout.py) has 43 columns 69.5 µm apart,
with 62 or 61 sites at 80 µm pitch. Inset odd columns by
40 µm along their length. The 2,645 positions in 3,120 × 5,040 µm
have at least 80 µm center spacing and 55 µm clear beyond
a 50 µm pillar to the die edge. The 306 signals include 26
controls. Reflect east and west to connect peers with opposite
directions. Put the host connection on the north edge.
See [Samsung Electro-Mechanics](https://www.samsungsem.com/global/product/substrate/package-substrate/fccsp.do)
for a sample 80 µm FC-CSP process and [Siemens, Fig. 18](https://site.eet-china.com/RC/Siemens_EDA_3DIC/paper/The-smart-path-to-chiplets-using-hierarchical-device-planning-and-pin-regions.pdf#page=25)
for staggered placement. This requires finer features than
the [90 µm comparison](https://sweden.kyocera.com/uploads/eu/DB_SC_FCBGA_organic_substrates_A4_2024_web.pdf#page=1).

At 1 mm gaps two rows of four stacks occupy 15.48 × 11.08 mm.
A 26 × 18 mm substrate fits the 503.19 mm² allocation. Allow
3 mm out and back, 6.04 mm between row centers and two
0.85 mm escapes to turn the ring ends. This uses 13.74 mm
of the 25 mm budget. Rotate one row and remap the lanes to
face host connections outward. Substrate turns, skew, crosstalk,
return paths and the achievable package price are unresolved.

On the wafer, [routes](rails.py) assigns a separate via to
every signal. Use a single bend on an escape layer beneath
the supply leads. Across all 306 routes the longest rectilinear
run is 83.5 µm. The largest X and Y excursions separately are
14 and 78 µm. Closed bounding boxes have at least 55.5 µm
of separation. The center distance to the nearest supply post
is at least 16.12 µm at an endpoint and 12 µm on a path. With
2 µm traces, 8 µm diameter signal ends and 14 µm feed posts,
both checks leave more than 2 µm. Lead boxes are at least
46 µm apart. This check covers the upper redistribution layers,
excluding line ends at inner vias, power-plane anti-pads and
connections on the logic die.

## Supply and return

The [DC calculation](rails.py) compares three coupled sheets
on **each** of supply and return. Treat every watt as a fixed
current at 0.63 V, the ASAP7 slow corner. This maps several
voltage domains to one equivalent current for a stress check.
It supposes the package can provide the required headroom
for DC drop. Separate pins and voltages, regulators and
time-varying currents need their own solution.

Use 1,169 incoming feeds and 1,170 returns. Give no power
credit to the additional contacts used around signal wires.

* Model 13 mΩ for an 80 µm diameter, 80 µm high C4 in
  [the connection table](https://gtcad.gatech.edu/www/papers/lingjun-tcpmt22.pdf#page=4).
  Scale length over area to 50 × 50 µm to estimate 20.8 mΩ.
  This transfers resistance across bump shapes and materials.
  Add a 12 × 2 µm copper lead, 34 µm along alternating
  directions by column then 12 µm out, plus a 14 µm round
  through-connection 6 µm high. Insulate the lead layer from
  the landing above. At the resistivity below the branch
  needs 62.556 mΩ. Use 63 mΩ.
* Use [copper conductivity, Table IV](https://hajim.rochester.edu/ece/sites/friedman/papers/TCPMT_21_RDL.pdf#page=5)
  and [the 20 °C temperature coefficient](https://nvlpubs.nist.gov/nistpubs/Legacy/circ/nbscircular31e4.pdf#page=12)
  to get ρ = (1 + 0.00393 × 65) / (5.88 × 10⁷) Ω m.
  On the back use two 9 µm planes per polarity, each with
  52% effective width after clearances. Hot equivalent sheet
  resistance is 2.281 mΩ/square, rounded up to 2.3. One further
  layer for escape makes six with the leads. Compare
  [Amkor's trace dimensions](https://www.semiconductorpackagingnews.com/uploads/2/2025_SPN_White_Paper_-_Current_Characterization_Of_Various_Cu_RDL_Designs_In_WLP.pdf#page=2),
  [Table 1 for polymer vias](https://pmc.ncbi.nlm.nih.gov/articles/PMC10575375/)
  and [Lau, Fig. 11](https://imapsource.org/article/74588-state-of-the-art-and-outlooks-for-2-3d-ic-integration/attachment/157004.pdf#page=4)
  for six metal layers on another structure.
* On the logic face require two top power layers, one per
  direction, each 3.5 µm thick, 20 µm stripes, one stripe
  per polarity every 48 µm. Budget 15 mΩ/square against 14.64
  in bulk. This asks for more copper than the 6 µm wide,
  50 µm pitch redistribution example in Table IV. It is a
  requirement for the SF7 transfer, outside the local ASAP7
  place and route. A 30 mΩ sheet comparison follows below.
* For memory power grids require 120 mΩ/square in each
  direction. At the same resistivity that takes 0.178 µm
  effective copper per direction and polarity. Two layers
  each 0.5 µm thick with 36% width per polarity would suffice
  in bulk. These are in addition to the array and data layers.
  Fine wiring, vias and barriers can raise sheet resistance.
* In each band put 64 package vias at 12 µm pitch.
  For port i, band j and position t, centers in µm are
  x = 30 + 768 (i mod 4) + 12 t and
  y = 30 + 1,248 floor(i/4) + 156 j. The 8,192 sites include
  3,952 supplies, 3,934 returns and 306 signals. A 5 µm
  copper core has 3.5 µm to the edge of its reservation.
  See [Fraunhofer IZM](https://www.izm.fraunhofer.de/content/dam/izm/de/documents/Abteilungen/ASSID_All_Silicon_System_Integration_Dresden/ASSID_flyer_online%282a%29.pdf#page=4)
  and [UMC p. 18](https://old.hotchips.org/wp-content/uploads/hc_archives/hc24/HC24-Tut2-Die-Stack/HC24.27.210-Foundry-Yu-UMC.pdf#page=18)
  for different via geometries and stress. Each requires
  local clearance and a new stress study.
* Scale [CEA-Leti's via](https://www.leti-cea.com/cea-tech/leti/english/Pages/What%27s-On/News/Heterogeneous-packaging-Optimizing-performance-and-power-consumption.aspx)
  at 1 µm diameter, 10 µm height and 0.7 Ω median. For
  5 µm diameter and 25 µm height this gives 0.07 Ω. Double
  it to 0.14 Ω across the memory films. Add 0.0392 Ω through
  the 7 µm memory substrate. The hot bulk value is 0.03480 Ω
  for the full 32 µm. Charge a further 0.099/4 Ω between
  the memory substrate and logic. Put four contacts in a square per
  supply via within the 12 µm slot. The joint estimate
  allows more than twice the [44.2 mΩ hybrid bond model
  at 2 µm pitch](https://gtcad.gatech.edu/www/papers/tvlsi23-gauthaman.pdf#page=4)
  for a short common landing and contact variation. The contact
  yield, current sharing and added series path need extraction.

Insulate the sheet edges and interpolate each contact voltage
from four nodes. Return current with the transpose of the
same weights. Solve both polarities independently with a
cosine-mode preconditioner and add the drops. Check Kirchhoff
residuals, both interface currents, input current and
the sum of all resistive losses against the current-weighted
drop. Deposit each edge loss equally at its endpoints and the
entire external branch loss at its tap. The [thermal
model](PROCESS.md#internal-contacts) uses a reduced thermal
conductance on the 25 µm path.

### Current and temperature limits

Use [Table 4 of this Cu pillar study](https://imapsource.org/article/57291.pdf#page=7)
as a 200 mA comparison. The 105 °C projections to 0.1% failures
vary from 41,000 to 290,000 hours across their tests. This
does not rate the proposed joints. For copper vias compare
the [10⁶ A/cm² design target](https://hajim.rochester.edu/ece/sites/kose/files/journals/3D_power_2013.pdf#page=8).
That gives 196 mA for a 5 µm copper core and 7.85 mA for
1 µm before temperature, liner and crowding corrections.
At 200 mA the lead carries 8.33 × 10⁵ A/cm². These checks are
insufficient to predict electromigration life.

For a branch change R → fR the current in the changed
branch is I / (f + (1 − f) Z/R), with Z the driving point
impedance in the original grid. Apply f = 1 − 0.2 × 20.8/63
for a 20% reduction in pillar resistance or 0.8 for a 20%
reduction in the whole branch. Since Z ≥ 0, I/f bounds that
current. The direct solver checks individual changes using Z.
The [small network test](../../tests/python/test_split_rows.py)
also changes which branch is limiting. The fast results
below use the bound. Voltages and thermal losses use original
resistances. Multiple changes, crack growth and crowding
within a joint remain open.

| 8 µm mesh | Pillar mA | Via mA | −20% branch bound mA | Drop mV | Loss W |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 137.07 | 56.16 | 171.34 | 43.30 | 4.54 |
| Stress, half of array draw on logic | 149.75 | 61.08 | 187.19 | 46.65 | 5.43 |
| Stress, all on memory wafer | 149.98 | 61.86 | 187.47 | 45.62 | 5.30 |
| Stress, all on memory wafer, SRAM local | 153.24 | 63.34 | 191.55 | 46.77 | 5.34 |

The heat split within the memory wafer does not affect its
supply current. Across the 24, 12 and 8 µm meshes the local case
gives a maximum branch bound of 191.70 mA. The direct check
at 24 µm gives 189.91 mA. Taking 192 mA gives 99.58049 ×
200 / 192 = 103.73 W. The lower [thermal limit](PROCESS.md#local-heating)
sets the 102 W cap.

The 24 µm controls in `rails.py --controls` exceed 200 mA
with 0.60 V or with short direct pillar leads in the local case.
With all array draw on the memory wafer and SRAM spread, drop
is 50.82 mV with a 30 mΩ logic sheet, 49.22 mV with a 240 mΩ
memory sheet and 62.63 mV with 0.28 Ω top vias. The last
exceeds the 60 mV used for charge sharing. The logic supply
must deliver the slow-corner voltage after the drop. No
regulator, rail separation, inductance, transient response
or qualification of the physical supply paths is implied.
