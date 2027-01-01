# From a bank address to a physical row

[Design](README.md) · [Address map](layout.py) · [Cells](square.py) · [Stack contacts](bonds.py) · [Power](rails.py) · [Process](PROCESS.md)

The two memory wafers have the same layout. Each one stores two
logical planes on opposite inputs of a sense amplifier. A plane
is a choice of array and input polarity. It costs no extra bond.
Only one plane is active per port. Keeping the [same program](control/README.md)
lets us compare this arrangement to the earlier four separate
wafers at identical payload and arithmetic throughput.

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

* Use 128 levels in the same material. Select one of twelve BLs
  per arm on the memory wafer. Drive WLs from both ends with
  twelve per strap. Connect the memory to logic **after** sensing
  and prefetch. Keep 16 independent ports and 2 KiB per bank row.
* A port is 738 × 1,464 µm. Divide it into eight bands. In each
  183 µm band reserve 12 µm for through connections, then 12 µm
  for [paired signal contacts](README.md#two-paths-per-signal).
  The remaining 159 µm holds the cells and end structures.
* Along X put 64 sense pairs, each with two arms of twelve BL
  columns. Their total width is 64 × 24 × 0.476 = 731.136 µm.
  Along Y each column has 1,064 BLs in 106.4 µm. Reserve the
  last eight positions as guards. Of 66 groups of 16 usable
  positions, 64 groups carry payload, one can hold check bits
  and one is a shift spare. Four mats omit the check group.
* Each BL has 256 cells. Use 122 levels for up to 244 rows.
  Leave eight cell sites for redundancy and four for edge
  effects. The last block also leaves eight more unused. The
  scored [row repair](control/README.md#replacing-damaged-groups)
  uses capacity from the separate 5% reserve. No repair yield
  or payload is credited for any unused physical sites.

~~~text
Per port on both memory wafers
physical bits = 2 × 8 × 64 × 2 × 12 × 1064 × 256 = 6,694,109,184
primary bits with checks = 4 × 32 × 1456 × 32 × 1036 = 6,178,471,936
payload bytes = 4 × 64 × 1456 × 2048 = 763,363,328
per stack = 16 × 763,363,328 = 12,213,813,248 bytes
per memory wafer per site = 6,106,906,624 bytes
~~~

## Open bitlines

Within a port an opening selects a logical plane p, bank pairs
in one half of the range 0…31 and row r. For pair b, use mats
m = 0…15 in bank b, then 16…31 in bank b + 32. A mat supplies
32 bits from each of two payload halves per beat, and at most
one check bit. [layout.py](layout.py) maps and inverts the
coordinates as follows.

~~~text
wafer d = p mod 2                       arm a = floor(p/2)
band s = floor((m mod 16)/2)            block = floor(r/244)
sense x = 4 (b mod 16) + 2 floor(m/16) + (m mod 2)
column k = 2 block + floor(b/16)        level z = floor((r mod 244)/2)
side = (r XOR z XOR m) mod 2
BL column along X = 24 x + 12 a + k
~~~

Connect the other arm at the same k to the reference input,
with its WL off. Swap polarity for a = 1. Alternate the side
order with level and mat so the test pattern alternates along
all three axes. Arm selection shares a physical latch. Two
open rows in opposite arms cannot coexist. Close the previous
group on the next opening, including a refresh or a repeated
plane. Keep the remaining 15 bank pairs isolated when reading
one pair from a fully opened group.

For payload wire w and serial beat t in 0…31, let
`upper, local = divmod(w, 512)` and
`i, group = divmod(local, 32)`. Add 32 × upper to group.
For check wires use i = w − 1,024 and group = 64. Then set

~~~text
m = i + 16 floor(t/16)
physical = group + (1 if group ≥ skip[i] else 0)
tap along Y = 16 physical + t mod 16
~~~

One [static skip](columns/README.md) per port and i applies to
every bank and row on both wafers. The default code 65 shifts
nothing. An interior skip displaces a suffix by one physical
group. Each 32-beat transfer uses the same 1,036 logical wires.
Data, guards, omitted columns and overrun rows have distinct
inverse outcomes. No dense translation table is required.

| Check in layout.py | Count or result |
| --- | ---: |
| BL columns, excluding Y index | 24,576 |
| Full and masked opening cases | 720 |
| Enabled sense positions across masks | 196,608 |
| Wire × beat round trips on the end page | 33,152 |
| Mat selections across all bank halves, arms and blocks | 24,576 |
| Directed wire × skip cases | 68,376 |
| Live tap checks over all skips | 1,094,016 |
| Row, mat parity and beat parity patterns | 46,592 |

At a fixed beat, active BL columns are at least 24 columns apart
and selected taps in one column have stride 16. All 16,656 spans
of sixteen consecutive candidate taps checked by `burst_check`
have distinct beat positions. At width 17 there are 16,576
possible repeats when counting both normal and spare positions.
A fault across a shared amplifier, a failed selector or a short
across a bus is a different failure mode. See the [SECDED limits](ecc/README.md).

## Circuits under the cells

[US20260031132A1, Figs. 1E–H](https://patents.google.com/patent/US20260031132A1/en)
describes vertical memory above a multiplexer. [Stratum,
§6.1.1](https://arxiv.org/pdf/2510.05245#page=10) puts high-voltage
circuits below memory at 32 nm and low-voltage circuits on a
separate 7 nm die. [IMW 2026](https://doi.org/10.1109/IMW68301.2026.11532889)
studies the pitch trade-off from sub-bitline selection.
Here the BL selectors and local I/O must also fit below the
array. Keep the WL selectors at the staircase, over their wiring.
Use the 70 × 50 nm IGO selector in Lee Fig. 6 as a geometry
and resistance reference. The BL version requires a different
process sequence under the cell stack. Thermal budget, overlay,
high-voltage devices and integration of low-voltage logic with
that process remain unresolved.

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
shared latch, 0.17 per driver and 0.76 plus two driver equivalents
per local differential I/O. Those are area targets for custom
circuits. No transistor layout exists for this combination.

[The placement calculation](square.py) uses a 45.696 × 159 µm
tile containing four sense pairs. Split it between the two
26.3 µm end regions and the body in the middle. Area in µm².

| End allocation | Calculation | Area |
| --- | --- | ---: |
| Shared control | (165 × 1464 + 150 × 738) × (14/26)^0.9 / 128 | 1,576.495 |
| Drivers, both ends and selects | (16 × 2 × 128 + 192 + 96) × 0.17 | 745.280 |
| Free in both ends | 45.696 × 52.6 − above | 81.835 |

| Body allocation | Calculation | Area |
| --- | --- | ---: |
| Sense amplifiers | 4 × 1064 × 0.50 | 2,128.000 |
| I/O and one precharge per four | 1056 × (0.76 + 0.34 + 0.44/4) | 1,277.760 |
| Nine [burst registers](columns/README.md) with buffers and receivers | 9 × ((10.1331 + 2 × 0.4374) × 4 / 0.4 + 8 × 1.10) | 1,069.911 |
| Free in body | 45.696 × 106.4 − above | 386.383 |

Reserve nine register slots even in columns carrying eight
streams. Across 1.6 µm of body length, 64 latches, 16 I/O
circuits and four precharges leave 13.596 µm of width. In
11.6 µm of length this leaves 38.835 µm² above one register
slot. I/O at 0.98 instead of 0.76 still fits. At 0.76 per
sense amplifier the body misses by 720.177 µm². At 0.20 per
driver, 15 nm peripheral features or a strip exponent of 0.7,
the ends miss by 49.685, 19.159 or 125.945 µm² respectively.

### Wordline exits and etch limits

At each end allow 128 staircase treads at 180 nm each. A tile
has 4 pairs × 2 arms × 2 sets of six BLs, each set with twelve
WLs per level. Use 192 sites along X and 128 along Y for
the 24,576 separate staircase taps per end. Each of the
16 sets shares one strap per level and needs twelve selects.
After the staircase, 26.3 − 23.04 = 3.26 µm remain. At 240 nm
pitch use 190 sites across and 12 rows, reserving one pitch.
[Enumerating the contacts](square.py) gives 2,240 feeds in
2,280 positions. The remaining 0.38 µm includes the reserve.
A 110 nm hole has 70 nm clearance to the next step and at
most 93.1 depth to width for the cell films. At 250 nm feed
pitch there are too few sites. These are geometrical checks.
Staircase overlay, routing across steps, transistor contacts
and alignment to under-array decode still need a layout.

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
| 87 or 96 | 9 | 26.3453 | 87.61 |
| 112, 120, 126 or 127 | 7 | 20.5898 | 67.58 |
| 128 | 6 | 17.7120 | 57.86 |

## Cell charge and row time

**Storage.** Try a horizontal double-sided rectangular cup with
outer width 80 nm, height 60 nm and length 135 nm. Across a
238 nm half-column allocate 40 nm of gate, 20 nm of half BL,
two 15 nm transitions and 135 nm of electrode. That leaves 13 nm.
Take 5.5 nm TiN wall from the midpoint of 3.5–7.5 nm in
[US20250374567A1, Fig. 11D](https://patents.justia.com/patent/20250374567).
For the dielectric use [Seo et al.](https://doi.org/10.1021/cm1010289)
at 0.41 nm equivalent oxide thickness, 6.5 nm physical thickness
and about 2 × 10⁻⁷ A/cm² at 0.8 V. A 20 nm separation between
electrodes leaves 7 nm for a common plate and variation. The
shorter inside dimension after coating is 36 nm. A void, reduced
coverage or an isolated patch of common plate can defeat this.

For charge ignore both caps. Reduce the inside perimeter by
eight film thicknesses and allow 90% coverage. For leakage
count the full inside, outside and the film on the outside.
With lengths in nm, ε₀ = 8.85419 × 10⁻⁶ fF/nm.

~~~text
C = 3.9 ε₀ × 0.90 × (280 + 236 − 52) × 135 / 0.41 = 4.74814 fF
area for leakage = (280 + 236 + 52) × 135 × 10⁻¹⁴ = 7.668 × 10⁻¹⁰ cm²
I = 0.02 + 0.15336 = 0.17336 fA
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
BL in fF = 0.128 × 128 + 1.1 × 12/8 + 1.4 × 128/87 = 20.09377
margin in mV = (520 × C − I × 32) / (C + BL) − 2 − offset
~~~

| Cell and condition, 32 ms hold | 40.4 mV offset | 80.8 mV offset |
| --- | ---: | ---: |
| 4.748 fF | 56.77 | 16.37 |
| Same, 1.15336 fA | 55.50 | 15.10 |
| Same, 2 fF more BL load | 49.38 | 8.98 |
| Same, 1.00 V | 52.94 | 12.54 |
| 4 fF | 43.70 | 3.30 |
| 4 fF and 2 fF more BL load | 37.10 | −3.30 |
| 3.55 fF | 35.44 | −4.96 |
| Outer surface only, 2.865 fF | 22.25 | −18.15 |

The last row holds leakage at the two-surface value. The
double-offset threshold is 3.818 fF with the proposed line
and 4.197 fF at 2 fF more. No immunity to row hammer,
supply noise or simultaneous switching follows from this test.
The [test holds](screen/README.md#holding-both-values) last
longer than the [refresh interval](control/README.md#refresh-interval).

**Opening and closing.** In [square.py](square.py) use the
following lumped values from Lee Figs. 1, 3, 6–9. Use both WL
ends for loading but no dual-end speedup. The IGO selector
at 2 V and 50 µA gives a 40 kΩ switch proxy. The IWO access
device at 10.4 µA gives 1.1 V / 10.4 µA, about 106 kΩ.
Read, discharge and hold biases differ. Transfer of this
resistance throughout a transition is a strong simplification.

~~~text
R_WL = 19.9 × 1064/1024 + 40 kΩ
C_WL = (94.4 + 33.2) × 1064/1024 fF
R_BL = 0.0167 × 128 + 2.7 × 12/8 + 40 = 46.1876 kΩ
WL transition = ln(100) × 0.001 × R_WL × C_WL = 37.048 ns
~~~

For initial charge sharing use BL and cell in series through
access plus BL resistance, settling to 1%. On restore put a
6 kΩ drive ahead of the BL resistance. Place BL capacitance
before the access resistor and storage after it. Solve the
two-pole step to 1% residual. Add twice the 1.1 ns amplifier
and 1.8 ns equalization times scaled by BL / (0.128 × 87 + 1.1).
This tests a full close and open in the same 120 ns allowance
even on consecutive refreshes. The [column schedule](columns/README.md)
checks for old data still draining at each such boundary.

| Case, ns | Restore | Open incl. restore | Close | Total |
| --- | ---: | ---: | ---: | ---: |
| 4.748 fF | 7.01 | 50.36 | 42.96 | 93.32 |
| Same, half access drive | 8.48 | 53.70 | 42.96 | 96.66 |
| Same, quarter access drive | 12.31 | 61.27 | 42.96 | 104.23 |
| 4 fF, WL capacitance ×1.5 | 6.60 | 68.12 | 61.48 | 129.61 |
| 4 fF, selector resistance ×2 | 10.98 | 79.01 | 67.38 | 146.39 |
| 4.748 fF, line resistance ×2 and 2 fF extra | 8.19 | 64.69 | 56.17 | 120.86 |

Generate local VPP at 1.6 V, disabled WL at −0.6 V and selector
levels up to 2.5 V as in Lee Fig. 7. Charge pumps, analog
coupling, leakage, decoder delay and oxide reliability in a
process supporting all these devices are open issues. The
lumped check leaves 26.68 ns nominal for unmodeled delay.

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
0.274 mm² per decimal MB, 14 panels still fit at $57.86.
At 0.50 the price rises to $58.92.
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
and the different selection scheme. One full charge of 214.32 fF
plus 135.22 fF at 0.77 V is 0.207 pJ. The increment is 0.216 pJ.
The second term charges two serial tracks on **both** wafers
and four pin loads, even though the duplicated path also
has a separate charge. At 6 fF per array tap the sum rises to
0.226 pJ. That exceeds the allowance at the same voltage.
This assumes one switched leg per [differential operation](columns/README.md).
It needs extracted activity and a rail-by-rail energy analysis.
Prefetch registers and duplicate contacts have separate charges.

For stress, replace 1,600 GB/s × 0.9856 pJ/bit by the raw rate
2,048 GB/s × 1.1264 pJ/bit, times eight bits per byte. Use
[opens](layout.py) for each program. Frequent refresh gives
4,014,080 rows per step. The 15-panel head opens 136 groups,
giving 178,816 unused rows. Divide by the shorter engine times
of 9.627485 and 9.211137 ms, rounded down. Hold other loads at
their priced values, including full compute and both prefetch
arrays. Multiply extra rows by the same 1.28 factor as payload.

| Panels | Refresh | nJ per row | Refresh W | Unused W | Total W |
| ---: | --- | ---: | ---: | ---: | ---: |
| 14 | Standard | 2.304 | 0.725 | 0.042 | 100.76 |
| 14 | Standard | 7.680 | 2.418 | 0.139 | 102.55 |
| 14 | Frequent | 2.304 | 0.961 | 0.042 | 100.99 |
| 14 | Frequent | 7.680 | 3.202 | 0.139 | 103.33 |
| 15 | Frequent | 7.680 | 3.347 | 0.149 | 107.17 |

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
the estimate to $60.14. Using 0.7 pJ per physical bit instead
of 0.5 adds 0.717 W before rounding.

The [staggered map](layout.py) has 41 columns 70.5 µm apart
with 73 or 72 sites on 80 µm pitch. Inset odd columns by
40 µm along their length. The 2,973 positions in 3,000 × 5,904 µm
have at least 80 µm center spacing and 47 µm clear beyond
a 50 µm pillar to the die edge. The 306 signals include 26
controls. Reflect the east and west edges to connect peers
with complementary directions. Put the host connection on
the north edge. See [Samsung Electro-Mechanics](https://www.samsungsem.com/global/product/substrate/package-substrate/fccsp.do)
for a sample 80 µm FC-CSP process and [Siemens, Fig. 18](https://site.eet-china.com/RC/Siemens_EDA_3DIC/paper/The-smart-path-to-chiplets-using-hierarchical-device-planning-and-pin-regions.pdf#page=25)
for staggered placement. This requires finer features than
the [90 µm comparison](https://sweden.kyocera.com/uploads/eu/DB_SC_FCBGA_organic_substrates_A4_2024_web.pdf#page=1).

At 1 mm gaps two rows of four stacks occupy 15.000 × 12.808 mm.
A 26 × 18 mm substrate fits the 566.784 mm² allocation. Allow
3 mm out and back, 6.904 mm between row centers and two
0.85 mm escapes to turn the ring ends. This uses 14.604 mm
of a 25 mm length budget. Rotate one row and remap lane order
to face host connections outward. The mapping checks sites.
Escape routing, end turns, skew, crosstalk, return paths and
the achievable substrate price remain open.

## Supply and return

The [DC calculation](rails.py) compares four coupled sheets
on **each** of supply and return. Treat every watt as a fixed
current at 0.63 V, the ASAP7 slow corner. This maps several
voltage domains to one equivalent current for a stress check.
It supposes the package can provide the required headroom
for DC drop. Separate pins and voltages, regulators and
time-varying currents need their own solution.

Use 1,333 incoming feeds and 1,334 returns. Give no power
credit to the additional contacts used around signal wires.

* Model 13 mΩ for an 80 µm diameter, 80 µm high C4 in
  [the connection table](https://gtcad.gatech.edu/www/papers/lingjun-tcpmt22.pdf#page=4).
  Scale length over area to 50 × 50 µm to estimate 20.8 mΩ.
  This transfers resistance across bump shapes and materials.
  Add a 16 × 4 µm copper lead, 34 µm along alternating
  directions by column then 12 µm out, plus a 14 µm round
  through-connection 6 µm high. Insulate the lead layer from
  the landing above. At the resistivity below the branch
  needs 36.978 mΩ. Use 38 mΩ.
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
* In each band put 60 external vias on 12 µm pitch. For port i,
  band j and position t, centers in µm are
  x = 39 + 738 (i mod 4) + 12 t and
  y = 30 + 1,464 floor(i/4) + 183 j. The 7,680 sites include
  3,688 supplies, 3,686 returns and 306 signals. A 5 µm
  copper core has 3.5 µm to the edge of its reservation.
  See [Fraunhofer IZM](https://www.izm.fraunhofer.de/content/dam/izm/de/documents/Abteilungen/ASSID_All_Silicon_System_Integration_Dresden/ASSID_flyer_online%282a%29.pdf#page=4)
  and [UMC p. 18](https://old.hotchips.org/wp-content/uploads/hc_archives/hc24/HC24-Tut2-Die-Stack/HC24.27.210-Foundry-Yu-UMC.pdf#page=18)
  for different via geometries and stress. Each requires
  local clearance and a new stress study.
* Scale [CEA-Leti's via](https://www.leti-cea.com/cea-tech/leti/english/Pages/What%27s-On/News/Heterogeneous-packaging-Optimizing-performance-and-power-consumption.aspx)
  at 1 µm diameter, 10 µm height and 0.7 Ω median. For
  5 µm diameter and 20 µm height this gives 0.056 Ω. Double
  that to 0.112 Ω per memory wafer. The hot bulk figure is
  0.04350 Ω over both wafers. Use four contacts per power
  path per join at 0.099 Ω each from the connection table.
  Four centers in a 2 × 2 pattern at 4 µm pitch fit inside
  the 12 µm reservation. They need a common pad on each face.

Use the resistance of half a via from the rear grid to B
(0.056 Ω), two half vias and a parallel group of four contacts
to A (0.13675 Ω), then half a via and another group of four to
logic (0.08075 Ω). This places electrical taps at mid-depth on
both wafers. The physical position of each device plane makes
that an approximation. The middle path traverses both cell
films. [The thermal model](PROCESS.md#internal-contacts) uses
that path with reduced heat conductance.

Insulate the sheet edges and interpolate each contact voltage
from four nodes. Return current with the transpose of the
same weights. Solve both polarities independently with a
cosine-mode preconditioner and add the drops. Check Kirchhoff
residuals, all three interface currents, input current and
the sum of all resistive losses against the current-weighted
drop. Deposit each edge loss equally at its endpoints and the
entire external branch loss at its tap.

### Current and temperature limits

Use [Table 4 of this Cu pillar study](https://imapsource.org/article/57291.pdf#page=7)
as a 200 mA comparison. The 105 °C projections to 0.1% failures
vary from 41,000 to 290,000 hours across their tests. This
does not rate the proposed joints. For copper vias compare
the [10⁶ A/cm² design target](https://hajim.rochester.edu/ece/sites/kose/files/journals/3D_power_2013.pdf#page=8).
That gives 196 mA for a 5 µm copper core and 7.85 mA for
1 µm before temperature, liner and crowding corrections.
At 200 mA the lead carries 3.125 × 10⁵ A/cm². These checks are
insufficient to predict electromigration life.

For a branch change R → fR the current in the changed
branch is I / (f + (1 − f) Z/R), with Z the driving point
impedance in the original grid. Apply f = 1 − 0.2 × 20.8/38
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
| Nominal | 137.25 | 65.17 | 171.56 | 48.84 | 4.65 |
| Stress, half memory energy on logic | 148.46 | 70.54 | 185.58 | 51.75 | 5.40 |
| Stress, 50.1% on B | 148.68 | 72.08 | 185.84 | 49.67 | 5.02 |
| Stress, 55% on B | 148.68 | 72.24 | 185.85 | 49.52 | 4.99 |
| Stress, all SRAM local | 152.74 | 74.69 | 190.92 | 51.35 | 5.08 |

Across the 24, 12 and 8 µm meshes the local case gives a
maximum branch bound of 191.44 mA. The direct check at 24 µm
gives 189.81 mA. At 0.60 V the 24 µm bound exceeds 200 mA.
Using the comparison current gives 103.33049 × 200 / 191.44 =
107.95 W. The lower [heat limit](PROCESS.md#local-heating)
sets the 104 W cap.

At 50.1% on B, the 24 µm controls in `rails.py --controls`
give 57.08 mV with a 30 mΩ logic sheet, 57.93 mV with
64 mΩ leads and 72.67 mV with twice the via resistance. The
last case exceeds the 60 mV allowance used for cell charge.
The delivered 0.63 V logic corner requires a supply set above
that voltage. Local regulation, high voltage generation,
inductance, noise and physical source and return paths for
each supply still require design and qualification.
