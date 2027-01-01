# From a bank address to a physical row

[Design](README.md) · [Address map](layout.py) · [Cells](square.py) · [Stack contacts](bonds.py) · [Power](rails.py) · [Process](PROCESS.md)

A 24 nm square pitch is the main cost bet in this design.
At 25 nm with the same local fill, the estimate rises from
**$101.53 to $110.12**. The following checks give the required
dimensions, signal margin and current distribution. They do not
establish that one process can produce them all.

## Counting cells

Allocate a memory port 834 × 1,200 µm and a contact strip
18 × 1,200 µm. Tile them four by four with a 24 µm rim.
Each of the 32 columns of mats has 65 rows. The two ends
supply half a row apiece. Per port per plane this gives
32 × 64 × 1,024 × 728 bits, or **182 MiB**. The same capacity
is 64 banks of 1,456 [2 KiB rows](https://arxiv.org/pdf/2604.08044#page=7).

| Per mat | Payload | Check | Repair | Dummy | Physical |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bitlines, 24 columns of mats | 1,024 | 16 | 16 | 4 | 1,060 |
| Bitlines, 8 columns of mats | 1,024 | 0 | 16 | 4 | 1,044 |
| Wordlines | 728 | 0 | 4 | 4 | 736 |

The [previous 488-row mat](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/ARRAY.md#counting-cells)
used 32 spare bitlines and eight spare wordlines. Use the
[1,456 rows and four spare wordlines of #505](https://github.com/inferphysics/lamport/pull/505).
[Ha, §3.3 and §4.8.2](https://www-vlsi.stanford.edu/people/alum/pdf/1810_Ha_DRAMEnergy.pdf#page=44)
describes 16 column spares and eight row spares for a smaller
512 × 512 mat and studies 768-cell bitlines. This proposal
reduces repair capacity per bit. Keep the four dummies per
dimension by analogy to bitlines in [WO 97/28532, p. 31](https://patentimages.storage.googleapis.com/23/fb/40/50d7383a49c8cb/WO1997028532A1.pdf#page=31).
The [5% service reserve](README.md#row-order-and-space) is separate.
There is no recovery credit in the yield estimate.

Within each side of 16 columns, give only the first twelve
the extra 16-line group. Both widths are multiples of four.
Keep each width through the stack of 65 mats.

~~~text
33,152 data and check positions + 640 spare and dummy = 33,792
33,792 × 65 × 736 = 1,616,609,280 physical cells per port and plane
33,792 × 0.024 + 33 × 0.696727… = 834 µm
65 × 736 × 0.024 + 64 × 0.810 = 1,200 µm
cell fraction = 1,616,609,280 × 0.024² / (834 × 1,200) = 93.0423%
~~~

For the area sweep round that fraction up to 93.1%. Use the
actual dimensions above for scoring. This requires circuitry
**under** the array. The lateral gaps alone cannot hold it.

## Open bitlines

With a shared strip of sense amplifiers between neighboring mats,
opening the wrong two wordlines at once destroys the reference
for sensing a bit. [DRAMScope, Fig. 9](https://scale.snu.ac.kr/papers/2024-04-Conference-ISCA-DRAMScope.pdf#page=8)
shows paired ends. [WO2020159800A1, Fig. 5](https://patents.google.com/patent/WO2020159800A1/en)
describes nonadjacent stripes that can be open concurrently.
The particular 16-way grouping below is a proposal.

One 4 KiB page takes banks b and b + 32, with b in 0–31.
Use the left 16 mat columns for b and the right 16 for b + 32.
A 120 ns opening selects a half (pairs 0–15 or 16–31) and row
r in 0–1,455. Activate both sides of the same wordlines.

~~~text
logical stripe k = 4 × (b mod 16) + 2 × floor(b/16) + floor(r/728)
wordline         = r mod 728
sense strips     = (k − 1) mod 64 and k
~~~

For k = 1 through 63, activate mat row k. Its even bitlines
use the preceding strip and its odd bitlines use the following
strip. For k = 0, activate row 0 on odd bitlines and row 64
on even bitlines. Their other halves are dummies. The two ends
supply one 1,024-bit data row per mat column together. No extra capacity
is claimed. For one opening k has one residue modulo four.
This gives 16 disjoint pairs of strips, including at wraparound.
Grouping adjacent codes 0–15 instead creates 15 conflicts.

Each bank supplies 16 beats. Take bank b first, then b + 32.
Let j be the beat within one bank. Each side has 16 mat columns.
Assign one wire to every group of sixteen bitlines. Consecutive
bitlines leave on different transfers. Alternate polarity across
mat columns so both ends contribute at every beat. The data and
check patterns in the raw lane keep the same beat parity.

~~~text
For data wire w in 0–1023
    upper, local = divmod(w, 512)
    mat, group   = divmod(local, 32)
    group       += upper × 32
For check wire w in 1024–1035
    mat, group   = w − 1024, 64
For both
    column on side = mat
    bitline = 16 × group + (j XOR (mat mod 2))
~~~

The physical circuit needs a 16-to-1 column select at each wire.
Mask unselected banks on writes. Refresh both halves at every
row and plane, including reserved pages. The [permutation test](layout.py)
checks all bank-row combinations and all beats and wires on
both sides for interior and end codes, then all concurrent opens.
It cannot check wordline drive, address noise or sense margin.

[Bit interleaving in SRAM](https://users.ece.cmu.edu/~bgold/papers/avf-asgi07.pdf#page=2)
motivates a locality test. Over all 49,008 horizontal windows of
length 16 in the distinct used row types of one side, no transfer
sees two live bits in the window. This holds before remapping.
The [codec](ecc/README.md) can correct one bit in each transfer.
At length 17, all 16,320 interior start positions put both endpoints
on the same beat. A two-bit error in that word triggers an alarm.

For column repair, route to a spare in the **same mat at the
same tap modulo 16**. This preserves the beat and the sensing
polarity. Place the four dummy lines between mats, after the
spare group. The [repair check](layout.py) includes every
spare and primary at once on one side. All 16,881 windows of
length 16 pass, including those between neighboring mats. Disabling
unused spares, replaced lines and end halves can only remove bits.
Deleting all four dummy lines gives 120 violations. Both sides
use identical geometry and different beats. This is a sufficient
constraint on repair, with no assumption that every fault can be
repaired. Vertical clusters, coupling, arbitrary remapping and
multiple faulty wires are outside this check.

## Circuits under the cells

Use [Tokyo Electron's November 2026 guide, p. 65](https://www.tel.com/ir/library/investors-guide/hq95qj0000000734-att/InvestorsGuide_E20261109_rev02.pdf#page=65)
for the 4F² vertical channel transistor (VCT) roadmap with F = 12 nm
and a 24 nm capacitor pitch. Use 24 nm in both directions.
[AlixLabs](https://alixlabs.com/2026/12/17/alixlabs-demonstrates-square-hole-array-patterning-for-4f%C2%B2-dram-capacitors/)
discusses square patterns and further pitch scaling. Patterning
alone says little about a finished memory. This is a future design.

Follow [Samsung's IEDM 2023 6-3 demonstration](https://doi.org/10.1109/IEDM45741.2023.10413772)
of a vertical oxide channel on top of peripheral transistors on
the same wafer. The transistor uses indium gallium zinc oxide
(IGZO). There is one memory wafer, including periphery, per plane.
The [separate-wafer sensitivity](PROCESS.md#the-risk-of-a-later-node)
shows what happens if that integration fails. Use [Lee et al.,
Table 2 and Fig. 2](https://doi.org/10.1109/JXCDC.2026.3704358) for a square alternative and 4-bitline
sense and 8-wordline driver groupings. Their silicon device,
pitch convention, process and bonded options differ. Their 2.79F
notation would map 24 nm to F = 8.60 nm, **not** 12 nm. The price
study includes that interpretation too.

[The area check](square.py) adapts dimensions from DreamRAM
([parameters](https://github.com/harvard-acc/DreamRAM/blob/5ba234cbe2c8b1460694917c7ae347d6c02a13ca/tech.py#L19-L74),
[scaling methods](https://github.com/harvard-acc/DreamRAM/blob/5ba234cbe2c8b1460694917c7ae347d6c02a13ca/tech.py#L149-L176),
[bank geometry](https://github.com/harvard-acc/DreamRAM/blob/5ba234cbe2c8b1460694917c7ae347d6c02a13ca/hbm.py#L162-L227)).
Use the 0.9 exponent in the dimension methods for all four
blocks. The separately declared 0.7 strip parameters would
give larger strips. Account for the change in pitch relative
to their 47 nm bitline and 41 nm wordline spacings at F = 16.
On the narrow mat, the repeat including gaps is 25.753 × 18.474 µm.
With s = (12/26)^0.9, all lengths below are in µm.

~~~text
base sense height H = 11 s × (47 × 12 / 16) / 24
sense = max(1.26 H, H + 2 × (65 − 8) × 0.024) = 10.792
space = 18.474 − sense
groups per driver column = floor(space / (8 × 0.024)) = 40
driver columns = ceil((736 / 8) / 40) = 3
drive = 3 × 5 s × (41 × 12 / 16) / 24 = 9.583
remaining rectangle = (25.753 − drive) × space = 124.21 µm²
decode = 2 s × (82.5 × 1,200 + 150 × 834) / (32 × 64) = 109.13 µm²
~~~

Charge two full pairs of decoders per port. Allocate only 64
repeats per column, leaving the two outside half rows for the
extra drivers. The narrow tile has **15.09 µm²** left for local
overheads. This is aggregate decoder area, requiring distributed
decoding. Raising the peripheral feature to 13 nm gives a
24.47 µm² deficit. Increasing both base strips by 10% gives a
4.53 µm² deficit. The sense band needs one local line per group
of 16 plus the overhead above eight. If differential signaling
requires 130 such lines inside the band, it misses by 49.94 µm².

For the vertical pickups use staggered tracks in each gap.
Assign line k to track 3(k mod 2) + (floor(k/2) mod 3).
The next contact on a track is 144 nm away. Six tracks at
112 nm need 672 nm, below both gap widths. The [check](square.py)
leaves intersections empty and fails at 117 nm. With two tracks
per side it passes at 96 and fails at 97 nm. The arrangement
alternates driven ends and sensing edges, compare [US 2025/0338510](https://patents.google.com/patent/US20250338510A1/en)
and [US 11,031,405, Fig. 3](https://patents.google.com/patent/US11031405B2/en).
These are required spacings, with no enclosure or process rule
check. In separate directions at 112 nm track pitch the narrowest
mat has 77 tracks left after 130 differential wires and 16 selects.
Half the port height has 3,249 left after 2 × 1,036 and 36 controls.
These counts omit turns, power, shields and repeaters.

## Cell charge and row time

The electrode must deliver enough charge after leakage and adjacent
line noise. Take a cylindrical exterior 11 nm across, 1.10 µm
high. Its 100:1 aspect ratio is aggressive even by the examples
in [US 12,193,208](https://patents.justia.com/patent/12193208).
Use 5 nm physical dielectric on each side, leaving 3 nm between
coated pillars. That gap must take the counterelectrode and process
variation. The plate can be shared. Etch taper, supports, film
conformality and plate resistance can invalidate this choice.

[The 2030 target discussed here](https://doi.org/10.1021/acsaelm.5c02598)
is 0.30 nm oxide-equivalent thickness (EOT). It needs effective
relative permittivity 65 at 5 nm. For the [charge budget](square.py)
apply planar EOT to 90% of the inner sidewall, giving
3.9 ε₀ × 0.9 π × 11 × 1,100 / 0.30 = **3.938 fF** when
lengths are converted from nm. A uniform coaxial film would
give 5.536 fF. Do not spend the difference.

Use 1 fA per cell from [IEDM 2023](https://doi.org/10.1109/IEDM45741.2023.10413772) at 85 °C. Charge
another 2 × 10⁻⁷ A/cm² on the **entire** sidewall for 1.076 fA
total. That density is from a different HfO₂/TiO₂ film at 0.8 V
with about 6.5 nm physical thickness and 0.41 nm EOT, described
in the [introduction to this study](https://doi.org/10.1021/acsaelm.6c00060).
It does not establish the joint leakage, temperature and thickness
target. A 6.5 nm film on this same geometry would leave zero gap.
The reported vertical device also needs negative off bias. Generating
that bias and protecting the rest of the circuitry need work.

Reproduce the half-shield reference in [Lee et al., Table 5](https://doi.org/10.1109/JXCDC.2026.3704358)
before changing any dimensions. Its 132.5 mV initial swing with
11.56 fF on the bitline at 1.1 V corresponds to an effective
3.669 fF in a charge divider. Subtract 71.5 mV of charge loss
and a further 15.03 mV to match the 45.97 mV residual. Subtract
the authors' 40.4 mV offset to recover 5.57 mV. Transfer the
entire loss and then add retention leakage, with possible overlap.

~~~text
C_BL = 11.56 × 736/1,280 + 3.3 × (12/26)^0.7 = 8.568 fF
M = (550 C_cell − t_ms I_fA) / (C_cell + C_BL) − 86.53 − offset_mV
~~~

The last capacitance term adds the DreamRAM sense load even if
the first term includes part of it. The following rows use a
32 ms hold. The second offset is twice the cited 3σ value.
Neither offset translates directly to a die failure probability.

| Cell | Bitline fF | Margin mV at 40.4 | At 80.8 |
| --- | ---: | ---: | ---: |
| 3.938 fF, 1.1 V | 8.568 | 43.51 | 3.11 |
| Same with 1 fF more wiring | 9.568 | 30.89 | −9.51 |
| Full-length reference load | 11.56 | 10.60 | −29.80 |
| 3.938 fF, 1.0 V | 8.568 | 27.76 | −12.64 |

At 1.1 V on the proposed bitline the two minimum capacitances
are 2.652 and 3.836 fF. Reducing the height to 660 nm gives
2.363 fF and fails both. At 0.35 nm EOT and full height the
first margin is +25.63 mV at 8.568 fF but −4.94 mV at 11.56 fF.
The silicon study does not characterize IGZO traps, dynamic
threshold shifts, plate coupling, refresh tails or the actual
shield layout. The design needs device characterization and
a full array noise simulation.

For a line delay sensitivity take the **6F² D1b** reference
in Lee et al., Fig. 5 of the appendix. Scale both resistance and
capacitance by the cell count ratio. Sum two lumped times to 1%.

~~~text
ln(100) × [81.2 × 30 × (1,060 / 1,024)²
         + 49.6 × 25 × (736 / 1,280)²] / 1,000 = 13.91 ns
~~~

Inputs are kΩ and fF. At 3× resistance and 1.5× capacitance it
becomes 62.59 ns. A full 1.1 V charge at 0.5 µA average cell
current takes another 8.66 ns. This leaves 48.75 ns of the 120 ns
for decode, precharge, latch, restoration, equalization and
turnaround beyond these proxies. The 0.5 µA is a requirement
in this example. Sustaining it throughout the write is harder
than achieving a peak current. At 6× resistance and 1.5×
capacitance the lines alone exceed 120 ns. No assertion here
proves a particular row cycle or the shorter test-mode hits.

## How sensitive is the area?

Grow the port at fixed aspect ratio, then add the original
strip and rim. Update the time-based test charge. These are
area sensitivities only. Recompute the reticle map, routing and
timing before using a larger rectangle.

| Change at fixed process prices | Die mm² | USD per card |
| --- | ---: | ---: |
| Selected | 16.755 | 101.53 |
| Restore 32 column spares | 16.993 | 102.98 |
| Add one mat row | 16.996 | 103.00 |
| Double check positions on wired mats | 16.931 | 102.60 |
| 82% cell fill | 18.959 | 115.31 |
| 25 nm square | 18.137 | 110.12 |
| 27 nm square | 21.087 | 128.89 |
| Previous 800 nm² cell | 23.099 | 141.92 |
| 1,000 nm² cell | 28.758 | 179.30 |
| Commodity DDR5 extrapolation | 27.001 | 167.61 |
| Same with 16 reference column spares | 26.197 | 162.29 |
| Commodity LPDDR5 extrapolation | 28.502 | 177.62 |

To see what is being asked of a new process, extrapolate
conventional DDR5 instead.
[Micron's 1γ brief, p. 1](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1)
compares bits per wafer on **16 Gb DDR5** to the same product
at 1β. Use 1.30 for its stated increase of over 30% and 1.25
for the [projected mid-twenties gain at 1δ](https://futurumgroup.com/insights/micron-accelerates-3d-dram-from-a-fifth-consecutive-node-of-process-leadership/).
[TechInsights on Y52K](https://www.techinsights.com/ko/node/57875)
gives 36.00 mm² full die and 35.83 mm² at the seals. Use the
full die. Count 128 data and eight stored check bits per
[Micron's DDR5 paper, p. 4](https://www.avnet.com/wcm/connect/51bec6b7-f8f1-40c3-832b-0b0ca7feb0f8/Micron-DDR5-Whitepaper.pdf?MOD=AJPERES&attachment=false&id=1597182667320#page=4).
Include **all** physical cells here and omit any spares and
dummies in the reference denominator. Use the 83% bank fraction
from [Y52P](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis). The DDR5 die could have a different fraction.

~~~text
A = 36.00 × 10⁶ × 0.83 × 1,616,609,280
    / (16 × 2³⁰ × (136/128) × 1.30 × 1.25)
  = 1,628,484.03 µm² per port
~~~

Even crediting 16 column and eight row spares per 512 on that
die gives 1,554,842 µm² against 1,000,800 available.
The older comparison
starts with [37.47 mm² for an LPDDR5X die](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report).
It counts useful capacity plus 12/1,024 for checks and applies
the same area fraction and node gains. It needs **1,720,718 µm²**
and also fails. Wafer output depends on yield, edge losses and
product mix. Applying these factors to a custom die introduces
substantial uncertainty. The [1c estimate at 0.59 Gb/mm²](https://newsletter.semianalysis.com/p/isscc-2026-nvidia-and-broadcom-cpo)
also loses the price advantage. See [wafer price risk](PROCESS.md#the-risk-of-a-later-node).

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
refresh program. Short retention adds 3,584 overlaps in each
layer column, still conflict-free when on time.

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
0.274 mm² per decimal MB, 14 panels still fit. At 0.50 the
estimate reaches $103.46. Restoring 0.219 pJ/bit adds 4.98 W.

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

| Panels | nJ per extra row after ×1.28 | Refresh W | Extra opens W | Raw traffic plus overhead W |
| ---: | ---: | ---: | ---: | ---: |
| 14 | 2.304 | 0.705 | 0.040 | 104.44 |
| 14 | 7.680 | 2.350 | 0.135 | 106.18 |
| 15 | 2.304 | 0.715 | 0.042 | 108.87 |
| 15 | 7.680 | 2.382 | 0.141 | 110.64 |

These averages use the schedule times of 9.906794 and 9.772142 ms.
The 15-panel head uses 136 opens, giving 178,816 extra rows in all.
Apply the [height multiplier](../../silicon/etched-rows.yaml)
to both row prices. With the [short-retention schedule](control/README.md#refresh-interval),
7,840 refreshes restore 4,014,080 rows. Charging 7.68 nJ per
additional row over the shorter engine times raises the estimates
to **107.032 and 111.611 W**. The 15-panel stress exceeds the 109 W
ceiling. At 7.68 nJ, 512 rows opened in 120 ns require 32.768 W
for that interval. No data burst shares it. The [DC check](#supply-and-return)
uses sustained loads. It cannot bound that transient.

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
the estimate to $105.88. Using 0.7 pJ per physical bit instead
of 0.5 adds 0.717 W before rounding.

The [staggered map](layout.py) has 49 columns 69.5 µm apart
with 60 or 59 sites on 80 µm pitch. Inset odd columns by
40 µm along their length. The 2,916 positions in 3,456 × 4,848 µm
have at least 80 µm center spacing and 35 µm clear beyond
a 50 µm pillar to the die edge. The 306 signals include 26
controls. Reflect the east and west edges to connect peers
with complementary directions. Put the host connection on
the north edge. See [Samsung Electro-Mechanics](https://www.samsungsem.com/global/product/substrate/package-substrate/fccsp.do)
for a sample 80 µm FC-CSP process and [Siemens, Fig. 18](https://site.eet-china.com/RC/Siemens_EDA_3DIC/paper/The-smart-path-to-chiplets-using-hierarchical-device-planning-and-pin-regions.pdf#page=25)
for staggered placement. This requires finer features than
the [90 µm comparison](https://sweden.kyocera.com/uploads/eu/DB_SC_FCBGA_organic_substrates_A4_2024_web.pdf#page=1).

At 1 mm gaps two rows of four stacks occupy 16.824 × 10.696 mm.
A 28 × 18 mm substrate fits the 536.15 mm² allocation. Allow
3 mm out and back, 5.848 mm between row centers and two
0.825 mm escapes to turn the ring ends. This uses 13.50 mm
of a 25 mm length budget. Rotate one row and remap lane order
to face host connections outward. The mapping checks sites.
Escape routing, end turns, skew, crosstalk, return paths and
the achievable substrate price remain open.

## Supply and return

The [DC calculation](rails.py) compares two coupled sheets
on **each** of supply and return. Treat every watt as a fixed
current at 0.63 V, the ASAP7 slow corner. This maps several
voltage domains to one equivalent current for a stress check.
It supposes the package can provide the required headroom
for DC drop. Separate pins and voltages, regulators and
time-varying currents need their own solution.

* The old 90 µm square grid fits 854 supplies and 854 returns.
  Equal sharing at 200 mA would suggest 107.6 W. With actual
  load positions the busiest site takes **307 mA** at 107 W.
  Staggering, spreading the signal groups and assigning the
  remaining sites in alternating polarity gives **1,306 supplies
  and 1,304 returns**.
* Model 13 mΩ for an 80 µm diameter, 80 µm high C4 in
  [the connection table](https://gtcad.gatech.edu/www/papers/lingjun-tcpmt22.pdf#page=4).
  Scale length over area to 50 × 50 µm to estimate 20.8 mΩ.
  This transfers resistance across bump shapes and materials.
  Add a uniform 34 × 10 × 5 µm copper lead on a separate layer,
  with a 10 µm round via through 6 µm of dielectric. Alternate
  the lead direction along the columns. The new tap centers
  have at least 46 µm separation. Total is 36.95 mΩ, rounded
  to 37. These leads trade voltage drop for current sharing.
  A lead layer needs insulation from the landing above it.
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
* On the active face require two top power layers, one per
  direction, each 3.5 µm thick, 20 µm stripes, one stripe
  per polarity every 48 µm. Budget 15 mΩ/square against 14.64
  in bulk. This asks for more copper than the 6 µm wide,
  50 µm pitch redistribution example in Table IV. It is a
  requirement for the SF7 transfer, outside the local ASAP7
  place and route. A 30 mΩ sheet comparison follows below.
* Pass through 30 µm of silicon with 5 µm copper cores.
  At 85 °C each needs 32.62 mΩ in bulk. Use 44 mΩ including
  junctions, above 47 × (30 / 70) × (7 / 5)² = 39.48 mΩ
  from the connection table. See [Fraunhofer IZM](https://www.izm.fraunhofer.de/content/dam/izm/de/documents/Abteilungen/ASSID_All_Silicon_System_Integration_Dresden/ASSID_flyer_online%282a%29.pdf#page=4)
  for dimensions and [UMC p. 18](https://old.hotchips.org/wp-content/uploads/hc_archives/hc24/HC24-Tut2-Die-Stack/HC24.27.210-Foundry-Yu-UMC.pdf#page=18)
  for a stress study at 28 nm. Use a 12 µm square per via,
  leaving 3.5 µm around the copper. That spacing needs a new
  stress analysis for these densities and for SF7.
* For each of 16 ports use 87 alternating positions on each
  side of the arithmetic panel outside the SRAM, plus 44
  across the top. Separate rows leave room for 306 signal
  vias. The [geometry test](../../tests/python/test_split_rows.py)
  checks the 3,794 sites against the rectangular blocks.
  Charge 0.546336 mm² to the 1.495158 mm² non-core allowance.
  This leaves 0.948822 mm² for the rest of that allowance.
  Electrical keep-outs in the upper metals need a full route.

Each sheet uses an insulated edge stencil. Interpolate a contact
voltage from four neighboring nodes, and put its current back
using the transpose of the same weights. Current goes from
the external contact to the back grid, through a via into the
front grid, and to the logic and the memory contact strips.
Check Kirchhoff residuals, total current at both interfaces and
all resistor losses against the integral of current times drop.
Calculate heat on each edge and split it equally over its ends.
Add all losses to the logic heat map for the [cooling calculation](PROCESS.md#local-heating).

For the memory strips, [the pad map](bonds.py) has 12,864 sites
per polarity. Use the [CEA-Leti result](https://www.leti-cea.com/cea-tech/leti/english/Pages/What%27s-On/News/Heterogeneous-packaging-Optimizing-performance-and-power-consumption.aspx)
for 1 µm diameter, 10 µm deep copper through-vias at 2 µm pitch
and 0.7 Ω median resistance, and 0.099 Ω per join from the
connection table. Charge four vias even though the fourth
memory face terminates the path. With equal draws at four
levels, multiply current by 1, ¾, ½ and ¼ on successive
links. At half the stressed memory load (10.898 W) the mean
first-level contact sees 1.345 mA. Out and back add 5.37 mV
to the top plane and 0.070 W of heat. Putting the whole memory
load through the strips doubles drop and quadruples that heat.
This series approximation excludes lateral loss within memory.

### Current and temperature limits

Use [Table 4 of this Cu pillar study](https://imapsource.org/article/57291.pdf#page=7)
as a 200 mA comparison. The 105 °C projections to 0.1% failures
vary from 41,000 to 290,000 hours across their tests. This
does not rate the proposed joints. For copper vias compare
the [10⁶ A/cm² design target](https://hajim.rochester.edu/ece/sites/kose/files/journals/3D_power_2013.pdf#page=8).
That gives 196 mA for a 5 µm copper core and 7.85 mA for
1 µm before temperature, liner and crowding corrections.
At 200 mA the lead carries 4 × 10⁵ A/cm². These checks are
insufficient to predict electromigration life.

At the busiest pillar on each polarity, reduce just the
pillar resistance by 20%. For a one-branch change R → fR,
solve the original network for its driving impedance Z.
The exact new branch current is I / (f + (1 − f) Z/R).
Use f = 1 − 0.2 × 20.8/37. A separate control uses f = 0.8
on the whole lead including the pillar. No distribution of
manufacturing variation or simultaneous faults is assumed.

| 14 panels, maxima over 24, 12 and 8 µm grids | Design | Stress | Stress with local SRAM |
| --- | ---: | ---: | ---: |
| Load W | 97.8525 | 107.0324 | 107.0324 |
| Busiest pillar mA | 154.54 | 168.96 | 172.68 |
| Pillar resistance reduced, mA | 173.01 | 189.07 | 193.23 |
| Whole lead resistance reduced, mA | 190.84 | 208.39 | 213.07 |
| Busiest logic via mA | 132.19 | 147.32 | 151.09 |
| DC drop to front, mV | 42.08 | 44.94 | 45.56 |
| Extra heat including memory risers, W | 4.36 | 5.09 | 5.06 |
| Peak °C including losses | 75.72 | 79.63 | 80.65 |
| All heat on logic °C | 76.61 | 81.17 | 82.19 |

Round maxima up. Redistributing the memory current over the
arrays instead of the strips puts drop at 46.21 mV and heat at
5.33 W under stress. At 24 µm grid spacing, the stressed
case with no extra lead reaches 230.22 mA in the pillar test.
A 3.6 mΩ back sheet reaches 203.04 mA. A 30 mΩ front sheet
reaches 65.70 mV of drop before the memory path. Doubling the
front sheet resistance can invalidate any timing margin.

Transient decoupling, local power and clock grids, actual
redistribution geometry, supply separation and contact defects
remain open. These results are necessary conditions under a
particular DC model. They provide no manufacturing guarantee.
