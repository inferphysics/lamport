# From a bank address to a physical row

[Design](README.md) · [Checks](layout.py) · [Electrical contacts](bonds.py) · [Command trace](control/image.py)

The primary calculation counts cells. A second check starts from
commodity die area and projected bits per wafer. Both are estimates
for a future process. Neither is a floorplan from a DRAM vendor.

## Counting cells

Each memory port gets a 1,133 × 1,004 µm array and a 24 × 1,004 µm
connection strip. Use 64 columns of mats, each with 512 data bitlines
and 488 logical wordlines. Of 65 mat rows, the two end rows supply
half a row each. The 64 × 64 × 512 × 488 useful bits give 122 MiB
per port. Keep the [2 KiB row](https://arxiv.org/pdf/2604.08044#page=7)
across 64 banks of 976 logical rows.

| Dimension | Payload | Check reserve | Repair | Dummy | Physical |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bitlines, 24 columns of mats | 512 | 16 | 16 | 4 | 548 |
| Bitlines, 40 columns of mats | 512 | 0 | 16 | 4 | 532 |
| Wordlines | 488 | 0 | 8 | 4 | 500 |

[Ha, §3.3 and Fig. 3.6](https://www-vlsi.stanford.edu/people/alum/pdf/1810_Ha_DRAMEnergy.pdf#page=43)
describes eight redundant wordlines and sixteen redundant bitlines
in a typical 512 × 512 mat. Keep both allowances. Use four dummies
as in the bitline example of [WO 97/28532, p. 31](https://patentimages.storage.googleapis.com/23/fb/40/50d7383a49c8cb/WO1997028532A1.pdf#page=31)
and allow the same number of dummy wordlines. Allocate a check
group only in a column connected to a check wire. The [mapping](#open-bitlines)
uses twelve of the 32 columns on each side for this. Earlier
versions paid for the same extra 16 positions on every column.
Carry each width continuously through the 65 mat rows. This
leaves 33,152 data and check bitlines plus 1,280 repair and
dummy lines. Mat widths vary by whole mux groups, with the
same cell pitch internally. This requires two array tile shapes,
compatible edge circuits and a decoder that reaches both.
None of this replaces the [5% group reserve](README.md#row-order-and-space).
Take no recovery credit in the yield model.

Use [J. Choe's 1d projection](https://www.linkedin.com/posts/jeongdong-choe-98563631_three-leading-dram-chip-manufacturing-companies-activity-7204520057102630913-VN_b)
of about 0.0008 µm² per cell. For aspect ratio only, keep the
37.9 to 33.1 bitline to wordline pitch ratio in the SK hynix 1b
column of the [2025 FMS table](https://files.futurememorystorage.com/proceedings/2025/20250807_DRAM-304-1_Jeongdong-Choe_Short-version.pdf#page=7).
Isotropic scaling of that earlier shape gives 30.27 and 26.43 nm.
These are targets. They give no information about the process
margin of the smaller capacitor.

[TechInsights' Y52P floorplan](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis)
allocates about 71% of the die to subarrays and 83% to banks
including periphery. Use 71/83 for local cell fill after moving
global control to logic. Transferring those fractions across
vendors, generations, mat shapes and bond processes is a risk.

~~~text
(24 × 548 + 40 × 532) / 64 = 538 physical bitlines per mat on average
64 × 65 × 500 × 538 = 1,119,040,000 cells
1,119,040,000 × 0.0008 × 83/71 = 1,046,538.82 µm² required
1,133 × 1,004 = 1,137,532 µm² available
Largest cell at this fill = 869.56 nm²
Minimum fill at 800 nm² = 78.70%
~~~

Cell rectangles occupy 1,042.11 × 859.06 µm. Dividing the remaining
width among 65 driver bands gives 1.398 µm per band. This is the
first whole µm of width to preserve the 1.393 µm budget of the
[uniform version](https://github.com/strongkeep-debug/lamport/blob/18f982aea0ebe6940eb95a6b25df36f1fb9a4ca5/experiments/split_rows/ARRAY.md).
The remaining height allows 2.265 µm for each of 64 sensing strips. The strips
must also support local decode, column selection, repair, power
and routing. None of the timing, noise and area constraints on those
circuits has been verified on the proposed process.

## Open bitlines

With a shared strip of sense amplifiers between neighboring mats,
opening the wrong two wordlines at once destroys the reference
for sensing a bit. [DRAMScope, Fig. 9](https://scale.snu.ac.kr/papers/2024-04-Conference-ISCA-DRAMScope.pdf#page=8)
shows paired ends. [WO2020159800A1, Fig. 5](https://patents.google.com/patent/WO2020159800A1/en)
describes nonadjacent stripes that can be open concurrently.
The particular 16-way grouping below is a proposal.

One 4 KiB page takes banks b and b + 32, with b in 0–31.
Use the left 32 mat columns for b and the right 32 for b + 32.
A 100 ns opening selects a half (pairs 0–15 or 16–31) and row
r in 0–975. Activate both sides of the same wordlines.

~~~text
logical stripe k = 4 × (b mod 16) + 2 × floor(b/16) + floor(r/488)
wordline         = r mod 488
sense strips     = (k − 1) mod 64 and k
~~~

For k = 1 through 63, activate mat row k. Its even bitlines
use the preceding strip and its odd bitlines use the following
strip. For k = 0, activate row 0 on odd bitlines and row 64
on even bitlines. Their other halves are dummies. The two ends
supply one 512-bit data row per mat column together. No extra capacity
is claimed. For one opening k has one residue modulo four.
This gives 16 disjoint pairs of strips, including at wraparound.
Grouping adjacent codes 0–15 instead creates 15 conflicts.

Each bank supplies 16 beats. Take bank b first, then b + 32.
Let j be the beat within one bank. On its side divide 32 mat
columns into 16 pairs. Assign one wire to every group of sixteen
bitlines. This puts consecutive bitlines on different transfers.
Logical positions within a mat access all 16 beats. The polarity
alternates across mat pairs so both ends contribute at every beat.

~~~text
For data wire w in 0–1023
    half, local = divmod(w, 512)
    mat, group  = divmod(local, 32)
For check wire w in 1024–1035
    half, tap   = divmod(w − 1024, 6)
    mat, group  = 3 × tap, 32
For both
    column on side = 2 × mat + half
    bitline = 16 × group + (j XOR (mat mod 2))
~~~

The physical circuit needs a 16-to-1 column select at each wire.
Mask unselected banks on writes. Refresh both halves at every
row and plane, including reserved pages. The [permutation test](layout.py)
checks all bank-row combinations and all beats and wires on
both sides for interior and end codes, then all concurrent opens.
It cannot check wordline drive, address noise or sense margin.

[Bit interleaving in SRAM](https://users.ece.cmu.edu/~bgold/papers/avf-asgi07.pdf#page=2)
motivates a locality test. Over all 48,288 horizontal windows of
length 16 in the distinct used row types of one side, no transfer
sees two live bits in the window. This holds before remapping.
The [codec](ecc/README.md) can correct one bit in each transfer.
At length 17, all 16,064 interior start positions put both endpoints
on the same beat. A two-bit error in that word triggers an alarm.
Vertical clusters, simultaneous faults elsewhere, coupling across
mats, remapping and multiple faulty wires need separate analysis.
Repair must preserve the sensing topology. A replacement that
changes the beat order also needs a new burst analysis.

## How sensitive is the area?

Hold the cost rules fixed, grow the array at constant aspect ratio,
then add the original electrical strips and rim. Recompute test
time from area. The larger rectangles would need new reticle maps,
routing and timing analysis.

| Variation | Die mm² | USD per card |
| --- | ---: | ---: |
| Selected | 19.003 | 134.82 |
| 24 repair columns | 19.003 | 134.82 |
| One additional mat row | 19.003 | 134.82 |
| 32 check positions on each wired mat | 19.003 | 134.82 |
| 82% local cell fill | 19.003 | 134.82 |
| 850 nm² cell | 19.003 | 134.82 |
| 900 nm² cell | 19.654 | 139.77 |
| 1,000 nm² cell | 21.791 | 155.79 |
| 0.59 Gb/mm², 83% bank fraction | 22.581 | 161.71 |
| LPDDR5 comparison below | 19.263 | 136.83 |
| DDR5 comparison below | 19.003 | 134.82 |
| DDR5 with 548 lines on every mat | 19.178 | 136.18 |
| DDR5 with 85% bank fraction | 19.279 | 136.95 |

These are area sensitivities. A passing area does not establish
driver pitch or the ability to route a larger number of lines.

For a second estimate use DDR5 on both sides of the node change.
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
from Y52P. The DDR5 die could have a different fraction.

~~~text
A = 36.00 × 10⁶ × 0.83 × 1,119,040,000
    / (16 × 2³⁰ × (136/128) × 1.30 × 1.25)
  = 1,127,259.87 µm² per port
~~~

That leaves 0.90%. Restoring the unconnected check groups
needs 1,148,213 µm² on this calculation. The older comparison
starts with [37.47 mm² for an LPDDR5X die](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report).
It counts useful capacity plus 12/1,024 for checks and applies
the same area fraction and node gains. It needs **1,153,448 µm²**
and no longer fits. Wafer output depends on yield, edge losses and
product mix. Applying these factors to a custom die introduces
substantial uncertainty. The [1c estimate at 0.59 Gb/mm²](https://newsletter.semianalysis.com/p/isscc-2026-nvidia-and-broadcom-cpo)
also loses the price advantage. See [wafer price risk](PROCESS.md#the-risk-of-a-later-node).

## Queue banks

Give each of 16 ports 24 whole-page slots. Split each 128-byte
beat into eight independently addressed 16-byte slices. Write
all eight together. For beat b select bank b mod 2 in each slice
and word 16 × slot + floor(b/2). The queue occupies
16 × 2 × 8 × 384 × 16 = 1,572,864 bytes using single-port banks.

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
reads and writes on one port and slice. The result holds with
either refresh program.

| Program | 16-byte reads | Overlap | Same bank | Same bank with writes one clock late |
| --- | ---: | ---: | ---: | ---: |
| 14 panels, layer | 8,785,920 | 6,161,476 | 0 | 6,157,970 |
| 14 panels, vocabulary | 8,224,768 | 6,722,094 | 0 | 6,725,292 |
| 15 panels, layer | 8,785,920 | 6,327,274 | 0 | 6,324,560 |
| 15 panels, vocabulary | 8,224,768 | 6,858,456 | 0 | 6,872,112 |

A read is at least 35 ns after the same word's fill. The schedule
can release a page credit before the final slice leaves. Even so,
the next fill of a word is at least 47 ns after its last read in
the layer and at least 657 or 741 ns later in the two vocabulary
programs. The columns at 4s replace most of the long register
chains for the [arithmetic panels](dot/README.md#operand-delivery).
Metadata also leaves in slices. Its last read starts at t + 59
and can settle at t + 75 within a 640 ns gap. For the full-rate
test drain all slices at once and keep the odd start.
[layout.py](layout.py) retains the undelayed control.
A one-clock error in burst arrival puts every overlap on the same
bank. Unplanned stalls require a halt and restart.

The queue needs up to 2,048 B/ns in each direction. Keep the
4,096 B/ns local allowance in addition. [#474](https://github.com/sdwous/lamport/blob/8b05b3e434afe819e4ac1a5bfdd100085acb7176/experiments/sf7_split_rows/README.md)
uses 4,096 GB/s for the SRAM term based on peak local traffic.
At that total across all three paths, a 14-panel drain of
3,584 B/ns plus a 2,048 B/ns fill would exceed it even without
an outgoing read. Our 8,192 GB/s includes all three. The rest of
the 4.25 MiB scratch budget after the queue is 704 pages before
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
0.274 mm² per decimal MB the 15-panel area estimate rises to $137.31.
At 0.50 it reaches $142.35. Restoring the earlier 0.219 pJ
per bit adds 4.98 W.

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

| Panels | nJ per additional row | Refresh W | Extra opens W | Raw memory case + overhead W | °C |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | 1.8 | 0.547 | 0.031 | 100.52 | 75.98 |
| 14 | 6 | 1.824 | 0.105 | 101.87 | 76.63 |
| 15 | 1.8 | 0.559 | 0.033 | 104.96 | 78.14 |
| 15 | 6 | 1.863 | 0.110 | 106.34 | 78.81 |

These increments are averages over 9.972514 ms at fourteen
panels. The 15-panel program uses 136 head opens for 178,816
extra rows and 9.761702 ms. Keep the row energy proxy per
2 KiB row, including the same command activity. A proportional
1036/1024 uplift to row overhead would add at most 0.024 W
to these four cases for the extra columns. At 1.8 nJ the
512 simultaneous rows alone require 9.216 W averaged over
100 ns. No data burst shares this interval. Peak inrush,
droop and the 100 ns row-to-row spacing need circuit analysis.

The [shorter retention schedule](control/README.md#refresh-interval)
raises visits from 5,920 to 7,680 per step. That restores 3,932,160
rows, an extra 901,120. At 6 nJ each, this adds 0.542 W at fourteen
panels and 0.554 W at fifteen, at the same step times. Stack
averages under the raw case reach 102.42 W and 106.90 W. The
simpler 10 K allowance with a 25 °C inlet then gives 84.90 °C
and 87.08 °C. At 0.90 mm² K/W per interface both exceed 85 °C
at that inlet. Both powers exceed the [100.71 W limit](PROCESS.md#local-heating)
from the separate spatial check.

## External connections

[Blue Cheetah's BlueLynx release](https://www.prnewswire.com/news-releases/blue-cheetah-demonstrates-industry-leading-silicon-proven-die-to-die-interconnect-solution-for-chiplets-301831103.html)
describes a 12 nm test chip and lists 7 nm support. Use the
bounds of 0.15 mm² per 16-bit data slice, 0.5 pJ per bit,
2 ns PHY latency, up to 25 mm organic traces, and 16 Gb/s per
wire. There is no evidence for all those limits simultaneously
on this design. Count each transmit and each receive slice
separately under the [BoW convention, §§8.5–8.7](https://opencomputeproject.github.io/ODSA-BoW/bow_specification.html).
Allow both optional AUX and FEC positions. There is no FEC
latency credit or assumed FEC protection.

~~~text
six TX + six RX for peers, one TX + one RX for the host
area = 14 × 0.15 = 2.10 mm²
energy = 14 × 16 × 16 × 0.5 / (184.8 × 8) = 1.2121 pJ per accounted bit
~~~

Round up to 1.22. Using 0.7 pJ/physical bit adds 0.71 W.
The [pad check](layout.py) uses a 51 × 44 grid at 90 µm.
From the die in dead-bug view, put three TX and three RX slices
on each of the left and right edges. Each slice takes ten
positions along the edge and three in depth. Use the outer
and inner rows for alternating signals and the middle one
for supply and return. Number signals in clockwise order on
TX and in reverse on RX. On opposing sides use complementary
directions at identical positions. The top edge takes a pair
of host slices. Reserve 26 control positions on the bottom.

The grid fits in 4,628 × 4,016 µm. Its 306 signal positions
leave 969 power and 969 ground. [Kyocera's substrate roadmap](https://sweden.kyocera.com/uploads/eu/DB_SC_FCBGA_organic_substrates_A4_2024_web.pdf#page=1)
lists a 90/50 µm Sendai sample pitch/diameter. A [Cu pillar
electromigration study, Table 4](https://imapsource.org/article/57291.pdf#page=7)
projects lifetime for different connections at 200 mA and 105 °C.
At the 100.71 W limit and a single 0.63 V rail, the mean
would be 165 mA per supply position. A 22% current imbalance
would bring the most heavily loaded sites above 200 mA. These
figures do not qualify our connections. The actual rails,
regulation, redistribution, current sharing and thermal cycle
lifetime need verification.

At 1 mm gaps, two rows of four stacks occupy 21.704 × 9.128 mm.
A 30 × 19 mm substrate leaves room to turn the two ring ends
within the 608.10 mm² allowance. For an end turn, 3 mm on
each side of the turn plus 5.064 mm between centers and up
to 1.62 mm for two pad depths leaves over 12 mm before 25 mm.
Turning the ring may need to swap lane order. The host also
needs a path out of each row. The grid checks positions only.
Escape, skew, crosstalk, return paths, rail drop, layer count
and actual package cost at this pitch are open.
