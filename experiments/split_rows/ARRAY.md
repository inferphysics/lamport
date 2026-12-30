# From a bank address to a physical row

[Design](README.md) · [Checks](layout.py) · [Electrical contacts](bonds.py) · [Command trace](control/image.py)

The primary calculation counts cells. A second check starts from
commodity die area and projected bits per wafer. Both are estimates
for a future process. Neither is a floorplan from a DRAM vendor.

## Counting cells

Each memory port gets a 1,152 × 1,004 µm array and a 24 × 1,004 µm
connection strip. Use 64 columns of mats, each with 512 data bitlines
and 488 logical wordlines. Of 65 mat rows, the two end rows supply
half a row each. The 64 × 64 × 512 × 488 useful bits give 122 MiB
per port. Keep the [2 KiB row](https://arxiv.org/pdf/2604.08044#page=7)
across 64 banks of 976 logical rows.

| Dimension | Payload | Check reserve | Repair | Dummy | Physical |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bitlines | 512 | 16 | 16 | 4 | 548 |
| Wordlines | 488 | 0 | 8 | 4 | 500 |

[Ha, §3.3 and Fig. 3.6](https://www-vlsi.stanford.edu/people/alum/pdf/1810_Ha_DRAMEnergy.pdf#page=43)
describes eight redundant wordlines and sixteen redundant bitlines
in a typical 512 × 512 mat. Keep both allowances. Use four dummies
as in the bitline example of [WO 97/28532, p. 31](https://patentimages.storage.googleapis.com/23/fb/40/50d7383a49c8cb/WO1997028532A1.pdf#page=31)
and allow the same number of dummy wordlines. Reserve a full
16-bitline group per mat for checks, even though only 12 of 32
mats on each side connect it. None consumes the additional
[5% capacity reserve](README.md#row-order-and-space). Give no
recovery credit for any of these provisions in the yield model.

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
64 × 65 × 500 × 548 × 0.0008 × 83/71 = 1,065,991.21 µm² required
1,152 × 1,004 = 1,156,608 µm² available
Largest cell at this fill = 868.01 nm²
Minimum fill at 800 nm² = 78.84%
~~~

Cell rectangles occupy 1,061.48 × 859.06 µm. Dividing the remaining
width among 65 driver bands gives 1.393 µm per band. The remaining
height allows 2.265 µm for each of 64 sensing strips. The strips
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
| Selected | 19.312 | 137.19 |
| 24 repair columns | 19.312 | 137.19 |
| One additional mat row | 19.312 | 137.19 |
| 32 reserved check columns per mat | 19.312 | 137.19 |
| 82% local cell fill | 19.312 | 137.19 |
| 850 nm² cell | 19.312 | 137.19 |
| 900 nm² cell | 20.009 | 142.35 |
| 1,000 nm² cell, earlier generation projection | 22.185 | 158.68 |
| 0.59 Gb/mm², 83% bank fraction | 22.578 | 161.71 |

A separate estimate starts with the full 37.47 mm² of a
[Micron 1β 16 Gb part](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report).
Transfer the [over 30% bits-per-wafer increase at 1γ](https://investors.micron.com/news/press-release/2025/Micron-Announces-Shipment-of-1-1-gamma-DRAM-Pioneering-Memory-Technology-Advancements-for-Future-Compute-Needs-02-25-2025/default.aspx)
as a density factor of 1.30, and the [projected mid-twenties gain at 1δ](https://futurumgroup.com/insights/micron-accelerates-3d-dram-from-a-fifth-consecutive-node-of-process-leadership/)
as 1.25. Count binary Gb and add 12 bits per 1,024 for checks.
Use the same 83% bank fraction. This replaces the physical cell
calculation. Do not apply the gains a second time.

~~~text
density = (16 / 37.47) × 1.30 × 1.25 = 0.693888 Gb/mm²
64 × 976 × 2048 × 8 × 0.83 × (1036/1024) × 10⁶ / (density × 2³⁰)
    = 1,153,448 µm² per port
~~~

This leaves only 0.27% spare area, compared with 7.83% in
the cell calculation. Wafer output also depends on yield,
edge losses and product mix. The projections are correlated and
do not independently validate either layout. At the older
[1c 0.59 Gb/mm² estimate](https://newsletter.semianalysis.com/p/isscc-2026-nvidia-and-broadcom-cpo)
the price advantage disappears. See [wafer price risk](PROCESS.md#the-risk-of-a-later-node).

## Queue banks

Each of 16 ports has 24 single-page slots. Within a page, number
the 128-byte beats 0–31. Beat j selects single-port SRAM bank
j mod 2 at word 16 × slot + floor(j/2). A bank is 384 × 1,024
bits, or two 384 × 512 arrays in parallel. Total queue space is
16 × 2 × 384 × 128 = 1,572,864 bytes. A burst fills the first beat
on an even local tick after the 24 ns receive delay. A packet
reads its first beat on an odd tick. Every burst runs for 32
consecutive ticks. The two sides always select opposite banks
if active together. Hold alignment through the output gathers
with up to one extra clock each.

Replay every beat in [the two templates](control/image.py).
Mark every word with its page and beat number. Reject an early
overwrite, wrong tag, missing read or address outside the slot.
All 80 layer bases have the same transfer times relative to launch.
The command check also decodes their absolute DRAM addresses.

| Program | Beats read | Overlapping beats | Same bank | Same bank with one late write clock |
| --- | ---: | ---: | ---: | ---: |
| 14 panels, layer | 1,098,240 | 765,858 | 0 | 765,776 |
| 14 panels, vocabulary | 1,028,096 | 844,817 | 0 | 846,258 |
| 15 panels, layer | 1,098,240 | 787,947 | 0 | 787,970 |
| 15 panels, vocabulary | 1,028,096 | 880,960 | 0 | 882,912 |

The last column shifts every incoming burst by one clock.
The overlap count changes too. These are checks on fixed
timing. Neither asynchronous arrivals nor recovery is modeled.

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
0.274 mm² per decimal MB the 15-panel area estimate rises to $137.85.
At 0.50 it reaches $142.88. Restoring the earlier 0.219 pJ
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
| 14 | 1.8 | 0.547 | 0.031 | 102.89 | 76.33 |
| 14 | 6 | 1.824 | 0.105 | 104.24 | 76.98 |
| 15 | 1.8 | 0.559 | 0.033 | 107.33 | 78.46 |
| 15 | 6 | 1.863 | 0.110 | 108.71 | 79.12 |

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
averages under the raw case reach 104.79 W and 109.27 W. The
25 °C inlet would exceed 85 °C in both cases, even without
adjusting for check columns.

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
The [pad check](layout.py) uses a 52 × 44 grid at 90 µm.
From the die in dead-bug view, put three TX and three RX slices
on each of the left and right edges. Each slice takes ten
positions along the edge and three in depth. Use the outer
and inner rows for alternating signals and the middle one
for supply and return. Number signals in clockwise order on
TX and in reverse on RX. On opposing sides use complementary
directions at identical positions. The top edge takes a pair
of host slices. Reserve 26 control positions on the bottom.

The grid fits in 4,704 × 4,016 µm. Its 306 signal positions
leave 991 power and 991 ground. [Kyocera's substrate roadmap](https://sweden.kyocera.com/uploads/eu/DB_SC_FCBGA_organic_substrates_A4_2024_web.pdf#page=1)
lists a 90/50 µm Sendai sample pitch/diameter. A [Cu pillar
electromigration study, Table 4](https://imapsource.org/article/57291.pdf#page=7)
projects lifetime for different connections at 200 mA and 105 °C.
At the 120.98 W limit even at a single 0.63 V rail, the mean
would be 194 mA per supply position. A 3.3% current imbalance
already brings the most heavily loaded sites above 200 mA. These
figures do not qualify our connections. The actual rails,
regulation, redistribution, current sharing and thermal cycle
lifetime need verification.

At 1 mm gaps, two rows of four stacks occupy 22.008 × 9.128 mm.
A 30 × 19 mm substrate leaves room to turn the two ring ends
within the 617.99 mm² allowance. For an end turn, 3 mm on
each side of the turn plus 5.064 mm between centers and up
to 1.62 mm for two pad depths leaves over 12 mm before 25 mm.
Turning the ring may need to swap lane order. The host also
needs a path out of each row. The grid checks positions only.
Escape, skew, crosstalk, return paths, rail drop, layer count
and actual package cost at this pitch are open.
