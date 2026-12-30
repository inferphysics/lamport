# From a bank address to a physical row

[Design](README.md) · [Checks](layout.py) · [Electrical contacts](bonds.py) · [Command trace](control/image.py)

The previous layout used a fraction of a commodity DRAM die
as a bank area. Here the primary calculation starts from a cell.
The two estimates differ by nearly $7 per card. Neither is a
layout from a memory vendor.

## Counting cells

A port has a 1,176 × 930 µm array and an adjacent 24 × 930 µm
strip for electrical contacts. Inside the array place 64 columns
of mats, each with 512 useful bitlines. A mat has 416 logical
wordlines. There are 65 mat rows, two of which supply half a row
apiece. This yields 64 × 64 × 512 × 416 bits, or 104 MiB per port.
The [2 KiB row size](https://arxiv.org/pdf/2604.08044#page=7)
is retained across 64 banks of 832 logical rows each.

| Dimension | Useful | Repair | Dummy | Physical |
| --- | ---: | ---: | ---: | ---: |
| Bitlines | 512 | 8 | 4 | 524 |
| Wordlines | 416 | 8 | 4 | 428 |

Use the 512 + 8 + 4 example in [WO 97/28532, p. 31](https://patentimages.storage.googleapis.com/23/fb/40/50d7383a49c8cb/WO1997028532A1.pdf#page=31)
for the bitline count. [Ha, §3.3 and Fig. 3.6](https://www-vlsi.stanford.edu/people/alum/pdf/1810_Ha_DRAMEnergy.pdf#page=43)
describes eight redundant wordlines and 16 redundant bitlines
in a typical 512 × 512 mat. We cut the wordline count
to 416, keep eight spare rows and allow four dummy rows.
The older example saves eight columns relative to Ha. Both
counts are design choices. The separate 5% capacity reserve
in the [page ledger](README.md#row-order-and-space) is additional.
No repair recovery is credited to the yield calculation.

Use [J. Choe's D1c projection](https://www.linkedin.com/posts/jeongdong-choe-98563631_three-leading-dram-chip-manufacturing-companies-activity-7204520057102630913-VN_b)
of about 0.001 µm² per physical cell. It is a projection for
the generation. For a shape check only, retain the 37.9 to 33.1
bitline to wordline pitch ratio from the **D1b** SK hynix column
of the [2025 FMS table](https://files.futurememorystorage.com/proceedings/2025/20250807_DRAM-304-1_Jeongdong-Choe_Short-version.pdf#page=7).
The measured D1b cell is 0.00125 µm². Scaling both directions
to the projected area gives pitches of 33.84 and 29.55 nm.

Take [TechInsights' Y52P floorplan](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis)
as a local circuit proxy. It allocates about 71% to subarrays
and 83% to arrays including their periphery. Use 71/83 inside
the array, with global control on logic. Applying it to a
different vendor, generation, mat size and bond scheme is a risk.

~~~text
64 × 65 × 428 × 524 × 0.001 × 83/71 = 1,090,656.85 µm² required
1,176 × 930 = 1,093,680 µm² available
Largest cell at this fill = 1,002.77 nm²
Minimum fill at 1,000 nm² = 85.306%
~~~

At the chosen pitches the cells occupy 1,134.79 × 822.15 µm.
Dividing the remaining width into 65 driver bands gives
0.634 µm per band. Dividing the height among 64 sensing strips
gives 1.685 µm per strip. These budgets also have to support
local decoding, column multiplexers, repair and power. Feasible
transistor dimensions, capacitor height, noise margins, refresh,
timing and the metal stack still need device-level work.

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
r in 0–831. Activate both sides of the same wordlines.

~~~text
logical stripe k = 4 × (b mod 16) + 2 × floor(b/16) + floor(r/416)
wordline         = r mod 416
sense strips     = (k − 1) mod 64 and k
~~~

For k = 1 through 63, activate mat row k. Its even bitlines
use the preceding strip and its odd bitlines use the following
strip. For k = 0, activate row 0 on odd bitlines and row 64
on even bitlines. Their other halves are dummies. The two ends
supply one 512-bit word per column together. No extra capacity
is claimed. For one opening k has one residue modulo four.
This gives 16 disjoint pairs of strips, including at wraparound.
Grouping adjacent codes 0–15 instead creates 15 conflicts.

Within the selected bank, beat j in 0–15 and wire w in 0–1023
select column 2j + floor(w/512) on its side and bitline w mod 512.
Transfer the lower bank in 16 ns and the upper bank in the
next 16 ns. One 16-pair group crosses all 64 mat columns.
The same mapping serves normal access, test and refresh. Mask
unselected banks on writes. A full refresh visits both halves
at every row and plane, including reserved page locations.
Local repair must redirect *within* a mat without changing which
strips are used. Test and programming of spare lines need extra
commands if the process requires them.

[layout.py](layout.py) checks all bank-row combinations, all
beats and wires on both sides for interior and end codes, and
all groups of simultaneously used strips. This factors the
address permutation at the boundary between row and column
selection. It cannot check analog coupling or wordline drive.

## How sensitive is the area?

Hold the cost rules fixed, grow the array rectangle at its current
aspect ratio and add the original strips and rim. The estimates
below use the updated area in test time. They are area bounds,
with no new field mapping, wire routing or timing analysis.

| Variation | Die mm² | USD per card |
| --- | ---: | ---: |
| Selected | 18.267 | 147.29 |
| 16 spare columns | 18.490 | 149.13 |
| One additional mat row | 18.492 | 149.13 |
| 32 check bits per 512 data bits | 19.306 | 156.09 |
| 82% local cell fill | 18.988 | 153.36 |
| 1,025 nm² cell | 18.664 | 150.63 |
| 1,050 nm² cell | 19.109 | 154.44 |
| 1,100 nm² cell | 20.000 | 161.96 |

No sideband ECC array is included. An [example of 128 + 8 SEC](https://tw.micron.com/content/dam/micron/global/public/products/white-paper/ddr5-new-features-white-paper.pdf#page=4)
motivates the 32-bit case. That row excludes codec area and
latency. LPDDR6's [optional system metadata](https://community.cadence.com/cadence_blogs_8/b/fv/posts/lpddr6-next-generation-lpddr-device-standard-and-how-it-differs-from-lpddr5)
can consume main capacity and gives no free cells. Testing for
manufacturing faults cannot replace correction in service.

For a cross-check, [SemiAnalysis, ISSCC 2026](https://newsletter.semianalysis.com/p/isscc-2026-nvidia-and-broadcom-cpo)
estimates 0.59 Gb/mm² for SK hynix 1c LPDDR6 based on GDDR7.
The estimate covers an entire die. The article places the extra
dual-subchannel peripheral burden near 5% of total die area.
If the remaining 95% had the same 83% array share as Y52P,
the bank fraction would be 0.7885. At binary Gb this gives

~~~text
64 × 832 × 2048 × 8 × 0.7885 × 10⁶ / (0.59 × 2³⁰) = 1,085,858 µm² per port.
~~~

That fits with 0.72% spare area. Without transferring this 5%
difference, using the previous 0.83 directly needs 1,143,008 µm²
and the enlarged card costs $154.12. Both alternatives replace
the cell calculation. No extra density benefit is added to it.

## Queue banks

Each of 16 ports has 24 single-page slots. Within a page, number
the 128-byte beats 0–31. Beat j selects single-port SRAM bank
j mod 2 at word 16 × slot + floor(j/2). A bank is 384 × 1,024
bits, or two 384 × 512 arrays in parallel. Total queue space is
16 × 2 × 384 × 128 = 1,572,864 bytes. A burst fills the first beat
on an even local tick after the 16 ns receive delay. A packet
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
| One layer | 1,098,240 | 766,594 | 0 | 766,512 |
| Vocabulary | 1,028,096 | 844,817 | 0 | 846,258 |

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
reserve. Two 8 KiB FP32 tiles per panel consume 56 pages.
Each writing panel needs 256 bytes per tick at peak. Four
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
0.274 mm² per decimal MB the area-based price rises to $148.92.
At 0.50 it reaches $154.71. Restoring the earlier 0.219 pJ
per bit adds 4.98 W, failing the raw memory power test.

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

| nJ per additional row | Refresh W | Extra opens W | Raw memory case + overhead W | °C |
| ---: | ---: | ---: | ---: | ---: |
| 1.8 | 0.547 | 0.031 | 102.08 | 83.75 |
| 6 | 1.824 | 0.105 | 103.43 | 84.50 |

These increments are averages over 9.969682 ms. At 1.8 nJ the
512 simultaneous rows alone require 9.216 W averaged over
100 ns. No data burst shares this interval. Peak inrush,
droop and the 100 ns row-to-row spacing need circuit analysis.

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
The [pad check](layout.py) uses a 53 × 41 grid at 90 µm.
From the die in dead-bug view, put three TX and three RX slices
on each of the left and right edges. Each slice takes ten
positions along the edge and three in depth. Use the outer
and inner rows for alternating signals and the middle one
for supply and return. Number signals in clockwise order on
TX and in reverse on RX. On opposing sides use complementary
directions at identical positions. The top edge takes a pair
of host slices. Reserve 25 control positions on the bottom.

The grid fits in 4,800 × 3,720 µm. Its 305 signal positions
leave 934 power and 934 ground. [Kyocera's substrate roadmap](https://sweden.kyocera.com/uploads/eu/DB_SC_FCBGA_organic_substrates_A4_2024_web.pdf#page=1)
lists a 90/50 µm Sendai sample pitch/diameter. A [Cu pillar
electromigration study, Table 4](https://imapsource.org/article/57291.pdf#page=7)
projects lifetime for different connections at 200 mA and 105 °C.
At the 104.32 W limit even at a single 0.63 V rail, the mean
would be 177 mA per supply position. A 13% current imbalance
already brings the most heavily loaded sites to 200 mA. These
figures do not qualify our connections. The actual rails,
regulation, redistribution, current sharing and thermal cycle
lifetime need verification.

At 1 mm gaps, two rows of four stacks occupy 22.392 × 8.536 mm.
A 30 × 19 mm substrate leaves room to turn the two ring ends
within the 584.55 mm² allowance. For an end turn, 3 mm on
each side of the turn plus 4.768 mm between centers and up
to 1.62 mm for two pad depths leaves over 12 mm before 25 mm.
Turning the ring may need to swap lane order. The host also
needs a path out of each row. The grid checks positions only.
Escape, skew, crosstalk, return paths, rail drop, layer count
and actual package cost at this pitch are open.
