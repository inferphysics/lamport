# Storage, timing and power limits

[Design and reproduction](README.md) · [Command path](CIRCUIT.md) ·
[Sources for chip prices, areas, power and confidence](../../silicon/plane-balance.yaml)

## Resident bytes and striping

One rank owns 8 query heads, one KV head and one eighth of the FFN.
Each of the 16 memory ports supplies 4 KiB from two 2 KiB bank rows.
A stripe is one such page on each port. An opening activates 16 pairs
per port. Consecutive stripes in the group use those pairs in order.
One activation group holds 1 MiB of payload.

| Per block per stack | Shape in FP8 bytes | 4 KiB pages |
| --- | --- | ---: |
| QKV | 8192 × 1280 | 2560 |
| Local keys and values | 32 × 4096 × 128 × 2 | 8192 |
| Output | 1024 × 8192 | 2048 |
| Gate and up | 8192 × 7168 | 14336 |
| Down | 3584 × 8192 | 7168 |
| Total | 2144 stripes | 34304 |

All 80 blocks begin on group boundaries. Two separate 8192 × 16064
tables follow, padding the local 16032 vocabulary entries to multiples
of 64. Each table takes 2008 stripes. There is room for a 2-page
embedding within one stripe.

For a block, reserve one side stripe for two BF16 normalization vectors,
one FP32 weight scale per group of 64 outputs, KV and activation scales
and the sine/cosine values for 32 positions. Use one further page per
request per 16 appends at 256 B each. Thus 64 appends need eight more
stripes per block. Put vocabulary scales and final normalization in the
last two stripes. [Tests](../../tests/python/test_plane_balance.py)
check sizes and every allocated tail page.

~~~text
stripes = 80 × 2144 + 2 × 2008 + 80 × 9 + 2 = 176258
whole groups required = ceil(176258 / 16) = 11017
addressable groups = 4 × 4 × 728 = 11648
after 5% reserve = floor(11648 × 0.95) = 11065
~~~

The engine accounts for 11,504,713,728 B. The physical ledger includes
padding and appends. It leaves 48 groups after the reserve. At four planes,
80 append slots would also fit. Keep 64 so the controller stride and
workload are identical to the previous five-plane case. [layout.py](layout.py) inverts
the capacity inequality for each plane count.

For stripe s use `(g, i) = divmod(s, 16)` and `(b, p) = divmod(g, planes)`.
The destination is plane p, banks `i + 16 (b mod 2)` and its partner 32
higher, row `floor(b/2)`. The tests invert every stripe address, including
the reserve. The [edge constraint](CIRCUIT.md) applies to both banks.

## Array footprint

The [November 2026 Tokyo Electron guide](https://www.tel.com/ir/library/investors-guide/hq95qj0000000734-att/InvestorsGuide_E20261109_rev02.pdf#page=65)
shows a generic 0a projection with 27 nm capacitor pitch. For a
[hexagonal storage-node array](https://semiwiki.com/lithography/323357-application-specific-lithography-sub-0-0013-um2-dram-storage-node-patterning/)
use alternate rows offset by half a pitch. Equal nearest-neighbor
spacing gives an area per center of `27² × √3/2 = 631.33 nm²`. Project
this onto the array as an effective 27 nm bitline pitch and 23.383 nm
wordline pitch. This requires suitable contact displacement and buried
routing. The roadmap does not demonstrate those pitches on an active
array. Using 6 times the square of the node label would imply a much
smaller cell and is not used.

The older controls in [report.py](report.py) use the
[1d projection](https://www.linkedin.com/posts/jeongdong-choe-98563631_three-leading-dram-chip-manufacturing-companies-activity-7204520057102630913-VN_b) at 0.0008 µm² per cell.
Transfer the bitline/wordline pitch ratio 37.9/33.1 from the SK hynix 1b
column of [Choe's FMS table](https://files.futurememorystorage.com/proceedings/2025/20250807_DRAM-304-1_Jeongdong-Choe_Short-version.pdf#page=7). This gives
about 30.27 and 26.43 nm. In both cases limit local cell fraction to 71/83 from
[TechInsights' Y52P analysis](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis).
These are extrapolations across processes. No source specifies a complete
layout with these dimensions.

The 16 data mux positions on each of 1036 wires give 16,576 data and
check bits per bank row. Two banks are 33,152 bits. In the 32 columns,
24 carry one extra group of 16 check bits. Starting with
[#455's array study](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/ARRAY.md),
use 16 spare and four dummy bitlines per column, four spare and four
dummy wordlines per mat, and no extra yield. See [REGA](https://comsec-files.ethz.ch/papers/rega_sp23.pdf#page=5),
[Ha](https://www-vlsi.stanford.edu/people/alum/pdf/1810_Ha_DRAMEnergy.pdf#page=44) and the [dummy line example](https://patentimages.storage.googleapis.com/23/fb/40/50d7383a49c8cb/WO1997028532A1.pdf#page=31).

~~~text
bitlines = 24 × 1060 + 8 × 1044 = 33792
physical wordlines in one mat = 728 + 4 + 4 = 736
physical cells per vertical column of four ports = 33792 × 257 × 736
area per port = 960 × 1230 µm², 85.437% cells averaged over four ports
~~~

Budget 1.416 µm per driver and 1.8 µm per sense band as design
targets. The drivers and cells need `33792 × 0.027 + 33 × 1.416` µm,
rounded up to 960. Take the larger of the height needed by the
cell fraction and `(4422.882 + 256 × 1.8) / 4` µm. Round up for
2 µm contacts. This leaves 1.443 µm per driver and 1.942 µm on
each of 256 sense strips. Both are tight. The opening budget includes the change in bitline length.
See [timing](#time-on-the-critical-path) below.

An adverse check projects a 16 Gb [DDR5 die](https://www.techinsights.com/ko/node/57875)
at 36.00 mm², retaining the 83% bank fraction. Count eight check bits
per 128 data bits per [Micron's DDR5 note](https://www.avnet.com/wcm/connect/51bec6b7-f8f1-40c3-832b-0b0ca7feb0f8/Micron-DDR5-Whitepaper.pdf?MOD=AJPERES&attachment=false&id=1597182667320#page=4).
Apply 1.30 and 1.25 bits-per-wafer factors from the
[1γ brief](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1)
and the [mid-twenties projection](https://futurumgroup.com/insights/micron-accelerates-3d-dram-from-a-fifth-consecutive-node-of-process-leadership/).

~~~text
Aport = 36e6 × 0.83 × 1597956096 / (16 × 2³⁰ × 136/128 × 1.30 × 1.25)
~~~

Including all repair and dummy positions here and none in the
reference, the control takes 36.32% more array area. Scaling the
arrays at fixed aspect with the original contact strips gives
$155.35 per card. This deliberately retains the old scaling factors
while the selected point takes a further roadmap step. It measures
exposure to a missed density target, with no new timing claim.

## What one group of redundancy buys

Follow the interleave in #455. Each of the two sides of a bank pair
has 16 mat columns. Each column has 64 groups of 16 data bitlines.
The first 12 also have one group of checks. Append one spare group
and four dummies per column. For transfer j within a side, read tap
`j XOR (column mod 2)` in **every** group. The sides use separate
transfers. For any defective column group, select its spare in the
same mat at the same tap. The beat and sense polarity are unchanged.
Even one failed bitline consumes the group. A second bad group,
including a bad spare, can make the mat unusable.

[repair.py](repair.py) enables all spares and primaries simultaneously.
None of the 16,881 windows of 16 consecutive bitlines on a side
contains two active bits of the same transfer, including across mats.
Turning off the failed originals or inactive halves cannot add a
collision. Removing the dummies produces 120 violations. At width 17,
16,576 windows violate the condition. The SECDED code is per transfer.
The test gives no protection against arbitrary two-bit faults,
vertical clusters, stuck decoders or a failed spare switch.

For a price P, reference R and packaging charge B = 8 × 0.025253 A,
an extra loss fraction f of working stacks costs `(P − B)/(1 − f) + B`.
Price parity occurs at `f = 1 − (P − B)/(R − B)`. For the two-column-spare
control at $114.34833 this gives **1.5637%**, or 0.3932% per plane
if compounded independently.

As a separate stress test, let demand for distinct replacement groups
be independent Poisson with mean u per mat. Ignore the small difference
between 64 and 65 primaries. With `K = 4 × 4 × 257 × 32 = 131584`
mats in a stack, the good fraction with one group divided by that with
two is `((1 + u)/(1 + u + u²/2))^K`. The 1.5637% limit occurs at
**0.00048956 demands per mat**. The relative loss is 1.05% at
0.0004 and 1.63% at 0.0005. These are thresholds for a conditional
model. No defect rate is inferred. The price book takes no repair
credit. Correlations, failure of spare circuitry, fabrication of the
extra selectors and common wordline failures need process data.

### A separate budget for row failures

[US6314030B1, 256K blocks 30](https://patents.google.com/patent/US6314030B1/en)
describes four redundant rows alongside 512 primary rows.
[US5808955A](https://patents.google.com/patent/US5808955A/en)
describes four sub-wordlines per main wordline. Here a longer strip
has 728 primary and four spare wordlines. This is a design choice.
Neither reference characterizes this process. Keep the earlier
eight-row alternative from [Ha, section 3.3](https://www-vlsi.stanford.edu/people/alum/pdf/1810_Ha_DRAMEnergy.pdf#page=44)
as a control. Both include four additional dummy wordlines.

Give every horizontal strip of 32 mats one common replacement address.
A fault on any one wordline in any of those mats consumes the full
quartet on that strip. Compare the high part of the logical row to
a programmed index in 0–181. On match select index 182. Keep the two
low bits, so consecutive addresses in a quartet still select four
different wordlines in order. Apply this same map during refresh
and on both halves of every shared edge. Leave the map off for raw
screening. A bad spare and a fault in any primary quartet together
exhaust the strip. [The check](repair.py) rejects out-of-range
addresses. Tests try every single failure and faults in two groups.

There are `4 × 4 × 257 = 4112` such strips. One 8-bit index plus a
valid bit per strip gives 37,008 logical configuration bits. These must
fit inside the local repair and decoder budgets. Fuse pitch, compare
delay and valid-bit reliability need layout data. No packing or speed
claim depends on the ability to replace just one failing cell.

Against an eight-spare control at $113.20187, the allowable relative
stack loss is only **0.5306%**. In the independent Poisson model above,
now applied to strips and demands for row quartets, this occurs at
0.00160996 demands per strip. Relative loss is 0.2052% at 0.001 and
0.8174% at 0.002. These limits are separate from column repair.
If both failure modes change, account for both. The 5% mapping
reserve is unchanged throughout.

## Physical packing

[packing.py](packing.py) enumerates every electrical pad of one port.
Use 32 shared pins and four per plane alongside the 1036 data
and check signals. See [the bus allocation](CIRCUIT.md#shared-pins).
Every four nets need two contacts each and six rails.
Tie the two paths at each level,
as in [#455's bond study](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/bonds.py).
Use the same 38.08 fF extra capacitance bound at 1 GHz and 1.2 V.
Retain 1.077402 W for 19,648 logical nets as an upper budget for
the new 17,344. There is no extra yield for redundancy.

A 14 × 1230 µm strip at 2 µm pitch has seven columns of 615 places,
43 whole 14-site tiles per column. Only 271 tiles are needed. All
1084 pairs have a 14 µm span with 813 sites per rail and 511 unused.
At fixed current this is a 0.37% increase per active supply contact
relative to 816 in the five-plane version.
The earlier six-plane control folds the last tile. Noise, thermal
pad overlap with circuitry and capacitive loading need extraction.

Use a 43 × 54 external grid at 90 µm, with a 20-position signal budget
per simplex slice under [BoW](https://opencomputeproject.github.io/ODSA-BoW/bow_specification.html).
Use three TX and three RX slices on each of two peer edges, one
pair for the host and 26 control sites. At least 1008 positions are left
on each rail. At a single 0.63 V rail and 111.03 W, mean current is
175 mA per supply. A 15% imbalance exceeds the 200 mA example
in this [pillar study](https://imapsource.org/article/57291.pdf#page=7).
See the [substrate pitch roadmap](https://sweden.kyocera.com/uploads/eu/DB_SC_FCBGA_organic_substrates_A4_2024_web.pdf#page=1).
The grid establishes site counts. It does not ensure signal escape,
timing closure, current sharing, electromigration life or regulation.

The nominal substrate allocation is 627.00 mm² across eight stacks.
Two rows of four with 1 mm gaps occupy 18.776 × 10.936 mm, inside
31.000 × 20.225 mm. The ring needs two end turns. Allowing 3 mm out and back,
one vertical center pitch and two nine-bump pad depths stays below 14 mm before
routing detours. The [BlueLynx example](https://www.prnewswire.com/news-releases/blue-cheetah-demonstrates-industry-leading-silicon-proven-die-to-die-interconnect-solution-for-chiplets-301831103.html)
uses up to 25 mm organic traces. Coexistence of this reach, bump
pitch, area, power, 16 Gb/s lanes and the selected process needs proof.

### Wafer placement

Use 12.5 µm streets and one additional 102.5 µm lane for 90 µm of
monitor structures and a cut at one horizontal edge of each field,
as in [the prior placement study](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/PROCESS.md#field-and-cut-checks).
The 6 × 6 shot fits the [26 × 33 mm limit](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Retain whole sites on partial shots. Include the half-streets,
2 mm of edge exclusion and a further 200 µm of radial clearance.
At grid origin (100, 24100) µm from wafer center the checker gets
76 full and 34 partial shots, with at least 212.6 µm clearance.
This phase was selected on a 100 µm grid. It yields **3347 sites**,
three more than the sizer uses. Widening the monitor lane to 150 µm
at this phase yields only 3342. Keeping 102.5 µm on both axes gives
3330. This assumes identical registration
across wafers. No extra sites are used for pricing.

For the aligned plasma cut retain #455's six worst-direction offsets
of 0.20 µm, two more than the join count, and 0.30 µm inward error per
cut edge. The opening is 10.7 µm. To stay below 10:1, allocate 40 µm of
memory, 15 µm logic and 30 µm for everything else. The stack is 85 µm.
The [thinning example](https://www.set-sas.fr/wp-content/uploads/electricallyyieldingcollectivehybridbondingfor3dstackingofics.pdf)
and [aligned cut concept](https://data.epo.org/publication-server/rest/v1.2/publication-dates/20200603/patents/EP3171399NWB1/document.pdf#page=4) do not demonstrate
the resulting stack. A 15 µm street gives $112.75. At the original
street and exclusions of 3 or 5 mm the model gives $114.10 or $117.19.

## Time on the critical path

Use the [#455 arithmetic panel](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/dot) and
[attention and normalization budgets](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows) as
projections. Keep 15 panels of 8.192 TFLOP/s, 64 output columns per
panel, weights streamed through a circular queue and BF16 partials
on the ring. The full device area calculation leaves 1.363 mm².
Panel placement, multi-bank SRAM density, precision of the vector
stages and model quality after conversion require implementation.

The [schedule](timeline.py) works in integer ns. [Lee et al.](https://arxiv.org/abs/1805.03048)
identify long bitlines and their capacitive load as sources of latency.
Use the [distributed wire model](https://www.eecs.umich.edu/courses/eecs427/w07/lecture3.pdf#page=11)
as a sensitivity. Hold resistance and capacitance per unit length fixed.
Scale the entire 100 ns array interval by the square of the line-length
ratio to the previous 588-line design, with no credit for shorter lines.
Use an even ns clock, then add two 500 MHz command cycles.

~~~text
ratio = (736 × 27) / (588 × 30) = 1.12653
open = 2 × ceil(50 × ratio²) + 4 = 132 ns
~~~

This scaling is a design scenario. Device drive, resistance per length,
wire loading per cell, read margin and restore time can change with
the process. The schedule passes a 144 ns opening but fails at 152 ns.
Peak raw input is 2048 B/ns. Charge 132 ns for an opening and 16 × 32 ns
for its pages. 1 MiB / 644 ns exceeds the 1600 B/ns engine setting. Use
two three-slice streams per hop, each at 86.4 B/ns payload. At
75 ns hop delay the 14 rounds plus drain take
`14 × (75 + ceil(32768 / 86.4)) + 96 = 6466 ns`. The 75 ns is
a target including distribution, reduction and retiming.
The [BoW PHY limit](https://www.opencompute.org/documents/bunch-of-wires-phy-specification-pdf/#page=6)
alone cannot establish collective latency.

* After output projection, refresh 40 groups in 5280 ns. A pair
  of 32-request append stripes takes 408 ns, or 784 ns including
  prior reads. Begin this work during the first exchange. Even
  when preserving existing pages the memory path has 402 ns
  left before the ring completes.
* After the down projection, use another 40 refresh slots. Reserve
  30 ns for control. The remaining 1156 ns allow the side read
  and 16 more fills before the next block starts. Read the side
  stripe first and release its slot before wraparound. Use the
  same lead during the embedding exchange, and keep the final
  exchange with no next decoder to prefetch. This uses a separate
  ring path during DRAM operations. With 6400 refresh visits per
  step, two complete programs cover all 11,648 groups. The fixed
  cyclic bound is 19.705 ms. Even a partial step followed by two
  whole ones takes less than 32 ms. See [ISSI Table 4.21](https://www.issi.com/WW/pdf/43-46LQ16512A.pdf#page=104)
  for the retention comparison. Idle time, prefill, pauses and
  faults require a separate refresh mechanism.
* In attention the streamed QK packet starts are 192 ns apart.
  The matching PV starts 448 ns later. A 169 ns QK stage, 185 ns
  score stage at +192, 169 ns PV stage and 183 ns merge at +640
  fit the four rotating request groups. The next score for that
  group starts at +960. The tests compare the actual FIFO read
  times with all 128 cached pairs. Use four more local positions,
  135 ticks, 64 ns of tail and 193 ns to normalize and drain.
* A dense wave of up to 15 panels reads no more than 1920 B/ns.
  Keep gate/up pairs together and account for padded logits.
  Pause during vocabulary gathers. Charge each as seven ring
  rounds plus 128 ns, padded to a whole two-clock period.

Keep the engine's full step time. Add any positive excess of the
scheduled block over `max(t_comp,t_read)` and of the two exchanges
over `t_sync`, using the same convention at the head. The first
exchange is inside the block replay so it is removed once there.
Charge 81 command starts at 30 ns each. Include the input exchange,
32 embedding reads, two final stripes and final normalization.
On 15 panels the body excluding exchanges takes 94,880 ns per
block and opens 135 groups. The head opens 136. The code holds all
other native overheads fixed.

| 15 panels, one change per row | Explicit ms/token |
| --- | ---: |
| Reuse previous 104 ns opening | 9.674241 |
| **132 ns, 40 refreshes, 75 ns hop, 32 ns burst, staged rewrite** | **9.852313** |
| 136 ns open | 9.893409 |
| 144 ns open | 9.975601 |
| 152 ns open | **10.057793** |
| 48 refreshes per barrier | 9.950393 |
| 100 ns hop | 9.907941 |
| 34 ns transfer | **10.065821** |
| Without lookahead | 9.873913 |
| Serial append | 9.911353 |
| Combined 144 ns open, 100 ns hop and 34 ns transfer | **10.220417** |

The schedule assumes fixed shapes, lookahead, no stalls and no
off-device sampling delay. The program with a 34 ns transfer retains
the stated 32 ns payload and charges a two-cycle gap between bursts.

### Scratch and port conflicts

Use 3.75 MiB of SRAM, 960 pages, with 912 usable. Keep the
[previous scratch allocations](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows)
of at most 854, 718 and 788 pages for dense, attention and head
phases respectively at 15 panels. These include 256 circular queue
pages, the current token's two KV pages, metadata, command banks,
residual and ring buffers. Even adding another two 16-page staging
buffers stays below 912. Use the stored 256-byte update per request
to replace the chosen pair of 128-byte beats in a page. Older
beats come from the prior page on a rewrite. Read and write
passes are serialized. A first write zeros the remaining positions.

Allow 2048 B/ns of queue writes, 2048 of queue reads and 4096 of local
traffic. The [inherited peak local budgets](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/ARRAY.md#queue-banks)
are 3584 B/ns of panel drain and 3792 during attention. Budget 16
B/ns for command reads. During the overlap intervals keep the ring
and residual path within eight times 172.8 B/ns plus instruction
reads. That leaves room for a separate 2048 B/ns local staging
pass. This is a requirement on the banking and streaming reduction,
not a synthesized SRAM or collective.

[audit.py](audit.py) checks single-port queue banks. Write 32 beats
per port starting on even clocks. For a descriptor scheduled at odd
clock t, slice s of beat b of the j-th page (zero-based within the
descriptor) leaves at `t + 32 floor(j/16) + 4s + b`. The slot comes
from the absolute page number divided by 16 modulo 16. Each slice
keeps even and odd beats in separate banks. Check ownership until
the last staggered slice has left. Count overlaps using prefixes of
write occupancy by cycle. A one-tick shift in arrivals is a negative
control.

| 15-panel template | 16-byte reads | Overlaps | Conflicts | Conflicts after +1 ns |
| --- | ---: | ---: | ---: | ---: |
| Block | 8,785,920 | 6,378,560 | 0 | 6,382,216 |
| Head | 8,224,768 | 6,814,776 | 0 | 6,830,448 |

The youngest beat at read is 35 ns old. The shortest interval before
overwrite is 47 ns in the block and 417 ns in the head. A slipped
burst needs detection and recovery.

## Heat screen

[thermal.py](thermal.py) uses an insulated rectangle and an isothermal
cooler reference over the top surface. Inputs follow
[#455's process analysis](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/PROCESS.md#cooler)
and the references in the [silicon book](../../silicon/plane-balance.yaml).

* Transfer 0.036 K cm²/W from the [jet cooler experiment](https://www.nature.com/articles/s41928-025-01449-4)
  with [25 µm channels at 120 mL/min](https://mech.pku.edu.cn/xwzx/xwkx/0baed6d32511433dab994392c9de3f0b.htm) to a
  target of 3.6 mm² K/W. Require a separate cooler attach here.
  Two 100 nm oxides, two Si/oxide interfaces and one central boundary
  give `0.2 / 1.36 + 2 × 0.0036 + 1/150 = 0.16093` mm² K/W.
  Reserve 0.20. Thickness and voids matter.
* A thermal pad grid at 1.75 µm pitch covers about 95.58% of the site.
  Assume 94% effective area. In parallel, 0.80 over 94% and 1.2
  elsewhere give 0.81633 mm² K/W. Round to 0.82 at each join. See
  [the hybrid bonding review, Table 3](https://www.mdpi.com/2079-9292/14/13/2682).
  The area averaging ignores local thermal resistance variation.
* Apply the [350 K bulk reference](https://ntrs.nasa.gov/api/citations/19660014513/downloads/19660014513.pdf#page=40)
  of 120 W/m K to 15 µm of logic and 10 µm per memory layer.
  The discrete cosine transform diagonalizes the insulated lateral
  Laplacian. Eliminate each vertical slice by combining its lateral
  conductance with the impedance above it, then include the insulated
  logic sheet below. A uniform memory contribution is applied at
  the lower face of each memory slab. The code checks conservation
  and the mean temperature against the one-dimensional network.

At 100.406496 W charge all 15 panels, even though the workloads
cannot switch all of them at peak throughout the step. Spread idle power
over the die and half of memory energy over the memory planes. Place
the full 5.471474 W of steering in the arithmetic rectangles, 1.077402 W
on the contact strips, and the remaining active logic on the rest of the
array footprint. The 1.050624 mm panel width would protrude past a
960 µm array edge. Turn every panel through 90 degrees. The 0.54648 by
1.050624 mm rectangles leave 413.52 µm across and 179.376 µm along the
array for space on either side in total. Reaching the old timing after
rotation requires new routing.

Test all 16 vacancies on the 144 × 128 grid. Slots 5 and 9 (row-major,
zero-based) give the lowest peak within 0.000001 °C. Choose 5.
At 25 °C inlet the coarsest grid, with four vertical subdivisions per
slab, gives 79.2335 °C. Doubling both the grid and subdivisions gives
79.2557 °C. Quadrupling both gives 79.2591 °C. The mean rise is
37.4030 K. Round the largest rise up to 54.25910 K. Scaling this one
map by 60 / 54.25910 gives a **111.03 W** cap rounded down to cents of
a watt. This cap only applies to this balance of loads.

| At 25 °C inlet, double grid | Local peak °C |
| --- | ---: |
| Nominal | 79.26 |
| Vacant corner 0 | 79.28 |
| Steering outside panels | 76.35 |
| Steering outside panels, other logic over whole die | 82.10 |
| Contacts at 0.88 mm² K/W | 80.88 |
| Silicon at 100 W/m K | 80.93 |
| Raw bandwidth and row stress | 80.51 |
| Last three together | 83.83 |

Include a static allowance for refresh and unconsumed rows. Take
40 groups refreshed twice per layer, 135 block opens, two reads before
two appends, 136 head and 34 other opens. Subtract two bank rows per
full page transferred. Give each embedding lookup only two rows of
credit. [The counter](report.py) allows 3,496,576 extra rows per step.
At [1.8 nJ per row](https://www.cs.utexas.edu/~skeckler/pubs/HPCA_2017_Subchannels.pdf#page=8),
scaled by 1036/1024 for checks and divided by 9.2 ms, this is less than
0.70 W. For the stress rows use 6 nJ, the explicit 9.852313 ms step,
2048 GB/s and 0.88 pJ/bit. The increment is 6.016 W. A 2 °C increase
in inlet temperature fails the last combined condition.

These tests are sensitive to spatial assumptions and inlet conditions.
The inlet targets are at the cooler, including any heat exchanger rise.
The 85 °C limit uses the ATLAS comparison. Pumping, coolant warming,
supply droop, hotspots below grid scale and temperature-dependent
leakage require further study. The physical design has little margin.
