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
request per 16 appends at 256 B each. Thus 80 appends need ten more
stripes per block. Put vocabulary scales and final normalization in the
last two stripes. [Tests](../../tests/python/test_plane_balance.py)
check sizes and every allocated tail page.

~~~text
stripes = 80 × 2144 + 2 × 2008 + 80 × 11 + 2 = 176418
whole groups required = ceil(176418 / 16) = 11027
addressable groups = 6 × 4 × 484 = 11616
after 5% reserve = floor(11616 × 0.95) = 11035
~~~

The engine accounts for 11,504,713,728 B. The larger physical ledger
above includes padding and appends. It leaves eight groups after
the reserve. The preceding 135-group-per-block layout uses 11,052
groups. It misses by seventeen here. With the same four-line alignment
it would require 488 lines per half. [layout.py](layout.py) inverts
the capacity inequality for each plane count.

For stripe s use `(g, i) = divmod(s, 16)` and `(b, p) = divmod(g, planes)`.
The destination is plane p, banks `i + 16 (b mod 2)` and its partner 32
higher, row `floor(b/2)`. The tests invert every stripe address, including
the reserve. The [edge constraint](CIRCUIT.md) applies to both banks.

## Array footprint

Use the [1d projection](https://www.linkedin.com/posts/jeongdong-choe-98563631_three-leading-dram-chip-manufacturing-companies-activity-7204520057102630913-VN_b) at 0.0008 µm² per cell.
Transfer the bitline/wordline pitch ratio 37.9/33.1 from the SK hynix 1b
column of [Choe's FMS table](https://files.futurememorystorage.com/proceedings/2025/20250807_DRAM-304-1_Jeongdong-Choe_Short-version.pdf#page=7). This gives
about 30.27 and 26.43 nm. Limit local cell fraction to 71/83 from
[TechInsights' Y52P analysis](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis).
These are extrapolations across processes. No source specifies a complete
layout with these dimensions.

The 16 data mux positions on each of 1036 wires give 16,576 data and
check bits per bank row. Two banks are 33,152 bits. In the 32 columns,
24 carry one extra group of 16 check bits. As in
[#455's array study](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/ARRAY.md),
count 32 spare and four dummy bitlines per column, eight spare and four
dummy wordlines per mat, and no extra yield. See [REGA](https://comsec-files.ethz.ch/papers/rega_sp23.pdf#page=5),
[Ha](https://www-vlsi.stanford.edu/people/alum/pdf/1810_Ha_DRAMEnergy.pdf#page=44) and the [dummy line example](https://patentimages.storage.googleapis.com/23/fb/40/50d7383a49c8cb/WO1997028532A1.pdf#page=31).

~~~text
bitlines = 24 × 1076 + 8 × 1060 = 34304
physical wordlines in one mat = 484 + 8 + 4 = 496
physical cells per vertical column of four ports = 34304 × 257 × 496
area per port = 1085 × 972 µm², 82.93% cells averaged over four ports
~~~

Reserve at least 2 µm per sense strip as an engineering target.
Take the larger of the height required by this target and that required
by the local cell fraction. Round up for 2 µm contacts. There is
1.417 µm for each of 33 driver bands and 2.026 µm for each of 256
sensing strips down a full column. The alternative in the price bridge
holds the prior 2.265 µm minimum. The horizontal length and capacitive
load of a data wordline remain risks. The longer bitlines on five
planes need new timing measurements.

An adverse check projects a 16 Gb [DDR5 die](https://www.techinsights.com/ko/node/57875)
at 36.00 mm², retaining the 83% bank fraction. Count eight check bits
per 128 data bits per [Micron's DDR5 note](https://www.avnet.com/wcm/connect/51bec6b7-f8f1-40c3-832b-0b0ca7feb0f8/Micron-DDR5-Whitepaper.pdf?MOD=AJPERES&attachment=false&id=1597182667320#page=4).
Apply 1.30 and 1.25 bits-per-wafer factors from the
[1γ brief](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1)
and the [mid-twenties projection](https://futurumgroup.com/insights/micron-accelerates-3d-dram-from-a-fifth-consecutive-node-of-process-leadership/).

~~~text
Aport = 36e6 × 0.83 × 1093199872 / (16 × 2³⁰ × 136/128 × 1.30 × 1.25)
~~~

This comparison counts all repair and dummy bits here and none in
the reference. It needs 4.42% more array area on six planes and
6.83% more on five with 64 append slots. Scaling the array under
the same aspect ratio gives $129.74 and $134.30 respectively.

## Physical packing

[packing.py](packing.py) enumerates every electrical pad of one port.
Use four groups of 32 command pins plus two more groups for the six
planes, together with the 1036 data and check signals. Every four nets
need two contacts each and six rails. Tie the two paths at each level,
as in [#455's bond study](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/bonds.py).
Use the same 38.08 fF extra capacitance bound at 1 GHz and 1.2 V.
It gives 1.077402 W across all 19,648 logical nets. No change to the
bond yield or proof of power integrity follows from redundancy.

An 18 × 972 µm strip at 2 µm pitch holds 9 × 486 sites. Lay out 34
complete 14-site tiles per column. The 307th uses two lists of seven
in the final rows with a horizontal span of seven pitches. Thus all
1,228 pairs retain a 14 µm span and there are 921 sites for each rail
and 76 unused sites. The five-plane control packs 299 tiles in eight
columns. Analog noise, thermal-pad overlap with underlying circuitry
and capacitive loading need extraction.

Use a 49 × 43 external grid at 90 µm, with a 20-position signal budget
per simplex slice under [BoW](https://opencomputeproject.github.io/ODSA-BoW/bow_specification.html).
Use three TX and three RX slices on each of two peer edges, one
pair for the host and 26 control sites. At least 900 positions are
left on each rail. At a single 0.63 V rail and 97.82 W, mean current
is 173 mA per supply. 16% imbalance would exceed the 200 mA example
in this [pillar study](https://imapsource.org/article/57291.pdf#page=7).
See the [substrate pitch roadmap](https://sweden.kyocera.com/uploads/eu/DB_SC_FCBGA_organic_substrates_A4_2024_web.pdf#page=1).
The grid establishes site counts. It does not ensure signal escape,
timing closure, current sharing, electromigration life or regulation.

The nominal substrate allocation is 561.75 mm² across eight stacks.
Two rows of four with 1 mm gaps occupy 20.84 × 8.872 mm, inside
29 × 19 mm. The ring needs two end turns. Allowing 3 mm out and back,
one vertical center pitch and two pad depths stays below 13 mm before
routing detours. The [BlueLynx example](https://www.prnewswire.com/news-releases/blue-cheetah-demonstrates-industry-leading-silicon-proven-die-to-die-interconnect-solution-for-chiplets-301831103.html)
uses up to 25 mm organic traces. Coexistence of this reach, bump
pitch, area, power, 16 Gb/s lanes and the selected process needs proof.

### Wafer placement

Use 12.5 µm streets and one additional 102.5 µm lane for 90 µm of
monitor structures and a cut at one horizontal edge of each field,
as in [the prior placement study](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/PROCESS.md#field-and-cut-checks).
The 5 × 8 shot fits the [26 × 33 mm limit](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Retain whole sites on partial shots. Include the half-streets,
2 mm of edge exclusion and a further 200 µm of radial clearance.
At grid origin (2010, 3730) µm from wafer center the checker gets
76 full and 38 partial shots, with at least 201.128 µm clearance.
That yields **3746 sites**, six more than the sizer uses. With
150 µm monitor lanes at this phase there are only 3734. Keeping
102.5 µm on both axes gives 3725. Five planes at (30, 11450) µm
give 3214 sites compared to 3208 charged. This assumes identical
registration across wafers. No extra sites are used for pricing.

For the aligned plasma cut keep #455's six worst-direction offsets
of 0.20 µm and 0.30 µm inward error on each cut edge. The opening
is 10.7 µm. To stay under 10:1, allocate 60 µm for memory, 15 µm
for logic and 30 µm for everything else. 105 µm leaves less than
2 µm for variation. The [thinning example](https://www.set-sas.fr/wp-content/uploads/electricallyyieldingcollectivehybridbondingfor3dstackingofics.pdf)
and [aligned cut concept](https://data.epo.org/publication-server/rest/v1.2/publication-dates/20200603/patents/EP3171399NWB1/document.pdf#page=4) do not demonstrate
the resulting stack. A 15 µm street gives $124.40. At the original
street and exclusions of 3 or 5 mm the model gives $125.90 or $129.26.

## Time on the critical path

Use the [#455 arithmetic panel](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/dot) and
[attention and normalization budgets](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows) as
projections. Keep 14 panels of 8.192 TFLOP/s, 64 output columns per
panel, weights streamed through a circular queue and BF16 partials
on the ring. The full device area calculation leaves only 0.103 mm².
Panel placement, multi-bank SRAM density, precision of the vector
stages and model quality after conversion require implementation.

The [schedule](timeline.py) works in integer ns. Peak raw input
is 2048 B/ns. Charge 104 ns to open a group and 16 × 32 ns for its
pages. 1 MiB / 616 ns exceeds the 1600 B/ns engine setting. Use
two three-slice streams per hop, each at 86.4 B/ns payload. At
75 ns hop delay the 14 rounds plus drain take
`14 × (75 + ceil(32768 / 86.4)) + 96 = 6466 ns`. The 75 ns is
a target including distribution, reduction and retiming.
The [BoW PHY limit](https://www.opencompute.org/documents/bunch-of-wires-phy-specification-pdf/#page=6)
alone cannot establish collective latency.

* After output projection, refresh 40 groups in 4160 ns. A pair
  of 32-request append stripes takes 352 ns, or 672 ns including
  prior reads. Begin this work during the first exchange. Even
  when preserving existing pages the memory path has 1634 ns
  left before the ring completes.
* After the down projection, use another 40 refresh slots. Reserve
  30 ns for control. The remaining 2276 ns allow the side read
  and 16 more fills before the next block starts. Read the side
  stripe first and release its slot before wraparound. Use the
  same lead during the embedding exchange, and keep the final
  exchange with no next decoder to prefetch. This uses a separate
  ring path during DRAM operations. With 6400 refresh visits per
  step, two complete programs cover all 11,616 groups. The fixed
  cyclic bound is 19.771 ms. Even a partial step followed by two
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
* A dense wave of up to 14 panels reads no more than 1792 B/ns.
  Keep gate/up pairs together and account for padded logits.
  Pause during vocabulary gathers. Charge each as seven ring
  rounds plus 128 ns, padded to a whole two-clock period.

Keep the engine's full step time. Add any positive excess of the
scheduled block over `max(t_comp,t_read)` and of the two exchanges
over `t_sync`, using the same convention at the head. The first
exchange is inside the block replay so it is removed once there.
Charge 81 command starts at 30 ns each. Include the input exchange,
32 embedding reads, two final stripes and final normalization.
On 14 panels the body excluding exchanges takes 95,206 ns per
block and opens 135 groups. The head opens 126. The code holds all
other native overheads fixed.

| Explicit ms/token | Six, 14 panels | Five, 15 panels |
| --- | ---: | ---: |
| Serial side fetch and append | 9.932573 | 9.721761 |
| Staged, including read before rewrite | 9.885053 | 9.674241 |
| 124 ns open, staged rewrite | 9.973733 | 9.795241 |
| Same, 48 refreshes per barrier | **10.027973** | 9.849481 |
| 124 ns open, rewrite, 100 ns hop, 40 refreshes | **10.033217** | 9.854549 |
| 34 ns burst only | **10.023681** | 9.872069 |
| 150 ns hop only | **10.063537** | 9.852199 |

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

| Six-plane template | 16-byte reads | Overlaps | Conflicts | Conflicts after +1 ns |
| --- | ---: | ---: | ---: | ---: |
| Block | 8,785,920 | 6,337,170 | 0 | 6,337,752 |
| Head | 8,224,768 | 6,681,932 | 0 | 6,686,320 |

The youngest beat at read is 35 ns old. The shortest interval before
overwrite is 47 ns in the block and 353 ns in the head. A slipped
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
* A thermal pad grid at 1.75 µm pitch fits over 95.39% of the site.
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

For the nominal power figure of 95.702816 W use the high activity
estimate for all 14 panels. Place the face heat in panel rectangles,
contact strips and the remainder of the active logic in proportion
to the area of each class. Spread the idle term everywhere. Put half
the array energy on memory layers. For the scored map, move the
entire 5.471474 W steering charge into the 14 panel rectangles.
The 1.050624 × 0.54648 mm hot area per panel omits extra delivery
height. Charge 1.077402 W on the strips. The 144 × 128 grid gives
83.5191 °C at 17 °C inlet. Doubling resolution and the four vertical
subdivisions gives 83.5229 °C. Quadrupling gives 83.5234 °C.
With the final temperature rise, floor `95.702816 × 68 / 66.523449`
to 10 mW for a map-specific cap of **97.82 W**.

| Local peak °C | Six at 17 °C | Five at 25 °C |
| --- | ---: | ---: |
| Steering outside the panel areas | 80.16 | 80.93 |
| Steering in the panels | 83.52 | 84.00 |
| Other logic spread over the whole die including panels, distributed steering | 87.05 | 86.73 |
| Contacts at 0.88 | 85.94 | 85.94 |
| Silicon at 100 W/m K | 85.42 | 85.94 |
| All array heat assigned to memory | 84.05 | 84.54 |
| Raw bandwidth and row stress | 85.31 | 85.36 |

The static charge includes an allowance for refresh and unconsumed
rows. With 40 groups refreshed twice per layer, 135 block opens, two
writes, 126 head and 34 other opens, subtract two bank rows per full
page transferred. Only credit two row reads per embedding lookup even
though two pages are reserved. [report.py](report.py) gives 3,409,536
extra rows per six-plane step, and 3,414,656 on five. Include a further
160 × 512 rows for prior reads. At [1.8 nJ per row](https://www.cs.utexas.edu/~skeckler/pubs/HPCA_2017_Subchannels.pdf#page=8),
scaled by 1036/1024 for checks and divided by 9.2 ms, that is under
0.70 W. For the last row of the table replace the allowance by 6 nJ
on each actual extra row of the first-write program. Force the array
to its raw 2048 GB/s at 0.88 pJ/bit as well. This exceeds both caps.

These tests are sensitive to spatial assumptions and inlet conditions.
The inlet targets are at the cooler, including any heat exchanger rise.
The 85 °C limit uses the ATLAS comparison. Pumping, coolant warming,
supply droop, hotspots below grid scale and temperature-dependent
leakage require further study. The physical design has little margin.
