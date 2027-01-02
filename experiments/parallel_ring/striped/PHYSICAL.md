# What has to fit

[Back to price and schedule](README.md) · [Cell and address checks](layout.py) · [Power model](stress.py)

This is a feasibility study. A failed cell margin, an extra
2 ns per burst or a less effective cooler could each invalidate
the selected point. The numbers below describe specific electrical,
logical and geometric tests. They do not establish manufacturability.

## The read path

One port occupies 678 × 1,496 µm. Eight bands run along its length.
Each 187 µm band has 12 µm for through connections, 12 µm for payload
contacts and 163 µm for the array. On both wafers, each of 64 sense
positions has two arms of eleven columns. Four positions share a
42.375 µm tile. Take the 238 nm half-column, 100 nm transverse pitch
and 80 nm layer spacing from the AOS case of
[Lee et al., Figs. 1, 3, 5, 6 and 9](https://arxiv.org/pdf/2603.12461).
That case models 87 layers. This projection requires 140.

For a row `r` select position `r % 11` at level `r // 11`.
Rows 0 through 1,455 occupy 133 levels. The last occupied level
uses four columns. Reserving six complete levels still leaves
18 unused row positions within the 134-level budget. With the
same reserve, 128 levels would need 12 columns, 87 would need
18. Eleven columns at either of those heights would fail.
The plane address picks a wafer and an arm. The other arm is
the reference. The upper bank group reverses the selected cell
side. Alternating by level and mat exchanges the bias without
adding a second address for any cell.

[layout.py](layout.py) checks the inverse mapping and 22,528
column positions per port across both wafers. It factors out
the repeated transverse taps. Each beat takes one tap from each of 64 groups in each of 16
active mats. Sixteen beats exhaust the first bank. A second
bank supplies the following 16 beats. Four of those mats have
one more group. In every mat reserve eight edge guards, giving
1,048 taps. One tile body measures 42.375 × 104.8 µm and has
29.1 µm left at each end.

| Geometric condition | Use | Available |
| --- | ---: | ---: |
| Width of 4 × 2 × 11 columns at 476 nm | 41.888 µm | 42.375 µm |
| Staircase straps and selects per end | 2,416 | 2,640 |
| Both ends, control and drivers | 2,366.33 µm² | 2,466.23 µm² |
| Body, sense, I/O and nine registers | 4,424.31 µm² | 4,440.90 µm² |

I used the peripheral area proxies of the [#455 array study][array].
Each end takes 140 steps of 180 nm. In the remaining 3.9 µm,
reserve one pitch and fit 15 rows of 176 feeds on 240 nm pitch.
Each of 16 sets needs 140 level straps and eleven selects.
A 120 nm contact through 11.2 µm has aspect ratio 93.3 and
60 nm left along a step. An array opening of 40 nm at full
height would require 280 to one. Three aligned sections with
at most 47 levels give 94 to one per section. The
[Tokyo Electron contact example](https://www.tel.com/blog/all/20241021_001.html)
concerns a different device. Maintaining overlap through several
etches, putting selectors below the array and preserving peripheral
area are unresolved.

### Reading the cell

Use the double-sided cup of the [#455 storage projection][cell].
An 80 × 60 nm outer cross-section, 5.5 nm wall, 135 nm length,
90% effective coverage and 0.41 nm equivalent oxide thickness
give 4.74814 fF. See [Seo et al.](https://doi.org/10.1021/cm1010289)
for the dielectric and [Fig. 11D](https://patents.justia.com/patent/20250374567)
for the wall range. This transfers separate measurements to a
hypothetical geometry. Use 0.17336 fA total leakage over 32 ms,
520 mV half-swing and a 2 mV loss. For a stress check subtract
twice the 40.4 mV comparison from
[Table 5](https://doi.org/10.1109/JXCDC.2026.3704358).
For the bitline charge 0.128 fF per level, 1.1 fF scaled by
11/8 and 1.4 fF scaled by 140/87. Total 21.6854 fF.

[The timing calculation](layout.py) uses the Lee IWO access
proxy of 106 kΩ, 40 kΩ selectors and a 6 kΩ restore driver.
Wordline loads scale by 1,048/1,024. Charge two wordline
transitions, sharing through the series capacitance, a two-pole
restore to 1% and scaled amplifier and precharge time. Linear
resistances are a simplification over the voltage excursion.

| Change | Margin after double offset, mV | Cycle, ns |
| --- | ---: | ---: |
| Selected | 10.40 | 92.96 |
| Add 2 fF to the bitline | 3.84 | 94.39 |
| Double access resistance | 10.40 | 96.28 |
| Reduce storage to 4 fF | **−2.04** | 92.20 |

The 120 ns allocation has room for the nominal RC estimate.
A negative margin still fails regardless of the timing result.

## What the four bits protect

For each beat insert one check after each quarter of 256 data
bits. Give physical wire `p` to stripe `p % 4`. Thus payload
bit `k` enters stripe `(k + k // 256) % 4`. Each check completes
a 257-bit even-parity set. A change to any one of the 1,028
wires produces a one-hot syndrome. The stripe of an optional
group in the last mat of a quarter follows the same cycle as
the data groups.

For a fixed mat, tap `u` uses beat `u % 16` within the bank.
Two live taps with the same beat are separated by a multiple
of 16. For the stripe to be the same as well, that multiple
must be divisible by four. The minimum separation is 64.
[The exhaustive check](layout.py) verifies all 31,520 windows
of 64 taps across all 32 mats. A shorter burst is contained in
one of these windows. Taps 0 and 64 in one mat give a concrete
miss. The guarantee does not cover addressing errors, faults
spanning mats, common logic failures or several disjoint bursts.

[stripes.v](stripes.v) runs the write tree and read tree in
parallel. Sample on edge n, register the check and syndrome
at n+1 and latch a fault at n+2. Reset clears validity, syndrome
and the sticky latch. It leaves the data pipeline unspecified.
Align data using the interface registers already in the price.
A controller must wait through the fault latency before accepting
a result. The address is outside these parity trees. The design
depends on aborting a faulty decode before commit.

### RTL and mapped gates

Use the [three pinned typical-corner libraries and tools](../bist/README.md#predictive-area)
in a fresh scratch directory. The commands below leave the
source tree untouched. Prepare the three unpacked files
`SIMPLE.lib`, `INVBUF.lib` and `SEQ.lib` at `$LIB` first.
Use the same Python environment for YoWASP and `python3`.

~~~sh
q=experiments/parallel_ring/striped
build=$(mktemp -d)
cp "$q"/stripes.v "$q"/exercise.v "$q"/map.sh "$q"/paths.py "$build/"
cp "$q"/../bist/area.py "$q"/../bist/gates.abc "$build/"
mkdir "$build/lib"
cp "$LIB"/SIMPLE.lib "$LIB"/INVBUF.lib "$LIB"/SEQ.lib "$build/lib/"
cd "$build"
iverilog -g2012 -Wall -s exercise -o rtl.out stripes.v exercise.v
vvp rtl.out
sh map.sh
iverilog -g2012 -Wall -s exercise -o mapped.out cells.v exercise.v
vvp mapped.out
python3 -B paths.py
~~~

I used Icarus Verilog 13.0 and YoWASP Yosys 0.72 (fef57373c).
Both simulations ran 5,402 clocks, including a one-wire injection
at every position. The reference constructs the physical order
explicitly. The RTL instead rotates lanes within each quarter.
[map.sh](map.sh) checks library hashes, maps the module, proves
4,115 equivalences with none unresolved, then writes a flattened
gate model. The [exercise](exercise.v) checks that model too.

The module uses 2,205 cells, including 2,044 XORs and 142
flip-flops. Its cell area is 370.244520 µm² per port. Sixteen
copies with 10% extra at 40% fill require 0.016291 mm², rounded
up to **0.017 mm²**. [paths.py](paths.py) walks all 151 endpoints
of the mapped graph. It takes the largest library value over
knots through the upper neighbor in both dimensions. It clamps
below the first knot and refuses loads or transitions beyond
the last knot. Assume 40 ps input and clock slew and 2 fF on
each primary output, in addition to the following per-cell load.

| Additional fF per driven net | Longest path at TT, ps | Peak slew, ps | Sixteen-port switched load, W |
| ---: | ---: | ---: | ---: |
| 1 | 400.04 | 109.22 | 0.0593 |
| 3 | 574.97 | 264.62 | 0.1012 |
| 6 | Outside table | 339.39 at rejection | — |

The estimate includes setup at capture and clock-to-Q at launch
where applicable. Primary input arrival is zero. The power column
charges every driven net and input pin load once per ns at
0.77 V. Internal energy, glitches, clock distribution, external
driver energy and leakage are unmeasured. Allow **0.5 W** beyond
the full #455 fixed allocation for the detector and new indexing.
That provision is an estimate. This screen cannot establish
1 GHz across PVT, routed delay, hold or clock skew.

## Placement and delivery

[expose.py](expose.py) rotates a 2.760 × 6.032 mm site and adds
12.5 µm streets. Center a street crossing at the wafer center.
A 4 × 11 field also has one 90 µm horizontal monitor strip and a
second 12.5 µm cut. The 24.178 × 30.600 mm field fits the
[26 × 33 mm limit](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Counting four corners of every pitch cell, including half streets,
gives 68 full and 40 partial fields. The outermost of 3,952 sites
is 101.35 µm inside the 148 mm radius. Charge the lower count of
3,947 from the engine. All three wafers need this
same pattern. Partial exposures, overlay and edge processing
need foundry agreement.

Use the [#455 etch and monitor assumptions][field]. Two 200 nm
join offsets and 300 nm inward error at each side leave 11.5 µm
of opening and at least 23.3 µm of rim. Of a 105 µm etch,
30 + 2 × (7 + 11.2) = 66.4 µm are silicon and cell films.
That leaves 38.6 µm for other layers. A stricter 150 µm radial
clearance on this grid gives 3,940 sites and **$51.37**. With a
3 mm edge the map yields 3,888 and **$51.99**. Use the actual
counts for these sensitivities instead of the area estimates.

[contacts.py](contacts.py) assigns 306 signal positions, including
26 controls, on a staggered 38 × 74 grid. A 69.4 µm transverse
pitch and 40 µm stagger keep 80 µm minimum spacing. There are
1,253 incoming pillars per polarity. Each band has 56 via
sites at 12 µm pitch. After signals there are 3,431 per polarity.
The longest assigned Manhattan reach between signal endpoints is
140.3 µm. This is a point assignment only. Signal escape, isolation,
skew and the separate voltage domains still need routing.

I moved the east and west signal groups three columns inwards
and used alternate positions 7 to 31 in the first row for
control pairs. This frees the outer three columns on each side
for power and return. On the 16 µm mesh a trial with side groups
flush to the edges and control pairs 1, 4, ..., 37 put the peak
incoming current at the cap at 162.76 mA. The selected assignment
reduces that to 148.93 mA at the expense of longer signal escape.
To reproduce the trial on this same die, remove the 3 from the
start of the `x` assignment in `pillars` and change `7 + 2 * i`
to `1 + 3 * i`. The signal-to-via reach above omits routing from
those vias to the PHY.

## DC and temperature

Run from the repository root using NumPy and SciPy. Include
the `reference` extra for SciPy. Constrain BLAS to one thread
for the larger run on a shared machine.

~~~sh
q=experiments/parallel_ring/striped
python -B "$q/layout.py"
python -B "$q/expose.py"
python -B "$q/contacts.py"
python -B "$q/stress.py" --pitch 16 --extra
python -B "$q/stress.py" --pitch 8
~~~

[stress.py](stress.py) constructs its own cell-centred network.
Use the [#455 electrical parameters][rails]. Each polarity has
four sheets, rear RDL, far memory B, near memory A and logic,
at 2.3, 120, 120 and 15 mΩ/square respectively. Interpolate
the contacts and inject currents with the transpose. Use
38 mΩ for each incoming branch, then 56, 136.75 and 80.75 mΩ
between planes. Convert device power to fixed current at a
common 0.63 V. The upstream supply must provide extra voltage
to cover the calculated drops. Both the single voltage and
the DC assumption limit this calculation.

Compute and SRAM energy are spread over the modeled rectangles
in `intervals`. The two empty compute positions receive one
quarter of the SRAM load. Distribute the memory power over
the active area. Keep 7.04 W of prefetch and duplicate-path
provision on the memory wafers, half on each. Charge all variable
memory energy to the memory wafers with 55% on B. Retain the
full provision even though the design uses fewer check bits.
The rectangle test covers the major heat sources. Landing bays
on upper metal can overlap cells below. The remaining control,
wiring and I/O allocations are aggregate. A complete place and
route remains open.

The selected power is 19.25 + 114.688 × 0.45 + 8 ×
(1.6 × 0.9856 + 8.192 × 0.143 + 0.1848 × 1.22) = **94.6506 W**.
Scale the [104 W comparison][cool] by 16.64832/17.712 and
round down to **97 W**. This is a limit on internal device
power. The local delivery loss is added separately as heat.

Apply 17 °C coolant and 3.8 mm² K/W cooler plus joint. Use
the [embedded cooler study](https://www.nature.com/articles/s41928-025-01449-4)
and the [#455 transfer and interface assumptions][cool].
Use silicon at 120 W/(m K). Split each 7 µm slab into two
intervals and the 30 µm logic into four. Charge 4.7 mm² K/W
between the near wafer and logic. Between memory devices use
4.2 + 2 × 11.2 / 1.2 = 22.87 mm² K/W. In the via case credit
one quarter of the [electronic thermal conductance](https://link.aps.org/accepted/10.1103/PhysRevApplied.13.024007#page=5)
of each power and return path, subtracting the displaced area.
The other calculation uses continuous films without this credit.

Solve with preconditioned conjugate gradients. The preconditioner
smears each type of contact uniformly and inverts a small matrix
per cosine mode. The actual operator retains each discrete path.
Check current across every interface, resistive work against the
sum of edge losses, normalized residuals and total heat leaving
the plate. The [tests](../../../tests/python/test_striped_read.py)
also solve a small instance by direct dense elimination and
compare a uniform load to a one-dimensional analytic answer.

| 345 × 754 cells | Internal W | Loss W | Drop mV | Peak pillar mA | Peak via mA | Peak °C | No via credit °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model | 94.65 | 4.65 | 41.58 | 145.32 | 61.83 | 74.23 | 76.36 |
| Command counts | 96.08 | 4.74 | 41.94 | 147.45 | 62.92 | 76.18 | 78.45 |
| All remaining headroom to memory | 97.00 | 4.80 | 42.17 | 148.83 | 63.62 | 77.44 | 79.81 |
| Continuous raw transfer and refresh | 103.83 | 5.27 | 43.88 | 159.03 | 68.82 | **86.84** | **89.89** |

The count-based line uses [service.py](service.py), including
all 1,028 wires at 1.1264 pJ/bit, refresh and unused rows
at 7.68 nJ per bank row. It divides by the shorter engine time,
retains full compute and charges **14.0435 W** of dynamic memory
power. The energy per bit already includes access to useful rows.
If every open is charged again, including useful transfers, that
rises to 18.4793 W and breaks the internal cap. The last line
imposes raw bandwidth throughout the entire period even during
refresh and compute stalls.

On the 172 × 377 grid the model and cap peaks are 73.96 and
77.16 °C. Raising the cooler resistance to 5.0 at the cap gives
85.93 °C. Even a steady solution below 85 °C needs a transient
and local hot-spot check. For a single branch whose resistance
drops 20%, the baseline current divided by 0.8 bounds the
changed current under constant total loads. The cap gives
186.03 mA and the overload 198.79 mA against the 200 mA
[comparison in Table 4](https://imapsource.org/article/57291.pdf#page=7).
This does not qualify the joints for lifetime or repeated pulses.

[array]: https://github.com/strongkeep-debug/lamport/blob/b43a55bb4c3f567dfca15ec93686b3b91c873939/experiments/split_rows/ARRAY.md#circuits-under-the-cells
[cell]: https://github.com/strongkeep-debug/lamport/blob/b43a55bb4c3f567dfca15ec93686b3b91c873939/experiments/split_rows/ARRAY.md#cell-charge-and-row-time
[field]: https://github.com/strongkeep-debug/lamport/blob/b43a55bb4c3f567dfca15ec93686b3b91c873939/experiments/split_rows/PROCESS.md#field-and-cut-checks
[rails]: https://github.com/strongkeep-debug/lamport/blob/b43a55bb4c3f567dfca15ec93686b3b91c873939/experiments/split_rows/ARRAY.md#supply-and-return
[cool]: https://github.com/strongkeep-debug/lamport/blob/b43a55bb4c3f567dfca15ec93686b3b91c873939/experiments/split_rows/PROCESS.md#cooler
