# From the sense amplifiers to one bit per clock

[Card](../README.md) · [Array coordinates](../ARRAY.md#open-bitlines) · [Factory test](../screen/paired/README.md) · [Checks](../../../tests/python/test_split_rows.py)

A 4 KiB page on one port takes 32 ns. Each of 1,036 logical
wires carries one bit per ns, including twelve wires for
checks. Within the memory wafer take four bits per wire at
a time. Compare the [8n prefetch example, p. 2](https://afarmahini.github.io/NDA.pdf#page=2).
One set of bitline sense amplifiers stays latched during a row
hit. The [I/O line amplifier example](https://patents.google.com/patent/US20080285361A1/en)
illustrates the separation between local and global I/O. The
timing, switch sizes and layout below are specific to this study.

## Prefetch and drain

Use a [four-bit register](burst4.v) at the local end of each
serial wire. One read or write selects four of the 32 beats per
wire. Each of eight phases operates four switches for each of
two mats. The selection is different for every physical group
of 16 taps. With [this permutation](../ARRAY.md#open-bitlines),
each group picks one of sixteen tiles and one of eight phases.
That gives 128 distinct selections. It also keeps the column
bus at one driver for each bit despite the changed row order.
The raw test can restrict a command to a single physical tile.
It bypasses the pair permutation and keeps the beat permutation.
[pick_test.v](pick_test.v) checks both modes with and without
fire. It tests all 16,896 selections against a second enumeration,
checking coverage, conflicts and inactive outputs at RTL and
after synthesis. [pick.v](pick.v) defines the boolean function.
The pulses need registered one-hot inputs for physical use.

For a 1 ns clock let u mark the start of one four-beat group
on a read. On a write let u be the end of collection of that
group. The first pulse follows the row timing budget. The next
group starts 4 ns later. The 500 MHz factory command
clock delivers two beats per tick through the same 1 GHz path.
Keep the same 4 ns spacing within each test page.

| From u, ns | Required action |
| ---: | --- |
| −0.500, first group only | Change the registered one-hot page. Allow 0.750 ns to settle. |
| 0.2125 nominal | Launch the phase pulse. |
| 0.6875 to 1.1875 | Switch on, allowing 320 ps transition and ±90 ps center error. |
| 1.1875 to 2.875 | Develop the differential signal. |
| 2.875 to 2.9375 | Capture in an isolating receiver while still driven. |
| 2.9375 to 3.4375 | Switch off with the same tolerances. |
| 3.5625 to 4.5625 | Actively reset both legs. |
| 4.625 | Finish releasing reset. The next enable can start at 4.6875. |

The receiver must retain the read value through the parallel
load at u + 4. A separate output register holds writes through
the last disconnect. Let the sense amplifier finish restoring
by u + 20. Even from u + 3.4375 there are 16.5625 ns left.
Keep the next opening behind the entire drain. Reads can drain
the isolated register while the next opening starts. The card
still charges eight clocks to prefetch including four for
alignment before the other transport and ECC stages.

[schedule.py](schedule.py) checks a complete step from the two
command images, including lookup rows and rotating refresh.
Each trace contains 1,389,136 read and 1,280 write groups.
It checks register occupancy, bus release, row and deck changes,
local restore, and the last fall before a page change. The
minimum bus guard is 62.5 ps and the smallest write-drain
slack before opening is 20 ns. The [factory](../screen/README.md)
traces have at least 16 ns drain slack and the same or larger
bus guard. Adjacent unguarded turns fail. This is a timing
contract. It depends on local clock phases, skew control, the
isolating receiver and the reset circuit.

## Physical lanes

Each of eight bands serves 2 × 66 physical streams including
spares and dummy positions. Give each four differential pairs,
528 per band or 4,224 per port. At each tap these cross 16
possible tiles. Put one leg of each pair on each of two
horizontal metal layers, requiring 528 of 665 positions at
160 nm pitch in the 106.4 µm body. Use a third horizontal layer
for the 528 local enables. Require the same data-wire RC on
both global layers. At 210 nm the data tracks no longer fit.

Fold groups by eights from left to right and back over eight
blocks per mat. [bonds.py](../bonds.py) assigns up to nine
streams per block. The longest shift hop is 44.25 µm and the
longest rectilinear path from register centroid to tie end is
120.4 µm. [square.py](../square.py) enumerates orthogonal jogs
from taps to registers. At most 16 spans overlap at one cut.
The longest jog is 15.30 µm. At a target 72 nm pitch the 9.05 µm strip
fits 125 tracks. This pitch is between the 64 and 80 nm routing
pitches in the [ASAP7 LEF](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef). The process transfer is a design target. Reserve 16 page lines, 8 phase trunks, 8 branch
lines and 18 serial tracks. That leaves 59 tracks with local
jogs and three taking all 72 jogs full height. At 250 nm even
local spans fail. These are directional counts on separate
layers. Blockages, contacts, shielding, power access, clock
distribution and the final route to each pin remain open.

## Voltage on a differential pair

[bus.py](bus.py) models one leg at 0.63 V using the
[ASAP7 M8 estimate](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/platforms/asap7/setRC.tcl).
Use 8.44765 Ω/µm, 0.103962 fF/µm and a 768 µm line.
Retain the old span to allow 60 µm for detours on this 708 µm
port. With no detours the nominal and heavier 6 fF, 8 kΩ
cases give 429.18 and 322.17 mV.
At each block center allow 4 fF for a bank tap, plus 4 fF
at the selected register and 3 fF at each of four reset
points. Add a 36 µm π branch at the register, longer than
19 µm to the register column plus 15.30 µm of transverse jog.
Charge M6 at 11.8796 Ω/µm and 0.187426 fF/µm. Connect a
write source or a read receiver at its tip. This raises each
leg from 159.842816 to 166.590152 fF. Use 6 kΩ to drive
and 4 kΩ to reset. For scale the slow-corner BUFx4 incremental
resistance between 23.04 and 46.08 fF is 2.29 kΩ by delay
or 1.61 kΩ by edge. The proposed switch must also drive the
local sense input through its connection.

Diagonalize the RC ladder using capacitance-weighted voltages.
Start one leg from full swing, the other at precharge. Subtract
twice the worst residual after clearing from the developed swing.
Check every register and bank position in both directions and
all four rotations of the precharge sites. Use **300 mV** as a
comparison following the [LIO accelerator example, Fig. 3](https://patents.google.com/patent/US20120294098A1/en).
A local amplifier on another part cannot set the receiver offset
or supply sensitivity of this one.

| 1.6875 ns drive, 1 ns clear unless stated | Developed mV | Residual mV |
| --- | ---: | ---: |
| Proposed | 411.046 | 4.328 |
| Double the branch | 388.251 | 6.778 |
| 6 fF per bank tap | 353.863 | 9.716 |
| 8 kΩ drive | 361.089 | 4.328 |
| 6 fF and 8 kΩ together | 304.954 | 9.716 |
| Both, 5 kΩ reset | 282.879 | 20.753 |
| Both, 8 fF receiver | 295.925 | 11.697 |
| Both, 1.5 ns drive and 1.1875 ns clear | 286.620 | 4.206 |
| Both, same change, omit branch | 302.103 | 2.869 |
| M6 for the trunk | 254.632 | 22.533 |

Doubling the trunk segmentation from 32 to 64 changes the
proposed result by less than 1 µV. The split between drive
and reset matters. The heavier loaded case would have passed
the shorter drive check if the line to the register had been
left out. It also fails at 0.9 ns clear with the chosen drive.
These are lumped estimates. An extracted net and a receiver
offset distribution are needed to judge yield.

## Serial link and static shift

For each mat size the [shift network](skip.v) for 65 logical
inputs on 66 physical positions. Compare [Fig. 7 of this group
repair scheme](https://patents.google.com/patent/US20040076042A1/en).
Keep both transceivers on one side disabled during turnaround.
Set the skip only while traffic is stopped. An external controller
writes and reads back 256 bytes of configuration before enabling
service. Reject a mismatch or a code above 65. No automatic fault
location, register upset protection or permanent programming is
inferred from this combinational test.

A skipped position can still be driven. For any 65-bit word
and legal code, [skip_check.py](skip_check.py) replaces that
position by an arbitrary bit and proves recovery by SAT. It
checks gate equivalence separately. The directed simulation
runs 17,160 cases at RTL and gates. The proof covers one
bad path shared across all banks and decks in each mat.
Two faults at different indices of one group, a short to a
neighbor or corruption of the steering code are outside it.
For the four mats with only 64 active streams, leave the last
logical input idle and disregard its output.

[wires.py](wires.py) reads slow-corner buffer tables in ps
and fF. Interpolate delay and transition at the full load and
take the worse polarity. Double both cell times on the memory
wafer as a sensitivity to moving from the predictive 7 nm
library to the periphery. Keep the earlier 14/7 timing penalty
at the stricter 12 nm area target. For resistance R, wire
capacitance C and far load L, add ln(2) × τ to delay and
combine ln(9) × τ with the library transition in quadrature,
where τ = R(C/2 + L) + 24 Ω × (C + L). The added 24 Ω is a
series allowance, above the scaled via and joint resistances.
This approximation does not solve coupled transient waveforms.

Use two parallel M9-like traces per serial path, each 8.89556
Ω/µm and 0.0928446 fF/µm. Halve R and double C. Add two
3 + 0.32 fF contacts and two 10 µm cross-ties at 0.2 fF/µm,
then four terminal loads at 4 fF each. See [the interface
budget](../README.md#two-paths-per-signal). Use 320 ps for the
BUFx24 input transition and as an output limit. The 156 µm
budget allows over 35 µm beyond the centroid route. Charge
55.608 fF in the [energy estimate](../ARRAY.md#row-energy).

| Traces | µm | Pin fF | Delay ps | Edge ps |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 132 | 4 | 264.11 | 133.74 |
| 2 | 132 | 4 | 261.93 | 129.27 |
| 2 | 156 | 4 | 268.63 | 140.31 |
| 2 | 168 | 8 | 290.25 | 178.99 |
| 1 | 240 | 12 | 367.72 | 367.50 |
| 2 | 240 | 12 | 337.07 | 272.30 |

On the logic side a BUFx4 with 110 µm of M9 and 4 fF at
120 ps input gives about 101 ps delay and 65 ps edge.

### Selection trees

Use the same library scaling on the memory wafer. Release the
registered one-hot page masks while all phases are low. For
each physical group, a local AND2x2 combines its page with the
corresponding phase. Give each phase one BUFx8 driving three
more over 108 µm. Each branch feeds 22 gates over 36 µm. Use
another BUFx8 for each of 16 page nets, driving up to 40 inputs.
For each AND output include eight switch gates at 1.5 fF and
50 µm of wire across the tile. Use M6 at 11.8796 Ω/µm and
0.187426 fF/µm for all three paths.

Check both AND timing arcs. With 320 ps input, delay to the
phase input is 469 ps. The AND output crosses 50% at 713 or
722 ps after launch. Including the full output transition gives
1,040 ps in the slower case. The 318 ps transition is just
inside the 320 ps budget. The page buffer takes 630 ps including
transition. Hold page selection steady until 62.5 ps after all
switches are off. Settle the next page by u + 0.250 ns. Even
subtracting 90 ps skew, the full AND delay and the full branch
slew from the 937.5 ps center leaves over 375 ps from u.
This checks the handoff at the AND inputs as well as the
data wires. The phase delay must be trimmed locally to keep
the entire 10–90% transition in its window. A 2 fF switch or
a longer route can break the transition limit. The phase source,
trim range and mixed-voltage switches need circuit validation.

Count 8 × (4 × 0.17496 + 66 × 0.08748) µm² per tile. Add
24 decode terms with a latch allowance of 0.2916 µm² and a
0.10206 µm² logic gate each, plus 16 × 0.17496 µm² for the
page buffers. Use the same (12/7)² and 40% placement factors as
[the register budget](../ARRAY.md#circuits-under-the-cells).
Charge one phase tree per tile per group, all 66 enabled leaves
per band and worst-case page activity. At 0.77 V that adds
0.062407 W per stack for switched capacitance. The fixed
reserve also has to cover pulse generation and internal power.

## Mapped blocks

[check.py](check.py) protects all eight register outputs with
HB4 hold buffers. It simulates 49,152 nibbles per direction at
RTL and gates. A bounded SAT proof loads one nibble, shifts four
bits and commits. A second proof checks preservation of state
and outputs given matching state. No reset data is promised.
Use a 500 ps ideal period for this predictive cell test to
reserve a factor of two relative to the target 1 ns. Allow
60 ps maximum input and output delay, 25 ps input transition,
4 fF load and 50/15 ps setup/hold uncertainties.

The logic shift network is combinational. Use 1 ns with 260 ps
maximum at both input and output, 40 ps input transition, 4 fF
and 50 ps setup uncertainty. Check data separately from all
inputs including the static code. The 110 µm steering hop is
within one 260 ps interface allowance. Keep this logic in a
separate transport stage from the vertical wire. A complete
path still needs receiver, level shifting, clock skew, control
fanout and post-route setup and hold verification.

| Library | Register setup / hold ps | Shift setup all / data ps | Register µW | Shift µW |
| --- | ---: | ---: | ---: | ---: |
| TT | 248.258 / 32.872 | 173.024 / 353.103 | 16.816 | 41.178 |
| SS | 169.711 / 37.837 | 46.525 / 312.592 | 13.287 | 33.421 |
| FF | 290.788 / 26.535 | 242.497 / 376.004 | 21.575 | 50.834 |

For power, use OpenROAD and switching traces at 1 GHz from
the mapped gates. The register trace sends 2,048 nibbles each way.
The shift trace uses skip 32, random data in one direction
at a time for 2,048 clocks each. Require zero unannotated pins.
The library reader also emits STA-1212 and ODB-1220 warnings.
The results exclude clock trees, extracted wires and analog
drivers. Use the largest estimate for each circuit.

* On the memory side there are 16 × 1,056 burst units.
  Charge each 5.05926 µm² and two 0.4374 µm² drivers before
  a factor (12/7)² for the 12 nm target, then apply 40% placement.
  Include local receivers in [the body budget](../ARRAY.md#circuits-under-the-cells).
  Retain 4× register power as in the 14 nm comparison. Run at full
  duty, charging 1.4581 W.
* On logic use 256 × (36.66870 + 8 × 0.2916 + 66 × 4 × 0.10206)
  µm² for shift groups, configuration and buffers. At 40% this
  is 0.04221 mm², rounded up to 0.05. Charge 256 × 50.83379 µW
  plus 0.10231 W of steering wire load.

## Reproduce

From this directory, with Python 3.11, NumPy and the Lamport
extension installed as in the [card study](../README.md#reproduce),
run the first two scripts. For the hardware checks set PDK7 to
the [ASAP7 platform directory](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/platforms/asap7)
with LEF and RVT NLDM files. Use Yosys 0.52 with ABC, Icarus
12.0, OpenSTA 2.0.17 and OpenROAD 26Q4-5064-g53b84b1bfd.
Omit `--power` to skip the OpenROAD step.

~~~sh
python bus.py
python schedule.py
python wires.py "$PDK7/lib/NLDM"
python check.py "$PDK7/lib/NLDM" --power
python skip_check.py "$PDK7/lib/NLDM" --power
work=$(mktemp -d)
iverilog -g2012 -s check_pick -o "$work/rtl" pick.v pick_test.v
vvp "$work/rtl"
yosys -q -p "read_verilog -sv pick.v; synth -top band_pick -flatten; check -assert; write_verilog -noattr $work/gates.v"
iverilog -g2012 -s check_pick -o "$work/net" "$work/gates.v" pick_test.v
vvp "$work/net"
~~~
