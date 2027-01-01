# From the sense amplifiers to one bit per clock

[Card](../README.md) · [Array coordinates](../ARRAY.md#open-bitlines) · [Factory test](../screen/paired/README.md) · [Checks](../../../tests/python/test_split_rows.py)

A 4 KiB page on one port takes 32 ns. Each of 1,036 logical
wires carries one bit per ns, including twelve wires for
checks. Within a memory wafer, take eight bits per wire at
a time. Compare the [8n prefetch example, p. 2](https://afarmahini.github.io/NDA.pdf#page=2).
One set of bitline sense amplifiers stays latched during a row
hit. The [I/O line amplifier example](https://patents.google.com/patent/US20080285361A1/en)
illustrates the separation between local and global I/O. The
timing, switch sizes and layout below are specific to this study.

## Prefetch and drain

Split 32 beats into four groups of eight. Select one bank pair
per page, its lower bank in groups 0 and 1 and upper bank in 2
and 3. In each bank select the first eight or last eight taps of
the sixteen for this stream. Every group uses different latches.
A [register](burst8.v) loads in parallel for reads, then shifts
out least significant bit first. On writes it shifts in serially
and commits the new byte to a separate holding register.

* Start read selection at t. Allow 5 ns for selection, 2.5 ns
  drive and 0.5 ns capture. Load at t + 8 and send until t + 16.
  A second group starts at t + 8. Precharge after the drive for
  3 ns, overlapping the next selection. The next drive has
  2.5 ns slack. The last group loads before the row closes.
  From the start of the first group, first data at the queue
  takes 8 ns prefetch + 8 ns transport and steering + 8 ns ECC.
* For a write, commit after eight serial beats. Drive 2.5 ns
  and latch in 0.5 ns. Leave 13 ns for restoration within the
  16 ns budget. Precharge the shared pair while the selected
  local amplifier finishes. At one quarter of the nominal access
  drive the [restore model](../ARRAY.md#cell-charge-and-row-time)
  uses 12.31 ns. Old and new groups cannot share those latches
  during restoration. A new opening must respect both wafers.

[schedule.py](schedule.py) checks command, serial port, bus,
bank and restore conflicts against the [issued images](../control/README.md).
The 14-panel frequent-refresh stream, with all 34 input and
scale reads forced onto B, has 694,568 read groups and 640 write
groups. The shortest gap from the end of restoration to a new
opening after a write is 24 ns. The factory examples have 20 ns
for the raw patterns and 152 ns for the service bursts. Negative
tests force early opening, an overlapping write and premature
read-to-write turnaround. The script also produces the [heat
pulses](../PROCESS.md#local-heating). It checks the sequence
seen at the memory interface. A clock tree and distributed local
decoder still have to implement the phases.

## Physical lanes

Each of eight bands holds two logical mats and serves 2 × 66
physical streams including spares and dummy positions. Give each
eight differential pairs, 1,056 pairs per band or 8,448 per port.
At a fixed tap these cross 16 possible bank-pair positions.
Place one leg on each of two horizontal metal layers, requiring
1,056 of 1,064 positions at 100 nm pitch in the 106.4 µm body.
Use M6-like RC on **both** layers. Direction, shielding and pitch
on the second layer require process support. At 105 nm they
already fail the gross count.

Fold groups of eight from left to right and back over eight
blocks per mat. [bonds.py](../bonds.py) assigns up to nine
streams per block and leaves at most 45.696 µm between adjacent
skip positions. The maximum rectilinear length from register
centroid to tie end is 144.9 µm. [square.py](../square.py)
enumerates the orthogonal jogs from taps to registers. At most
32 wire spans overlap at one section. The longest jog is 15.35 µm.
At 100 nm pitch the 13.596 µm register strip fits 135 tracks.
Reserve another 16 for selects and 18 for paired serial wires,
leaving 69. Taking all 144 jogs full height instead would miss
by 43. At 250 nm pitch even the local-span count fails. This
is a track budget. Via blockages, shielding, coupling, controls,
repair routing and the path to a particular register pin need
a physical route.

## Voltage on a differential pair

[bus.py](bus.py) models one leg at 0.63 V using the
[ASAP7 M6 estimate](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/platforms/asap7/setRC.tcl).
Use 11.8796 Ω/µm, 0.187426 fF/µm and the full 738 µm span.
At each block center allow 4 fF for a bank tap, plus 4 fF
at the selected register and 2 fF for each of four precharge
positions. That gives 214.320388 fF per leg. Use 6 kΩ for
drive and reset. For scale the slow-corner BUFx4 incremental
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

| 2.5 ns drive, 3 ns clear unless stated | Developed mV | Residual mV |
| --- | ---: | ---: |
| Proposed, 32 sections | 431.792 | 0.152 |
| Same, 64 sections | 431.793 | 0.152 |
| 6 fF taps and 8 kΩ | 348.528 | 0.457 |
| Same on M4 | 309.560 | 0.564 |
| 10 fF taps and 8 kΩ | 286.257 | 2.108 |
| 6 fF, 8 kΩ, 2 ns drive and 1 ns clear through 3 kΩ | 273.077 | 9.479 |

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
bad path shared across all banks and wafers in each mat.
Two faults at different indices of one group, a short to a
neighbor or corruption of the steering code are outside it.
For the four mats with only 64 active streams, leave the last
logical input idle and disregard its output.

[wires.py](wires.py) reads slow-corner buffer tables in ps
and fF. Interpolate delay and transition at the full load and
take the worse polarity. Double both cell times on the memory
wafer as a sensitivity to moving from the predictive 7 nm
library to a 14 nm peripheral target. For resistance R, wire
capacitance C and far load L, add ln(2) × τ to delay and
combine ln(9) × τ with the library transition in quadrature,
where τ = R(C/2 + L) + 24 Ω × (C + L). The added 24 Ω is a
series allowance, above the scaled via and joint resistances.
This approximation does not solve coupled transient waveforms.

Use two parallel M9-like traces per serial path, each 8.89556
Ω/µm and 0.0928446 fF/µm. Halve R and double C. Include an
**equally long idle branch** on the second wafer in the far
load. For the [shared vertical path](../README.md#two-paths-per-signal)
add 2 × 2 × (12 + 0.32) + 3 × 20 × 0.2 = 61.28 fF, and
charge four connection loads at 4 fF each. Use the library
maximum transition of 320 ps at the BUFx24 input and as the
output limit. The output sees 135.22 fF at 156 µm per branch.

| Traces per branch | µm | Pin fF | Delay ps | Edge ps |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 145 | 4 | 364.87 | 340.53 |
| 2 | 145 | 4 | 344.49 | 288.68 |
| 2 | 156 | 4 | 352.11 | 304.18 |
| 2 | 168 | 4 | 360.65 | 321.94 |
| 2 | 145 | 6 | 352.28 | 305.10 |
| 2 | 156 | 6 | 360.16 | 321.21 |
| 2 | 145 | 8 | 360.07 | 321.54 |

The 156 µm target allows about 11 µm beyond the centroid route.
Count both traces in the [energy estimate](../ARRAY.md#row-energy).
Longer routes or loads can require another buffer. The script
also shows what changes if the idle branch can be isolated and
if the local differential pair is replaced by one full-width
unbuffered wire. The 738 µm M6 case misses the edge limit even
without taps. On the logic side a BUFx4 with 110 µm of M9 and
4 fF at 120 ps input gives about 101 ps delay and 65 ps edge.

## Mapped blocks

[check.py](check.py) protects all sixteen register outputs with
HB4 hold buffers. It simulates 24,576 bytes per direction at
RTL and gates. A bounded SAT proof loads one byte, shifts eight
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
| TT | 248.258 / 33.579 | 173.024 / 353.103 | 31.915 | 41.178 |
| SS | 169.711 / 39.020 | 46.525 / 312.592 | 25.203 | 33.421 |
| FF | 290.788 / 26.647 | 242.497 / 376.004 | 40.990 | 50.834 |

For power, use OpenROAD and switching traces at 1 GHz from
the mapped gates. The register trace sends 1,024 bytes each way.
The shift trace uses skip 32, random data in one direction
at a time for 2,048 clocks each. Require zero unannotated pins.
The library reader also emits STA-1212 and ODB-1220 warnings.
The results exclude clock trees, extracted wires and analog
drivers. Use the largest estimate for each circuit.

* On the memory side there are 2 × 16 × 1,056 burst units.
  Charge each 10.13310 µm² and two 0.4374 µm² drivers before
  a factor of four in area at 14 nm, then apply 40% placement.
  Include the local receivers in [the body budget](../ARRAY.md#circuits-under-the-cells).
  Multiply register power by four and keep both wafers at full
  duty, charging 5.541 W.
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
~~~
