# A page test with one checker per port

[Back to the design and prices](../README.md) · [RTL](bist.v) ·
[Command reference](oracle.cc) · [Fault checks](check.v) ·
[Mapping](map.sh) · [Area audit](area.py)

The eight-port card budgets **5.4222 s** for the memory test.
The schedule below uses **4.7419 s**, leaving about 680 ms.
The price also buys 3.9482 s for logic and external I/O. The RTL
does not schedule the latter. Failures latch without early exit.

This extends the [previous controller in #460](https://github.com/Neutize/lamport/tree/458293df19bc6f2ac354dd13e6a1a96485d38489/experiments/parallel_ring/bist).
Thanks to [#455](https://github.com/strongkeep-debug/lamport/tree/a44a3d53fa25b9ec4738a0eceaf2b5602c0e0bc0/experiments/split_rows)
for the coordinate and walking-line checks and for separating the
interface allowance. The new order issues six page operations per
array slot across eight buses. It tests both active and quiet peers.

## Contract with the memory controller

Use a 500 MHz clock. On `issue`, port `p` with `mask[p]` set accepts
one 4 KiB command to plane `(rotation + p) % 4`. Add the port's
two-bit `offsets` field to `page`. Divide by 64 for the physical
row. The remainder names a pair of banks on opposite sides of the
bond field. Each port visits all 92,928 pages per plane, including
the spares. No two enabled lanes share a bus. Eight lanes at one
beat every 2 ns need 512 GB/s, a quarter of raw decode bandwidth.

| Ticks | Elapsed time | Work |
| --- | ---: | --- |
| 0–49 | 100 ns | Accept, precharge and activate |
| 50–81 | 64 ns | Send or check 32 beats of 1,024 bits |
| 82–99 | 36 ns | Drain comparisons, allow turnaround, check acknowledgement |

The timer issues `prepare` two clocks before each beat. Every lane
registers the pattern twice, records mismatches by 32-bit slice
and reduces those bits into a sticky failure flag. Missing read
data or a missing acknowledgement on tick 99 also sets the flag.
The tester can read the flags after `done`. A bad response cannot
stall other ports. No scan path, repair controller or PHY is in
the RTL. The memory port has to meet this fixed latency.

## Operations

Take three consecutive pages per port. Visit them in four slots,
resting ports (0,1), (2,3), (4,5), (6,7) respectively. Shift the
rest pairs by one port on odd runs, including (7,0). Each port
rests once and visits the pages in order. For a descending sweep,
reverse the rotations, groups and page ordinals. For a read/write
pair keep the mask and address unchanged until the write completes.
Across both shifts, each ordered pair of different ports has at
least one slot with the first active and the second resting.

1. Start with a full background write. Read and invert, then read
   and restore, in separate ascending sweeps. Repeat those two
   sweeps downwards and finish with a read. That is ten accesses
   per page. Alternate zeros and a checkerboard across four runs.
2. Write address tags on every page before reading any. A 64-bit
   piece holds a 32-bit tag and its inverse. Concatenate zero (1),
   page (17), port (3), plane (2), beat (5) and piece (4). Repeat
   with the polarity reversed. This distinguishes storage aliases
   that would return the same uniform word.
3. On each port and plane, walk one and zero over all 1,024 data
   lines. Write and read page zero in isolation. Then enable all
   ports, writing and reading all rotations and both polarities.
   On a line the even beats carry `1024 × port + line` bit by bit
   from least significant to most significant, zero extended to
   16 bits. Each odd beat is the inverse of its preceding beat.
   This gives 8,192 distinct signatures of weight 16. A digital
   wired-AND or wired-OR between unequal lines changes a sample.

Four marches and two write/read tag passes take
`44 × 4 × 8 × 92,928 / 6` slots. The walks take
`8 × 4 × 2 × 1,024 × 2` and the simultaneous signatures take 16.
Issue a full sweep after each 72,000 commands and any remaining
partial block in each phase. Use 50 ticks per group for two
half-rows on each plane and all 1,452 physical rows. The largest
interval between equivalent refreshes is
`72,000 × 200 + 11,616 × 100` ns, or **15.5616 ms**.

| Work | Slots | Sweeps | Seconds | Allowance |
| --- | ---: | ---: | ---: | ---: |
| Arrays | 21,807,104 | 303 | 4.713386 | 5.264271 |
| Interfaces | 131,088 | 2 | 0.028541 | 0.157928 |
| Total | 21,938,192 | 305 | 4.741926 | 5.422200 |

Counts include the 130,842,624 enabled-port accesses during
the array phase. At 225 ns per slot the arrays take 5.258563 s.
At 226 ns they take 5.280370 s and miss the budget. This control
in [ring.py](../ring.py) keeps refresh time constant. The actual
timer uses 200 ns. Analog faults, repair, training time and
thermal limits need measurement. Some symmetric write and read
faults can cancel. The simulation cannot establish production yield.

## Reproduce in a scratch directory

Use a fresh copy of this folder. None of these tools are required
by Lamport. I used Icarus Verilog 13.0, a C++17 compiler, Python 3.14
and `yowasp-yosys==0.72.0.0.post1310` (Yosys 0.72, fef57373c). The
first two checks need no process library. Leave assertions enabled.

~~~sh
iverilog -g2012 -Wall -s check -o rtl.out bist.v check.v
vvp rtl.out

YOWASP_MOUNT="/work=$PWD" yowasp-yosys -Q -p '
    read_verilog -sv /work/bist.v
    hierarchy -top ring_order
    proc
    opt
    write_cxxrtl /work/order.cc
'
pkg=$(python3 -c 'import pathlib,yowasp_yosys as y; print(pathlib.Path(y.__file__).parent)')
c++ -std=c++17 -O2 -I. -I"$pkg/share/include/backends/cxxrtl/runtime" oracle.cc -o oracle
./oracle
~~~

* [check.v](check.v) drives port 5 with three pages per plane,
  blocks of eight commands and three refresh groups. It checks 704
  slots and 88 sweeps before the serial walk. A separate instance
  exercises 3,591 lane cases including all 1,024 single-bit read
  corruptions, a missing acknowledgement and a missing data beat.
  The disabled lane ignores bad inputs.
* [oracle.cc](oracle.cc) steps the synthesized command sequencer
  at full geometry, one edge per command. Independent loops check
  all 21,938,192 slots, port masks, per-port page offsets, rotations,
  end markers and retirement. The shorter RTL test above checks
  the intervening clock cycles and refresh timing.

## Predictive area

Use the RVT typical libraries from [OpenROAD-flow-scripts at
b57f399](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/b57f399ddc169b18491ebf8d9550a790b1b0c3bb/flow/platforms/asap7/lib/NLDM).
Unpack the two gzip files. [area.py](area.py) checks SHA-256 on
all three unpacked inputs before synthesis. No library is bundled.

| File at that revision | Local name |
| --- | --- |
| `asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz` | `lib/SIMPLE.lib` |
| `asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz` | `lib/INVBUF.lib` |
| `asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib` | `lib/SEQ.lib` |

~~~sh
sh map.sh
sed 's/^module ring_lane (/module reference_lane (/' bist.v > ref.v
iverilog -g2012 -Wall -s check -o cells.out ref.v mapped.v check.v
vvp cells.out
~~~

[map.sh](map.sh) maps with ABC, using only simple gates, inverters,
buffers and sequential cells. It keeps state names for matching.
ABC warns about a missing buffer and inverter while reading SIMPLE
alone. INVBUF is appended before mapping. The separate counter reads
each cell type from JSON, ignores only Yosys hierarchy metadata and
rejects any type absent from the pinned libraries. Use `sh map.sh yosys`
for a native build. Different builds or mapping options can change area.

| Module | Cells | Cell area, µm² | Multiplicity |
| --- | ---: | ---: | ---: |
| Shared timer including order | 1,038 | 91.489500 | 1 |
| Lane with variable port number | 16,278 | 1,699.765560 | 8 |

Cell area is **13,689.61398 µm²**. At 40% utilization plus
10% overhead, the estimate is 37,646.44 µm². Keep the original
**0.16 mm²** allowance. It leaves room for implementation costs,
although neither the clock tree nor physical routes have been
verified. These are predictive cells, with no timing or foundry
equivalence claim.

The mapping check reimports Liberty functions. Yosys proves
227 timer and 3,973 lane points with zero unproven. Induction
checks continuing agreement after synchronization. The simulation
exercises reset and injected faults. The last two commands run
the same testbench on the mapped lane with the RTL timer.

For the [ASAP7](https://github.com/The-OpenROAD-Project/asap7) process and library, see
[Clark et al., Microelectronics Journal 53, 105–115 (2016)](https://doi.org/10.1016/j.mejo.2016.04.006)
and [Vashishtha, Vangala and Clark, ICCAD, 992–998 (2017)](https://doi.org/10.1109/ICCAD.2017.8203889).
