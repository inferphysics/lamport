# Correcting a stored bit and checking the destination

[Design](../README.md) · [Data path](protect.v) · [Address selector](page_key.v) · [Checks](check.py) · [Page test](io_test.cpp)

A port moves 1,024 data bits per ns. Add twelve wires and twelve
stored bits per beat, 384 bits per 4 KiB page. No extra transfers.
A half-duplex path handles encoding and decoding on different
cycles. The [factory test](../screen/README.md) compares raw bits
including checks. Manufacturing tests and in-service error correction
address different risks. Neither gets a yield credit.

## Guarantees and counterexamples

Use the odd-column construction described by [Hsiao](https://people.eecs.berkeley.edu/~kubitron/courses/cs252/handouts/papers/hsiao70.pdf#page=1).
The data columns here favor a regular decoder and shared XORs.
They do not minimize the number of ones. Including the requested
address follows the approach in [ST AN4446, p. 101](https://www.st.com/resource/en/application_note/an4446-spc574k72xx-safety-manual-stmicroelectronics.pdf#page=101).
The following matrix, permutation and implementation are specific
to this design.

* Data position 0 gets column 7. For positions i from 1 to 1,023
  use 2048 + 1024 × parity(i) + i. Reserve the twelve unit vectors
  for the stored checks.
* Location bit j, 0 through 29, has a column with ones at j mod 3,
  3 + floor(j/3) mod 3 and 6 + floor(j/9). All other bits are zero.
  These 30 columns use three fields of widths 3, 3 and 4.
* On write XOR the selected data and location columns into the checks.
  On read repeat the operation with the **intended** address and
  XOR in the stored checks. The result is the syndrome. A matching
  stored-bit column selects one correction. An unrecognized nonzero
  syndrome, including an address column, raises `poison`.

All 1,066 columns are distinct with odd weight. Any pair XORs to
a nonzero even-weight value. With correct logic this corrects any
single stored bit and detects all double errors, including mixed
data and address errors at the 30 location inputs. No multiple
address-only difference can select a correction. An odd number
of address flips leaves at least one bit set in each field and
bit 11 clear. An even number has even syndrome weight.

Address bits 0, 1, 3 and 4 together give a zero syndrome on one
beat. Flipping data bits 1, 2 and 4 mimics a single error in bit 7.
[check.py](check.py) includes both counterexamples. There is no
guarantee for three or more arbitrary errors or for simultaneous
wrong-page substitution and corruption of the delivered payload.

## Binding an intact page

Use the pre-repair page coordinate {stack 3, port 4, plane 2, row
11, pair 5} followed conceptually by the five beat bits. The
[selector](page_key.v) assigns the beat bits, low first, to
positions 6, 1, 4, 7 and 16 of the thirty location inputs. It
rotates the page bits in six separate bundles by the low three
beat bits. The particular grouping is printed as `BUNDLES` in
[check.py](check.py). All members of a bundle have the same
projection onto syndrome bits 0, 3 and 4.

For a fixed beat the page contribution is linear. To compare
two intact pages delivered in the same order, take the XOR of
their tags. The beat terms cancel. For each page bit build a
column from its ten-bit contribution to each successive beat.
The ranks from one through eight beats are 8, 12, 16, 20, 24,
25, 25 and 25. Rank 25 after six beats excludes every distinct
ordered page substitution, including one between stacks. One
alarm suffices to reject a page.

For a beat exchange on one page, different rotations force a
difference in the three invariant checks irrespective of the
page. With equal rotations all page bits cancel, leaving distinct
beat contributions. The proof checks all 496 unordered pairs.
[Physical interleaving](../ARRAY.md#open-bitlines) spreads up to
16 consecutive bitline taps in one band across different transfers.

The receiver must keep the intended location independently of a
misdirected read. A common fault changing both the request and
the expected address, a stale copy at the right address, arbitrary
splicing across pages and failure of the check circuit are outside
these claims. A write sent to a wrong location can destroy valid
data before a later read detects a problem.

## Timing and containment

The selector captures the intended coordinate two clocks before
the matching data enters [protect.v](protect.v). Its two stages
can run within the 16 clocks of transport on reads. Use the known
append destination before a write. After eight more rising edges
the registered result is ready. Flush the pipelines before the
first operation and ignore invalid slots. The scheduler must
track direction and valid bits. It must suppress writes on a
flush. A 32-beat burst occupies consecutive clocks. Separate
pages do not need to wait for the pipeline to empty.

Track the OR of `poison` for every transaction. Block consumer
commit and reject the step on any alarm. For detected errors the
payload pins remain unchanged and are untrusted. A corrected read
returns the repaired word. Neither background scrubbing nor
writeback, restart, cross-stack rollback or fault logging is
implemented. The [command study](../control/README.md) models
latency, with error handling left to the supervisors. The clean
schedule carries no retry traffic.

## Local implementation

Run the predictive [ASAP7 flow](../dot/README.md#reproduction).
Use the same NLDM, LEF and RC revisions as the arithmetic blocks,
TT mapping with a 500 ps ABC target, a 1 ns clock and three
OpenROAD threads. The [constraints](port.tcl) allow 50/25 ps
setup/hold uncertainty, 140–400 ps input delays, 5–100 ps input
transition, −75 and 400 ps output delays and 0.1–5 fF loads.
Both detailed-route DRC reports are empty. Use one local SPEF
per block and three library corners.

| Block | Registers | Mapped µm² | Routed cells µm² | Charged outline µm² |
| --- | ---: | ---: | ---: | ---: |
| page_key | 60 | 30.968 | 53 | 1,262.511 |
| protect | 8,841 | 3,408.658 | 4,606 | 12,994.629 |

| Corner | Selector setup / hold ps | Codec setup / hold ps | Selector mW | Codec mW |
| --- | ---: | ---: | ---: | ---: |
| SS | 98.272 / 99.831 | 34.865 / 41.302 | 0.198942 | 23.5922 |
| TT | 255.457 / 68.004 | 204.407 / 53.196 | 0.251940 | 29.8756 |
| FF | 341.036 / 39.273 | 299.848 / 31.209 | 0.325105 | 38.6184 |

Charge the full outlines for all 16 ports, including space left
over in the smaller block. The two outlines give 0.22811424768 mm²
per stack. Count 16 × (38.6184 + 0.325105) mW as a fixed worst
corner charge. Add 192 × 1 Gb/s × 1.1264 pJ/bit = 0.2162688 W for the
extra stored bits at the upper end of the array range. Interface registers and secondary contacts also
count those wires. There is no extrapolation from a single code
word to an error rate.

[Switching tests](switch.v) record 320 clocks after eight warm-up
cycles. The selector gets 160 clocks of page traffic and 160 of
inverted inputs. The codec gets 256 clocks of writes, clean reads
and single faults, then 64 of alternating inputs. These separate
traces stress switching. They are not a measured workload or
an upper bound. VCD annotation covers 1,154 and 78,339 pins,
with zero unannotated in each report. Earlier vectorless reports
limit some activity to 1/slew. The physical flow also warns about
LEF grid rounding, empty macro grids, output timing groups and
the tap cell lacking a timing model. The detailed placer used
a fallback search. No cross-block routing, DRAM timing, delay
simulation, glitch power or package extraction is claimed.

## Reproduce

Use the tools and platform revisions in the [dot study](../dot/README.md#reproduction).
From this directory with tool paths free of whitespace, use a
fresh output directory for each invocation.

~~~sh
python check.py
work=$(mktemp -d)
env -u PDK7 bash run.sh "$work/rtl"
PDK7=/path/to/flow/platforms/asap7 bash run.sh "$work/physical"
~~~

The last command includes the functional tests. [match.py](../dot/match.py)
compares mapped and routed transitions, clocks and outputs for
arbitrary two-state register contents within each block. Compare
RTL and routed logic by simulation, with ideal wires between them.

* [page_test.cpp](page_test.cpp) checks 34,432 permutations,
  including all basis and complementary page bits on every beat.
* [port_test.cpp](port_test.cpp) runs 578,974 clocks, including
  1,024 data basis vectors, 1,036 single corrections, 30 single
  location alarms, 567,645 distinct pairs and 8,192 mixed trials.
* [io_test.cpp](io_test.cpp) connects the two blocks using
  [memory_io.v](memory_io.v) for 412,009 clocks. Write sixteen
  pages into a behavioral store and check 512 clean, 512 corrected
  and 512 doubly corrupted transfers. Test all swaps on each page
  (7,936) and 2,048 wrong destinations. Require at least one alarm
  within six beats of each wrong destination and both affected
  beats to alarm on every swap.
