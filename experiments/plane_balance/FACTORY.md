# Time to screen one clean stack

[Factory schedule](factory.py) · [Page replay](replay.py) · [Card cost](README.md#card-bill)

Can all sixteen ports be tested together for **$0.28 per stack**? At the
modeled timings, yes. The tight constraint is a write paired with a read.
At 512 MB/s a 174 ns write retains that charge. A 176 ns write costs
another cent. Opening every page from scratch still gives a card price
of **$112.71**. All of these are projections.

Use [#474's parallelism](https://github.com/sdwous/lamport/tree/f2cdee39965a41d11e9dc26d2c927602820bb25e/experiments/sf7_split_rows)
across ports and serialize the planes. [#455's screen](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/screen)
supplies the March backgrounds, page transfer and drain estimates, service
templates, staged retention test, walking patterns and a conditional
open-page alternative. That study already identifies a blind spot of
testing every port simultaneously. Here I time a different refresh order
and add masked probes at **every group** to recover some of the coverage.

## Charge

Use [Taouil et al., ATS 2010 p. 6](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6)
for the historical example and [CPI-U](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm)
for the ratio. Transfer the area scaling and floors from
[the earlier cost comparison](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/PROCESS.md#test-time).
The 14-interval allowance keeps the earlier seven-plane budget despite
using four planes. The 1.8% allowance per join exceeds the paper's 1%.
These choices and the fixture rate need vendor quotes.

| Seconds | Modeled | Minimum | Charged |
| --- | ---: | ---: | ---: |
| Logic, external links and setup | unmeasured | L = 6 × 19.593792 / 50 | 2.351255040 |
| Array | 2.322106936 | 14 L / 16 | 2.322106936 |
| Interface | 0.186480672 | 4 × 0.018 L | 0.186480672 |
| Total | | | 4.859842648 |

Multiply by `0.0382 × 321.943 / 218.056` USD/s. The result is
$0.274092 before rounding up. About 105 ms extra would cross the next
cent boundary. Use a full 4 KiB plus check bits on each enabled port.
A command reads or writes the same page coordinate on all active ports.

| Array stage | Time with sweeps, ms |
| --- | ---: |
| Initial writes and final reads | 395.100160 |
| Read and invert ascending | 653.033472 |
| Read and invert descending | 653.033472 |
| Address fills including holds | 162.775040 |
| Address reads | 98.775040 |
| Idle-port probes | 44.190720 |
| Service image setup | 9.649536 |
| Service trips | 305.549496 |

## Order and refresh

A plane has 1456 rows × 32 bank pairs, giving 46,592 page addresses
per port. Issue all controls at 500 MHz in raw mode. Allow 132 ns to
open the group, 32 single-edge beats of 1036 bits per port and 36 ns
to complete a cold command, 232 ns in total. A write **immediately**
following a read of the same page with the identical port mask and no
refresh pays 64 ns + 36 ns + 40 ns for extra turnaround, 140 ns.
The 40 ns is a design margin. A different page, a probe or the first
read in any pair always pays full price. Require physical write
completion with no write merging, automatic close between paired
commands or bypass from a write queue. See
[CROW, section 2](https://ghose.web.illinois.edu/papers/19isca_crow.pdf#page=3)
for open-row operation. No timing diagram there validates this stack.

1. Bypass ECC and spare substitution. For each of four passes, visit
   all planes in turn. Use uniform, checkerboard, uniform and
   checkerboard patterns. Use row and physical tap parity for the
   checkerboard. At each plane first write ascending. Read and invert
   twice ascending and twice descending, then read ascending. Each
   phase covers every pair and every row, row varying fastest. Reverse
   both indices on descent. A phase never splits a read/write pair.
2. In a separate pass fill every plane before reading any of them.
   Encode port, plane, row, pair, beat and 64-bit slot using 4, 3, 11,
   5, 5 and 4 bits, respectively. Complement the 32 bits for the high
   half of each word. Send two row bits, pair and beat on the check
   wires. Repeat with opposite polarity. This catches collisions in
   data addresses under ordinary readback. Consistent permutations or
   aliasing on the check wires alone may escape.
3. Finish every block with a full sweep in a fixed order, one
   132 ns restore per group, hence 1.537536 ms across the stack.
   A full paired phase on one plane needs `46592 × (232 + 140)` ns
   plus a sweep. This fails the 15 ms constraint. Refresh after
   36,189 pairs and again after 10,403 pairs. Including refresh
   the parts take 14.999844 and 5.407452 ms. A slower option
   splits differently. No pair crosses a refresh.
   In each polarity, after the last tag fill, start a second sweep
   exactly 32 ms after the start of the preceding sweep. Do nothing
   else in between. Other blocks take at most 14.999844 ms including
   the sweep at the quoted settings. Identical order makes the
   interval between corresponding restores equal to the block time.

The holds are stress screens. Qualification up to 85 °C is required.
See [ISSI Table 4.21](https://www.issi.com/WW/pdf/43-46LQ16512A.pdf#page=104)
for a different device and [Liu et al. Fig. 3](https://pdl.cmu.edu/ftp/NVM/dram-retention_isca13.pdf#page=4)
for retention variation. The ordinary 15 ms budget leaves 1 ms to
a 16 ms engineering limit. The test assumes uninterrupted clocks.
Stalls need a fresh schedule.

## Idle-port probes

Select one stripe in each of the 11,616 interior groups. Rotate the
slot with row, bank half and plane. Probe all 16 stripes on each
boundary group in rows 0, 727, 728 and 1455. This adds 512 addresses.

At each selected address, write all, invert on the enabled ports,
then read all. Drive the inverse value to the masked ports too, with
their write enables low. Use both initial polarities. In the interior
use complementary odd and even masks. At boundaries use each bit of
the port ID and its complement, eight masks with eight ports each.
Use 232 ns even when a probe revisits an open page.

Model one idle port incorrectly accepting the write when a specific
other port is enabled. Compare the former against its old value.
A full-port write cannot exercise this error. Every ordered pair on
opposite parities is separated in the interior. Every ordered pair
is separated at the boundaries. Counting address, direction and
polarity once gives `11616 × 128 × 2 + 512 × 240 × 2 = 3219456`
distinguishable faults in **this model**. [factory.py](factory.py)
applies the erroneous enable to a bit vector for each mask family
and pair, then weights by the number of addresses. No independence
or observed failure rate is inferred.

The probes leave 174,240 stripe addresses without a partial-write
test. Interior same-parity errors, short transients, other simultaneous
switching patterns, individual bank enables and repeated same-value
disturbances can escape. This program does not implement the optional
bank-selective and repeated-write extensions in #455.

## Service and interfaces

Retain [#455's service tester](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/screen#tester-time)
with its full-rate datapath and monitors. The following are time
allocations for clean devices. They are outside the raw-mode replay.

* With normal checking enabled, run four write/read trips on each
  of the 11,065 usable groups, including 48 spare capacity groups.
  Reload two 1 MiB templates and 8192 control bytes once. Allow 1 ms
  of setup per plane, then 2048 ns active, 4 µs control and 64 B
  per trip. Two 132 ns activations and 32 full-rate stripes of 32 ns
  require 1288 ns of the active slot before pipeline overhead.
* For interfaces, walk both values on every wire, one port at a time,
  on each plane. Each pattern gets a write and read. Use a full
  refresh per port. For signatures write and read a tagged page and
  its inverse, then use the full-rate template, one per plane.
  Each template gets 1600 ns, two 1 MiB images, 512 B control,
  1 ms setup and a sweep. Walking uses 159.932416 ms and signatures
  with service use 26.548256 ms.
* Round each external transfer up to the next 2 ns slot at an effective
  512 MB/s. Serialize data movement and commands. The array program
  uses 204 sweeps including both hold repetitions, the interface 68.

| Paired write ns | MB/s | Test USD | Card USD |
| ---: | ---: | ---: | ---: |
| 140 | 512 | 0.28 | 112.62 |
| 174 | 512 | 0.28 | 112.62 |
| 176 | 512 | 0.29 | 112.71 |
| 232 | 512 | 0.29 | 112.71 |
| 140 | 128 | 0.28 | 112.62 |
| 140 | 96 | 0.29 | 112.71 |

At 64 MB/s even a single image load exceeds the 15 ms budget.
The current template rejects that fixture.

## Scope and reproduction

The all-port assumption requires **independent power qualification**.
[Wang et al., section 4.2](https://hsienhsinlee.github.io/MARS/pub/3dic12.pdf#page=4)
use a different source of parallelism. [Tulsyan et al.](https://research.google/pubs/enhancements-in-memory-test-for-improved-diagnosability-and-comprehensive-multi-bank-test/)
discuss simultaneous stress. The projected pin rate, activation current,
probe card, tester parallelism and thermal conditions must coexist.
One refresh every 132 ns across 512 bank rows alone corresponds to
6.98 W at 1.8 nJ per row, 23.27 W at 6 nJ. These averages omit current
spikes. The 0.06 mm² allowance transfers the previous design's lanes,
sequencer and monitors. The comparator and tester control must be
retimed for this geometry. No test-mode layout has been qualified.

The price excludes separate process checks of spare and dummy lines,
analog margin sweeps, destructive failure diagnosis, fuse programming,
retest, additional corners and handling. A duplicated contact can hide
an open path. Treat the charge as a comparison within the price model.

From the repository root with development dependencies installed, run

~~~sh
uv run python -m experiments.plane_balance.four
uv run python -m experiments.plane_balance.replay
uv run pytest -q tests/python/test_plane_balance.py
~~~

The replay independently visits the raw stages in address order. It
checks a representative tap per port in the March passes, one
representative 32-bit tag field per page, the same probe list as the
price calculation and all raw timing boundaries. It models no DRAM
physics. Expected raw counts before service follow.

~~~text
cold, immediate writes, sweeps, raw ns 5382272 2981888 182 2006907904
~~~
