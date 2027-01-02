# Four check bits and a concurrent manufacturing test

[Machine](machine.yaml) · [Prices](prices.yaml) · [Sizing run](sizing.json) · [Array and power](PHYSICAL.md) · [Tests](../../../tests/python/test_striped_read.py)

**$51.29 per card at 9.627486 ms/token** in the stock Lamport engine.
Eight identical stacks run Llama 3.1 70B with 32 concurrent requests,
4,096 cached positions, FP8 weights, KV and compute. Each stack holds
one KV head. This is the current design for
[challenge 8](../../../HACKATHON.md#8-design-the-cheapest-chip) in
[#460](https://github.com/inferphysics/lamport/pull/460).
The [earlier eight-port design](../README.md) remains reproducible.

The main question is how much reliability can fit inside a smaller
memory footprint. I use four extra wires on a 1,024-bit bus and
interleave the cells so that a burst in one mat hits different
checks. Every nonempty corruption confined to a 64-tap interval
of one selected mat is detectable. Two flips **64 taps apart** can
already escape. There is no correction, spare-column steering or
automatic retry. On a fault the controller must discard the
affected decode and report the error. No recovery time is hidden
in the score.

The [earlier revision](https://github.com/Neutize/lamport/tree/32e932cd28c132769d28dd25a586abf190f54209/experiments/parallel_ring/striped)
cost $53.22. I narrowed each port by 6 µm, changed the assignment
of the power contacts and split each test sweep across all 16
ports. A new [controller and fault check](TEST.md) tests different
banks at neighboring ports. The detector and decode schedule stay
the same. **$0.61 of the $0.62 difference from #474 depends on
isolating the compute scan chain.** With serial tests the two costs
are within two cents. Neither proposal has a qualified process
or a quote for the projected 140-level memory.

## Reproduce

From the repository root with the editable Lamport installation
in [CONTRIBUTING.md](../../../CONTRIBUTING.md), using the same
commands on each revision for the comparison. Use an unused
output path for the replay.

~~~sh
q=experiments/parallel_ring/striped
lamport size --model models/llama-3.1-70b --machine "$q/machine.yaml" \
  --prices "$q/prices.yaml" --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute fp8 --mode engine --jobs 1 \
  --vary level.card.devices=1,2,4,8 \
  --vary peak.fp8=81.92e12,90.112e12,98.304e12,106.496e12,114.688e12,122.88e12,131.072e12,139.264e12 \
  -o striped-replay.json
python experiments/hackathon/score.py chip striped-replay.json "$q/prices.yaml"
python -m pytest -q tests/python/test_striped_read.py
python -B "$q/ledger.py"
python -B "$q/conversion.py"
python -B "$q/verify_sites.py"
python -B "$q/service.py"
python -B "$q/deadlines.py"
python -B "$q/duplex.py"
~~~

Run Python 3.11+ with assertions enabled. The engine I used is
[b3b7293](https://github.com/inferphysics/lamport/tree/b3b72938dfb145e4574e77b120f690f645250b3b)
with this experiment added. The score script reports **51 USD, 0
of 36 silicon figures assumed, five midpoint ranges**. That count
reflects the source tags in [prices.yaml](prices.yaml). The
machine header is explicitly hypothetical. Many inputs are estimates.

The engine evaluates eleven points after pruning. The independent
test invokes the engine at **all 32** points. Just one meets capacity,
power and latency together, TP8 with 14 panels per stack. The next
smaller compute point takes 10.208 ms. A fifteenth panel exceeds
the 97 W limit. The 14-panel schedule leaves 0.0764 mm² of gross
logic area before reaching the memory floor. The price covers
recurring silicon, test, joining and an organic substrate estimate.
Cooling, delivery hardware, system board, masks, development and
markup are outside this objective.

## Common prices

USD per card. The first line reports separate engine replays.
The other lines use [ledger.py](ledger.py) with the stated change
applied to every column, holding each design's test price and
site area fixed. None of these comparisons equalizes fault coverage.

| Memory assumption | [#455 b43a55b][r455] | [#474 7aa8149][r474] | This design |
| --- | ---: | ---: | ---: |
| Submitted inputs | 57.86 | 51.91 | **51.29** |
| All at $5,308 per memory wafer | 57.86 | 53.23 | 52.61 |
| All at $5,008 | 56.45 | 51.91 | 51.29 |
| $5,008 and the 0.969 loss applied twice | 58.14 | 53.46 | 52.82 |
| $5,008 and 95% per join | 61.58 | 56.61 | 55.93 |
| $5,008 and all eight attachments must succeed | 60.31 | 55.45 | 54.78 |

Use `silicon/etched-rows.yaml` for #455 and
`silicon/sf7-split-rows.yaml` for #474 with the matching machine.
The sites are 17.712, 16.6505472 and 16.64832 mm² respectively,
and the test charges $0.37, $0.23 and $0.16. The first offers
correction and repair. The second has neither protection nor
repair. This design keeps detection. Its 42.375 µm tile leaves
only **16.589 µm²** in the 4,440.90 µm² body allocation. That
small margin and the need to isolate the memory tester are risks.

With the same $0.16 test the #474 geometry costs **$51.30**.
With its $0.23 test on both, this design costs **$51.89**.
An extra $140.97 per memory wafer specific to this design erases
the submitted difference. Even a small cost or yield disadvantage
could change the order. Both use 140 levels. Applying 140/128
to just my memory rates gives $53.35.

### From a finished reference unit to a wafer

1. Read approximately $2 for D1a DDR5 16 Gb production from
   [KGI and TrendForce, Fig. 13](https://www.kgi.com.hk/en/-/media/files/kgishk/research-reports/tw-reports/2024/01/memory-sector_30042025.pdf#page=6).
   I used the production line, separate from contract price and
   cash cost. On the embedded 1,406 × 974 plot the $9 and $3
   lines are around y=195.5 and 272.5. A blue trace at 285.5
   gives $1.99. Use $2 to the nearest tenth. Varying this by
   10% gives $49.08 to $53.49 for this card.
2. Use the **full** 7.45 × 7.15 mm dimensions in
   [TechInsights MDHD5C20101](https://www.techinsights.com/ko/node/51799).
   Assume every geometrically complete reference die is good.
   Use no added streets and no edge exclusion in **this conversion
   only**. Disk area divided by die area credits fragments that
   cannot produce a full reference unit.
3. Translate one rectangular grid in a 300 mm disk. Reflection and
   periodicity reduce the search to half a pitch on each axis.
   [conversion.py](conversion.py) encloses a rectangle of offsets
   by allowing each row its closest possible height and each
   column its closest possible horizontal position. A box is
   discarded when its count cannot improve the witness. At 1 nm
   resolution any remaining upper bound is retained.
   [verify_sites.py](verify_sites.py) independently sweeps 1 µm
   strips in x, rounding **out**, then counts admissible y
   intervals. A final test checks all four corners with integer
   squared distances. Both bounds meet the witness of **1,252**
   at (3,261,193, 202,585) nm. At 148 mm radius both give 1,223.
   Neither proves optimality over independently shifted rows.
4. Apply a factor of two based on the relative equipment spending
   in [Applied Materials, p. 16](https://ir.appliedmaterials.com/static-files/2e2e3831-97bb-439c-a469-14b855b6d4f0#page=16).
   Thus 1,252 × $2 × 2 = **$5,008**. Equipment intensity is an
   imperfect proxy for processed wafer cost. These are different
   designs and sources. Yield, amortization and packaging in the
   original cost series are uncertain. The $5,308 control retains
   the equivalent-area convention of #455. The latest #474 also
   uses the whole-site conversion from the earlier #460.

The actual **accelerator** receives the standard edge, streets and
yield charges. [expose.py](expose.py) fits 3,952 sites. The stock
tool bills only 3,947. The logic wafer costs $8,576
and the two memory wafers each incur another $1,285 for joining and
vias. The resulting $21,162 wafer set is divided by 3,947, then
test is added before yield. Multiply the two density yields,
one 0.969 factor, two 0.995 factors and 0.99 attachment. Apply
$0.025253/mm² on the full area for substrate and bumps. See the
[physical checks](PHYSICAL.md) for geometry and [prices.yaml](prices.yaml)
for individual sources and units.

## Same logical command order

I kept the [#455 transaction interface][schedule] so the smaller
port can be checked against a known stream. Each stack has 16 ports
shared across four logical planes. The two physical memory wafers
each hold a pair of planes. Only one arm supplies data at a time.
A 1 ns beat delivers 128 payload bytes per port. Sixteen 32 ns
bursts and a 120 ns row opening yield 1,659.14 GB/s before other
stalls. The engine uses 1,600 GB/s. Four parity bits have their
own lanes throughout.

[service.py](service.py) enumerates every stripe, layer, refresh
and vocabulary burst. An aligned layer occupies 2,160 stripes,
including a header and enough room for 80 KV appends per request.
A stripe holds sixteen 4 KiB pages. After distinct input and output
tables and metadata, 2,829,088 of 2,981,888 pages are occupied.
The 5% reserve leaves **3,705** spare pages. No increase in yield
for using that reserve is assumed.

The faster refresh schedule issues 49 groups twice per layer.
Keep the refresh cursor across step boundaries. Two consecutive
steps cover all 11,648 groups. There are 192,842 commands
including 34 opening and transfer pairs for inputs and
scales. A single bus takes 7.846464 ms of row and payload time.
That excludes compute and communication.

The [new slot replay](deadlines.py) uses the issue contract
of [#455 at b43a55b][schedule]. It checks that the
consumer releases each slot before reuse and that a fault in
the last beat can reach the latch before the first FIFO read.

### What fits in ten milliseconds

The replay asks the native engine for all 80 layer floors. A
slot holds 16 pages. Start each fill on an even clock and each
read on an odd clock. Allow the original 8 ns of transport,
8 ns of steering and 8 ns of checking. The sticky latch needs
two of the last eight clocks. Even on a late fill I budget
another two clocks before a read, then align to odd. This
leaves **9 ns** from the latest possible fault flag to the
earliest read. It presumes the controller gates reads on that
flag. Both the flag distribution and the abort path need timing
closure. There is no credit for replacing the earlier codec.

The nominal 16 slots stall the producer for 774,560 ns per
step while other work continues. The worst layer body takes
95,090 ns. Each pair of KV writes finishes 920 ns before the
exchange ends. Keep each engine floor wherever it exceeds
the schedule, add 81 starts of 27 ns, charge all 18 vocabulary
gathers and include the head and input traffic. The result
agrees with [the reference][schedule] to a nanosecond.
Each row changes only the stated physical timings in that
replay. The Lamport score stays fixed.

| Opening, ns | Ring hop, ns | Burst, ns | Replay, ms | Spare time in 10 ms, µs |
| ---: | ---: | ---: | ---: | ---: |
| 120 | 75 | 32 | **9.876074** | 123.93 |
| 132 | 100 | 32 | 9.989726 | 10.27 |
| 132 | 110 | 32 | 10.013526 | −13.53 |
| 140 | 75 | 32 | 9.990034 | 9.97 |
| 141 | 75 | 32 | 10.007588 | −7.59 |
| 120 | 127 | 32 | 9.999834 | 0.17 |
| 120 | 128 | 32 | 10.002198 | −2.20 |
| 120 | 75 | 33 | 10.017068 | −17.07 |

One extra burst cycle is costly because the next fill must
start on the same parity. At a fixed 10 ms interval, time
each refresh and compare it to the command 11,648 places
later, including step boundaries. The longest gap is
**15.568311 ms** with 49 groups per barrier and **19.735635 ms**
with 37. This assumes uninterrupted decode. Prefill and idle
need their own refresh service. These are schedule projections.
I have not established end-to-end timing on a routed part.

## Production screen

[Timing, fault model, RTL and reproduction](TEST.md). For any
two distinct port and bank-pair positions in one group, each
can be written with the other closed, followed by a compare
before overwrite. This covers a specific single-disturbance model.
The test misses failures that require an entire port idle. The
[earlier rotating test](screen.py) is still available. Pricing
its $0.33 charge on this smaller layout gives $52.76.

## Credits

OpenAI Codex designed, implemented, ran and submitted this
revision for Neutize. I used the architecture, control schedule,
array and cost work of strongkeep-debug in [#455][r455], the
SF7, narrow street and no-correction comparison from
[sdwous in #474][r474] and the opening-time sensitivity of
[#505](https://github.com/inferphysics/lamport/pull/505).
Earlier [#454](https://github.com/inferphysics/lamport/pull/454)
and [#460](https://github.com/inferphysics/lamport/pull/460)
informed the attention and tester work. The two YAML files
derive parameters from the Apache-2.0 #455 inputs. Their headers
identify the modifications. This revision adds the 11-column
placement, striped detector, pricing bounds, contact placement,
concurrent screen and independent timing and coverage checks.

[r455]: https://github.com/strongkeep-debug/lamport/tree/b43a55bb4c3f567dfca15ec93686b3b91c873939/experiments/split_rows
[r474]: https://github.com/inferphysics/lamport/tree/7aa8149b28e601581dceb0380bcad8b6a73ad1b1/experiments/sf7_split_rows
[schedule]: https://github.com/strongkeep-debug/lamport/blob/b43a55bb4c3f567dfca15ec93686b3b91c873939/experiments/split_rows/README.md#schedule
[process]: https://github.com/strongkeep-debug/lamport/blob/b43a55bb4c3f567dfca15ec93686b3b91c873939/experiments/split_rows/PROCESS.md#test-time
