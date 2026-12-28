# Two DRAM planes and balanced reads for partial batches

[Machine](machine.yaml) · [Silicon inputs](../../silicon/n7-paired-planes.yaml) · [Sizing result](sizing.json) · [Physical replay](replay.py) · [Tests](../../tests/python/test_n7_paired_planes.py)

The [four-device fold](FOLD.md) carries this layout to three planes
per device and reduces the card price to **$420.21 at 9.7956 ms/token**.
This page records the eight-device control and the shared mapping.

**$499.04 for eight devices at 9.2102 ms/token** in the Challenge 8
engine. The second design at this price takes 8.8958 ms. Both use
Llama-3.1-70B, FP8 weights and KV, BF16 compute, batch 32, context
4,096, TP8 and one group in flight. The machine is hypothetical. Of
36 silicon figures, 24 are estimates, 10 cite papers and two cite
vendor documentation. Four use range midpoints.

The key uncertainty is density. [SemiAnalysis](https://newsletter.semianalysis.com/p/isscc-2026-nvidia-and-broadcom-cpo)
projects 0.59 Gb/mm² for SK hynix 1c LPDDR6 in its discussion of
ISSCC 2026 paper 15.7. SK hynix did not disclose the die area there.
A 5% shortfall would bring this card to $532.80, just above the
$531.39 [four-stack control](https://github.com/inferphysics/lamport/pull/437).

## Where the savings come from

Keep the clocks, controller count, efficiencies, links and memory
rates of [#414](../hackathon/n7_five_plane.md). Reduce capacity from
12,000 to 11,700 MiB per device. Compared with
[#435](https://github.com/inferphysics/lamport/pull/435), each stack
gives up 300 MiB and needs one fewer DRAM wafer and bonding step.
The die grows from 8.91 to 9.288 mm on a side and the DRAM wafer
price rises from $4,988 to $5,992. The net saving is $46.49 per card.

[SK hynix](https://news.skhynix.com/en/1c-lpddr6-development-2026/)
describes a 10 nm-class process. Use the `[10]` wafer cost and
defect density in [AccelStack](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
as proxies. The public model supplies a single price there. It omits
wafer yield at that node, so retain the 0.975 wafer factor from
the 16 nm section. Custom bonded DRAM may cost substantially more.
The LPDDR6 projection supplies only the area per bit.

## A square with room for the bus

Use the 3 µm pitch, 1,280 rows and 2 KiB per bank row from
[ATLAS, Section 2.2, Fig. 3 and Table 3](https://arxiv.org/pdf/2604.08044).
The bank count, grouping, pad budget and mapping below are design choices.

- Each plane contains 6 × 5 channels. Each channel has 6 × 13
  physical banks. Divide these into three groups of 4, 4 and 5 rows
  of banks. Groups contain 24, 24 and 30 banks respectively. Bank
  pairs lie horizontally inside their group. A page spans two banks.
- Allocate 1,024 data sites, equal numbers for supply and return,
  and at least 192 additional sites in a band across each group.
  A 516 × 7 band has 3,612 sites, leaving 540 beyond data and power.
  Each band taps the same bus. One bank drives it at a time across
  both planes. Each of two 5 mm² controllers runs 15 of 16 channels.
  The target of 62.5 GB/s per channel fits under the 64 GB/s pin
  limit at 0.5 Gb/s. Total stack bandwidth stays at 1.875 TB/s.
- A bank holds 20 × 2^20 bits. Interpret the projection as 590
  **million** bits/mm². A site of 9 µm² then covers 5,310 bits.
  A bank of 86 × 46 sites needs 589.02 million bits/mm².
  Each channel occupies 516 × (13 × 46 + 3 × 7) = 516 × 619 sites.
  The full 3,096 × 3,095 layout fits a 3,096 square with one row left.

For a bank width `w` in pitches and density `D` in millions of bits/mm²,
the minimum height is `ceil(20971520 / (9 D w))` and each band needs
`ceil(3264 / (6 w))` rows. The test checks widths 1 through 86.
Wider banks exceed 3,096 pitches in width alone. This proves minimality
only for this rectangular family. Extra vias, control, keep-out regions,
ECC, redundant rows, thermal limits and refresh all need validation.

## A page permutation without padding

For page `p` the channel is `p mod 30`. Divide `p` by 30, then use
the next radix 39 for the bank pair, 2 for the plane and 1,280 for
the row. The two planes expose 2,995,200 physical pages per device.
The replay checks both 2 KiB halves of every page.

Place KV first. Each request per layer takes 256 pages for one K/V head
at 4,096 tokens. Let `s = 256 × layer + page offset`. Request-major
storage puts simultaneous reads 256 pages apart. Since 256 and 30
share a factor of two, one batch at a single offset uses just half the
channels. Offset-major storage makes a batch contiguous, but a single
request then strides by 32 and also uses only half the channels.

Keep the 32 physical pages `[32s, 32s + 31]` together. Change ownership
within that interval. No page table or padding is needed.

1. For requests 0 through 29 the slot is `(phase[r] − s) mod 30`.
   Because `32 ≡ 2 (mod 30)`, the channel is `(phase[r] + s) mod 30`.
   Every request visits all 30 channels once every 30 offsets.
2. Requests 30 and 31 take the last pair of slots. Swap ownership
   every 15 offsets. The pair traverses all 15 adjacent channel pairs
   before the swap. Each request now sees both parities.
3. For prefix batches `b` of 1, 2, 4, 8 and 16 requests the first
   `b` phases are the set `floor(30j / b)` for `0 ≤ j < b`. These sets
   nest when the batch doubles. A circular interval of `k` channel
   positions contains either `floor(bk / 30)` or `ceil(bk / 30)` phases.
   Each channel therefore sees one of those two page counts in any
   consecutive window of length `k`. The busiest channel attains the
   counting lower bound. This also holds for batches 29 through 32.

[replay.py](replay.py) checks every KV inverse, every prefix batch,
all 30 start phases and all 30 nonempty window remainders. A full
period adds exactly `b` pages to every channel. Even outside the exact
batch sizes the largest absolute deviation from the mean is at most
50/30 pages. This bound assumes active requests occupy the first `b`
slots. Arbitrary subsets need a separate analysis.

### A cost of spreading requests

For each of 80 layers, start cold and read a prefix or suffix of `k`
pages from each active request. Each cell reports the maximum number
of pages on any channel, then the maximum number of distinct
(channel, plane, group, row) combinations touched. These maxima are
computed independently. The second count is an idealized lower bound
on row openings if reads for a common row can be grouped.

| Batch | k | Request first | Offset first | Permuted |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 30 | 1 / 30 | 2 / 30 | 1 / 30 |
| 1 | 256 | 9 / 60 | 18 / 256 | 9 / 256 |
| 8 | 8 | 4 / 64 | 4 / 28 | 3 / 60 |
| 16 | 8 | 5 / 128 | 8 / 44 | 5 / 60 |
| 32 | 1 | 3 / 32 | 2 / 32 | 2 / 32 |
| 32 | 15 | 18 / 473 | 16 / 60 | 16 / 60 |
| 32 | 256 | 274 / 660 | 274 / 660 | 274 / 660 |

The full batch reads exactly the same physical addresses as offset-first
for every window. At batch eight the busiest queue can shrink while
opening more rows. The scorer does not price these queue lengths or row openings. No timing adjustment
is applied for the permutation.

### Capacity and context

Each device stores 80 decoder layers. Replicate the two per-layer
normalization vectors and split Q, K, V, O, the three MLP projections,
the embedding table and the untied vocabulary head eight ways.
At the problem's FP8 rates these payloads and KV take 2,808,768 pages,
including both tables. Forcing everything onto the stack gives
11,504,713,728 bytes in the engine with unchanged TPOT and no host
or SRAM allocation. This accounts for the tensors in the model.
It leaves space for working buffers without asserting a specific
kernel schedule.

| Per device | 4 KiB pages |
| --- | ---: |
| Physical capacity | 2,995,200 |
| Usable at 95% | 2,845,440 |
| Engine payload | 2,808,768 |
| Optional 16-bit scales, one per 256 bytes, page-aligned per part | 22,102 |
| Still free inside the 95% limit | 14,570 |

The scale allowance is a capacity check only. At the engine's own
accounting without those scales, automatic placement uses zero host
bytes through context 4,337. It uses 131,334,144 at 4,338. Check
the actual growth requirement before choosing this capacity.

## Price and time limits

In the [cost model](../../docs/design/silicon-cost.md) the 9.288 mm
square gives `A = 86.266944` mm². The scribe lane adds 0.2 mm to the
site pitch. For `r = 145 / (9.288 + 0.2)`, complete bonded sites are
`floor(π(r² − √2 r)) = 665`. With the default yield terms:

`Y = (1 + 0.09 A / 1000)^(-10) (1 + 0.08 A / 1000)^(-10) × 0.975 × 0.95² × 0.99 = 0.752713`

`card USD = 8 × (((9500 + 2 × (5992 + 1000)) / 665 + 10) / Y + 0.025253 A)`

The $10 test charge applies per stack, outside the site division.
Below, the replay resizes the banks using the same integral search.
The wafer-price stress in the last row varies only the DRAM wafer cost.

| Million bits/mm² | DRAM wafer USD | Pitch units per side | Sites | USD/card |
| ---: | ---: | ---: | ---: | ---: |
| 590 | 5,992 | 3,096 | 665 | 499.04 |
| 580 | 5,992 | 3,160 | 638 | 518.68 |
| 560.5 | 5,992 | 3,204 | 620 | 532.80 |
| 531 | 5,992 | 3,276 | 592 | 556.68 |
| 590 | 7,000 | 3,096 | 665 | 531.26 |

The $531.39 reference is crossed near $7,004 per DRAM wafer at the
nominal density. The scorer also applies the DRAM defect and wafer
terms once. Applying them independently to the second die multiplies
`Y` by `0.975 × (1 + 0.08 A / 1000)^(-10)`. That changes this bill
alone to $546.56. A fair ranking under a different yield model would
require rescoring every design.

### Compute and delivery

Each device has six BF16 arrays with 96 rows, two operations per MAC,
and the [TPUv4i clock](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
of 1.05 GHz. Supply for both edges at 112 and 128 columns takes
2.6208 and 2.8224 TB/s before partial sums or other traffic. SRAM
targets 3 TB/s. Two eight-lane links face the ring neighbors and
five lanes serve the host at [112 Gb/s per lane](https://doi.org/10.1109/JSSC.2023.3313524).
The host path is capped at 64 GB/s.

The standard search plans seven of 12 points. The test evaluates all
12 separately. Every two- and four-device point misses 10 ms. Eight
devices with 80 or 96 columns take 11.767 and 10.275 ms respectively.
Only the following two remain. The last column reduces compute, stack
and ring rates by 10% simultaneously on the same hardware.

| Columns | BF16 TFLOP/s | Logic mm² | W/device | TPOT ms | Reduced rates ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 112 | 135.4752 | 77.863 | 70.81 | 9.2102 | 10.0660 |
| 128 | 154.8288 | 84.034 | 74.76 | 8.8958 | 9.7158 |

The scorer selects 112 columns. With 128, the DRAM footprint still
sets the price. The wider point leaves just 2.233 mm² of logic
headroom versus 8.404 mm². Both include 2.298 mm² of SRAM, 10 of
controllers, 13.23 of links and 9.14 fixed, plus the array area.
The array coefficient excludes vector and control logic. As a stress
test, adding two extra ATLAS shares of NoC, control and vector area
(2 × (6.60 + 3.67 + 1.25) mm², as in #437) raises the 112-column
floor to 100.903 mm². Rounding the side up to 3,349 pitches and
repeating the site and yield calculation gives $581.37. The static
power estimate applies only at the scored footprint. SRAM traffic,
achievable utilization and cooling need physical validation.

## Reproduce

From the repository root after the [build steps](../../CONTRIBUTING.md):

```sh
uv run --no-sync lamport check experiments/paired_planes/machine.yaml
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/paired_planes/machine.yaml --prices silicon/n7-paired-planes.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine \
  --vary level.card.devices=2,4,8 \
  --vary peak.bf16=96.768e12,116.1216e12,135.4752e12,154.8288e12 \
  -o experiments/paired_planes/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/paired_planes/sizing.json silicon/n7-paired-planes.yaml
uv run --no-sync python experiments/paired_planes/replay.py
uv run --no-sync pytest -q tests/python/test_n7_paired_planes.py
```

The machine builds on #377, #394 and #414. The packaging and cost
model follow #216 and #344. The comparisons with #433, #435 and #437
motivated the two-plane design. The port-balance and vocabulary checks
in #436 and #437 motivated the replay. OpenAI Codex developed and
tested this submission for Neutize.
