# Two bank counts on a four-layer bonded stack

Eight devices cost **$769.49 at 9.715 ms/token** in the model. The price
is $5.99 lower than [#377](https://github.com/inferphysics/lamport/pull/377)
with the same wafer and organic substrate prices. There is a trade-off.
At the reserve used by Lamport, a fifth extra position per sequence spills
to host memory. For a 64-token extension, four more banks per layer raise
the model cost to **$772.47**.

[Price book](../../silicon/n7-resident.yaml) · [Grid](ch8_n7_resident_sizing.json) ·
[Independent checks](../../tests/python/test_silicon_n7_resident.py)

## What fits

The target is a decode step for 32 sequences of 4,096 positions on
Llama-3.1-70B with FP8 weights and KV, BF16 compute. Lamport chooses TP8,
DP1 and PP1 in engine mode. The on-device footprint per device at the
target is 10,971.75 MiB. With 5% reserved, 11,440 MiB of stacked memory
and 112 MiB SRAM give 10,974.4 MiB usable. An extra position needs
32 × 80 layers × 2 × 8 KV heads × 128 bytes / 8 = 0.625 MiB per device.

[ATLAS, table 3](https://arxiv.org/pdf/2604.08044#page=7) describes four
bonded DRAM layers. Each physical bank has 1,280 rows of 2 KiB. Each
controller here serves 14 long channels with 36 banks per layer and two
short channels with 34. Across both clusters each layer has
2 × (14 × 36 + 2 × 34) = 1,144 banks, or 1,144 × 800 / 8,192 = 111.71875 mm²
at the paper's density. All four layers are paid for. Each channel has
two rows of banks per layer, so a logical row spans 18 or 17 banks
(36 or 34 KiB). This is a proposed organization, not an ATLAS simulation.

Stripe 4 KiB pages over the 32 channels until each has 340 MiB. The
remaining 560 MiB go to the 28 long channels. Only those 28 count toward
the 1.75 TB/s budget, using 1 TB/s per 16 ports. Charge both complete
5 mm² controllers. The test inverts every page address, including the
change of stripe width. It checks storage capacity and uniqueness only.
Traffic skew, controller timing and a circuit implementing the second
stripe width need independent validation.

### Can the two bank counts tile a layer?

An equal-cell construction fills a 52 × 22 rectangle. On the top two
rows put two 17 × 2 strips and one 18 × 2 strip. The middle 18 rows
hold 26 vertical 2 × 18 strips. Rotate the top pair of rows by 180°
for the bottom. Each controller owns one end and thirteen vertical
strips, giving it exactly two short channels and fourteen long ones.
The test maps every (controller, channel, bank) to a different cell
and checks for holes. Repeat the layout on all four layers.

This counts cells only. It requires rotatable strips and says nothing
about bank aspect ratio, routing or bond pads. The price advantage
disappears if each DRAM layer needs the equivalent of **eight more
cells** (0.78125 mm²). That brings the footprint to #377's 112.5 mm²
and the cost to $775.47. Twelve extra cells cost $777.24. Spare area on
the logic die cannot offset a larger DRAM layer in a matched stack.

## Area and cost

Each cluster has 56 MiB of SRAM and two 120 × 120 BF16 arrays at 1.05 GHz.
Two operations per multiply-add give 120.96 TFLOP/s per device. A 112 Gb/s
lane gives 14 GB/s. Each ring neighbor gets ten lanes, and host and
expansion have five lanes each. The price includes both of those ports.

| Area per device in mm² | Two clusters | Three clusters in #377 |
|---|---:|---:|
| Arrays | 38.567 | 40.174 |
| SRAM | 32.179 | 20.686 |
| Controllers | 10.000 | 15.000 |
| Link ports | 18.900 | 21.420 |
| Fixed | 9.140 | 13.710 |
| Total logic | 108.786 | 110.990 |
| DRAM floor | 111.719 | 112.500 |

The logic fits with 2.933 mm² left. At the floor there are 509 matched
sites per wafer. Count one logic wafer and four DRAM wafers, four bonds,
one test per stack and attachment to a single organic substrate. Per
device the model assigns $19.235 to logic, $74.130 to memory and $2.821
to the substrate. As in [#344](https://github.com/inferphysics/lamport/pull/344)
and #377, the stack has one systematic DRAM yield factor. The source
labels cover the same 36 silicon inputs with 25 estimates and zero
assumed. Architecture choices and the base machine's performance
coefficients are still model inputs. None of this is a vendor quote.

## How much smaller could it be?

Hold SRAM at 112 MiB and keep the same mix on both controllers. Converting
one short channel to a long one on each controller adds four banks per
layer. At 4,096 the minimum number of physical banks per layer is
ceil((10,971.75 / 0.95 − 112) / 10) = 1,144. This is the first symmetric
layout in this family that can keep the entire step on the devices.

| Banks/layer | Long + short channels | Cost for eight | Context | ms/token | Host bytes/device |
|---:|---:|---:|---:|---:|---:|
| 1,140 | 26 + 6 | $766.53 | 4,096 | 9.715 | 131,334,144 |
| **1,144** | **28 + 4** | **$769.49** | **4,096** | **9.715** | **0** |
| 1,148 | 30 + 2 | $772.47 | 4,160 | 9.724 | 0 |

The middle row is the scored design. For both controls keep the full
10 mm² of controller area and use the memory floor to price the stack.
Cap bandwidth at the lesser of the tail rate and the original 1.75 TB/s.
For the smaller design that gives 1.625 TB/s. It clears the latency target
but fails the on-device requirement I set for this experiment.

## How sensitive is the saving?

The fixed allowance is a share of the ATLAS non-core area. It excludes
explicit accounting for routing and core control. The following stress
cases use the same wafer, test, yield and substrate terms in both columns.
For each new logic area use the larger of that area and the DRAM floor.

| Scenario | Two clusters | #377 |
|---|---:|---:|
| Original modeled areas | $769.49 | $775.47 |
| Add 10% to all logic | $826.68 | $844.76 |
| Replace the fixed share by 73.12 mm² on each die | $1,249.78 | $1,228.59 |

The last row charges 800 − 16 × 45.43 mm² on every die regardless of the
cluster count. It reverses the ranking. That is a counterfactual, not
a claim that every shared block has a fixed size. The $5.99 difference
uses unrounded costs. It is well within the uncertainty of the area
proxies. See the [fixed-area discussion](https://github.com/inferphysics/lamport/pull/266#issuecomment-7891973457).

## Bandwidth and context controls

The base file's unused FP8 peak and 64 TB/s SRAM rate are optimistic.
Set FP8 peak equal to BF16 and SRAM to 2 TB/s for the bandwidth tests.
The reduced rates describe utilization of installed ports. Keep the
original port cost. At 90% of stack and ring bandwidth the plan takes
9.847 ms. At 85% it misses the target with 10.332 ms. Both remain resident.

**Whole pages.** After the 5% reserve, round each tier down to whole
4 KiB pages. SRAM contributes 27,238 and DRAM contributes 2,782,208.
Rounding the total demand up to pages leaves 678 pages at 4,096
positions and 38 at 4,100. At 4,101 even ideal repacking falls short by
122 pages (488 KiB). Lamport actually moves 131,334,144 bytes to the
host. That is the placement it found, not the minimum byte deficit.
For 4,160, one extra long channel per controller adds 40 MiB per device
at the same 28-port bandwidth budget. This gives 9.724 ms and no host
allocation.

## What if compute slows down too?

The original search includes an equal-cost alternative with four
124 × 124 arrays. At its modeled 129.1584 TFLOP/s it gives 9.261 ms
but leaves only **0.319 mm²** between logic and the DRAM floor. The
official 120 × 120 point leaves **2.933 mm²**. The larger arrays trade
layout margin for compute margin.

For this separate stress test, keep 90% of each design's own stack
and ring rates. Give all three 3 TB/s SRAM and cap each FP8 peak at
its BF16 peak. Keep the installed hardware and prices fixed. Vary only
decode efficiency from the base machine's 70%. Each point stays resident.

| Decode efficiency | 120 × 120 (scored) | 124 × 124 (same price) | #377 |
|---|---:|---:|---:|
| 70% | 9.847 ms | 9.841 ms | 9.351 ms |
| 68% | **10.025 ms** | 9.844 ms | 9.536 ms |
| 65% | **10.337 ms** | 9.850 ms | 9.836 ms |

A two-point drop in efficiency can erase the latency margin even
when a bandwidth-only check passes. The alternative avoids that miss
in these scenarios, provided its logic fits. The table is a sensitivity
calculation. The grid and its selected point are unchanged.

Physical routing, vector and control area, heat removal and power
delivery remain open. The grid fixes the idle term to the winning area.
Recalculate it for any other footprint. Costs exclude board, cooling,
energy and engineering. The model predicts a step, not an entire session.

## Reproduce

From the repository root with Lamport built, run on CPU.

```sh
lamport size --model models/llama-3.1-70b --machine machines/fractile-like.yaml \
  --prices silicon/n7-resident.yaml --tpot-target-ms 10 \
  --concurrency 32 --context 4096 --weights fp8 --kv fp8 --compute bf16 \
  --vary level.node.devices=1 \
  --vary level.card.devices=2,4,8 \
  --vary tier.sram.capacity_bytes=117440512 \
  --vary tier.stacked_dram.capacity_bytes=11995709440 \
  --vary tier.stacked_dram.read_bytes_per_s=1750GB/s \
  --vary level.card.bytes_per_s=140GB/s \
  --vary level.node.bytes_per_s=70GB/s \
  --vary peak.bf16=77.4144e12,90.8544e12,105.3696e12,113.0304e12,120.96e12,129.1584e12,137.6256e12 \
  -o experiments/hackathon/ch8_n7_resident_sizing.json
python experiments/hackathon/score.py chip experiments/hackathon/ch8_n7_resident_sizing.json silicon/n7-resident.yaml
python -m pytest -q tests/python/test_silicon_n7_resident.py
```

The 21-point grid compares two, four and eight devices and four arrays
with sides 96, 104, 112, 116, 120, 124 and 128. At 116, TPOT is 10.217 ms.
At 124 the point has the same bill and runs faster, but leaves less
logic area free. The score here is for the first feasible minimum-cost
point returned by the official search. The search planned ten points and
pruned the rest. No global optimum is claimed.
