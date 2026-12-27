# Can the same 4,620 banks fit on seven layers?

**$717.28 for eight stacks at 9.92483 ms/token** is the lowest cost in
these two Lamport grids. It requires a directed ring. Keeping the original
I/O while adding the seventh layer would cost **$829.28**. The pin budget
and die area determine whether the extra layer saves anything.

Both plans serve one Llama-3.1-70B decode step at batch 32 and context
4,096 with FP8 weights and KV, BF16 compute and TP8. Neither moves model
data to the host there. Both leave just 192 usable 4 KiB pages per stack.

| Layout | Banks per layer | Active ports | Area per site | Sites per wafer | Eight stacks | ms/token |
|---|---:|---:|---:|---:|---:|---:|
| Six, alternating pairs | 770 | 28 | 75.1953 mm² | 766 | $719.29 | 9.864 |
| **Seven, directed ring** | **660** | **30** | **64.4531 mm²** | **897** | **$717.28** | **9.925** |

[Seven-layer machine](ring-memory.yaml) · [Prices](ring-prices.yaml) ·
[Grid](ring-grid.json) · [Six-layer machine](fixed-memory.yaml) ·
[Prices](../../silicon/n7-pairs.yaml) · [Grid](grid.json) ·
[Tests](../../tests/python/test_silicon_n7_pairs.py) · [Reproduce](#reproduce)

Only the seven-layer result is submitted for scoring. The six-layer
control comes from [the original experiment](https://github.com/luxujing0/lamport/tree/2b77c0e1cadedfa4bdc49d21d805f33d3d4bfd9e/experiments/paired_banks).
The counts in each price file are 27 estimates, eight paper figures and
one vendor figure. Both machines are hypothetical. A $1.13 difference
from the six-layer [$718.41 reported in #401](https://github.com/inferphysics/lamport/pull/401)
is smaller than the uncertainty in manufacturing or routing.
[#401's 16 MiB SRAM](https://github.com/eddiezhan/lamport/blob/3a025f2d46bee3b7419566369ed10fcc0eb6a16e/experiments/hackathon/ch8_n7_769.yaml#L23-L29)
can hold weights, KV and scratch data. The ring reserves its 2 MiB for
scratch alone, so stacked DRAM must hold all weights and KV. For 64 more
positions under the regular FP8 accounting, the $725.47 spare-bank
control below has room. With BF16 vocabulary tables it also runs short.
The [larger six-layer control](#what-would-fit-a-sampled-continuation)
has room for both tables and the continuation.

## Why wiring changes the answer

The extra wafer and bond cost $4,275.23 per wafer stack. Seven layers
shrink the DRAM floor but the logic has to shrink too. With the six-layer
logic footprint of 75.0647 mm², seven layers cost $829.28. The directed
ring and smaller SRAM bring that logic down to 64.4101 mm². At six layers
this change alone saves nothing because DRAM still sets the footprint.
At seven it puts the logic just below the new floor.

| Change from six to seven | Six | Seven |
|---|---:|---:|
| 16 BF16 arrays, two controllers and shared residual | 57.5355 mm² | 57.5355 mm² |
| SRAM | 4 MiB, 1.1492 mm² | 2 MiB, 0.5746 mm² |
| Serial RX/TX units | 26, 16.38 mm² | 10, 6.30 mm² |
| Payload per ring direction used / host | 126 / 64 GB/s | 119.7 / 12 GB/s |
| Logic headroom under the memory footprint | 0.131 mm² | 0.043 mm² |

[Zhang et al.](https://doi.org/10.1109/JSSC.2023.3313524) report 0.63 mm²
and 690 mW per 112 Gb/s RX/TX. On each device nine receivers face the
predecessor and their transmitters face the successor. The tenth unit
serves the host. All ten are charged even during a resident step. There
is no reverse ring or redundant path. Routing the two halves to different
neighbors is a design assumption. A second set of nine lanes would raise
the cost to $776.29 before any allowance for additional control logic.
The 12 GB/s host port alone needs at least 0.959 s to load 11.505 GB.
This study prices the resident step, excluding cold load and prefill.

### Can a one-way ring reproduce the simulated collectives?

For the chosen TP8 plan, [the engine](../../crates/lamport-core/src/cost/step.rs)
compares a ring and a one-shot reduction. Each of the 80 layers reduces
32 × 8,192 × 2 bytes twice. Divide that payload into eight chunks. Seven
reduce-scatter rounds and seven gather rounds each move one 65,536-byte
chunk per device through its single outgoing edge while it receives from
the other side. The test tracks all eight contributions to each chunk and
checks the time against the sum of the engine's per-layer synchronization
times. This argument applies to the full ring. It gives no guarantee
for arbitrary subgroups, one-shot dispatch or an all-to-all exchange.

At 200 ns/hop and 119.7 GB/s, one reduction takes
14 × (200 ns + 65,536 B / 119.7 GB/s) = **10.465 µs**, below the
one-shot time of 200 ns + 7 × 524,288 B / 119.7 GB/s. The 160 reductions
cost **1.6744 ms**. The link assumes 95% payload efficiency. As a packing
check, split a chunk into 128 records of 512 data bytes plus eight bytes
of overhead. With 64b/66b encoding and nine lanes, each lane needs at most
925 codewords, for 95.42% payload overall. Extra framing, FEC, clock
recovery, retries or buffering can exhaust the difference.

The regular scoring step calls the head projection without the separate
vocabulary synchronization in the sampled-row path. As a stress test
add one embedding reduction and a seven-hop gather of 32 × 128,256
BF16 logits. The local shard is 1,026,048 bytes. With 95% payload the
gather adds 61.403 µs. This check assumes streaming consumption of logits.
The full 8,208,384-byte output cannot live in the 2 MiB scratchpad.

| Payload / raw ring rate | Engine step | Adding communication only |
|---:|---:|---:|
| 95% | 9.92483 ms | 9.99670 ms |
| 90% | 9.99296 ms | 10.06859 ms |
| 85% | 10.06911 ms | Already over target |

**The 9.99670 ms estimate holds storage fixed.** Replaying the same TP8
plan with [`sampled_step`](../../crates/lamport-core/src/cost/step.rs)
fails the capacity check on both layouts. The sampled path stores the
untied embedding and output tables in BF16, adding one byte per element
over the FP8 weights used by the challenge's `size --mode engine` search.
That adds 2 × 128,256 × 8,192 / 8 = 262,668,288 bytes per device. Only
192 × 4,096 bytes were free. Each device now needs 11,767,382,016 bytes
of stacked DRAM against a usable 11,505,500,160, a **261,881,856-byte
shortfall**. The challenge scores cover the regular decode step only.

Even without the extra collectives, lowering decode efficiency from
70% to 69% gives **10.02042 ms**. The engine score does not establish
an end-to-end serving latency.

### What would fit a sampled continuation?

Add one bank per active port per layer. Keep the scored TP8 plan,
bandwidth and compute fixed. For each layout the test runs the actual
`sampled_step` cost model with 32 equal contexts at every length from
4,096 through 4,160. The 65 states cover 64 successive increments and
both endpoints. The model charges 655,360 extra bytes per position per
device. Neither expanded design uses host memory in any of those states.

| Variant outside the scoring grids | Banks per layer | Eight stacks | Fastest step | Slowest step |
|---|---:|---:|---:|---:|
| Six, 14 pairs of 28 and 29 | 798 | $743.88 | 9.990276 ms | 9.999564 ms |
| Seven, 30 ports of 23 | 690 | $747.81 | 10.044446 ms | 10.053734 ms |

The six-layer pairing alternates the extra bank across layers as before.
Each port now has 171 banks. The seven-layer alternative gives 161 per
port. Costs use the independent wafer calculation with the larger memory
footprint. Neither variant changes the two scoring files. The exercise
isolates capacity at fixed rates and does not revalidate routing or heat.
Six layers fit the time budget by less than half a microsecond at the
longest context. Even a small scheduling cost could erase that margin.

### Mapping and cooling at seven layers

[DeepStack, pp. 7 and 10–12](https://arxiv.org/pdf/2604.04750v4#page=12)
sweeps connected layers and describes a seven-layer case with a different
workload and parallelism. Use that depth with the ATLAS bank geometry
below. Each layer has a 5 × 3 grid of 4 × 11 tiles. Two ports take
2 × 11 banks apiece in each tile. Thirty ports each have 22 × 7 = 154
banks. Stripe pages across ports first, then through layers, then banks
on a layer. Each port uses 93,625 or 93,626 of its 93,632 usable pages.
The 20 × 33 array needs bank aspect ratios compatible with the area model.
If square banks forced a 26 × 26 repack with 16 paid but unused sites,
the area alone would cost $733.68 for eight devices.

Fifteen active ports on each controller provide 1.78125 TB/s at 95%
of nominal. The same compute and 4 TB/s SRAM interface as the control
use shorter, 128-step operand buffers. Two buffers with FP32 output
tiles, a full BF16 residual and two exchange chunks use
2 × (128 × 1,920 + 32 × 1,792 × 4) + 524,288 + 2 × 65,536 = 1,605,632
bytes. After a 5% reserve, 386,662 bytes remain. This budget assumes
local accumulation and reuse between phases. Extra spills, SRAM ports,
on-chip reductions and simultaneous attention traffic need verification.

With the same thermal proxy as the control, 58.32 W at
0.63 × 100 / 64.4531 °C/W gives 82.00 °C against the 85 °C target.
A 6% increase in resistance exceeds the target. The $1.13 margin over
#401 also disappears with 0.15 mm² of extra logic or a change in this
design's bond yield alone from 95% to 94.97%. At a common 94% yield the
six-layer control wins, $765.44 against $771.43. Charging DRAM yield
independently on each layer at the nominal bond yield gives $1,008.55
and $1,038.52 respectively. At seven layers the working design has no
spare bank and cannot lose one without spilling.

## Six-layer control

### Why 770 cells per layer?

The TP8 plan puts 11,504,713,728 bytes on each stack, including KV. Reserve all
4 MiB of SRAM for scratch. With Lamport's 5% reserve on stacked DRAM, a physical
bank contributes 1,280 rows × 2 KiB × 0.95 = 608 usable 4 KiB pages. The plan
needs 2,808,768 pages. Rounding up gives **4,620 banks**, or 770 per layer.
One fewer bank leaves a deficit of 416 pages, even with perfect packing.

[ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7) supplies the row and
bank sizes. Each layer has fourteen 5 × 11 tiles, seven across and two down.
A pair of ports shares a tile. The ports count in from opposite ends and take
turns owning the middle bank.

| Port | Layer 0 | 1 | 2 | 3 | 4 | 5 | Banks | Usable pages |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 28 | 27 | 28 | 27 | 28 | 27 | 165 | 100,320 |
| B | 27 | 28 | 27 | 28 | 27 | 28 | 165 | 100,320 |

Stripe page q by port (q mod 28), then bank (floor(q / 28) mod 165),
then row pair (floor(q / 4,620)). Each bank has 640 pairs. Reserve the
last 32. The workload fills 607 stripes and 4,428 pages of the next one.
The tests invert all 4,620 bank locations and check the first used, last
used and first unused row pair at each location. Four ports need 100,314
pages each and 24 need 100,313. Only six or seven usable pages per port remain.
This requires tight packing across tensors. Padding and block alignment
could consume it.

[ATLAS, Fig. 3](https://arxiv.org/pdf/2604.08044#page=3) allows physical banks
to form a logical bank across dies. A 5 × 33 organization gives a 66 KiB
logical row instead of the paper's 4 × 32 and 64 KiB. Mapping a page to
adjacent physical rows can require two row activations. These checks cover
the mapping and capacity. Traffic distribution, refresh, controller logic,
bank aspect ratios and routing still need physical validation.

### Spending $6.18 on headroom

With either memory layout, one more position needs 32 × 80 layers × 2 × 8 KV heads
× 128 bytes / 8 = 655,360 bytes per device. With 192 pages spare, 160 fit.
At 4,098 positions the planner moves 131,334,144 bytes to host memory even
though the modeled step remains below 10 ms.

For a control, put seven 3 × 37 strips on each layer. A strip has two
55-cell groups and a 111th cell. Alternate which group owns that cell with
depth. Each pair gains three banks over six layers. Give one to each port
and keep one as a spare. This assumes flexible addressing across the stack.
The spare is a capacity allowance. No repair yield benefit is assumed.

| Layout | Paid banks per layer | Active banks per stack | Eight stacks | Last resident position tested |
|---|---:|---:|---:|---:|
| Six-layer pairs | 770 | 4,620 | $719.29 | 4,097 |
| Paired, one spare per pair | 777 | 4,648 | $725.47 | 4,203 |
| Equal 30 ports, [#394](https://github.com/inferphysics/lamport/pull/394) | 780 | 4,680 | $728.15 | 4,337 reported |
| Round all 28 ports up to 28 banks per layer | 784 | 4,704 | $731.76 | — |

The independent cost calculation charges for all 4,662 physical cells in
the spare variant. The planner sees only the 4,648 active ones. Keeping the
same compute and rates, 4,203 positions take 9.879 ms and 4,204 spill.
The spare configuration is outside both grids. The design in #394 has its own
compute, SRAM, link and cooling assumptions.

### Can the arrays be fed?

Two clusters each have eight 32 × 112 BF16 arrays. This puts the batch
dimension on 32 rows. At [1.05 GHz](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
and two operations per MAC, the peak is 120.4224 TFLOP/s. The 1,792 combined
columns cover the TP8 feed-forward shard (28,672 / 8) in two groups. Padding,
small projections and array fill can all reduce utilization.

Here is a steady-state traffic budget, conditional on FP8 weights being
expanded at the array edge and BF16 activations being multicast within
each cluster. A reduction step takes 1,792 weight bytes and two copies of
32 BF16 activations. Two 512-step buffers and two FP32 output tiles use
2 × (512 × 1,920 + 32 × 1,792 × 4) = **2,424,832 bytes** of 4 MiB.
Accumulation spans both half tiles.

At the inherited 70% decode efficiency, weight reads are 1.317 TB/s.
Counting both a write and a read for operands and FP32 output over 1,024
steps gives **3.152 TB/s** against a 4 TB/s SRAM budget. At 100% it would
take 4.502 TB/s and the weights alone would exceed the stack rate. The
70% check is necessary but does not demonstrate a working schedule.
Attention, traffic bursts and the implementation cost of multicast and
conversion are open risks.

Two whole 16-channel controllers each use fourteen ports. Their nominal
rate is 28 / 16 × 1 TB/s, below the pin limit of 28 × 64 GB/s. The six-layer
machine uses 95% of this rate. Each ring neighbor gets ten 112 Gb/s lanes
with 90% of line rate available. Six more lanes serve the 64 GB/s host
path. All 26 local transceivers are charged. Every device pays for its own
two ring ends. No second card, external host endpoint or expansion port
is included in the price.

| Fraction of gross ring / nominal stack | Decode efficiency | ms/token |
|---|---:|---:|
| 100% / 100% | 70% | 9.747 |
| **90% / 95%** | **70%** | **9.864** |
| 90% / 90% | 70% | 9.919 |
| 85% / 85% | 70% | 10.407 |
| 90% / 95% | 68% | 10.058 |

### What could erase the saving?

**Area.** At the ATLAS density each layer sets a floor of
770 × 800 / 8,192 = 75.1953 mm². Arrays 38.3955, SRAM 1.1492,
controllers 10, links 16.38 and fixed area 9.14 add to 75.0647 mm².
Only **0.131 mm²** remains. Ten extra memory cells per layer would tie
the footprint of #394. The fixed area follows the shared residual proxy
of #377. A dedicated pair of extra vector, network and control blocks at
the [ATLAS Table 4](https://arxiv.org/pdf/2604.08044#page=10) areas
adds 2 × (1.25 + 6.60 + 3.67) mm² and raises the cost to $935.71.
Another six-lane port alone gives $752.48. These are area sensitivities.

**Heat.** [DeepStack, pp. 5–6, 9 and 11](https://arxiv.org/pdf/2604.04750v4#page=6)
models six active memory layers for a different workload. Applying that
height to these banks is an extrapolation. Its uniform-power thermal fit
gives 0.62 °C/W at six layers for the reference tile. Scaling inversely
with area gives 0.62 × 100 / 75.1953 °C/W. At 25 °C ambient, the 85 °C
design target allows 72.76 W after rounding down. Lamport gives **70.11 W**
per stack, or **82.80 °C** with this proxy. Just 5% more thermal resistance
raises it to 85.69 °C. Hotspots, delivery loss and cooling cost are unresolved.
The 10.34 W static term uses the selected footprint. Recompute it before
comparing energy at other points.

**Yield.** There are 766 matched sites per wafer. The calculation includes
one logic wafer, six DRAM wafers and six bonds. Lamport applies DRAM yield
once and bond yield per layer. Comparing heights while keeping 4,620 banks
and the original six-layer logic area fixed gives these cost-only controls.

| DRAM layers | Banks per layer | Model yield | Independent DRAM yield per layer |
|---:|---:|---:|---:|
| 3 | 1,540 | $872.90 | $1,084.78 |
| 4 | 1,155 | $777.11 | $1,012.48 |
| 5 | 924 | $735.53 | $996.29 |
| 6 | 770 | $719.29 | $1,008.55 |
| 7 | 660 | $829.28 | $1,245.04 |

Independent DRAM losses favor five layers in this calculation. With the
model's yield law and a common 90% bond yield, [#391](https://github.com/inferphysics/lamport/pull/391)
also wins, $949.82 versus $989.10. If only the paired design drops from
95% to 94.8% bond yield, its $728.25 already exceeds #394 at 95%.
The $8.87 difference is smaller than the uncertainty in these estimates.

## Reproduce

Build the [release extension](../../CONTRIBUTING.md#setup) on the
submission, based on 9cd1d4e. From the repository root run the following
commands in a POSIX shell with Lamport on the Python path.

~~~sh
d=experiments/paired_banks
for label in six seven
do
  if [ "$label" = six ]
  then
    machine="$d/fixed-memory.yaml"
    prices=silicon/n7-pairs.yaml
  else
    machine="$d/ring-memory.yaml"
    prices="$d/ring-prices.yaml"
  fi
  python -m lamport.cli check "$machine"
  python -m lamport.cli size --model models/llama-3.1-70b \
    --machine "$machine" --prices "$prices" --tpot-target-ms 10 \
    --concurrency 32 --context 4096 --mode engine --jobs 8 \
    --weights fp8 --kv fp8 --compute bf16 --vary level.card.devices=2,4,8 \
    --vary peak.bf16=86.016e12,94.6176e12,103.2192e12,111.8208e12,120.4224e12,129.024e12,137.6256e12 \
    -o "$label.json"
  python experiments/hackathon/score.py chip "$label.json" "$prices"
done
python -m pytest -q tests/python/test_silicon_n7_pairs.py
~~~

Both 21-point grids use the same candidate widths and device counts.
The tests plan every combination, including points pruned by the sizer,
and check the selected point, price binding and reserve. Compare grid
files as JSON, sorting points by their values if necessary. Each search
fixes its memory and topology. Neither establishes a global minimum.

Credit to [#344](https://github.com/inferphysics/lamport/pull/344) and
[#377](https://github.com/inferphysics/lamport/pull/377) for the wafer and area
model, [#216](https://github.com/inferphysics/lamport/pull/216) for bank
geometry and the seven-layer precedent, [musidd](https://github.com/inferphysics/lamport/issues/39#issuecomment-8113965395)
for raising the height question, Neutize for the fixed-capacity comparison
in #394, and eddiezhan for the tighter 769-bank design in #401 that
prompted the directed-ring comparison. OpenAI Codex designed and tested this
[follow-up](https://github.com/inferphysics/lamport/issues/39#issuecomment-8115727903)
for @luxujing0.
