# Trading a bond step for a wider DRAM die

[Logical machine](ch8_n7_five_plane.yaml) · [Four-layer prices](../../silicon/n7-quad-strips.yaml) · [Grid](ch8_n7_quad_strips_sizing.json) · [Checks](../../tests/python/test_silicon_n7_quad_strips.py)

Eight devices cost **$603.74 at 9.2102 ms/token** in the model. Against
[#414](n7_five_plane.md) that saves $58.25 (8.80%, using unrounded costs).
The die footprint grows from 81 to 87.6096 mm². One fewer DRAM wafer and bond
step more than pay for that area. The main risk is fitting the banks
and their vertical wiring at the proposed pitch.

## What changes inside a channel

Reuse the machine file from #414 verbatim. Despite its name, it specifies
only the interface, capacity and performance. The price book determines
the layer count. Both designs expose 30 channels at 62.5 GB/s, 400 MiB
per channel, 12,000 MiB total. The two controllers each serve 15 channels.
In the TP8 split each device holds its share of the FP8 weights and KV
at batch 32 and context 4,096, with no host spill. Compute is BF16.

Keep the 2 KiB × 1,280-row physical bank and 32-bank logical row from
[ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7). Its
[Fig. 3c](https://arxiv.org/pdf/2604.08044#page=3) describes grouping
aligned banks across dies. Here each channel goes from five layers of
32 banks to four layers of 40 banks, keeping all 160 banks. A layer has
five strips of eight banks. Combine the same strip across the four layers
into a 64 KiB logical row. The four strips for a logical row share one path.
There is no bandwidth credit for the other layers.

For a zero-based 4 KiB page `p`, use `divmod(p, 16)` to get the logical stripe and
page slot. As in #414, the stripe cycles through channels first, then
five groups, then the 1,280 row indices. The group now selects a strip.
`divmod(slot, 4)` selects the layer and the bank pair within the strip.
Each page stays on one layer. The last page (3,071,999) occupies banks
38–39 in strip 4 of layer 3, channel 29, row 1,279, counting from zero.

## Area and routing budget

[TechInsights, comparison before Fig. 3](https://www.techinsights.com/blog/memory/micron-1a-dram-technology)
reports 0.299 Gb/mm² for an 8 Gb Samsung non-EUV D1z DDR4 part. Using
the same nominal capacity convention, each bank needs
`(20/1024)/0.299 = 0.065322 mm²`. This is a planar die density proxy.
It supplies only an area estimate. The vertical interface is hypothetical.

Arrange channels five across by six down. With eight banks across by
five down in each channel, a plane spans 40 × 30 banks. To keep the die
square, use `3k × 4k` pitches per bank on a 3 µm grid. Reserve 1,024 sites
each for data, supply and return per eight-bank strip, following the
site-count test in #414. With the entire planar equivalent rounded up to
whole rows of pitches, the remaining sites per strip are

`8 × (3k) × (4k − ceil(bank area in µm² / (9 × 3k)))`.

* At k = 25 only 1,800 sites remain. The minimum budget is 3,072.
* At k = 26 the bank fits in 78 × 94 pitches. Ten more rows give
  6,240 sites per strip, leaving 3,168 after that reservation. These
  are grid locations, without any guarantee of routability.
* Each edge is `40 × 78 × 3 = 30 × 104 × 3 = 9,360 µm`. The 1,200
  bank equivalents occupy 78.3863 mm². The 9.2233 mm² balance includes
  rounding and must cover extra decoders, mini-TSV keep-outs, power
  delivery, redundancy and the vertical connections.

## How far the result carries

Hold process, packaging, test and yield parameters fixed. For each density
choose the smallest integer k meeting the site budget. Charge four DRAM
layers at each point. The final row uses the bank area from #394.

| Planar proxy | Effective Gb/mm² | k | Sites left per strip after banks | Cost for eight |
| --- | ---: | ---: | ---: | ---: |
| Samsung D1z DDR4 | 0.299 | 26 | 6,240 | $603.74 |
| SK hynix D1z DDR4 C-die | 0.296 | 26 | 6,240 | $603.74 |
| [Samsung D1z LPDDR5](n7_five_plane.md) | 16 / 61.20 | 27 | 3,240 | $649.49 |
| Micron D1z DDR4 | 0.247 | 28 | 4,704 | $698.18 |
| [ATLAS](../../silicon/n7-six-high.yaml) | 0.200 | 31 | 5,208 | $862.08 |

At k = 26 five pitch rows suffice for the 3,072 sites. The resulting
minimum is about 0.281033 Gb/mm², before extra routing margin. At k = 27 the
threshold falls to 0.260115 Gb/mm². Below that, the next integer layout
costs more than #414. The LPDDR5 control clears the minimum by only 168 sites.

The [cost equation](../../docs/design/silicon-cost.md) gives 655 sites
per wafer at k = 26. Each finished stack costs $73.25571, with $2.21241
for the substrate and bumps. The comparison with #414 fixes the DRAM wafer
at $3,275.23. If *only this design* needs a custom wafer at $4,099, it
still wins by less than a cent for eight devices. At $4,100 it loses.

## Two compute choices at the same cost

The repository’s grid search returns the first qualifying point in cost and
grid order. Two choices tie because the DRAM footprint sets the die area.
Each uses six 96-row arrays at 1.05 GHz. The last column reduces
BF16 peak, stack bandwidth and ring bandwidth together while keeping
the hardware cost fixed.

| Columns | Peak BF16 TFLOP/s | Logic area (mm²) | Power (W/device) | Nominal (ms) | At 90% (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 112 | 135.4752 | 77.8634 | 70.99 | 9.2102 | 10.0660 |
| 128 | 154.8288 | 84.0341 | 74.94 | 8.8958 | 9.7158 |

The wider arrays keep the step under 10 ms in that stress test but
leave only 3.5755 mm² for unmodeled logic. Feeding both BF16 edges alone
takes 2.8224 TB/s of the 3 TB/s SRAM path. Reducing just the stack rate
by 20% pushes both choices above 10.40 ms. The model inherits #414's
efficiencies and timing. Bank conflicts, address decoding, cooling and
the cross-die control path need physical validation.

## Reproduce from the repository root

```sh
uv run lamport check experiments/hackathon/ch8_n7_five_plane.yaml
uv run lamport size --model models/llama-3.1-70b \
  --machine experiments/hackathon/ch8_n7_five_plane.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine \
  --vary level.card.devices=2,4,8 \
  --vary peak.bf16=96.768e12,116.1216e12,135.4752e12,154.8288e12,174.1824e12 \
  --prices silicon/n7-quad-strips.yaml \
  -o experiments/hackathon/ch8_n7_quad_strips_sizing.json
uv run python experiments/hackathon/score.py chip \
  experiments/hackathon/ch8_n7_quad_strips_sizing.json silicon/n7-quad-strips.yaml
uv run pytest -q tests/python/test_silicon_n7_quad_strips.py
```

The test enumerates all 15 configurations, including the ones pruned
by inverse search. It independently prices the four-layer geometry,
checks both ends of every bank pair and repeats the 90% comparison.
