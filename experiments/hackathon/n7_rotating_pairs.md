# Three DRAM layers with a rotating page pair

[Machine](ch8_n7_five_plane.yaml) · [Costs](../../silicon/n7-rotating-pairs.yaml) · [Sizing run](ch8_n7_rotating_pairs_sizing.json) · [Checks](../../tests/python/test_silicon_n7_rotating_pairs.py)

The model prices eight devices at **$545.53** for **9.2102 ms/token**
with no host spill. Against the [four-layer proposal](https://github.com/inferphysics/lamport/pull/433),
the estimate saves $58.21 (9.64%) using unrounded totals. The cost includes a
52% higher price per DRAM wafer. One fewer wafer and bond, and 725 sites per
wafer instead of 655, offset the premium. The main uncertainty is how much
density survives a change from LPDDR5X to many small banks with vertical I/O.

## The last page makes the layers balance

Keep [the logical interface from #414](n7_five_plane.md) fixed. Each device
has 30 channels of 400 MiB, each served by a shared 62.5 GB/s path. The
machine filename reflects its original five-layer implementation. The
silicon file specifies a different physical layout under that interface.

Use the 1,280 rows of 2 KiB per physical bank from
[ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7).
Pair adjacent banks so a 4 KiB page stays on a single die. Each channel
needs 80 pairs, or five groups of 16. Three equal dies cannot share 16
pages evenly. Start each group with five aligned pairs per layer. Give
its last page to **one** layer and rotate that choice. This extends the
cross-die grouping in [Fig. 3c](https://arxiv.org/pdf/2604.08044#page=3).
The asymmetry and the extra address decoding are design proposals.

Here is the full round trip. Pages and all coordinates start at zero.
A pair numbered `p` uses banks `2*p` and `2*p+1` in that channel on that die.

```python
def locate(page):
    stripe, slot = divmod(page, 16)
    height, channel = divmod(stripe, 30)
    row, group = divmod(height, 5)
    if slot < 15:
        layer, pair = slot % 3, 5 * group + slot // 3
    else:
        layer, pair = (group + channel) % 3, 25 + group // 3
    return channel, layer, pair, row


def recover(channel, layer, pair, row):
    if pair < 25:
        group, col = divmod(pair, 5)
        slot = 3 * col + layer
    else:
        group = 3 * (pair - 25) + (layer - channel) % 3
        if group == 5:
            return None
        slot = 15
    return ((row * 5 + group) * 30 + channel) * 16 + slot


for page in range(12000 * 256):
    assert recover(*locate(page)) == page
assert locate(3_071_999) == (29, 0, 26, 1279)
```

Each layer exposes 27, 27 and 26 pairs in some order over each run of
three channels. It addresses 1,600 banks out of 1,620. The 10 unused
pairs per die cost area and provide no capacity or yield credit. With
1,024,000 pages per layer the total is 12,000 MiB. The sizing coefficient
is `1600 * 1280 * 2048 / 79.3881` bytes/mm².

## Shortest square in this tile family

Follow #414's 3 µm pitch and 1,024 data sites plus equal counts for supply
and return. This is a site budget. It does not establish routability.
Give each of the five aligned groups its own band and reserve a sixth band
for the extra pairs. All six share the one channel bus. Two controllers
still carry 15 channels each.

[TechInsights](https://www.techinsights.com/blog/samsung-k4k6e165ye-d1b-16gb-lpddr5x-process-analysis)
reports 446.67 Mb/mm² on a Samsung 16 Gb D1b LPDDR5X die. Under the same
nominal capacity convention each bank needs `20 / 446.67` mm² before
routing. Tile six channels across and five down. For a side of `30k` pitches
each channel has `5k` columns and `6k` rows.

- At `k = 99`, place six banks across at 82 columns each in a 495-column
  channel. Round the height up to `ceil(20e6 / (446.67 * 9 * 82)) = 61`.
  Stack nine rows of banks and six seven-row bands. They take
  `9*61 + 6*7 = 591` of the 594 rows. Even ignoring the last three columns,
  a band has `492*7 = 3444` sites for 3,072.
- The resulting side is 8.91 mm. At `k = 98` the entire square is
  77.7924 mm², already below the 77.8634 mm² logic estimate. At `k = 99`,
  only 1.5247 mm² remains for additional logic. More decoding area,
  refresh, conflicts, vertical skew and cooling all need physical checks.

## Price and density move together

[Samsung](https://news.samsung.com/global/samsung-electronics-begins-mass-production-of-industrys-thinnest-lpddr5x-dram-packages-for-on-device-ai)
describes 12 nm-class LPDDR5X. For a sensitivity interval use the 14 nm
and 10 nm parameters in [AccelStack](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
The midpoint is $4,988 and both nodes give 0.08 defects/cm².
These are process proxies. Neither section supplies an independent
wafer yield, so keep the 0.975 estimate used in #414 and vary it below.

Using the [repository equation](../../docs/design/silicon-cost.md), keep
the rest of the bill fixed, including the $9,500 logic wafer and 95% bond
yield. Minimum density leaves just enough whole rows for the six bands.
Each price covers all eight devices.

| k | Minimum Mb/mm² | $3,984 wafer | $4,988 | $5,992 |
| ---: | ---: | ---: | ---: | ---: |
| 99 | 444.27 | $499.59 | $545.53 | $591.47 |
| 100 | 431.83 | $509.13 | $556.17 | $603.22 |
| 102 | 414.98 | $528.29 | $577.53 | $626.78 |
| 104 | 397.54 | $548.42 | $599.99 | $651.55 |
| 105 | 387.01 | $558.78 | $611.54 | $664.30 |

The chosen footprint can lose only about 0.54% of the proxy density.
A 10% loss needs `k = 104`. At the upper wafer price that case costs
$47.80 more than #433. At `k = 99` and the midpoint price, reducing just
wafer yield to 87.84% or bond yield to 91.75% also loses to #433. The
next basis point in each case wins. All three layers use the repository's
shared DRAM yield model.

## Compute and bandwidth

Only three of the 15 grid points meet the target. All use TP8 and six
96-row arrays per device at 1.05 GHz. Wider arrays now grow the die and
increase the bill. The stress column reduces peak compute, stack and
ring bandwidth by 10% together while keeping hardware cost fixed.

| Columns | BF16 TFLOP/s | Price | TPOT (ms) | Stress (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 112 | 135.4752 | $545.53 | 9.2102 | 10.0660 |
| 128 | 154.8288 | $575.95 | 8.8958 | 9.7158 |
| 144 | 174.1824 | $617.94 | 8.8883 | 9.7074 |

The 144-column point is a numerical control. Feeding both BF16 edges
would take more than the 3 TB/s SRAM path. With only stack bandwidth
reduced to 85% the selected point reaches 9.9642 ms. At 80% it misses
the target. No additional bandwidth follows from stacking.

## Reproduce from the repository root

```sh
uv run lamport check experiments/hackathon/ch8_n7_five_plane.yaml
uv run lamport size --model models/llama-3.1-70b \
  --machine experiments/hackathon/ch8_n7_five_plane.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine \
  --vary level.card.devices=2,4,8 \
  --vary peak.bf16=96.768e12,116.1216e12,135.4752e12,154.8288e12,174.1824e12 \
  --prices silicon/n7-rotating-pairs.yaml \
  -o experiments/hackathon/ch8_n7_rotating_pairs_sizing.json
uv run python experiments/hackathon/score.py chip \
  experiments/hackathon/ch8_n7_rotating_pairs_sizing.json silicon/n7-rotating-pairs.yaml
uv run pytest -q tests/python/test_silicon_n7_rotating_pairs.py
```
