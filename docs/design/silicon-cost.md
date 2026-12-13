# Silicon cost model

`lamport size --prices FILE` accepts a **`silicon-v1`** file in place of a linear `prices-v1` file. "Cheapest" then means cheapest to build: die area turned into yielded die cost, plus memory, packaging and, optionally, lifetime energy. Designs that exceed the reticle or a power cap are excluded. It is for architects sizing a chip before tape-out, where costs are not linear in resources.

```sh
lamport size --model models/llama-3.1-70b --machine machines/fractile-like.yaml \
  --prices silicon/illustrative-n3.yaml --tpot-target-ms 20,10,5 \
  --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --vary tier.sram.capacity_bytes=128MB,256MB,512MB,1GB \
  --vary tier.stacked_dram.read_bytes_per_s=4TB/s,8TB/s,16TB/s,32TB/s,64TB/s \
  --vary peak.bf16=250e12,500e12,1000e12
```

```
TPOT <= 5.000 ms: cost 11,112.33
  machine: tier.sram.capacity_bytes 128MB (grid floor), tier.stacked_dram.read_bytes_per_s 8TB/s, peak.bf16 250e12 (grid floor)
  per device: die 190 mm2 at 82% yield = 102, memory 480, package 807; 229 W
  plan: tp4 dp1 pp2, TPOT 4.701 ms, bottleneck read:stack
  binding: tier.stacked_dram.read_bytes_per_s (at 4TB/s: TPOT 7.474 ms, saves 62.14)
  one step up: ... stacked_dram 16TB/s: TPOT 4.055 ms for +126.68; peak.bf16 500e12: TPOT 4.701 ms for +622.33
```

On this illustrative file, for this model and workload:
- Doubling stacked-DRAM bandwidth costs about 60 per device and cuts TPOT by a third.
- Doubling compute costs ten times as much and changes nothing.

The figures are illustrative; the shape of that trade-off is the kind of answer the model exists to give.

## The model, per device

| Part | Formula |
|---|---|
| Die area A | fixed + Σ SRAM bytes · mm²/byte + peak FLOPS (the file's format) · mm²/FLOPS + Σ off-die memory interface bandwidth · mm²/(B/s) + Σ link bandwidth (every topology level) · mm²/(B/s) |
| Chiplets (optional) | the logic area may be split into n ≤ `chiplets.max` dies of `A/n + overhead` each, plus an assembly cost per die. The cheapest n whose dies fit the reticle is used, so a small die stays whole and an oversize design becomes buildable |
| Dies per wafer | `π (d/2)² / a − π d / √(2a)` for each die of area a, d = wafer diameter − 2 × edge exclusion |
| Yield | negative binomial, `(1 + A · D0 / α)^−α` |
| Die cost | n × wafer price / (dies per wafer × yield), + n × assembly when split |
| Memory | Σ off-die tier capacity × price per byte (HBM, GDDR, LPDDR, DDR, stacked DRAM) |
| Packaging | fixed per device + per mm² of die |
| Power (full rate) | static + peak FLOPS × J/FLOP + Σ tier path bandwidth × 8 × J/bit + link bandwidth × 8 × J/bit |
| Energy (optional) | power × utilisation × years × price per kWh × PUE |

- Machine cost is device count × cost per device.
- Host memory, NVMe and remote stores are system costs and aren't counted.
- An off-die memory kind on the machine that the file doesn't price, or gives no interface area for, is refused rather than costed at zero.

**Design rules.** A machine whose die exceeds the reticle (even split into the most chiplets allowed), or whose power exceeds `cap_w`, is excluded. The search still plans it, because its TPOT is real and pruning may use it, but it can't be the answer. The output says how many planned machines broke a rule.

## Exactness

The cheapest-first search (`sizing.md`) stays exact:
- **Cost never falls along an axis.** Every resource adds area, memory or power, and die cost rises with area: fewer dies per wafer, and lower yield. With chiplets, the cost is the cheapest over the allowed splits, a minimum of rising functions, so it rises too. Expanding the heap from the smallest machine therefore visits machines in cost order.
- **A varied parameter must add cost.** The search refuses one that costs nothing in the file, the same rule as for price files.
- **Excluded machines don't distort the search.** They are only disqualified as answers; their TPOT still prunes smaller machines correctly.

`tests/python/test_silicon.py` checks the answer against exhaustive planning on a grid where the reticle rules out the fastest machines. It also checks the formulas, monotonicity and the strict loader.

## The file (`silicon-v1`)

Parsed strictly: unknown keys are refused, and every figure needs a `source` with a `ref` and a `confidence`. The confidence is one of `measured`, `vendor_doc`, `paper`, `vendor_claim`, `estimate` (analyst or press) or `assumed`. Rates are given as `<value>` per `per`, with machine-file units (`1MB`, `1TB/s`; FLOPS as a number). See `silicon/illustrative-n3.yaml` for every key.

**Ranges.** A figure published as a range is taken at its **midpoint**, and the range is recorded beside it: `value: 26000` with `range: [25000, 27000]`, in the figure's own units. The loader refuses a value that isn't the midpoint of its range, so no file can pick the end that favours its answer. A conservative bound on an `assumed` figure is not a range; say so in its `ref`.

## The illustrative file

`silicon/illustrative-n3.yaml` describes a 3 nm-class accelerator **for trying the model, not as a cost estimate for any chip**:

| Kind | Figures |
|---|---|
| Primary (`paper`) | HBM4 and LPDDR5 bump-map areas, HBM3, LPDDR5 and UCIe I/O energy per bit (Intel/AMD, arXiv 2510.06513) |
| Press or analyst estimates (`estimate`) | N3 wafer price, N5 defect density, N3E SRAM bitcell area, HBM3E and LPDDR5X prices, CoWoS cost |
| Assumed (`assumed`), derivation in each source | compute area per PFLOPS (from H100's die and peak), SRAM array efficiency, stacked-DRAM interface area and price, link area, static power, energy per FLOP, the yield clustering parameter, chiplet overhead and assembly cost |

The memory energies are I/O only. DRAM core energy is not included, which understates memory power.

No public figure was found for stacked-DRAM-on-logic cost or interface area. Those two drive the stacked-DRAM answers above, so they are the first figures to replace with your own.

## Limits

- **Chiplets are equal splits.** Logic is divided evenly, with one overhead and one assembly cost per chiplet; heterogeneous chiplets, such as separate I/O dies, aren't modelled. Die-to-die energy and latency aren't charged; the planner's machine file carries the chip's links.
- **Compute area is linear in peak FLOPS for one format.** Other formats ride on the same hardware.
- **No NRE.** Masks, IP licences and design cost are a fixed cost outside the per-unit model, and they don't change which machine is cheapest per unit.
- **Power is at full rate**, an envelope rather than an average. Utilisation applies only to the energy cost.
- **The figures are what you put in the file.** The model's structure is standard; the numbers in the illustrative file are mostly estimates and assumptions.
