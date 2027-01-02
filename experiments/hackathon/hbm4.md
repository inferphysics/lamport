# Can one logic die feed the whole batch?

**The memory format changes the answer.** The [price file](../../silicon/n7-hbm4.yaml)
gives USD 2,742.17 at 9.449 ms/token on one 7 nm logic die with four HBM4
stacks. An all-resident replay leaves only 708.35 MiB after the planner's
reserve. Keeping just the input table in BF16 would consume 1,002 MiB extra.

This is a sizing estimate for Challenge 8. It does not establish a supplier
price, achievable clock, floorplan, thermal design or serving result.

## Reproduce

Use the checkout root. The first command regenerates the [grid](ch8_n7_hbm4_sizing.json).

```sh
lamport size --model models/llama-3.1-70b --machine machines/h100-host.yaml \
  --prices silicon/n7-hbm4.yaml --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine \
  --vary tier.hbm.capacity_bytes=96GiB \
  --vary tier.hbm.read_bytes_per_s=11980.8GB/s \
  --vary peak.bf16=550.5024e12,688.128e12,825.7536e12 \
  -o experiments/hackathon/ch8_n7_hbm4_sizing.json
python experiments/hackathon/score.py chip experiments/hackathon/ch8_n7_hbm4_sizing.json silicon/n7-hbm4.yaml
python -m pytest -q tests/python/test_silicon_n7_hbm4.py
```

The template supplies a single device, zero peer traffic, 16-token KV pages,
600 ns memory startup and the uncalibrated efficiencies. The grid replaces
the BF16 peak, HBM capacity and bandwidth. It makes no prediction for an H100.
Use FP8 storage with explicit BF16 compute as in #176.

## How many stacks?

[Samsung](https://news.samsung.com/global/samsung-ships-industry-first-commercial-hbm4-with-ultimate-performance-for-ai-computing)
gives 11.7 Gb/s per pin and up to 13 Gb/s. Use 11.7 for the design.
Each 2,048-bit stack supplies 2,995.2 decimal GB/s. Three larger 36 GiB
stacks would have ample space but take 11.233 ms at the same compute peak.
Even the 13 Gb/s ceiling on all three gives 10.231 ms. Four smaller stacks
provide more pins. They also put the design close to its capacity limit.

The [HBM4 addressing walkthrough](https://humbleowl39.github.io/DV_SKOOL/hbm4_jedec_dd/02_addressing_bank_groups/)
summarizes Table 4 of an April 2025 JESD270-4 draft. For an independent
cross-check, the [Ramulator 2 refresh table](https://github.com/CMU-SAFARI/ramulator2/blob/7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da/python/ramulator/dram/hbm4.py#L176-L183)
for JESD270-4A pairs 24,576 Mbit dies at eight high with 6,144 Mbit per
channel. On that eight-high stack of 24 Gb dies, count
32 channels, two pseudochannels, two stack IDs and 16 banks. Three valid
high row prefixes give 12,288 logical rows. A row holds 32 columns of 32 B.

```text
32 × 2 × 2 × 16 × 12,288 × 1,024 B = 25,769,803,776 B per stack
4 stacks × 24 GiB × 0.9             = 92,771,293,593.6 B budget
70,553,706,496 − 8,192 + 32 × 4,096 × 80 × 2 × 8 × 128 = 92,028,534,784 B
```

The last line reproduces the step inventory. It excludes the final norm
vector and assumes a byte per weight and KV element. Entering `96GB`
would allow only 86.4 billion bytes and fails an all-HBM fit. Use `96GiB`.

At this revision engine search places 1,050,673,152 B of input embeddings
on the host. The [test](../../tests/python/test_silicon_n7_hbm4.py)
constructs a separate all-HBM plan for **every** grid point, caps the
template's FP8 and FP16 peaks at the purchased BF16 rate, and gets the
same times with zero host and NVMe bytes. Runtime storage for scales,
workspace or higher precision tensors can exhaust the remaining space.

## Logic and package

Use three clusters per stack. Each gets 998.4 GB/s, close to the
[ATLAS](https://arxiv.org/pdf/2604.08044#page=7) 1 TB/s per core. Keep
the fixed costs of 12 clusters including their private buffers. Replace
the 3D controller and compute array charges. At 1.05 GHz one dense
128 by 128 array supplies 34.4064 BF16 TFLOP/s, counting two operations
per MAC. This uses [TPUv4i](https://markgottscho.com/cv/papers/2021_NJouppi_ISCA.pdf)
for array density and clock. Getting enough data to two arrays per
cluster is an open engineering question.

| Arrays per stack | Total arrays | BF16 TFLOP/s | ms/token |
| ---: | ---: | ---: | ---: |
| 4 | 16 | 550.5024 | 13.643 |
| 5 | 20 | 688.1280 | 11.127 |
| 6 | 24 | 825.7536 | 9.449 |

Size one package for the largest option. The two smaller options retain
its idle allowance and package rates. Both fail latency regardless of price.
Recompute package charges for a new winning geometry.

* Logic area is 382.44 fixed + 263.28 matrix + 146.29 interface = 792.01 mm².
  A 26 by 30.462 mm outline fits within one exposure field.
* Four [12.8 by 11 mm footprints](https://securities.miraeasset.com/bbs/download/2145269.pdf?attachmentId=2145269#page=2)
  add 563.2 mm². Two per side span 25.6 mm along the 26 mm edge.
  The area model allows a 27 by 55.21 mm interposer. This requires stitching,
  within [TSMC's CoWoS-S size envelope](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/cowos.htm).
  This rectangle check omits keep-outs, PHY escape and power delivery.
* At full rate the book charges 363.63 W, including I/O at 0.9 pJ/bit.
  Doubling idle power and replacing that term with a hypothetical 5 pJ/bit
  inclusive of the arrays gives 865.51 W against the 1 kW envelope.

### Recurring cost in USD

The silicon-interposer route follows #252. Use Feng and Ma,
[Chiplet Actuary, DAC 2022, Eq. 4](https://arxiv.org/pdf/2203.12268#page=3),
their [parameters](https://github.com/Yinxiao-Feng/chiplet-actuary/blob/42dd5deeec2b2f2daf13b1f3ac6042df2d4e3b62/parameter.ini)
and [chip-last equations](https://github.com/Yinxiao-Feng/chiplet-actuary/blob/42dd5deeec2b2f2daf13b1f3ac6042df2d4e3b62/chiplet_actuary/package.py#L169-L214).
Also apply [AccelStack's 0.97 wafer yield](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
to the interposer. Each stack arrives assembled and incurs one attachment.

1. Top area is 1,355.209 mm². Multiply by 1.1 for a 1,490.730 mm²
   interposer. The 55 nm wafer gives 27.254 gross sites with a 5 mm edge
   exclusion and a 0.2 mm scribe. Interposer yield is 42.14%.
2. Charge USD 1,937 per wafer, 0.005/mm² for C4, 0.01/mm² for microbumps
   on **all five** components and 0.005/mm² on four times the interposer
   area for substrate. Scale for five 95% bonds and a 99% final attachment.
   Interposer, substrate and bumps together cost 291.07.
3. Before attachment, logic costs 302.57 and HBM costs 1,575.05. Add
   573.44 in lost good parts using the yield of the bonds alone. Split
   the package cost by area and attribute each part's scrap to that part.
   Round up to 602.00 fixed and 0.3315/mm² of logic. The test reconstructs
   the entire bill before this rounding and bounds the difference.

[Silicon Analysts](https://siliconanalysts.com/data/hbm-pricing) lists
15.28 per GB for HBM4 based on a 36 GB stack. Charge every decimal GB,
including the 7.37% difference between advertised units and addressable
bytes. The effective charge is 393.76 per 24 GiB stack. The biggest price
risk is applying a per-GB estimate from a 12-high stack to the eight-high
part. Charging the full 550 per stack instead raises the total to **3,558**
including additional bonding loss. To reprice, add the change in memory
cost divided by `0.95**5 * 0.99` to the unrounded 2,742.13.
These estimates omit host hardware, board, cooling, NRE and electricity.

## Rate sensitivity

Hold the hardware bill fixed. At 90% memory rate and 95% compute the
resident replay takes 9.890 ms. At 85% memory alone it misses at 10.055 ms.
At 90% compute alone it misses at 10.381 ms. Run in the repo test environment.

```python
from runpy import run_path

case = run_path("tests/python/test_silicon_n7_hbm4.py")
run, bw, peak = case["_resident"], case["BANDWIDTH"], 24 * case["ARRAY"]
for memory, compute in [(1, 1), (0.90, 1), (0.90, 0.95), (0.85, 1), (1, 0.90)]:
    step = run(96 * 2**30, bw * memory, peak * compute)
    assert step["feasible"] and step["realisable_engine"]
    print(memory, compute, round(step["tpot"] * 1000, 3))
for speed in (11.7, 13):
    step = run(108 * 2**30, 3 * 256e9 * speed, peak)
    assert step["feasible"]
    print("3 stacks", speed, round(step["tpot"] * 1000, 3))
```
