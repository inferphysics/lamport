# One 7 nm logic die with four HBM4 stacks on a fan-out RDL interposer (CoWoS-R)

This Challenge 8 entry builds directly on merged `#252` (`lyjlcbhtq`: ATLAS
`73.12 mm²` full-chip residual and Chiplet Actuary / AccelStack package
equations), `#266` (`a88132100`: single-die `4 × 24 GiB` HBM4 architecture and
JESD270-4A addressing), and `#268` (`Miniswarm`: 23-array `471.719 mm²` N7 die
using the `73.12 mm²` residual).

Every logic-die and power figure from `#268` is kept unchanged (`0 of 20`
assumed). Two sourced changes cut recurring system cost from **USD 2,402** to
**USD 1,900** at the exact same **9.81 ms/token** TPOT:

| Item | `#268` (CoWoS-S, decimal GB) | This file (`n7-hbm4-cowos-r.yaml`) |
|---|---|---|
| Logic die (`23 × 34.4064 TFLOP/s` BF16) | `471.719 mm²`, USD 126.47 | `471.719 mm²`, USD 126.47 (unchanged) |
| HBM4 memory (`4 × 24 GiB = 96 GiB`) | `15.28 / 1GB` → USD 1,575.05 | `15.28 / 1GiB` → USD 1,466.88 |
| Interposer technology | Silicon interposer (`[CoWoS]`/`SI`) | Fan-out organic RDL (`[FO]`, CoWoS-R class) |
| Interposer area / yield (`Y1`) | `1,138.411 mm²`, `50.80%` | `1,241.902 mm²`, `55.17%` |
| Attachment yield (`Y2 × Y3`) | `0.95^5 × 0.99 = 76.60%` | `0.98^5 × 0.99 = 89.49%` |
| `packaging.per_device` | USD 579.49 | USD 237.55 |
| `packaging.per_mm2` | USD 0.2567 | USD 0.1474 |
| Total cost (TPOT `9.81 ms`) | **USD 2,402** (`0` assumed) | **USD 1,900** (`0` assumed) |

This is a sizing estimate for Challenge 8. It does not establish a supplier
quote, achievable clock, floorplan, thermal design, or serving result.

## Why these two changes

1. **Fan-out organic RDL interposer (TSMC CoWoS-R class, Chiplet Actuary / AccelStack `[FO]`).**
   Monolithic silicon interposers (`CoWoS-S`) are the single largest non-DRAM
   cost driver in `#268` (`USD 700.58`, of which `USD 480.60` is KGD scrap at
   `0.95^5 × 0.99`). Global Unichip Corp. (GUC) publicly taped out an HBM4
   controller and PHY IP supporting up to **12 Gbps** on **TSMC CoWoS-R**
   ([TechPowerUp coverage of GUC's CoWoS-R HBM4 tape-out](https://www.techpowerup.com/333671/guc-announces-tape-out-of-the-worlds-first-hbn4-ip-on-tsmc-n3p);
   [GUC 12 Gbps HBM4 demo press release](https://www.guc-asic.com/en/news/PressReleases/PR_20260423)),
   above the `11.7 Gbps` per-pin rate used here. Evaluating Feng & Ma's
   published fan-out RDL interposer model (`Chiplet Actuary`, DAC 2022, Eq. 4
   and `class FO` in `chiplet_actuary/package.py`) with AccelStack's `[FO]`
   `wafer_yield = 0.97` raises chip-attachment yield from `0.95` to `0.98` per
   die (`Y2 × Y3 = 89.49%`), lowers the interposer carrier wafer cost from
   `USD 1,937` to `USD 1,200`, and cuts total packaging + KGD scrap from
   `USD 700.58` to **`USD 307.01`** (a `USD 393.57` saving).

2. **Consistent JEDEC binary GiB memory pricing (`per: 1GiB`).**
   As verified from JEDEC `JESD270-4A` and Ramulator 2 in `#266`, each 24 Gb
   HBM4 DRAM die holds `24 × 2^30 bits = 3 GiB`, so an 8-high stack is `24 GiB`
   and a 12-high "36 GB" stack is **`36 GiB`** (`38.6547` decimal GB).
   Silicon Analysts quotes `USD 550` for a 12-high 36 GiB stack
   (`550 / 36 = USD 15.2778/GiB`, rounded up to `USD 15.28 / 1GiB`). Pricing
   `96 GiB` at `USD 15.28 / 1GB` (decimal) double-counts the `1.07374×`
   binary/decimal factor (`USD 393.76` per 8-high stack instead of
   `8/12 × 550 = USD 366.67`). Switching to `per: 1GiB` follows the same
   JEDEC binary DRAM unit convention merged in `silicon/n7-gddr6.yaml` (`#260`)
   and prices `4 × 24 GiB` at `USD 1,466.88` (`USD 366.72` per 8-high stack).

## Reproduce

```sh
lamport size --model models/llama-3.1-70b --machine machines/h100-host.yaml \
  --prices silicon/n7-hbm4-cowos-r.yaml --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine \
  --vary tier.hbm.capacity_bytes=96GiB \
  --vary tier.hbm.read_bytes_per_s=11980.8GB/s \
  --vary peak.bf16=756.9408e12,791.3472e12,825.7536e12 \
  -o experiments/hackathon/ch8_n7_hbm4_cowos_r_sizing.json
python experiments/hackathon/score.py chip experiments/hackathon/ch8_n7_hbm4_cowos_r_sizing.json silicon/n7-hbm4-cowos-r.yaml
python -m pytest -q tests/python/test_silicon_n7_hbm4_cowos_r.py
```

The grid sweeps 22, 23, and 24 dense TPUv4i-class `128 × 128` BF16 arrays
(`34.4064 TFLOP/s` each at `1.05 GHz`). 22 arrays take `10.211 ms` and miss;
23 arrays hit **`9.814 ms`** at **USD 1,900** (`1,900.43` rounded, `1,900.39`
exact).

## Package bill and sensitivities

For the `471.719 mm²` logic die (`73.120` fixed + `252.313` compute +
`146.286` HBM4 interface) and four `12.8 × 11 mm` HBM4 footprints (`563.200 mm²`):

- Top area: `1,034.919 mm²`; RDL interposer (`× 1.2`): `1,241.902 mm²`
  (`34.4102` gross sites on a 300 mm wafer with `5 mm` edge exclusion and
  `0.2 mm` scribe; `Y1 = (1 + 0.0005 × 1241.902 / 3)^-3 × 0.97 = 55.17%`).
- Yield-adjusted RDL interposer (`USD 83.22`), organic substrate (`USD 25.09`),
  and microbumps (`USD 11.56`) total **`USD 119.87`** (`USD 0.115829/mm²` of
  top area).
- Logic die cost: **`USD 126.47`** (`113.84` gross DPW, `65.98%` yield).
- HBM4 memory cost: **`USD 1,466.88`** (`96 GiB × USD 15.28/GiB`).
- KGD scrap at `Y2 × Y3 = 0.98^5 × 0.99 = 89.49%` (`11.75%` scrap rate):
  `USD 172.31` (HBM4) + `USD 14.86` (logic) = **`USD 187.16`**.
- Unrounded total: **`USD 1,900.39`**; rounded-up file rates (`per_device =
  237.55`, `per_mm2 = 0.1474`) give **`USD 1,900.43`**.

Sensitivities (holding the CoWoS-R package and 23-array die fixed):

- **Decimal `1GB` HBM4 pricing (`USD 1,575.05`, matching `#266`/`#268`):**
  **USD 2,021** (`USD 381` below `#268`'s `USD 2,402`).
- **Flat `USD 550` per 8-high stack (`USD 2,200` memory):** **USD 2,720**.
- **Per-cluster NoC + control (`+123.24 mm²` → `area.fixed = 196.36 mm²`):**
  recomputing the same `[FO]` model gives **USD 1,987** (or **USD 2,108** with
  decimal `1GB` pricing).
