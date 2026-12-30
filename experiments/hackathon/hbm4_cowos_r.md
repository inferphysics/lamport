# One 7 nm logic die with four HBM4 stacks on a fan-out RDL interposer (CoWoS-R)

This Challenge 8 entry builds directly on merged `#252` (`lyjlcbhtq`: ATLAS
`73.12 mm²` full-chip residual and Chiplet Actuary / AccelStack package
equations), `#266` (`a88132100`: single-die `4 × 24 GiB` HBM4 architecture and
JESD270-4A addressing), merged `#268` (`Miniswarm`: 23-array N7 die using the
`73.12 mm²` residual), and `#290` (`Miniswarm`: Silicon Analysts cost-guide
`USD 500 / 36 GiB` HBM4 factory-gate audit, ruled accepted by the maintainer on
22 December 2026).

Three sourced improvements over merged `#268` (`USD 2,402`) and `#290`
(`USD 1,751`) cut recurring system cost to **USD 1,726** (`0 of 15` assumed) at
the exact same **9.81 ms/token** compute-bound TPOT:

| Item | `#268` (CoWoS-S) | `#290` (CoWoS-R, 11.7 Gbps) | This file (`n7-hbm4-cowos-r.yaml`) |
|---|---|---|---|
| HBM4 speed & PHY density | `11.98 TB/s` @ `12.21 mm²/(TB/s)` | `11.98 TB/s` @ `12.21 mm²/(TB/s)` | `10.55 TB/s` (`10.3 Gbps`) @ `10.0 mm²/(TB/s)` |
| Logic die (`23 × 34.4064 TFLOP/s` BF16) | `471.719 mm²`, USD 126.47 | `471.719 mm²`, USD 126.47 | `430.905 mm²`, USD 110.23 |
| HBM4 memory (`4 × 24 GiB = 96 GiB`) | `15.28 / 1GB` → USD 1,575.05 | `13.89 / 1GiB` → USD 1,333.44 | `13.89 / 1GiB` → USD 1,333.44 |
| Interposer technology | Silicon (`[CoWoS]`/`SI`) | Fan-out RDL (`[FO]`, CoWoS-R) | Fan-out RDL (`[FO]`, CoWoS-R) |
| Interposer area / yield (`Y1`) | `1,138.411 mm²`, `50.80%` | `1,241.902 mm²`, `55.17%` | `1,192.926 mm²`, `56.30%` |
| Attachment yield (`Y2 × Y3`) | `0.95^5 × 0.99 = 76.60%` | `0.98^5 × 0.99 = 89.49%` | `0.98^5 × 0.99 = 89.49%` |
| `packaging.per_device` | USD 579.49 | USD 221.87 | USD 220.58 |
| `packaging.per_mm2` | USD 0.2567 | USD 0.1474 | USD 0.1436 |
| Total cost (TPOT `9.81 ms`) | **USD 2,402** (`0` assumed) | **USD 1,751** (`0` assumed) | **USD 1,726** (`0` assumed) |

This is a sizing estimate for Challenge 8. It does not establish a supplier
quote, achievable clock, floorplan, thermal design, or serving result.

## Why these changes

1. **Fan-out organic RDL interposer (TSMC CoWoS-R class, Chiplet Actuary / AccelStack `[FO]`).**
   Global Unichip Corp. (GUC) publicly taped out an HBM4 controller and PHY IP
   supporting up to **12 Gbps** on **TSMC CoWoS-R**
   ([TechPowerUp coverage of GUC's CoWoS-R HBM4 tape-out](https://www.techpowerup.com/333671/guc-announces-tape-out-of-the-worlds-first-hbn4-ip-on-tsmc-n3p);
   [GUC 12 Gbps HBM4 demo press release](https://www.guc-asic.com/en/news/PressReleases/PR_20260423)),
   comfortably above the `10.3 Gbps` per-pin rate used here. Evaluating Feng &
   Ma's published fan-out RDL interposer model (`Chiplet Actuary`, DAC 2022,
   Eq. 4 and `class FO`) with AccelStack's `[FO]` `wafer_yield = 0.97` raises
   bonding yield from `0.95` to `0.98` per die (`Y2 × Y3 = 89.49%`) and lowers
   the carrier wafer from `USD 1,937` to `USD 1,200`.

2. **Consistent JEDEC binary GiB memory pricing at the maintainer-ruled `USD 13.89 / 1GiB`.**
   Per JEDEC `JESD270-4A` (Ramulator 2, cited in `#266`), each 24 Gb die is
   `3 GiB`, so a 12-high stack is `36 GiB` and an 8-high stack is `24 GiB`
   (matching `per: 1GiB` merged in `silicon/n7-gddr6.yaml`). Following
   `@Miniswarm`'s source audit and the maintainer's 22 December 2026 ruling on
   `#290`, we use the Silicon Analysts cost guide FAQ print of `USD 500` per
   `36 GiB` 12-high stack (`500 / 36 = 13.8889`, rounded up to **`USD 13.89 / 1GiB`**,
   total `USD 1,333.44` for `96 GiB`), noting that the same guide's memory table
   also prints `USD 500` against a 48 GB stack (a different capacity, not used).

3. **Right-sized HBM4 operating speed (`10.3 Gbps`, `10.5472 TB/s`) and JEDEC 8 GT/s interface area (`10.0 mm²/(TB/s)`).**
   At `23` BF16 arrays (`791.3472 TFLOP/s`), the workload is compute-bound at
   `9.814 ms/token` for any HBM bandwidth at or above `10.50 TB/s`; running the
   four HBM4 stacks at `11.7 Gbps` (`11.9808 TB/s`) buys zero latency reduction
   while charging `146.29 mm²` of interface area (`12.21 mm²/(TB/s)` from 6.4 GT/s).
   Running the four stacks at **`10.3 Gbps/pin`** (`2.6368 TB/s` per stack,
   **`10.5472 TB/s`** aggregate — comfortably below Samsung's mass-produced
   `11.7 Gbps`, Micron's `11+ Gbps`, and GUC's `12 Gbps` CoWoS-R PHY rating) and
   using the JEDEC `JESD270-4A` 8 GT/s interface area of **`10.0 mm²/(TB/s)`**
   from Das Sharma et al. p. 6 (`8 × 2.5 = 20 mm²` per stack / `2 TB/s`, the
   exact `10 mm²/(TB/s)` figure already merged in `silicon/n3-sourced.yaml`)
   still allocates **`26.37 mm²` per stack interface** (32% above the `20 mm²`
   bump footprint) and shrinks the logic die from `471.719 mm²` to
   **`430.905 mm²`**, cutting logic die + CoWoS-R package + scrap by `USD 25.18`.

## Reproduce

```sh
lamport size --model models/llama-3.1-70b --machine machines/h100-host.yaml \
  --prices silicon/n7-hbm4-cowos-r.yaml --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine \
  --vary tier.hbm.capacity_bytes=96GiB \
  --vary tier.hbm.read_bytes_per_s=10547.2GB/s \
  --vary peak.bf16=756.9408e12,791.3472e12,825.7536e12 \
  -o experiments/hackathon/ch8_n7_hbm4_cowos_r_sizing.json
python experiments/hackathon/score.py chip experiments/hackathon/ch8_n7_hbm4_cowos_r_sizing.json silicon/n7-hbm4-cowos-r.yaml
python -m pytest -q tests/python/test_silicon_n7_hbm4_cowos_r.py
```

The grid sweeps 22, 23, and 24 dense TPUv4i-class `128 × 128` BF16 arrays
(`34.4064 TFLOP/s` each at `1.05 GHz`). 22 arrays take `10.211 ms` and miss;
23 arrays hit **`9.814 ms`** at **USD 1,726** (`1,726.13` rounded, `1,726.12`
exact).

## Package bill and sensitivities

For the `430.905 mm²` logic die (`73.120` fixed + `252.313` compute +
`105.472` HBM4 interface) and four `12.8 × 11 mm` HBM4 footprints (`563.200 mm²`):

- Top area: `994.105 mm²`; RDL interposer (`× 1.2`): `1,192.926 mm²`
  (`36.1894` gross sites on a 300 mm wafer with `5 mm` edge exclusion and
  `0.2 mm` scribe; `Y1 = (1 + 0.0005 × 1192.926 / 3)^-3 × 0.97 = 56.30%`).
- Yield-adjusted RDL interposer (`USD 77.65`), organic substrate (`USD 24.10`),
  and microbumps (`USD 11.11`) total **`USD 112.86`** (`USD 0.113532/mm²` of
  top area).
- Logic die cost: **`USD 110.23`** (`126.08` gross DPW, `68.35%` yield).
- HBM4 memory cost: **`USD 1,333.44`** (`96 GiB × USD 13.89/GiB`).
- KGD scrap at `Y2 × Y3 = 0.98^5 × 0.99 = 89.49%` (`11.75%` scrap rate):
  `USD 156.63` (HBM4) + `USD 12.95` (logic) = **`USD 169.58`**.
- Unrounded total: **`USD 1,726.12`**; rounded-up file rates (`per_device =
  220.58`, `per_mm2 = 0.1436`) give **`USD 1,726.13`**.

Sensitivities (holding CoWoS-R `[FO]`, 23-array compute, and `USD 13.89/GiB` fixed):

- **Retaining `#266`/`#268`'s `12.21 mm²/(TB/s)` at `10.3 Gbps` (`454.2 mm²` die):** **USD 1,740**.
- **Retaining `#266`/`#268`'s `12.21 mm²/(TB/s)` at `11.7 Gbps` (`471.7 mm²` die, `#290` point):** **USD 1,751**.
- **Decimal `1GB` HBM4 pricing (`13.89 / 1GB`):** **USD 1,836**.
- **Per-cluster NoC + control (`+123.24 mm²` → `area.fixed = 196.36 mm²`):** **USD 1,806**.
