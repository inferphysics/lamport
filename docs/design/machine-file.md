# Machine file format and calibration storage

Version 3, 2026-12-05 (v2 plus the implementation details settled in v0.1: `device_count`, the structured `vendor_totals`, time suffixes, strict fields). A JSON Schema (`schemas/machine-v1.json`) is generated from this. `architecture.md` refers here and doesn't repeat the format.

## 1. Rules
- YAML, one machine per file, `schema: machine-v1`.
- **Units:**
  - The key names the base unit: `_bytes`, `_bytes_per_s`, `_ns`, `_flops_per_s`.
  - A value is either a plain number in that unit, or a string with an **exact** unit suffix:
    - binary units are powers of two: `KiB`, `MiB`, `GiB`, `TiB`;
    - decimal units are powers of ten: `kB`, `MB`, `GB`, `TB`, and `kB/s` … `TB/s` (plus `KiB/s` … `GiB/s`);
    - durations: `ns`, `us`, `ms`, `s`;
    - `_flops_per_s` values are plain numbers only (`638e12`).
  - Any other suffix is rejected, so nothing is guessed. Values must be finite and ≥ 0.
- **Strict parsing:** unknown fields, duplicate keys, YAML anchors/aliases and custom tags are rejected; input is capped at 1 MiB (`security.md`). A new field means a new schema version.
- Every number may carry a **source and confidence**: `measured`, `vendor_doc`, `vendor_claim`, `paper`, `assumed`. Reports show the weakest confidence that influenced a result.
- A machine = devices of one type + topology. Mixed-device machines are out of scope for v0.x.

## 2. Schema

**Access paths:**
- Each tier names the **path** it is read through.
- Tiers on the same path share its bandwidth; different paths are read in parallel.
- **Shared nodes** (host DRAM, a PCIe switch, a NIC) cap the total traffic of every device that uses them (`cost-model.md` §3).

**Per-device figures with a totals check:**
- Figures are **per device** (the unit in `topology[0]`).
- Vendors often publish per-card totals. These go in `vendor_totals`, and the validator checks that devices × figures reproduce them.

**d-Matrix Corsair** (figures per chiplet = per-card totals ÷ 8):
```yaml
schema: machine-v1
name: corsair-2card-bridged              # 2 cards bridged all-to-all (16 chiplets)
cost_kind: in_memory_compute             # layerwise | dataflow | in_memory_compute (cost-model.md §4)
device_count: 16                         # must equal the product of the topology counts
vendor_totals:                           # per card, from Hot Chips 2025
  per: card                              # `device`, a topology level, or `machine`
  tiers:                                 # keyed by tier name
    sram:  {capacity_bytes: 2GB,   read_bytes_per_s: 150TB/s}
    lpddr: {capacity_bytes: 256GB, read_bytes_per_s: 400GB/s}
  peak_flops_per_s: {mxint8: 2.4e15, mxint4: 9.6e15}
  source: {ref: "Hot Chips 2025 d-Matrix slides", confidence: vendor_doc}
device:                                  # one chiplet
  paths:
    - {id: local, read_bytes_per_s: 18.75TB/s, latency_ns: 10}
    - {id: lpddr_bus, read_bytes_per_s: 50GB/s, latency_ns: 120,
       source: {ref: "LLVM 2025 talk gives 25.6 GB/s per interface; check per-chiplet channel count", confidence: vendor_doc}}
  tiers:                                 # fastest first
    - name: sram
      kind: sram                         # sram | hbm | gddr | lpddr | ddr | host | nvme | remote_store
      path: local
      capacity_bytes: 250MB              # 2 GB per card / 8; some sources say 1.28 GB per card: run both
      page_bytes: 64
      min_move_bytes: 4KiB
      kv_page_tokens: null
      kv_formats: [bf16, fp8]
      uses: [weights, kv, scratch]
    - name: lpddr
      kind: lpddr
      path: lpddr_bus
      capacity_bytes: 32GB
      page_bytes: 4KiB
      kv_formats: [bf16, fp8]
      uses: [weights, kv]
  compute:
    peak_flops_per_s: {mxint8: 3.0e14, mxint4: 1.2e15}
    efficiency: {decode: 0.7, prefill: 0.8, attention: 0.6}   # defaults; calibration overrides
  weights_bound_to_compute: true
topology:                                # innermost first; counts multiply to the machine size (2 x 4 x 2 = 16)
  - {level: package, devices: 4, bytes_per_s: 128GB/s, hop_ns: 115,  shared: false}
  - {level: card,    devices: 2, bytes_per_s: 128GB/s, hop_ns: 115,  shared: false}
  - {level: bridge,  devices: 2, bytes_per_s: 64GB/s,  hop_ns: 650,  shared: true}    # DMX Bridge, all-to-all
shared_nodes: []
shared_stores: []
capabilities:                            # HAL describe() overrides
  hal_level: 0
  decode_from_host: false
  shape_buckets: null                    # e.g. [{batch: 8, seq: 4096}, ...]; cost model pads to these
  move_windows: null
vendor_rules:                            # baseline B1, each with its source
  - {rule: "tp inside card, pp across cards", source: "d-Matrix Aviator docs"}
```
**Switched vs mesh levels.** `bytes_per_s` is per device, per direction. On a switched fabric (NVLink with NVSwitch) every group inside the level gets it. On a point-to-point mesh (AMD Infinity Fabric), each pair of devices has its own link: set `link_bytes_per_s` to one link's bandwidth, and a group spanning `k` units of the level gets `min(bytes_per_s, (k − 1) · link_bytes_per_s)`. For 8×MI300X that is 64 GB/s for a TP-2 pair and 448 GB/s for TP-8:
```yaml
topology:
  - {level: xgmi, devices: 8, bytes_per_s: 448GB/s, link_bytes_per_s: 64GB/s, hop_ns: 2000}
```

The figures shown here are illustrative; the maintained files are in `machines/` with a source on every figure. There, the D2D (128 GB/s, 115 ns) and DMX Bridge (512 GB/s per bridge, 400 ns) figures come from the Hot Chips 2025 slides; the package-to-package link on a card is still `assumed`.

**GPU host** (shared nodes in use):
```yaml
cost_kind: layerwise
device:
  paths:
    - {id: hbm,  read_bytes_per_s: 3.35TB/s}
    - {id: pcie, read_bytes_per_s: 50GB/s, write_bytes_per_s: 50GB/s, duplex: full, latency_ns: 1000, via: [pcie_switch0, host_dram]}
  tiers:
    - {name: hbm,  kind: hbm,  path: hbm,  capacity_bytes: 80GB, uses: [weights, kv, scratch]}
    - {name: host, kind: host, path: pcie, capacity_bytes: 1TB,  uses: [weights, kv]}
    - {name: nvme, kind: nvme, path: pcie, capacity_bytes: 8TB,  uses: [kv], read_bytes_per_s: 12GB/s}
shared_nodes:                            # caps across all devices whose paths go through them
  - {id: pcie_switch0, bytes_per_s: 64GB/s, devices: [0, 1]}
  - {id: host_dram,    bytes_per_s: 300GB/s, devices: all}
```
A tier may cap its own bandwidth below its path's (NVMe above); the effective rate is the lower of the two.

GPU hosts: generated by `lamport describe --local`. It reads device properties, measures host and NVMe bandwidth, and reads the PCIe/NVLink topology. Generated files mark each value `measured`.

### Several models on one machine

`device.reconfig_ns` is the dataflow reconfiguration time between graphs. `device.multi_model` says how a device holds several models: `hot_tier` holds the active model's weights (and its KV), `store_tier` holds every model, and `source` says where the rule comes from. Both tiers must exist and differ. SN40L files set `{hot_tier: hbm, store_tier: ddr}` (arXiv 2405.07518v2). `lamport pd --mix` sizes a mix only on a machine that has it; `lamport plan --mix` likewise (`cost-model.md` s2). No shipped file sets `reconfig_ns`, because no source states it: the commands cost it as zero and say so, and `--reconfig-ms` tries a value, labelled assumed.

### Modelling common memory systems

The format describes tiers, the paths they are read over, and what is shared, not product names. Most designs map onto it without a new field.

| Design | How to write it |
|---|---|
| On-die SRAM (Groq-, Cerebras- or Corsair-style) | `kind: sram` tier on a `local` path at the aggregate SRAM bandwidth. Set `weights_bound_to_compute: true` if weights must sit where they are computed (in-memory compute) |
| DRAM stacked on the logic die (Fractile-like, Raptor-style 3D DRAM) | `kind: stacked_dram` on its own path, beside SRAM on another path. The two are read in parallel |
| HBM | `kind: hbm`; one path per device at the total stack bandwidth |
| LPDDR or DDR on the card | `kind: lpddr` or `ddr` on its own path |
| Memory behind CXL, attached to the accelerator (e.g. LPDDR5X expansion) | A `ddr` or `lpddr` tier on its own path, with the CXL link's bandwidth and latency. Put a CXL switch or pooled memory that several devices share in `shared_nodes`, and list it in the path's `via` |
| Host memory over PCIe or C2C | `kind: host` on a path `via` a shared `host_dram` node. `capabilities.decode_from_host` says whether decode may read KV from it in engine mode. Leave `weights` and `kv` out of `uses` if decode can't read from it at all |
| Chiplets, cards, boards, racks | One `topology` level each, innermost first, with link bandwidth and hop latency. The device is the innermost unit |

`lamport check` validates the result, and `lamport plan` shows which tier and path each layer is limited by, which is the quickest test that a description behaves as intended.

### Power

An optional `power` block gives the figures for energy per token (#232):
```yaml
power:
  device_idle_w: 105      # per device, powered with no work
  device_max_w: 700       # per device at full rate (board power limit, or measured)
  host_w: 4600            # the rest of the machine: CPUs, NICs, switches, fans
  source: {ref: "DGX H100 datasheet: 10.2 kW system max; ...", confidence: assumed}
```
- **The source is required.** Vendors rarely publish idle power, so say how each figure was got.
- **Machines with power figures include their host, so they compare fairly.** On the DGX files, `host_w` is the system maximum minus the GPUs' maximums. On SN40L, `device_max_w` is each RDU's share of the rack maximum, host included, and `host_w` is 0.
- **Idle power is assumed** at 15% of `device_max_w` in every shipped file, because no vendor publishes it. The figures are therefore marked `assumed`. Power figures don't count towards the file's weakest confidence; energy outputs carry their own.
- **What uses them:** a layout's draw is computed per instance:
  - prefill instances draw idle + (full − idle) × their load (an M/G/1 server is busy that share of the time);
  - decode and colocated instances draw full-rate watts, because they step continuously and each step reads the weights;
  - devices no instance uses draw idle watts, and the host draws its watts whenever the machine is on.

  Measured decode draw is often below the board limit, so the draw is an upper bound, and requests/s per kW a lower bound. `lamport pd` reports requests/s per kW and joules per output token for each layout, and `pd --decode-machine` for the paired layout and for the two machines run separately. `lamport plan` reports tokens/s per kW and joules per output token, with the plan's devices at full rate and the rest idle. A machine without a `power` block reports no energy.
- **Shipped with power figures:** `h100x8-nvlink`, `h200x8-nvlink`, `b200x8-nvlink`, `a100x8-nvlink`, `sn40l-8` and `sn40l-16`. Other machines need a published system figure that includes the host; contributions with sources are welcome.

## 3. Validation
- Schema check, then semantic checks:
  - tiers ordered by bandwidth;
  - devices × per-device figures reproduce `vendor_totals` within 1%;
  - every `via` names a defined shared node;
  - every tier's `path` is defined;
  - capacities > 0;
  - `uses` non-empty;
  - topology device counts multiply to the machine size;
  - power figures finite and not negative, idle no more than full rate.
- `lamport check machine.yaml` prints problems and the confidence summary.

## 4. Calibration storage
- **Layers, applied in order:** base machine file → calibration file → user overrides on the command line or in a config file.
- **Calibration file** `<name>.calib.yaml`:
  - fitted parameters with confidence intervals (`cost-model.md` §10: efficiencies, overheads, CPU per step, α/β, EP skew, path bandwidths, contention curves, restore `overlap`, speculative acceptance);
  - the data set hash;
  - the date;
  - engine and driver versions;
  - fit error per parameter.
- Results record the machine file hash, the calibration hash and the Lamport version (N13).
- **Sharing across instances:** all instances of the same machine type and engine version share one calibration. The controller merges per-instance measurements into it with damping (`cost-model.md` §10). Outlier instances are flagged rather than averaged in.

## 5. Vendor calibration kit
A list of measurements a vendor runs on their own hardware, privately, to fill `<name>.calib.yaml`. No compiler or HAL integration is needed.

| Measurement | Fits |
|---|---|
| Read bandwidth per tier and path, alone and concurrent | path bandwidths, contention |
| One transformer layer (dense and MoE) at a grid of batch × context, per number format | `eff_*`, `overhead_layer` |
| Full-model decode step at 3–5 batch sizes, and prefill at 3 chunk sizes | end-to-end check, `c0`, `c1` |
| Collective latency/bandwidth per topology level at 5 message sizes | α/β |
| Shape buckets compiled, and the padding behaviour | `shape_buckets` |
| Model switch time (if multi-model) | `reconfig_ns`, `multi_model` (which tier holds the active model), load rate |

- **Implemented (v0.1):**
  - `lamport calibrate kit MACHINE` prints the measurement template, with the machine's tiers and topology levels filled in.
  - `lamport calibrate fit MEASUREMENTS -o <name>.calib.yaml` fits it. Each value carries a 95% interval, and the file records the data hash.
  - `lamport plan --calibration <name>.calib.yaml` plans on the calibrated machine and records the calibration's hash in the plan.
  - Schemas: `schemas/calib-measurements-v1.json` and `schemas/calib-v1.json`.
  - Contention under concurrent copies, `conv_rate`, shape buckets and model-switch time are not fitted yet.
- The vendor keeps the calibration file private (A11).

## 6. Where files live
- **Public machine files:** `machines/` in the repo.
- **Private files** (vendor specs, customer calibrations): `~/.lamport/machines/` or a path given by the user. Lamport never uploads them; there is no telemetry (A11).
- **Precedence:** a private file with the same name overrides the public one, and the CLI prints which file was used.

### Starting a new file
A draft generated from this schema (`python/lamport/machine_draft.py`) lists every field once, in the order of section 2, with no figures:
- **Required fields** are empty keys. **Optional fields** are commented out; uncommenting a block uncomments all of it at the right indentation.
- **Sources:** every block that carries figures (paths, tiers, compute, topology levels, shared nodes and stores, vendor totals, power) has an empty `source: {ref, confidence}`, present whenever its block is, with the allowed confidence values. The machine's own top-level `source`, a default for unsourced figures, stays optional.
- **Lists** show one example item. **Maps** (`additionalProperties`: `peak_flops_per_s`, `vendor_totals.tiers`) show one commented example entry under the key `<name>`.
- **Comments** give the first sentence of the schema's description, then the allowed values, unit or kind, and the default. A device set reads `all or list of integers`. Comments are ASCII.

It is built from `machine.schema()` when it is written, so it follows the schema without edits. Tests check that:
- every schema field is in it;
- it still parses, with no duplicate keys, when every optional field is uncommented;
- every key of every shipped machine file appears in it at the same nesting;
- every block with figures has its source.

A draft fails `lamport check` until it is filled in.
- `lamport schema --draft [--name NAME]` prints it to stdout.
- `lamport vendor init DIR --name NAME` (no `--from`) writes it to the private workspace's `machines/NAME.yaml`.

## 7. Safety
- Files are loaded with a safe parser (no YAML tags), size-limited and schema-validated before use (`security.md`).

## Generated machine files (`lamport detect`)
On an NVIDIA host, `lamport detect -o FILE` writes a machine file from `nvidia-smi --query-gpu` (model, count, memory, PCIe link) and `nvidia-smi topo -m` (full NVLink, NVLink pairs, or PCIe only), plus datasheet figures from `python/lamport/gpu_specs.py`, matched by the exact name `nvidia-smi` reports. `--from GPUS TOPOLOGY` does the same from saved outputs of a remote host.

On an AMD Instinct host (no `nvidia-smi`, `amd-smi` present) it uses `amd-smi static --asic --bus --vram --json` and `amd-smi topology --json`; `--from` recognises their JSON. Every ROCm 6.x and 7.x output shape is accepted (bare list or `gpu_data` wrapper; legacy and current field names; both topology layouts). Direct xGMI links become a mesh level (`link_bytes_per_s`). Supported: MI300X, MI325X, MI350X, MI355X, MI210. Refused: MI300A (CPU and GPU share HBM; AMD's peer figures disagree), MI250X/MI250 (two GCDs per package with unequal in-package and external links), MI100 (two BF16 rates in AMD's documents), MI308X and HF variants (no public data sheet), partitioned GPUs (CPX mode) and SR-IOV guests without PCIe details. The AMD fixtures follow a real 8×MI300X capture; no other AMD output was available to test against.
- **Confidence:** memory capacity and link widths are `measured`; bandwidth and peak FLOPS are `vendor_doc` (dense; sparse datasheet figures halved per NVIDIA's footnote); latencies, achieved PCIe (80% of theoretical) and host DRAM bandwidth are `assumed` until `lamport calibrate`.
- **Files built without a host:** `tools/datasheet_machines.py` regenerates the shipped files that were built from datasheet figures and a hand-written GPU list (A100, H200, B200, H100 PCIe, L40S, MI325X, MI355X). It runs the same builder with `measured_on_host=False`, so their per-GPU and host memory are `assumed` with the given value in `ref`, and no figure is `measured`. A test fails if a shipped file drifts from the script.
- **Refusals, not guesses:** mixed GPU models, NVLink groups that aren't complete and equal, and GPUs without a primary-sourced datasheet entry are errors. `--gpu NAME` picks the entry when the reported name differs (e.g. a bare `NVIDIA H100`).

