# Guide for accelerator vendors

How to use Lamport on your own hardware, or on hardware you haven't built yet, without your data leaving your machines. Everything here runs on a laptop CPU and needs no access to the chip.

| You want to | Use | Section |
|---|---|---|
| Describe your chip | a machine file, checked by `lamport check` | [1](#1-describe-the-machine) |
| Know how a model would run, and why | `lamport plan` | [2](#2-plan-a-model) |
| Choose SRAM, DRAM, bandwidth and card count before tape-out | `lamport size`, with a price file | [3](#3-size-the-hardware) |
| Make the numbers match your silicon | `lamport calibrate` | [4](#4-calibrate-against-your-silicon) |
| Check a runtime against the HAL interface | `lamport hal-conformance` | [5](#5-optional-the-hal-interface) |
| Hand a plan to your compiler | `lamport plan --export` | [6](#6-hand-the-plan-to-your-toolchain) |
| Put it all in one document | `lamport report` | [7](#7-one-report) |

Read [the accuracy statement](accuracy.md) first. Lamport's search and placement are exact for the model, but absolute times are not calibrated until you do step 4.

## 0. Keep your data private

Lamport never uploads anything. It has no telemetry, and the planning commands open no network connection (`SECURITY.md`). The risk is a confidential file landing in a public repository, so keep your files in a **separate, private workspace**, never in a clone of this repository:

```sh
lamport vendor init ~/acme-lamport --name acme-x1 --from machines/fractile-like.yaml
```

```
acme-lamport/                 # private repository or directory
├── .lamport-private          # marks the workspace
├── README.md
├── machines/acme-x1.yaml     # your machine file (a renamed copy of --from, or a blank draft)
├── prices/acme-x1.yaml       # your price file (placeholders to replace)
├── calibration/              # kits, measurements, fitted calibrations
└── results/                  # plans, sizing runs, exports
```

The workspace has three guards:
- **Location.** `vendor init` refuses to create a workspace inside a clone of the public Lamport repository.
- **Outputs.** Every command warns when it reads files from a workspace and writes its output outside that workspace.
- **Commits.** `tools/hooks/pre-commit` refuses commits that add files from a workspace. Install it in any clone of the public repository: `cp tools/hooks/pre-commit .git/hooks/`.

Install Lamport from a release wheel (`pip install lamport-<version>-...whl`) and pass the workspace paths on the command line. Models can be the configs shipped in `models/`, or any Hugging Face `config.json`. Every output records the SHA-256 of the files it used, so results stay traceable without copying the files.

## 1. Describe the machine

A machine file gives, per device:
- memory tiers, with their capacity and the path each is read over;
- path bandwidth and latency;
- peak compute per number format, and the efficiency reached;
- the topology levels (chiplet, card, node), with link bandwidth and hop latency.

Every figure carries a source and a confidence level (`assumed`, `vendor_claim`, `paper`, `vendor_doc`, `measured`). The format is in [machine-file.md](design/machine-file.md). There are two ways to start:
- **From the closest example** (`--from`). `machines/` has examples for Corsair, SN40L and a stacked-DRAM design (`fractile-like.yaml`, all figures assumed). `vendor init --from` copies one and renames it; replace every figure, and remove the tiers and blocks your chip doesn't have.
- **From a blank draft** (no `--from`). `vendor init` then writes a draft generated from the machine schema:
  - every field once, with required ones empty and optional ones commented out;
  - an empty `source` (`ref`, `confidence`) on every block that carries figures;
  - each field's allowed values, unit and default;
  - no figures.

  It fails `lamport check` until you fill it in, so nothing from another chip can stay in it unnoticed. Use this when no example is close.

`lamport schema --draft --name acme-x1` prints the same draft to stdout, for example for a machine file with public, sourced figures to contribute to this repository's `machines/`.

```sh
lamport check machines/acme-x1.yaml
# machines/acme-x1.yaml: ok (sha256 02339b486613, weakest source: assumed)
```

The check rejects unknown fields and out-of-range values, and reports the weakest source behind your figures.

## 2. Plan a model

```sh
lamport plan --model models/llama-3.1-70b --machine machines/acme-x1.yaml \
  --concurrency 16 --context 4096 --weights fp8 --kv fp8 -o results/acme-x1.plan.json
```

The plan gives:
- the best split (tensor, pipeline, data and expert parallelism), found by an exact search;
- where each layer's weights, experts and KV cache live across your tiers, placed by an exact MILP;
- the predicted TPOT, and the slowest stage's time broken down by cause;
- the gap to a proven lower bound, and other splits within 10%, reported as ties.

## 3. Size the hardware

**Sweep one parameter** to see where the bottleneck moves:

```sh
lamport size --model models/llama-3.1-70b --machine machines/acme-x1.yaml \
  --concurrency 16 --context 4096 --weights fp8 --kv fp8 \
  --vary tier.stacked_dram.read_bytes_per_s=4TB/s,8TB/s,16TB/s,32TB/s
```

**Find the cheapest machine** that meets your latency targets. Write a price file in your own units. Lamport doesn't know your costs, and the file never leaves your directory:

```yaml
# prices/acme-x1.yaml
schema: prices-v1
currency: relative            # or USD
per_device:
  price: 100
  source: {ref: "die, package and board share", confidence: assumed}
prices:
  tier.sram.capacity_bytes:           {price: 400, per: 1GB,   source: {ref: "...", confidence: assumed}}
  tier.stacked_dram.capacity_bytes:   {price: 20,  per: 1GB,   source: {ref: "...", confidence: assumed}}
  tier.stacked_dram.read_bytes_per_s: {price: 5,   per: 1TB/s, source: {ref: "...", confidence: assumed}}
```

```sh
lamport size --model models/llama-3.1-70b --machine machines/acme-x1.yaml --prices prices/acme-x1.yaml \
  --tpot-target-ms 5,3 --ttft-target-ms 500 --prompt 4096 --concurrency 16 --context 4096 \
  --weights fp8 --kv fp8 \
  --vary tier.sram.capacity_bytes=128MB,256MB,512MB \
  --vary tier.stacked_dram.capacity_bytes=16GB,32GB,64GB \
  --vary tier.stacked_dram.read_bytes_per_s=4TB/s,8TB/s,16TB/s,32TB/s \
  --vary level.node.devices=1,2,4 -o results/acme-x1-sizing.json
```

On this example's assumed figures, the 108-machine grid needs 25 planner runs:

```
TPOT <= 5.000 ms: cost 3,324.80
  machine: tier.sram.capacity_bytes 128MB (grid floor), tier.stacked_dram.capacity_bytes 32GB,
           tier.stacked_dram.read_bytes_per_s 8TB/s, level.node.devices 1 (grid floor)
  plan: tp4 dp1 pp1, TPOT 3.968 ms, TTFT 282.0 ms, bottleneck read:host_link
  binding: tier.stacked_dram.capacity_bytes (at 16GB: TPOT 75.621 ms, saves 1,280.00);
           tier.stacked_dram.read_bytes_per_s (at 4TB/s: TPOT 6.403 ms, saves 80.00)
  one step up: ... tier.stacked_dram.read_bytes_per_s 16TB/s: TPOT 2.736 ms for +160.00 ...
```

How to read it:
- **The answer is the cheapest machine on the grid**, exactly. The search is checked against brute force ([sizing.md](design/sizing.md)).
- **Binding** resources are the ones where one step cheaper misses the target. Halving the stacked DRAM pushes weights to host memory and TPOT to 76 ms. Halving its bandwidth gives 6.4 ms.
- **Grid floor** means the parameter is at its smallest value. Extend the grid down to look for a cheaper machine.
- **The bottleneck here is a tie between two paths.** The placement keeps 0.4% of each layer's weights in host memory, so the host link streams them while the stacked DRAM streams the rest, and both finish together. That is the placement MILP using every path you described. If your chip can't read from host memory during decode, leave `weights` and `kv` out of the host tier's `uses` list, and the placement won't put either there.

## 4. Calibrate against your silicon

On hardware, or on an RTL or cycle-accurate simulator:

```sh
lamport calibrate kit machines/acme-x1.yaml -o calibration/acme-x1.kit.yaml
# run the listed measurements, fill in the file, then:
lamport calibrate fit calibration/acme-x1.kit.yaml -o calibration/acme-x1.calib.yaml
lamport plan ... --calibration calibration/acme-x1.calib.yaml
```

The kit asks for:
- read bandwidth per tier;
- one layer at a grid of batch sizes and contexts;
- full decode steps at three to five batch sizes;
- point-to-point transfers per topology level.

`fit` estimates bandwidths, efficiencies, per-layer and per-step overheads, and link latency and bandwidth, each with a 95% interval. Plans made with `--calibration` record the calibration's hash. `lamport size --calibration` sizes on the calibrated model: measured bandwidths carry over to what-if machines as a fraction of nominal, and prices stay on the nominal figures. `--bracket` repeats the search at both ends of the calibration's 95% intervals, which shows whether the answer depends on measurement uncertainty. `--confidence 0.95` gives the cheapest machine that meets the target with that confidence over the fitted values, the premium it costs, and whether it is certified as the cheapest on the grid; `--floors` gives the least of each resource any design needs, between grid values too; `--frontier --bracket` lists every cost/TPOT trade-off on the grid and flags the ones that measurement uncertainty could overturn ([sizing.md](design/sizing.md)). Keep all of these files private, like the machine file.

## 5. Optional: the HAL interface

If you want Lamport to drive your runtime (reserve memory, place, move, time), implement the interface in [hal.md](hal.md). Levels:
- **L0:** describe the machine;
- **L1:** reserve, place, copy and events.

Check it with the conformance suite. `--remote` runs your backend in its own process, behind a token-authenticated local socket, so a crash or a bug in it can't take Lamport down:

```sh
lamport hal-conformance acme_hal:fixture            # in process
lamport hal-conformance acme_hal:fixture --remote   # isolated
# the reference backend: lamport hal-conformance lamport.hal.sim:fixture -> "conforms to HAL L1"
```

None of this is needed for planning or sizing.

## 6. Hand the plan to your toolchain

```sh
lamport plan ... --export results/acme-x1.export.json
```

The vendor-neutral export (`schemas/plan-export-v1.json`) carries:
- the split;
- the stage boundaries;
- per-layer-group memory budgets per tier;
- the expert placement.

[export-translation-notes.md](design/export-translation-notes.md) maps it onto the controls Corsair and SN40L document. No vendor yet documents a control for per-tier memory budgets, so budgets are advisory until your compiler exposes one.

## 7. One report

```sh
lamport report results/acme-x1.plan.json --sizing results/acme-x1-sizing.json \
  --calibration calibration/acme-x1.calib.yaml --machine machines/acme-x1.yaml \
  --title "ACME X1: Llama-3.1-70B" -o results/acme-x1-report.md
```

The report is one Markdown file with these sections:
- the recommended deployment and where its time goes;
- the placement of every layer group;
- the cheapest hardware per target, with the binding resources;
- the fitted calibration with 95% intervals, or a plain "uncalibrated" notice;
- every machine-file figure with its source, weakest first;
- the SHA-256 of every input.

It recomputes nothing, and it warns when the inputs don't belong together, for example a calibration the plan didn't use. It is written into your workspace, like everything else.

## Working with us

For a structured study with us on your design, see [pilot engagements](pilot.md). Questions, missing machine-file features and bugs go in [GitHub issues](https://github.com/inferphysics/lamport/issues), but never with confidential figures. For work that involves your private data, open an issue asking for a private contact, and we'll arrange an NDA first.
