# Pilot engagements for accelerator vendors

A fixed-scope study, run with an accelerator team on their own machine description, and on their silicon or simulator if they have one. This page describes the scope. Terms are agreed per engagement.

## What you get

| Deliverable | From |
|---|---|
| A machine file for your design, every figure sourced, checked by `lamport check` | [vendor guide §1](vendor-guide.md#1-describe-the-machine) |
| A calibration against your silicon, RTL or cycle-accurate simulator, with 95% intervals on every fitted value, and the prediction error before and after | [§4](vendor-guide.md#4-calibrate-against-your-silicon), [accuracy](accuracy.md) |
| For the models and workloads you choose: the best split, the placement of weights, experts and KV across your memory tiers, and comparison with your current rules | `lamport plan` |
| Inverse sizing: the cheapest configuration meeting your latency targets under your cost model, with the resources that bind and the cost/latency frontier | `lamport size`, [sizing](design/sizing.md) |
| Optionally, a HAL conformance run for your runtime, and a plan export in your toolchain's terms | [§5](vendor-guide.md#5-optional-the-hal-interface), [§6](vendor-guide.md#6-hand-the-plan-to-your-toolchain) |
| One report with every assumption, its source and the hash of every input | `lamport report` |

## How it runs

- **Duration:** six to eight weeks, at a fixed scope.
- **Where:** on your machines. Your files live in a private workspace (`lamport vendor init`). Nothing is uploaded, and the planning tools open no network connection ([SECURITY.md](../SECURITY.md)).
- **Confidentiality:** a mutual NDA before any of your data is shared. Your machine file, prices, measurements and results stay yours and never enter the public repository.
- **Your effort:**
  - a technical contact;
  - the figures you can share for the machine file;
  - the calibration measurements (`lamport calibrate kit` lists them), or access to someone who can run them.

## Success criteria, agreed at the start

1. **Calibration:** after calibration, the predicted decode step time is within an agreed error of your measurements on held-out configurations.
2. **Ranking:** for pairs of configurations predicted more than 20% apart, the predicted order matches the measured order.
3. **Sizing:** the inverse-sizing answer for a known configuration of yours reproduces it, or the report explains the difference.

What the study can and can't conclude is stated in the report. Results that don't meet a criterion are reported, not dropped.

## Status

Lamport has not yet completed a vendor pilot. The [accuracy statement](accuracy.md) lists what has and hasn't been validated.

## Contact

Open an issue on [GitHub](https://github.com/inferphysics/lamport/issues) asking for a private contact. Don't include confidential details in the issue.
