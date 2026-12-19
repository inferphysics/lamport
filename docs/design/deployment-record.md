# Deployment record

`deployment-v1` describes a whole deployment in one file: every role, the machine each runs on, the plan its instances run, and the links between machines ([decision 0015](../decisions/0015-heterogeneous-deployments.md), #227). `lamport pd` writes it with `--deployment FILE`. The schema is [`schemas/deployment-v1.json`](../../schemas/deployment-v1.json), generated from `crates/lamport-core/src/deployment.rs`.

```sh
lamport pd --model models/llama-3.1-70b --machine machines/h100x8-nvlink.yaml \
  --decode-machine machines/sn40l-16.yaml --link-bytes-per-s 50GB/s \
  --workload workloads/azure-conv-2023.yaml --ttft-target-ms 500 --tpot-target-ms 30 \
  --deployment deployment.json
```

## Contents

| Field | Meaning |
|---|---|
| `kind` | `colocated` (one role), `disaggregated` (prefill and decode on one machine) or `paired` (on two machines) |
| `roles[]` | One pool of identical instances each: `name` (`colocated`, `prefill`, `decode`), `machine_path`, `instances`, `devices_per_instance`, `first_device`, `requests_per_s_per_instance`, `batch` (decode and colocated), and `plan`: the `plan-v1` IR every instance runs |
| `links[]` | `from` and `to` roles, what they carry (`kv`), `bytes_per_s` per device, `latency_s`, `source`: `given` (between machines, from `--link-bytes-per-s`) or `machine_topology` (the slowest level spanning one machine), `kv_conversion` (`from`, `to`) when the roles keep KV in different formats, and the hand-off: `overhead_s` (connector cost per request), `relayout` and `layerwise` |
| `targets` | Mean TTFT and TPOT targets the deployment was sized for |
| `prediction` | `requests_per_s` within the targets, and the `binding_role` whose capacity sets it |
| `workload`, `workload_sha256`, `lamport_version` | Provenance |

A role's machine name and SHA-256, calibration, formats, split and placement are in its plan's `provenance` and fields, unchanged from `plan-v1`. A deployment record adds only what a single plan can't say: how many instances, where they sit, and what crosses between roles.

## What is checked

Before it is written, the record is validated in Rust (`Deployment::validate`, `Deployment::check_devices`). The writer refuses:
- no roles, or two roles with one name;
- roles that don't fit the kind (`colocated` alone, or `prefill` and `decode`);
- a paired deployment on one machine, or a disaggregated one on two;
- roles that plan different models (config SHA-256);
- instances whose devices don't match their plan's split;
- roles that overlap on a machine or exceed its devices;
- a link to a missing role, or one with a non-positive bandwidth or a negative latency;
- prefill and decode roles without a KV link between them;
- a KV conversion that doesn't match the two roles' KV formats, or roles whose KV formats differ with no conversion on the link;
- a binding role that isn't one of the roles.

## What it doesn't record yet

- **Engine launch settings.** Launch files stay per engine and per machine (`pd --engine -o`). A role whose engine Lamport has no profile for gets a plan, not a launch file.
- **`afd`'s attention and FFN roles.** `afd` searches each half with its own cost model and keeps no plan IR per half; that comes next.
- **Tail targets.** `--tail` with `--deployment` is refused; the record holds the mean-target layout.
- **When pairing loses.** If `pd --decode-machine`'s verdict is to run each machine separately, nothing is written. Plan each machine with its own `lamport pd`.
