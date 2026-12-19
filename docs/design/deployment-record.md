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
| `roles[]` | One pool of identical instances each: `name` (`colocated`, `prefill`, `decode`), `machine_path`, `instances`, `devices_per_instance`, `first_device`, `requests_per_s_per_instance`, `batch` (decode and colocated), `plan` (the `plan-v1` IR every instance runs), `launch` (per engine, the `engine-launch-v1` settings that run it; absent for a plan-only role) and `prefill_tokens_per_s` (prefill roles: one chunk over its predicted time) |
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
- a binding role that isn't one of the roles;
- a launch keyed by another engine, for another role, starting at another device, or whose replicas don't cover exactly the role's devices.

## Launch settings

`lamport pd --engine vllm --deployment FILE` puts each role's launch settings in the record. With `--decode-machine`, `--engine` names what runs the prefill machine and `--decode-engine` what runs the decode machine. Lamport has no way to tell from a machine file which engines run on it, so it doesn't guess. A role with no engine given is **plan-only**: its plan, instances and devices are recorded, with no launch, and `lamport pd` says so.

## Exporting to orchestrators

`lamport export FILE --to dynamo|llm-d --model ID -o OUT` writes the files an orchestrator deploys (#235, decision 0015: Lamport plans, others run traffic):

| `--to` | Writes | Follows |
|---|---|---|
| `dynamo` | one `DynamoGraphDeployment` (`nvidia.com/v1beta1`): a frontend, and prefill and decode workers running `python3 -m dynamo.vllm --disaggregation-mode ROLE` with the role's vLLM arguments | Dynamo v1.8.0, `examples/backends/vllm/deploy/disagg.yaml` |
| `llm-d` | `disaggregatedset.yaml` (`DisaggregatedSet`: prefill and decode roles, decode behind the routing sidecar) and `router-values.yaml` (the router's Helm values: P/D scheduling profiles, `peakPrefillThroughput` from `prefill_tokens_per_s`) | llm-d v1.1.0, `guides/pd-disaggregation` |

```sh
lamport export deployment.json --to dynamo --model meta-llama/Llama-3.1-70B-Instruct \
  -o dgd.yaml --node-selector prefill=nvidia.com/gpu.product=NVIDIA-H100-80GB-HBM3
```

- **Workers:** each role with a vLLM launch becomes `replicas` pods of `devices_per_replica` accelerators, running exactly the launch's arguments.
- **Plan-only roles:** they become pods with the plan's replicas and accelerators, an image placeholder, no command, and a `lamport.inferphysics.dev/plan-only` annotation saying why. The operator supplies the worker; for example, a non-GPU decode machine's own serving stack.
- **Cluster details the record doesn't hold:** given as flags. `--image ROLE=IMAGE`, `--node-selector ROLE=KEY=VALUE` (to put each role on its machine type) and `--gpu-resource ROLE=NAME` (default `nvidia.com/gpu`; a placeholder for plan-only roles).
- **`peakPrefillThroughput`** is Lamport's prediction for one prefill instance. llm-d measures the same quantity (`chunk / median TTFT`); re-measure it with llm-d's calibration recipe.
- **Refused, with the reason:**
  - colocated records (one `lamport serve`);
  - launches the engine can't realise;
  - instances wider than one node of their machine (multi-node workers aren't exported yet);
  - records whose KV format changes between roles (NIXL ships the KV as it is).
- **Fidelity:** tests check that every field written is one the pinned upstream example uses (`tests/fixtures/orchestrators/`), and that the router's plugins and scheduling profiles match llm-d's.

## What it doesn't record yet

- **`afd`'s attention and FFN roles.** `afd` searches each half with its own cost model and keeps no plan IR per half; that comes next.
- **Tail targets.** `--tail` with `--deployment` is refused; the record holds the mean-target layout.
- **When pairing loses.** If `pd --decode-machine`'s verdict is to run each machine separately, nothing is written. Plan each machine with its own `lamport pd`.
