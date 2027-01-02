# Deployment record

`deployment-v2` describes a whole deployment in one file:
- every role, and the pool of machines it runs on;
- the plan its instances run;
- the links between machines.

It comes from decisions [0015](../decisions/0015-heterogeneous-deployments.md) and [0018](../decisions/0018-heterogeneous-graph.md) (#227, #281). `lamport pd` writes it with `--deployment FILE`. The schema is [`schemas/deployment-v2.json`](../../schemas/deployment-v2.json), generated from `crates/lamport-core/src/deployment.rs`.

**v1 records.** Lamport still reads `deployment-v1` records (frozen schema: [`schemas/deployment-v1.json`](../../schemas/deployment-v1.json)). It converts each to v2, with one pool of one machine per machine file, named after the file.

```sh
lamport pd --model models/llama-3.1-70b --machine machines/h100x8-nvlink.yaml \
  --decode-machine machines/sn40l-16.yaml --link-bytes-per-s 50GB/s \
  --workload workloads/azure-conv-2023.yaml --ttft-target-ms 500 --tpot-target-ms 30 \
  --deployment deployment.json
```

## Contents

| Field | Meaning |
|---|---|
| `kind` | `colocated` (one role), `disaggregated` (prefill and decode on one machine), `paired` (on two machines), `afd` (attention and FFN, on one machine or two) or `graph` (any colocated, prefill and decode roles on any pools, from `pd --deployment-graph`; decision 0018) |
| `pools[]` | Machines of one machine file: `id`, `machine_path`, `machine_sha256`, `count` (how many machines), and optionally `prices` (the price file), `machine_cost` and `currency` (one machine's cost from it), and `available` (how many can be had; `count` may not exceed it) |
| `cost` | When every pool is priced: `currency`, `total` (sum of `count × machine_cost`) and `per_request_per_s`. A price file says what its prices mean (purchase, rental or a relative figure); Lamport only adds them up, so the record has no cost per hour or per token |
| `roles[]` | One set of identical instances each: `name` (the role's id, unique; links and the prediction refer to it), `kind` (`colocated`, `prefill`, `decode`, `attention` or `ffn`; records without it read it from `name`; #284), `machine_path`, `pool` (the pool's id), `machine` (the first machine of the pool it uses, from 0), `per_machine` (instances on each machine; by default as many as fit), `instances`, `devices_per_instance`, `first_device` (on each of its machines), `requests_per_s_per_instance`, `batch` (decode and colocated), `plan` (the `plan-v1` IR every instance runs), `launch` (per engine, the `engine-launch-v1` settings that run it; absent for a plan-only role) and `prefill_tokens_per_s` (prefill roles: one chunk over its predicted time) |
| `links[]` | `id`, `from` and `to` roles, what they carry (`kv`), `bytes_per_s` per device (a hand-off moves over `min(p, d)` devices at this rate), `capacity_bytes_per_s` (the whole link, shared by every hand-off; #283), `latency_s`, `source`: `given` (between machines, from `--link-bytes-per-s`) or `machine_topology` (the slowest level spanning one machine), `kv_conversion` (`from`, `to`) when the roles keep KV in different formats, and the hand-off: `overhead_s` (connector cost per request), `relayout` and `layerwise`; `fabric` when several role-to-role links run over one physical link, whose `capacity_bytes_per_s` their traffic shares |
| `targets` | Mean TTFT and TPOT targets the deployment was sized for (every kind but `afd`) |
| `prediction` | `requests_per_s` within the targets, the `binding_role` whose capacity sets it, and `binding_link` when a link's capacity sets it instead. An `afd` record sizes one batch instead: its `concurrency`, `context_tokens` and `tpot_s`, with no request rate |
| `workload`, `workload_sha256`, `lamport_version` | Provenance |

A role's machine name and SHA-256, calibration, formats, split and placement are in its plan's `provenance` and fields, unchanged from `plan-v1`. A deployment record adds only what a single plan can't say: how many machines, how many instances, where they sit, and what crosses between roles.

**Where instances sit.** A role's instances fill machines in order. Starting at machine `machine` of its pool, each machine holds `per_machine` instances from `first_device` on, then the next machine takes over. For example, with 8-device machines and 2-device instances, 7 instances from device 0 fill machine 0 (4 instances) and then machine 1 (3 instances). A layout repeated on every machine, such as prefill and decode within each copy, sets `per_machine` on both roles and starts decode after prefill's devices.

**Several machines of a type.** `lamport pd --decode-machine ... --target-rps R --prices A --decode-prices B --deployment FILE` writes the cheapest layout at rate `R`. That is either the paired mix or one machine type alone. Its pools hold the machine copies it buys, each with its price, and the record has the total cost. `--available N` and `--decode-available N` cap how many copies of each machine a mix may buy, and are recorded on the pools (decision 0018, step 5). The record is plan-only: launches for machine copies aren't written yet, so `--engine` is refused.

## What is checked

Before it is written, the record is validated in Rust (`Deployment::validate`, `Deployment::check_devices`). The writer refuses:
- no roles, or two roles with one name;
- a role without a kind, or roles whose kinds don't fit the deployment's (`colocated` alone; `prefill` and `decode`; `attention` and `ffn`; for `graph`, any of `colocated`, `prefill` and `decode`);
- a record other than `afd` without its workload, targets, request rate, or each role's rate; an `afd` record without its concurrency, context and step time;
- a paired deployment on one machine, or a disaggregated one on two;
- roles that plan different models (config SHA-256);
- instances whose devices don't match their plan's split;
- no pools, two pools with one id, a pool with no machines, or one using more machines than are `available`;
- a priced pool without a finite cost and a currency; a deployment cost when not every pool is priced, in another currency, or that isn't the sum of its pools (or the rate);
- a role that names a missing pool, a pool of another machine file, or a machine its pool doesn't have;
- instances that don't fit a machine, a role that needs more machines than its pool has, or roles that overlap on any machine of a pool;
- a link to a missing role, or one with a non-positive bandwidth or capacity, or a negative latency;
- links without distinct ids (records without ids get `{from}-{to}`), or a binding link that isn't one of them;
- prefill and decode roles without a KV link between them, or a prefill role with no KV link to a decode role; attention and FFN roles without an activations link each way;
- links over one `fabric` that don't all give the same capacity;
- a KV conversion that doesn't match the two roles' KV formats, or roles whose KV formats differ with no conversion on the link;
- a binding role that isn't one of the roles;
- a launch keyed by another engine, for another role, starting at another device, or whose replicas don't cover exactly the role's devices: on its one machine, or for a role on several machines (`instances` above `per_machine`), on each machine, with the role filling them (a whole number of `per_machine`).

## Launch settings

`lamport pd --engine vllm --deployment FILE` puts each role's launch settings in the record. With `--decode-machine`, `--engine` names what runs the prefill machine and `--decode-engine` what runs the decode machine. Lamport has no way to tell from a machine file which engines run on it, so it doesn't guess. A role with no engine given is **plan-only**: its plan, instances and devices are recorded, with no launch, and `lamport pd` says so.

With `--deployment-graph`, `--engine` names what runs every pool, and a pool's `engines` in the graph file override it (#321). A launch describes one machine, so a role on several machines runs the same launch on each and fills them: it can have more instances than the solve needs, never fewer. Its prediction stays the solve's rate.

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
- **Cluster details the record doesn't hold:** given as flags. `--image ROLE=IMAGE`, `--node-selector ROLE=KEY=VALUE` (to put each role on its machine type) and `--gpu-resource ROLE=NAME`. Without the flag, a vLLM role takes its machine's [serving profile](serving-profile.md)'s device resource (`nvidia.com/gpu` when the machine has none) and its KV connector; plan-only roles get a placeholder.
- **`peakPrefillThroughput`** is Lamport's prediction for one prefill instance. llm-d measures the same quantity (`chunk / median TTFT`); re-measure it with llm-d's calibration recipe.
- **Refused, with the reason:**
  - colocated records (one `lamport serve`);
  - launches the engine can't realise;
  - instances wider than one node of their machine (multi-node workers aren't exported yet);
  - records whose KV format changes between roles (NIXL ships the KV as it is).
- **Fidelity:** tests check that every field written is one the pinned upstream example uses (`tests/fixtures/orchestrators/`), and that the router's plugins and scheduling profiles match llm-d's.

## What it doesn't record yet

- **Tail targets.** `--tail` with `--deployment` is refused; the record holds the mean-target layout.
- **When pairing loses.** If `pd --decode-machine`'s verdict is to run each machine separately, nothing is written. Plan each machine with its own `lamport pd`.

## Attention-FFN records

`lamport afd ... --deployment FILE` writes the recommended AFD layout when the verdict is to disaggregate (#284). It has:
- an `attention` role of `r` instances and an `ffn` role of one instance, each with its half's plan;
- an `activations` link each way, at the machine's slowest topology level (one machine) or as given (`--ffn-machine`, `--link-bytes-per-s`);
- the batch it was sized for.

AFD sizes one batch at one context, so the record has no workload, targets or request rate. `lamport export` refuses it: Dynamo and llm-d deploy prefill and decode workers only.
