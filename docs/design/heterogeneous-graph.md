# Heterogeneous deployments as a graph (proposed)

**Status: draft for design review. Nothing here is implemented.** Line references are to `main` at `0ec6a79`.

Lamport already plans deployments that mix machines. It can put prefill on one machine and decode on another (`pd --decode-machine`), and attention and the FFN on two machines (`afd --ffn-machine`). It can also keep several models resident on one machine (`pd --mix`). [Decision 0015](../decisions/0015-heterogeneous-deployments.md) set the rules for these:
- roles name their machine;
- the link between machines is explicit;
- calibration is per machine;
- a mixed layout is compared with each machine on its own.

Each of these features is a special case with its own data structure, though. This document proposes one representation that covers them all and scales past two machine types. It then proposes seven migration steps, each of which ships on its own.

## What limits us today

| Limit | Where |
|---|---|
| A deployment has exactly one `colocated` role, or exactly `prefill` and `decode`. | `RoleName` is a closed enum (`crates/lamport-core/src/deployment.rs:46-53`). `validate` checks the role set against the kind (`:277-286`). |
| Every role plans the same model, so a draft model or a separate encoder can't be a role. | `deployment.rs:287-295` |
| A link carries only KV, and only between the roles `prefill` and `decode`. It has no identity, so two flows can't share it. | `Carries` has one variant (`deployment.rs:90-93`); `Link` (`:107-132`) |
| A link delays a request but never limits throughput. A paired layout's rate is `min(n_p·r_p, n_d·r_d)`, whatever the KV bytes per second. | `HeteroSizer.paired` (`python/lamport/disagg.py:797-806`), `transfer_s` (`:249`) |
| No transfer is charged against a NIC or a shared node. | `docs/design/afd.md:62`; `transfer_s` |
| Machines are told apart by file SHA-256. Two machines of one SKU are indistinguishable, and copy counts are worked out separately in sizing. | `check_devices` (`deployment.rs:409`); `_copies` and `size_mix` (`disagg.py:1254`, `:1283`) |
| Heterogeneous search is a Cartesian product over the two machines' instance sizes. | `HeteroSizer.run` (`disagg.py:833-837`); `size_mix` (`:1288-1300`) |
| AFD has its own enumeration and produces no deployment record. | `docs/design/afd.md` |
| Prices live outside the record. Only machine parameters are priced; links aren't. | `sizing.machine_cost` (`python/lamport/sizing.py:481`) |
| The simulator knows three instance kinds and treats a link as a delay callback. | `python/lamport/simulate.py:228-229` |

## The representation: three layers

Each layer holds one kind of data. Attributes, capacities and topology are kept apart, as Kubernetes dynamic resource allocation does.

1. **Resources: what exists.**
   - A *machine* stays a `machine-v1` file, unchanged.
   - A *pool* is a number of machines of one SKU, with an optional price and an optional limit on how many are available.
   - A *fabric link* is a named edge between pools. It has bandwidth, hop latency and whether it is shared, the same fields as `TopologyLevel`. It also says which NIC path or shared node it uses up.
2. **Phases: what has to run.**
   - A *unit* is something that can be placed. It has an id, a kind (`colocated`, `prefill`, `decode`, `attention`, `ffn`, `drafter`, `encoder`, and later more), a model, and the part of that model it holds.
   - An *edge* joins two units and says what crosses it: KV pages, activations per layer, draft tokens or embeddings.
3. **Mapping: the answer.**
   - For each unit: its pool, how many instances, and one `plan-v1` per instance. The plan IR doesn't change.
   - For each edge: the link it uses and its bytes per second.
   - The prediction, and which unit or link limits it.

```yaml
schema: deployment-v2
workload: workloads/azure-conv-2023.yaml
targets: {ttft_s: 0.5, tpot_s: 0.03}
pools:
  - {id: gpu, machine: machines/h100x8-nvlink.yaml, count: 4, prices: prices/h100.yaml}
  - {id: rdu, machine: machines/sn40l-16.yaml, count: 2}
links:
  - {id: fabric, between: [gpu, rdu], bytes_per_s_per_device: 50e9, latency_s: 10e-6,
     shared: true, source: given}
units:
  - {id: pf, kind: prefill, model: models/llama-3.1-70b}
  - {id: dc, kind: decode, model: models/llama-3.1-70b}
  - {id: dr, kind: drafter, model: models/llama-3.2-1b}
edges:
  - {from: pf, to: dc, carries: kv, layerwise: true, relayout: true}
  - {from: dr, to: dc, carries: draft_tokens}
mapping:                                  # written by the solver
  - {unit: pf, pool: gpu, instances: 4, devices_per_instance: 2, plan: {...plan-v1...}}
  - {unit: dc, pool: rdu, instances: 2, devices_per_instance: 8, plan: {...plan-v1...}}
  - {unit: dr, pool: rdu, colocated_with: dc}
flows:
  - {edge: pf->dc, link: fabric, bytes_per_s: 2.1e10}
prediction: {requests_per_s: 13.0, binding: [dc], cost_per_hour: ...}
```

Today's records become simple cases. A colocated record is one unit. A paired record is two units, one edge and one link, on one or two pools. The cost model doesn't change: each unit's instances are planned and costed exactly as roles are now. A unit that holds part of a model uses `Inventory::part`, as AFD does.

## Search

Two levels. The inner level is the exact machinery we already have; only the outer level is new.

1. **Per unit and pool (unchanged and exact).** For each unit and each pool that may hold it, we enumerate instance sizes. For each size, the split search and the placement MILP give a plan, a rate per instance and the bytes per request on each edge. `Sizer` already memoises this (`disagg.py:210-212`, `:282-299`).
2. **Across units (new).** One HiGHS model.
   - **Variables:** integer instance counts per (unit, pool, configuration), and the served rate.
   - **Constraints:**
     - each pool's machines (devices used ≤ count × devices per machine);
     - each unit's capacity (rate ≤ the sum of instances × rate per instance);
     - each link's capacity (rate × bytes per request ≤ bandwidth);
     - availability limits.
   - **Objective:** the highest rate, or the lowest cost at a target rate.
   - **Variable count:** machines of one SKU are interchangeable, so counts replace per-device binaries. The number of variables grows with configurations, not devices.

Exactness holds over the enumerated configurations, with stage two solved to the MIP gap. We say that in the output, as the search does today.

Before we claim this scales, we measure it on synthetic instances: up to hundreds of pools and several shared links. The published flow-graph planners we know of (Helix; HexGen-2) place individual devices or groups. Their reported search times grow quickly with cluster size and with the number of device types. Counting machines is meant to avoid that, but nobody has shown it yet.

**Certification stays as it is.** The analytic model screens the candidates. The simulator and the P99 tail planner (`python/lamport/tail.py:396`) then certify the best ones, with links as queued resources once step 7 lands.

## Migration: seven steps

Each step merges and ships on its own. Every step keeps today's commands and records working, and each says how we test that.

### 1. Pools: a SKU and a count

- **Change.**
  - Add `pools` to the deployment record: id, machine file and SHA-256, count, and an optional price file. A role names its pool, and its instances' first device becomes a pair (machine index, device).
  - `check_devices` checks against the pool's `count × device_count` rather than one machine per SHA.
  - Sizing's copy arithmetic (`_copies`, `size_mix`) reads pool counts.
- **Touches.** `deployment.rs` (`Role`, `check_devices` at `:409`, schema generation), `disagg.py:1254-1331`, `schemas/deployment-v1.json`.
- **Compatibility.** A record without `pools` gets one implicit pool per machine SHA, with count 1. Old records validate unchanged.
- **Done when.** A paired deployment can span 4 × H100 nodes and 2 × SN40L racks in one record, and the exporters still emit it.

### 2. Links with identity, sharing and capacity

- **Change.**
  - `Link` gets an `id`, an optional `shared` group and an optional `via`: the machine path or shared node it uses up.
  - The analytic sizer adds the missing throughput cap: rate × KV bytes per request ≤ the link's bandwidth across the devices it joins. `transfer_s` keeps its delay.
  - Endpoints stay `RoleName` until step 3.
- **Touches.** `deployment.rs:107-132` and `validate_links` (`:349`), `HeteroSizer.paired` (`disagg.py:797-806`), `transfer_s` (`:249`), `docs/design/afd.md`.
- **Compatibility.** Without `shared`, a link behaves as today, except for the new cap. The cap can only lower a rate, and only when the link really can't carry the KV. Golden P/D results change only in cases that were link-bound, and the PR lists those.
- **Done when.** A paired layout reports when the link limits it, and a test sets a link too slow for the decode pool's KV intake.

### 3. Open roles: an id plus a kind

- **Change.**
  - Replace the closed `RoleName` with a free `id` and a `kind`. The three kinds we have now are presets with today's rules.
  - Validation becomes a table of rules per kind, for example: a `decode` needs an incoming `kv` edge, and a `drafter` must name a `decode` unit to serve.
  - The single-model check (`deployment.rs:287-295`) applies only within kinds that must share a model.
  - `afd` emits a record with `attention` and `ffn` roles.
- **Touches.** `deployment.rs:46-53`, `:269-310`; the Python layout dicts, which are already keyed by role string (`disagg.py:120-140`); the exporters (`python/lamport/orchestrators.py`). The exporters accept only the roles they can deploy, and refuse the others with a reason, as they now refuse instances wider than one node (`:130-136`).
- **Compatibility.** Old records keep `name: prefill`, which reads as `{id: prefill, kind: prefill}`. The schema version goes to `deployment-v2` with a reader for v1.
- **Done when.** An AFD result round-trips through the record, and the v1 golden records validate.

### 4. More model parts

- **Change.** `Inventory::part` (`crates/lamport-core/src/cost/inventory.rs:379`, `:743`) gains `Encoder` (the vision encoder alone) and `WithoutEncoder`, so an encoder can run on another pool. A draft model is already a separate inventory, attached by `with_draft()`. That makes it a unit of its own, not a part.
- **Touches.** `inventory.rs`, `CostModel.part` in Python, `crates/lamport-core/tests/afd.rs`. The partition property must hold for the new parts too: every tensor in exactly one part, and stored bytes adding up.
- **Compatibility.** This only adds parts; existing parts don't change.
- **Done when.** A vision model's encoder and decoder can be planned on two machines and their bytes reconcile.

### 5. Cost and availability in the record

- **Change.**
  - Pools carry their price file reference and an optional `available` count.
  - Links can carry a price per GB or per hour.
  - The record's prediction includes cost per hour and cost per million tokens when prices are given.
- **Touches.** `sizing.py:466-488` (price loading and `machine_cost`), the deployment record and schema, and `--prices` and `--decode-prices` in `cli.py`, which become per-pool.
- **Compatibility.** Without prices, nothing changes. Prices without availability behave as today.
- **Done when.** `pd --target-rps` with two priced pools writes a record whose cost matches today's printed figure.

### 6. The outer solve

- **Change.**
  - Add the count-based HiGHS model above, in a new module `python/lamport/graph.py`. It takes pools, units, edges and links, and calls the per-unit sizers.
  - `HeteroSizer.run` (`disagg.py:833-837`) and the pool product in `size_mix` (`:1288-1300`) call it.
  - Prefill sizing that depends on the decode size (`prefill_pool(p, d)`, `:317`) enters as one configuration per pair (prefill size, decode size). That keeps the outer model linear.
- **Touches.** `disagg.py`, `residency.py` (mix sizing), `cli.py` (`pd`).
- **Compatibility.** `HeteroSizer` stays as the regression oracle, and a test checks that both give the same best layout on every existing two-machine case. A test also runs synthetic graphs with 3–5 machine types and shared links, and records solve time.
- **Done when.** `pd` accepts a graph file (`--deployment-graph`) with more than two pools, and the two-machine results are unchanged.

### 7. Links in the simulator

- **Change.**
  - The simulator's instance kinds follow the unit kinds.
  - Links become resources with a bandwidth and a queue. Each transfer holds the link for its bytes divided by bandwidth, and waits when the link is busy. This replaces the `transfer_s(prompt)` callback (`simulate.py:228-229`).
  - `HeteroTailPlanner` (`tail.py:396`) generalises to graphs.
- **Touches.** `simulate.py`, `tail.py`, `disagg.paired_instances`.
- **Compatibility.** A link with unlimited capacity reproduces today's delays exactly. A test pins that.
- **Done when.** A P99 run shows a link becoming the bottleneck as load rises.

### Order

- Steps 1, 3 and 4 are independent.
- Step 2 is independent too, but its endpoints become role ids once step 3 lands.
- Step 5 needs step 1.
- Step 6 needs steps 1 and 2, and is simpler after step 3.
- Step 7 needs step 2.

Proposed order: 1, 2, 3, 4, 5, 6, 7.

## What doesn't change

- The machine file (`machine-v1`).
- The plan IR (`plan-v1`).
- The cost model, the split search and the placement MILP.
- Calibration per machine.
- Decision 0015's rule that links are inputs, because they depend on cabling. A link can also come from a fabric preset, but it is never inferred from the machine files.

## Not in scope

- Run-time routing, autoscaling or failover. Lamport plans; engines and orchestrators run.
- Pipeline stages split across machine types. This is possible later as a unit kind, but it isn't needed for the steps above.
- Mixed SKUs inside one instance.

## Questions for the review

1. **Record version.** Should graph records be `deployment-v2`, or a separate `deployment-graph-v1` that embeds v1 records per unit?
2. **Link figures.** Should a link's bandwidth be per device (as today) or per link? Per link is what a cabling diagram gives. Per device is what the paired formula uses.
3. **Drafter placement.** Is the drafter a unit placed with its decode unit (today's behaviour, `colocated_with`), a unit that may go to another pool, or both?
4. **The `afd` command.** Should step 3 move `afd` onto the record, or leave AFD's pairwise enumeration in place? Its per-layer exchange is synchronous, so it doesn't break down into independent rates.
5. **The outer solver.** Should the outer model live in Python (fast to change) or in Rust (beside the placement MILP)?
6. **Exporters.** Should Dynamo and llm-d export stay limited to the roles they support, or should we add a generic Kubernetes export for the other kinds?
