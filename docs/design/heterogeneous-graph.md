# Heterogeneous deployments as a graph

**Status: reviewed 2026-12-21; recorded in [decision 0018](../decisions/0018-heterogeneous-graph.md). All seven steps are implemented: the outer solve is in `crates/lamport-core/src/graph.rs`, graph files (`pd --deployment-graph`) and the binding in `python/lamport/graph.py`, queued links in `python/lamport/simulate.py`, and P99 certification of the solve's answer in `python/lamport/tail.py` (#310, #318). Follow-ups are #317, #319–#323.** Line references are to `main` at `0ec6a79`.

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
     - **Bandwidth is per link**, as a cabling diagram states it; the spread over devices is derived. v1 records' per-device figures are still accepted and converted.
     - **Figures come from the user or a named fabric preset** (for example a 400G RoCE or NVLink-switch file), and the record always says which. They are never guessed from the machine files.
   - A *time-shared pool* (`shares: time`) holds several units that take turns, as multi-model residency (`pd --mix`) does. Its capacity follows the residency model's cycle, including switching time, not a split of devices.
2. **Phases: what has to run.**
   - A *unit* is something that can be placed. It has an id, a kind (`colocated`, `prefill`, `decode`, `attention`, `ffn`, `drafter`, `encoder`, and later more), a model, and the part of that model it holds.
   - An *edge* joins two units and says what crosses it: KV pages, activations per layer or embeddings.
   - **Not every unit has an independent rate.** Prefill, decode, colocated and encoder units are per request, so their throughputs add and the outer solve sizes them. Three kinds run in lockstep with another unit, so they are sized with it:
     - **A drafter** runs with its decode unit, k draft passes per verify. It stays colocated by default. Putting it on another pool is an explicit what-if, costed as the link's latency added to every decode step, not as a flow.
     - **Attention and FFN (AFD), and experts on another pool,** exchange activations twice per layer. They keep `afd`'s pairwise enumeration, and the record stores the result.
   - Each unit carries its own speculation settings and its calibration status, so the report can name the least-calibrated side.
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
  - {id: fabric, between: [gpu, rdu], bytes_per_s: 400e9, latency_s: 10e-6,
     shared: true, source: {preset: fabrics/roce-400g.yaml}}
units:
  - {id: pf, kind: prefill, model: models/llama-3.1-70b}
  - {id: dc, kind: decode, model: models/llama-3.1-70b}
  - {id: dr, kind: drafter, model: models/llama-3.2-1b, with: dc}   # colocated with decode
edges:
  - {from: pf, to: dc, carries: kv, layerwise: true, relayout: true}
mapping:                                  # written by the solver
  - {unit: pf, pool: gpu, instances: 4, devices_per_instance: 2, plan: {...plan-v1...}}
  - {unit: dc, pool: rdu, instances: 2, devices_per_instance: 8, plan: {...plan-v1...}}
  - {unit: dr, pool: rdu, colocated_with: dc}
flows:
  - {edge: pf->dc, link: fabric, bytes_per_s: 2.1e10}
prediction: {requests_per_s: 13.0, binding: [dc], cost_per_hour: ...,
             calibration: {pf: public, dc: uncalibrated}}
```

Today's records become simple cases. A colocated record is one unit. A paired record is two units, one edge and one link, on one or two pools. The cost model doesn't change: each unit's instances are planned and costed exactly as roles are now. A unit that holds part of a model uses `Inventory::part`, as AFD does.

## Search

Two levels. The inner level is the exact machinery we already have; only the outer level is new.

1. **Per unit and pool (unchanged and exact).** For each unit and each pool that may hold it, we enumerate instance sizes. For each size, the split search and the placement MILP give a plan, a rate per instance and the bytes per request on each edge. `Sizer` already memoises this (`disagg.py:210-212`, `:282-299`).
2. **Across units (new).** One HiGHS model, written in Rust beside the placement MILP (`lamport-core`, a new `graph` module). Until the pool sizers are ported, the Python sizers enumerate each unit's configurations and pass them in through the bindings.
   - **Variables:** integer instance counts per (unit, pool, configuration), and the served rate.
   - **Constraints:**
     - each pool's machines (devices used ≤ count × devices per machine);
     - each unit's capacity (rate ≤ the sum of instances × rate per instance);
     - each link's capacity (rate × bytes per request ≤ bandwidth);
     - availability limits.
   - **Objective:** the highest rate, or the lowest cost at a target rate.
   - **Variable count:** machines of one SKU are interchangeable, so counts replace per-device binaries. The number of variables grows with configurations, not devices.

Exactness holds over the enumerated configurations, and the outer model is solved to optimality. We say that in the output, as the search does today.

**Deterministic, like placement (decision 0017).** When several count choices give the same rate or cost, the outer solve takes:
1. the fewest devices;
2. then the lowest cost;
3. then pool and unit order.

It is solved lexicographically, as placement is, so the record is the same on every solver path.

Before we claim this scales, we measure it on synthetic instances: up to hundreds of pools and several shared links. The published flow-graph planners we know of (Helix; HexGen-2) place individual devices or groups. Their reported search times grow quickly with cluster size and with the number of device types. Counting machines is meant to avoid that, but nobody has shown it yet.

**The gate.** Step 6 ships only when synthetic tests show all of the following:
- the same best layout as `HeteroSizer` on every shipped two-machine case;
- under 10 s for 10 pools, 5 units and 50 configurations per (unit, pool);
- identical records across solver paths.

If the speed test fails, the fallback is to enumerate the best few pools per unit, and to say so in the output.

**Gate results (22 Dec 2026).** The speed test failed for an exact solve over every pool, so the fallback applies above 5 pools.

- **Exact over every pool is too slow at 10 pools.** On synthetic graphs with 10 pools, 5 units and 50 configurations per (unit, pool), the highest rate took 8–48 s. The lowest cost at a target rate took 0.1–2.4 s at 20 requests/s, but 9–77 s at 50–99% of the fleet's capacity. It is a max-min integer allocation; the stages after the first (fewest devices, lowest cost, the tie-break) each re-prove optimality on a tight set.
- **Up to 5 pools the solve is exact:** 0.9–3.8 s on three graphs, for the highest rate and for the lowest cost at 50% and 90% of capacity.
- **Above 5 pools, a limited solve:**
  - The LP relaxation over every pool is solved like placement (decision 0017), so its vertex doesn't depend on the solver path.
  - Its 5 most-used pools are solved exactly.
  - The other pools keep the relaxation's machine counts, rounded down. Each pool's spare machines go back to the largest fractional parts, so no pool is overfilled.
  - The record names the pools solved exactly (`pools_limited_to`).
  - At 10 pools this took 0.01–3.9 s. It reached 95–97.5% of the exact highest rate, and cost 0–2.1% more than exact at 50% of capacity.
  - Near capacity (90%) it can find no answer, even though one exists. The output says so, and an exact solve over every pool remains available.
- **Identical answers on every solver path:** checked on four paths (presolve on/off, two seeds) for every case above.
  - Getting there needed the hold on each earlier stage taken at its rounded integer value, not the solver's figure: a solution within the solver's tolerance of integral can report slightly less than any integral one reaches. Placement's canonical solve had the same latent issue and now uses the same rule; no placement result changes.
- **The same best layout as `HeteroSizer`** on all five shipped two-machine cases (H100 with SN40L; the same with a binding link, an FP8-to-BF16 KV conversion, and a re-blocking hand-off; H100 with A100): the same (prefill size, decode size) pair, rate, instances, devices and link-bound flag, through the Python binding (`lamport.graph`, `tests/python/test_graph.py`). The solve takes whole machines; the instances in use are the ones its rate needs, as `HeteroSizer.paired` counts them.

**Pinned hand-offs (22 Dec 2026).** A prefill instance's rate depends on the decode instance it hands off to: the KV crosses over `min(p, d)` devices, and the decode side may convert or re-block it. Traffic between pools can't say that, so a configuration can **pin** an edge's traffic to one configuration of the receiving unit (`to`).
- A pinned configuration, and every configuration traffic is pinned to, has a served rate of its own. Pinned traffic goes to its target over the link between their pools, and the target serves at least all that is pinned to it.
- Dominance pruning compares only configurations with the same pins, and keeps every target. Graphs without pins build the same model as before: the gates above give the same answers to the digit.
- `HeteroSizer`'s pairs fit in one graph, a prefill configuration per (prefill size, decode size) pinned to that decode size. On the five cases its rate is `HeteroSizer`'s best, and it picks a pair that reaches it.
- **Speed.** Pins multiply the near-equal choices, since every prefill machine can serve any decode configuration. On synthetic graphs with every prefill size on every pool pinned to every decode configuration (5 pools, 600-650 configurations, 20-25 targets), the exact lowest cost took up to 47 s. So a second limit applies, like the pool limit: above 6 targets, only those the LP relaxation serves most (then configuration order) are kept, and the configurations pinned to the others are left unused. The record names the targets kept (`targets_limited_to`).
  - At 5 pools this took 0.1-2.2 s. Against the exact solve it reached the same highest rate on two graphs of three and 99.95% on the third, and cost 0-0.8% more at 50% and 90% of capacity.
  - At 10 pools (2,250-2,450 configurations), with both limits, it took 0.1-2.8 s.
  - Identical answers on the four solver paths in every case.
  - Ranking the spare targets by the cheapest pair through them did no better, and was slower. Keeping 8 targets didn't help either: the exact optimum sometimes uses a target the relaxation leaves empty, for integrality.

**Colocated units and the sender's bytes (22 Dec 2026).** Two more inputs, so a graph file can describe what `pd` compares today.
- A configuration can run other units in the same instances (`colocated`). It serves whole requests (colocated prefill and decode, or both inside one machine), and the traffic between its units stays inside it. So a pool running on its own can join a mix: one pool serving whole requests while two others pair. Every edge touching one of its units must join two of them, and it neither pins nor is pinned to.
- A pin can carry its own bytes per request, in place of the edge's. The KV crosses in the prefill pool's format, so the bytes depend on the sender.
- Graphs without either build the same model: the gates above give the same answers.

**Graph files (`pd --deployment-graph`).** A `deployment-graph-v1` file is the solve's input in the user's terms. Paths in it are relative to the file.

```yaml
schema: deployment-graph-v1
pools:
  - {id: h100, machine: ../machines/h100x8-nvlink.yaml, count: 2, prices: ../prices/h100.yaml}
  - {id: sn40l, machine: ../machines/sn40l-8.yaml, count: 2, serves: [decode],
     formats: {kv: bf16}, calibration: public}
links:
  - {between: [h100, sn40l], bytes_per_s: 400GB/s, device_bytes_per_s: 50GB/s, latency_us: 10,
     overhead_us: 0, relayout: false, layerwise: false}
```

- A pool may run `prefill`, `decode`, `colocated` and `disaggregated` (prefill and decode inside one machine, `pd`'s layout on one machine); all four by default.
- A link joins two pools in both directions, each with `bytes_per_s`. `device_bytes_per_s` is each device's share during a hand-off, which crosses over `min(p, d)` devices. Both come from the user (decision 0015).
- Machines aren't shared between configurations, so prefill and decode on two machines of one pool need a link from the pool to itself (`between: [a, a]`).
- Each pool's machine is sized once (`Sizer`), and every pair of pools a link joins reuses those sizers (`HeteroSizer.from_sizers`).
- The plan searches behind the sizing (98% of its time) are independent and release the GIL, so they run on a thread pool, one per CPU by default (`GraphSizer(workers=...)`). The configurations are then read from the sizers' caches in order, so the answer doesn't depend on the worker count. On the three-pool example below, on 8 cores: 198 s in turn, 71 s with 4 workers, 51 s with 8, the same 119 configurations and solution each time.
- On a three-pool example (H100, A100 and SN40L, two machines each; Llama 3.1 8B, code workload), the solve took 0.06 s over 119 configurations, the same answer as the exact solve. Each pool ran best on its own there; restricting H100 and A100 to prefill and SN40L to decode, both GPU pools fed SN40L decode over their own links.
- **Records** (`pd --deployment-graph --deployment FILE`): a `deployment-v2` record of kind `graph`. Its roles are any mix of colocated, prefill and decode, one per configuration chosen (prefill and decode inside one machine is two roles sharing its machines), each filling whole machines of its pool in configuration order. Each pool's `count` is the machines in use and `available` the file's count. Every prefill role needs a KV link to a decode role. Links over one graph link carry the same `fabric` and capacity: their traffic together fits it. The record is plan only, and `lamport export` refuses it until the exporters write more than one prefill and one decode role.
- A two-pool file gives `HeteroSizer`'s best paired rate on all five shipped cases. Splitting a pool into two identical pools, each with its own link, gives the same rate and devices while no link is full.

**`size_mix` and `HeteroSizer.run` (#309).**
- `size_mix` (`pd --decode-machine --target-rps`) also solves the two machines as a graph at each rate (`disagg.mix_graph`): prefill per (prefill size, decode size) pinned, decode per size, and each machine's own best layouts as whole-request configurations. The result is the `mixed` option. It replaces the one-pair options (all paired at one pair of sizes, or one machine type alone) only when cheaper beyond rounding, so every answer they gave stays where it was optimal.
- Without a given capacity, the link is the machines' own lanes, as `size_mix` already assumed: a graph link's optional `lane_bytes_per_s` adds a row per end, so its traffic fits the rate per device times the devices of the machines that send over it (prefill pinned to the far pool) or receive from it. Machines serving whole requests add none.
- Unbounded counts are capped by what the cheapest one-pair option's cost could buy of each machine, so the solve never searches dearer fleets.
- **Measured** on three shipped cases (H100 with SN40L, the FP8-to-BF16 hand-off, H100 with A100), at 5, 40, 150 and 400 req/s and three price settings: the same cost as the one-pair options in 31 of 36, and 5.6-20% cheaper in 5, all at 400 req/s, by splitting the fleet (for example two H100 machines colocated and one SN40L machine on its own, 6,800 against 7,200 for three H100 machines).
- `HeteroSizer.run` (one machine of each type) keeps its enumeration. The solve gives the same rate there (checked on every shipped case), but it can't express `run`'s tie-break, the fewest devices *in use*: it counts whole machines. So routing `run` through it could only change ties, never improve the rate.

**Price map and entry price (#544, #547; `pricemap.py`).** The fleets that serve a target rate don't depend on price; only their cost does, and a fleet's cost is linear in one pool's machine price `q`. So the cheapest cost `V(q)` is the lower envelope of one line per fleet: concave, piecewise linear, with that pool's machine count falling as `q` rises.
- `pd --deployment-graph --target-rps R --price-map POOL=LO:HI` gives the cheapest fleet at every price of `POOL` in the range, the other pools at their prices. It solves at both ends, then where the two fleets' lines cross, and recurses on any cheaper fleet found there (dichotomic search). The map matches `V` at every breakpoint and end; between them `V` is concave and the map linear, and every map line is a real fleet's cost, so they agree throughout. Two solves per piece, plus one.
- `--entry-price POOL` gives the highest price at which `POOL` is still in a cheapest fleet. With `c0` the cheapest cost without the pool, it solves at price 0, then where the fleet's line meets `c0`, until no cheaper fleet is found there (Dinkelbach's method). Below the entry price every cheapest fleet uses the pool; above it, none is cheaper than `c0`.
- **Exact over the configurations solved.** Each solve adds link-load configurations at the machine counts it uses (#319), so a solve at one price can add configurations a solve at another would use. Both repeat their search until a whole pass adds none, and report `certified` only then and when no solve was limited (more than five pools, or more than six pinned targets, without `--exact`).
- **Measured** on H100 prefill with SN40L decode (Llama 3.1 8B, code workload, 400 req/s, H100 at 2,400 per machine, up to four of each): three pieces over SN40L prices 0–6,000 in five solves (one SN40L and three H100 below 1,200; two H100 and one SN40L to 2,400; three H100 above). Point solves on a 31-price grid match the map. The entry price, 2,400, took four solves. On the three-pool example (H100, A100 and SN40L, four machines each at 2,400, 1,600 and 2,000; 100 req/s; `exact`), the map over SN40L prices 0–4,800 took three solves (2.5 s; a 21-price grid took 19.6 s and matches it), and the SN40L and A100 entry prices, 1,200 and 800, three solves each. Without `exact` the same answers come back uncertified, since those solves keep 6 of their pinned targets. Random fleet sets (40 seeds, up to 25 fleets) match brute force at 250 prices each.
- **Two machines** (`pd --decode-machine --target-rps R --price-map decode=LO:HI`, `--entry-price prefill|decode`): the same search on `mix_graph`. Without `--available`, each machine's count is what its slowest configuration and the link's lanes would need to serve the whole rate (`disagg.bound_mix_pools`). No cheapest fleet uses more at any price, so the feasible fleets, and the map, don't depend on the prices. The `size_mix` table still caps counts by what its cheapest option could buy, which only holds at its own prices.
- Not yet: maps over several pools' prices at once (the cells of a price box). A map over one pool's price is a slice of it.

**Robust pick (opt-in, `--robust-pick`; [decision 0022](../decisions/0022-robust-pick.md)).** The solve also runs at `target ÷ k` for five TPOT slow-down scenarios (held-out-model error on the public corpus, ×0.76 to ×1.61), then keeps the plan with the smallest worst-case shortfall: a plan meets scenario `k` when `k` is at most its headroom (`target ÷ its nominal TPOT`). On 484 held-out decisions it cut missed TPOT targets from 14% to 1% at no clear throughput cost. It was proposed to cut regret and doesn't, so missed targets are the only claim.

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
  - Add the count-based HiGHS model above in Rust (`crates/lamport-core/src/graph.rs`), with a binding. It takes pools, units, edges, links and each unit's enumerated configurations. Python's sizers produce those configurations until they are ported.
  - `HeteroSizer.run` (`disagg.py:833-837`) and the pool product in `size_mix` (`:1288-1300`) call it.
  - Prefill sizing that depends on the decode size (`prefill_pool(p, d)`, `:317`) enters as one configuration per pair (prefill size, decode size). That keeps the outer model linear.
- **Touches.** `lamport-core` (new `graph` module), `lamport-py` (binding), `disagg.py`, `residency.py` (mix sizing), `cli.py` (`pd`).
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

**Built (#310, first part).**
- `simulate.Link`: a link's bandwidth per device at each end, an optional shared fabric, and `wire(prompt)` for one hand-off (`simulate.Wire`: bytes, time off the wire, layer-wise credit and floor). A prefill instance with a link sends each finished prompt's KV as a flow; its rate is max-min fair over the sender's lanes, the receiver's lanes and the fabric, and is recomputed whenever a flow starts or ends. This is the same per-end lane count the solve's lane rows use (#309).
- The decode instance is chosen when the prompt finishes, so its lanes are known when the flow starts. A flow that runs alone takes `Sizer.transfer_s` exactly; a test pins it request by request.
- `disagg.paired_instances` gives the paired layout's prefill instances a queued link by default (`queued=False` keeps the delay), so `pd --decode-machine --tail` and `--simulate` queue.
- **Finding.** `HeteroSizer.paired`'s analytic rate doesn't bound the link. On llama-3.1-8b with azure-code-2023 (the lognormal workload shipped before 0.5.0), over 2 GB/s per device, the best 2×2 layout's analytic 65 req/s would put four times their bandwidth on the decode machine's lanes. The delay model never saw it; queued, P99 TTFT passes 3 s at a quarter of that rate. The P99 planner now certifies such layouts lower. The analytic screen should get the lane bound too.
- **Fixed (#317).** Two causes. The analytic sizer counted every device's lanes but put instances on only some devices; a hand-off lands on its own instances' devices. And the simulator sent routing ties to the first idle prefill instance, so its lanes carried nearly all the KV. `HeteroSizer.instances_for` now adds instances until the link's M/G/1 queueing (sending lanes, receiving lanes, any given capacity) fits the mean TTFT target, lowering the rate only when whole machines can't; routing ties go to the instance given the fewest requests. Over 2 GB/s the analytic 64.5 req/s now certifies at P99 at 54–60 req/s, and the analytic mean TTFT is within 40% of the simulated one up to 95% lane use. The outer solve's lane rows still count whole machines' devices and don't queue; its configurations fill whole machines, so their lanes match, but its rate can sit above what the queue allows.
- **In the outer solve (#319).** The link's waits depend on how many instances share the load, which the count-based MILP chooses, so they enter through configurations at a load. For each pair of pools and decode size, `HeteroSizer.paired` at given machine counts fixes the load on each decode instance and over the link; the decode configuration is capped at it, and each prefill size is rated at it (`HeteroSizer.prefill_rate`: its pool's rate less the sending, receiving and capacity queues). A prefill configuration rated at a given link's load carries `link_load`, and the solve holds that link to it with one binary per link and load (`graph.rs`). The first loads are at every machine of both pools; each solve adds the loads at the machine counts it used and re-solves, up to `REFINE` times, until none is new. Two pools whose solution uses every machine are exact on the first solve: a two-pool graph equals `pd --decode-machine` on every shipped case, including 2 GB/s.
**Built (#310, second part).**
- `GraphSizer.instances(solution)`: every instance a solution runs, each on its own pool's cost model. A prefill instance hands off to its configuration's decode instances (`Instance.targets`) over its pool pair's queued link; a graph link's `bytes_per_s` becomes a `simulate.Fabric` shared by every prefill configuration crossing it that way. Prefill and decode inside one machine hand off within that machine by delay (`Instance.transfer_s`), as `pd --simulate` does for one machine.
- Routing picks the instance that would drain its outstanding work soonest at its rated speed (`Instance.speed`, its configuration's requests/s times the tokens its load counts), so colocated, prefill and decode instances of different machines compare fairly; equal speeds route by load as before. Ties go to the instance listed first, not to its memory address, so runs repeat exactly.
- `tail.GraphTailPlanner` and `pd --deployment-graph --tail`: the solve's highest-rate deployment, certified at P99 as a single machine's layouts are. Re-solves without the answer's busiest link, its links, its prefill configurations, a pool or colocated instances are certified beside it, and the highest certified rate is picked (#322; [tail](tail.md#deployment-graphs)). `--tail` with `--target-rps` or `--deployment` is refused.
- **Compatibility.** A two-pool graph's solution and `paired_instances` give every request the same KV arrival and finish (test).
- **Evidence.** H100 prefill and SN40L decode, one machine each (llama-3.1-8b, azure-code-2023 as shipped before 0.5.0, P99 TTFT 300 ms, TPOT 20 ms). Over a 400 GB/s link the solve's 170.9 req/s certifies at 160.2. Over 10 GB/s the solve's 40.8 req/s certifies at no rate: alone, a request's 1-device prefill plus its P99 hand-off of about 90 ms already reaches 0.22–0.31 s, so the solve's mean-target answer can't meet a 300 ms P99.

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
- Decision 0015's rule that links depend on cabling. A link is given by the user or taken from a named fabric preset, always with its source, and never inferred from the machine files.

## Toward a runtime

The review chose to design toward a run-time controller: a multi-vendor counterpart to an SLA planner, which re-solves as load changes and drives the orchestrators that run the deployment. Nothing in steps 1–7 builds it, but they must not block it. So:
- **A record is a complete solve input.** Its inputs (pools, units, edges, links, targets) are kept apart from the answer, so a controller can change the load or availability and solve again.
- **The outer solve is fast and deterministic** (Rust, lexicographic). A controller can re-run it often, and a small change in load doesn't reshuffle the whole deployment for no reason.
- **The record keeps what a controller needs.** That's each unit's rate per instance and its configurations, so it can scale a unit up or down a step without a full search.
- **A controller would drive Dynamo, llm-d and engines through their APIs.** It doesn't replace them. Deciding to build one is a separate decision, after steps 1–3.

This changes decision 0009's "applying a plan stays static" for the future, not for now.

## Not in scope

- Building the run-time controller (see above).
- Pipeline stages split across machine types. This is possible later as a unit kind, but it isn't needed for the steps above.
- Mixed SKUs inside one instance.

## Decisions from the review (2026-12-21)

1. **Scope.** Steps 1–3 now. Step 6 waits for the gate. Steps 4, 5 and 7 follow.
2. **Record version.** `deployment-v2`, with a reader that converts v1 records for at least two minor releases. Changes after v2 are additive only, until a v3 with a written migration.
3. **Link figures.** Per link. They come from the user or a named fabric preset, always with the source.
4. **Drafter.** Colocated by default. Putting it on another pool is a what-if, costed as a decode step-time term.
5. **The `afd` command.** It emits a record with `attention` and `ffn` roles and keeps its own enumeration. *(This is the review's default; not separately confirmed.)*
6. **Outer solver.** Rust, from the start.
7. **Exporters.** Dynamo and llm-d export only the roles they support, and refuse the others with a reason. *(This is the review's default; not separately confirmed.)*
8. **Commitments.**
   - Determinism everywhere, the outer solve included.
   - Honest confidence for each unit in the record and the report.
9. **Runtime.** Design toward one (above).
