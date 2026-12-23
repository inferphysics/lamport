# 0018: Deployments are graphs of units on pools

- **Status:** accepted, 2026-12-23 (proposed 2026-12-21); all seven steps implemented (#310, #318). Issue #279. Design: [heterogeneous deployments as a graph](../design/heterogeneous-graph.md).
- **Context:**
  - [Decision 0015](0015-heterogeneous-deployments.md) let one deployment span two machine files: prefill on one and decode on the other, or attention and the FFN. Each feature built on it (paired sizing, residency, tail planning, export) is a special case for two machines and one link.
  - Mixed deployments in production now pair more than two kinds of hardware, and a model's parts (encoder, drafter, experts) can sit on different chips.
  - Lamport can't express more than two machine types, two machines of one SKU, a link shared by two flows, or a role other than colocated, prefill or decode.

## Decision

1. **The representation.** A deployment is a graph:
   - *pools* (a machine file and a count, optionally priced, optionally time-shared);
   - *units* (an id and a kind, a model and the part of it they hold);
   - *edges* between units, typed by what crosses them;
   - *links* between pools, each with an identity and a capacity.

   The solved mapping gives each unit its pool, instance count and per-instance `plan-v1`, and each edge its link and flow. The machine file, the plan IR and the cost model don't change.
2. **The record.** `deployment-v2`. Lamport reads `deployment-v1` and converts it for at least two minor releases. Changes after v2 are additive only, until a v3 with a written migration.
3. **Links.** Bandwidth is stated per link. A link comes from the user or a named fabric preset, always with its source, never inferred from the machine files. A link limits throughput as well as adding delay.
4. **Units with independent rates are sized together; lockstep units are not.**
   - The outer solve sizes prefill, decode, colocated and encoder units together.
   - A drafter is colocated with its decode unit by default. Putting it on another pool is a what-if, costed as the link's latency added to every decode step.
   - Attention/FFN and cross-pool experts keep their pairwise sizing.
5. **Search.**
   - Today's exact per-unit search and placement stay.
   - A new outer model, written in Rust, chooses integer instance counts per (unit, pool, configuration) under pool, unit and link constraints. It is exact over the enumerated configurations.
   - It ships only after a synthetic scaling gate:
     - the same answers as today's two-machine sizer;
     - under 10 s for 10 pools, 5 units and 50 configurations;
     - identical records across solver paths.
6. **Determinism everywhere.** The outer solve follows decision 0017's rule: the same inputs give the same record on every solver path. Ties go to the fewest devices, then the lowest cost, then pool and unit order.
7. **Honest confidence.** Each unit's calibration status is in the record and the report, and the least-calibrated unit is named.
8. **Toward a runtime.**
   - Records keep their inputs separate from the answer, plus each unit's configurations, so a future controller can re-solve as load changes.
   - Such a controller would drive Dynamo, llm-d and the engines through their APIs, not replace them.
   - Building it is a separate decision. This updates [decision 0009](0009-narrow-to-planner.md)'s "applying a plan stays static" as a direction, not a commitment.

## Consequences and next steps

- **Ship first, as three PRs:**
  1. pools;
  2. links with identity, capacity and per-link bandwidth;
  3. open roles (an id and a kind; legacy kinds as presets; `afd` emits a record).

  Then the encoder part, cost and availability in the record, the Rust outer solve behind its gate, and queued links in the simulator.
- **Results that change:**
  - The link cap can lower some paired rates that today ignore link throughput; those cases are listed when it lands.
  - The rest of the migration keeps today's results. `HeteroSizer` stays as the regression oracle for two machines.
- **Exporters.** Dynamo and llm-d export only the roles they support, and refuse others with a reason.
