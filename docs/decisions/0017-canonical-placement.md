# 0017: Placement is canonical and exact

- **Status:** accepted, 2026-12-23 (proposed 2026-12-21). Issue #157.
- **Context:** A split usually has many placements with the same predicted time. Compute-bound layers have slack, identical layers are interchangeable, and classes with no bytes can sit anywhere. Which one the placement MILP returned depended on HiGHS's path: presolve, random seed, version. #61's sweep found 1,276 cases placing bytes differently at equal cost, and 6 plans slower (one by 28%) because stage rebalancing started from different per-layer times. #255's comparison with `main` found the same kind of difference: 13 searches whose rebalanced split changed. So the plan, its launch flags and sometimes its speed depended on the solver, not only on the model, machine and workload.

## Decision

1. **Exactly time-optimal.** Each stage's placement minimises time with no MIP gap.
2. **Canonical among the time-optimal.** Among placements with that time, Lamport takes the one that minimises the canonical weight. For each class on each tier, that weight is:
   - its read time;
   - then 10⁻³ µs per rank of tier, so unread bytes settle on the fastest tier that allows them;
   - then 10⁻³ µs for each latency path a layer uses;
   - then a 10⁻⁷ relative premium that lets later layers, and groups that use more paths, spill first.
3. **One placement per group.** Identical layers of a stage that use the same latency paths get the same fractions. This is #255's aggregation, now part of the rule. Groups that use the first slow path take the type's latest layers, slower groups later.
4. **Recomputed exactly.** The solver only makes the discrete choices: which integer columns are set, which rows are tight, which duals are nonzero. The fractions themselves are then solved from the problem's own coefficients, in a fixed order. So solver noise (about 10⁻⁷) never reaches the plan. The steps for each stage:
   1. The time MILP gives the optimal time.
   2. With time held at that optimum, the canonical MILP chooses the integer columns.
   3. With those fixed, the time LP's duals give the face of time-optimal solutions (complementary slackness). That face is built from the problem's data, not from the solver's objective value.
   4. The canonical LP picks a vertex of that face.
   5. The vertex is recomputed from its tight rows by Gaussian elimination.
5. **The same in Rust and the reference.** `python/lamport/reference/stage_placement.py` builds the same per-stage problems and takes the same steps. `test_placement_parity.py` checks that both give the same fractions, not just the same time.

## Consequences

- **Byte-identical across solver paths.** The same inputs give byte-identical placements, TPOT and objective whatever the solver path: presolve on or off, any seed. `placement_does_not_depend_on_solver_path` checks this, and also that no vertex fell back to the solver's values.
- **Search is slower than #255, still well inside requirement N2.**

  | Benchmark | Before #255 | #255 | This decision |
  |---|---|---|---|
  | 405B on 64 × H100 | 1.19 s | 15.8 ms | 194 ms |
  | 405B on 64 × SN40L | 6.56 s | 30.3 ms | 369 ms |
  | 1T MoE on 1,024 × H100 | 258 ms | 12.1 ms | 47 ms |

  Measured with the search benchmark, on one laptop. The extra time is the second MILP and two LPs per stage.
- **#255's shortcuts are replaced.**
  - Its certified rounding (within 10⁻⁷ of the LP bound) and its 1 ps KV tie-breaker are gone. A rounded answer is near-optimal, so the solver path could still choose it, and the canonical weight now does the tie-breaker's job.
  - Its LP-first step stays in a narrower form: when an LP relaxation is already integral, it is the MILP's optimum.
- **Placements change; golden cost vectors don't.** Placement outputs change wherever the old solver happened to pick another time-optimal placement, and TPOT moves only within the old 10⁻⁶ gap. `golden/costmodel-v1.json` gives placements as inputs, so it is unchanged.
- **Rebalancing starts from canonical per-layer times,** so `Stages::Rebalanced` results no longer vary with the solver.
