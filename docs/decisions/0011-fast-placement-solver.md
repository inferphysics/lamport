# 0011: Staged fast paths and aggregated formulation for placement

- **Status:** proposed, 2026-12-13.
- **Context:** ADR [0008](0008-milp-solver.md) kept the per-layer MILP in HiGHS and noted that the next speed gain lay in aggregating identical layers. At 405B–1T scale (`search/dense-405b-*`, `search/moe-1t-*`), solving a full-model per-layer MILP on every candidate split took 0.46–3.27 s. Because pipeline stages share neither capacity nor placement variables, and models have only `T_u` (typically 1–3) structurally distinct layer types, each stage can be decomposed, cached, and solved through a hierarchy of self-certifying exact paths before falling back to per-layer HiGHS MILP.

## Placement paths (`crates/lamport-core/src/cost/placement.rs`)

All paths operate on a single pipeline stage (`StageSpec { counts: Vec<(type_id, count)>, has_head, has_emb }`) inside a reusable `PlacementContext` that caches solved stage LPs and MILPs across identical stages and `rebalance` rounds. Let `L_s` be the stage layer count, `T_u` the unique layer types in the stage, `nt` the memory tiers, `np` the access paths, and `nn` the shared nodes.

| Path | When it applies | Complexity | Certification / gap tolerance |
|---|---|---|---|
| **Capacity lower bound** (`capacity_lower_bound`) | All modes (`hal`, `engine`), any `nt`, `np`, `nn`; runs in `search_within` before `lp_bound` | `O(pp · nt · T_u log T_u)` arithmetic, 0 HiGHS calls | Valid lower bound (`<= lp_bound <= tpot`); feasibility pre-check uses `1 - 1e-7` (strictly looser than the LP's `CAP_RHS = 1 - 1e-6`) |
| **Unconstrained closed form** (`try_unconstrained_stage`) | `Mode::Hal`, `disjoint_path_nodes` (no shared node spans >1 path), `np <= 5`, `nt <= 8` | `O(T_u · 2^np · nt)` arithmetic, 0 HiGHS calls | Post-sliver (`< 1e-6` dropped & renormalized) layer time `z_actual <= z_lb · (1 + 1e-10) + 1e-9` and every tier's usage `<= 1 - 1e-6` |
| **Aggregated Balas LP** (`try_hal_balas_lp_stage`) | `Mode::Hal`, `np <= 5`, `nt <= 8` (including shared nodes spanning paths) when unconstrained does not certify | 1 continuous HiGHS LP: `O(T_u · 2^np · nt)` vars/rows (independent of `L_s`) | Integrality check `|n - round(n)| <= 1e-6` or union-averaging across masks; certifies exact post-sliver capacity `<= 1.0` and `z_primal <= obj_lp · (1 + 1e-10) + 1e-9` |
| **Aggregated stage MILP** (`solve_stage_milp_highs`, `HalAgg` / `EngineAgg`) | `HalAgg`: `Mode::Hal`, `np <= 5`, `nt <= 8` when Balas LP does not certify. `EngineAgg`: `Mode::Engine`, `count >= 2`, `np <= 5`, discrete `(t_w, t_e, kv_mask)` configs `<= 48` and `< 2 · count` | 1 HiGHS MILP: `O(T_u · 2^np)` (HAL) or `O(T_u · |configs|)` (Engine) integer vars (independent of `L_s`) | HiGHS `mip_rel_gap = 1e-6`, `time_limit = 60.0` s, `CAP_RHS = 1 - 1e-6`, sliver drop `< 1e-6` (identical to 0008) |
| **Direct per-layer stage MILP** (fallback in `solve_stage_milp_highs`) | Any remaining case (`nt > 8`, `np > 5`, `count == 1`, or large Engine config count) | 1 HiGHS MILP per unique stage: `O(L_s · (np + nt))` vars/rows | Same as 0008 (`mip_rel_gap = 1e-6`, `time_limit = 60.0` s, `CAP_RHS = 1 - 1e-6`) |

### Method summaries

1. **Analytical capacity lower bound (`capacity_lower_bound`).**
   For each stage, checks total weight/KV/combined capacity against `1 - 1e-7`. Then, for every fast-tier prefix `F = 0..k` (`k < nt`), computes forced overflow bytes beyond `Σ_{t ∈ F} limit_t` (using unmargined `limit_t` so the bound cannot overstate overflow) and solves a 1D fractional knapsack ordered by minimum read-cost penalty per evicted byte to bound the minimum slow-tier read time, combined with `max(t_comp, read_bytes / Σ_p bw_p)` and LM-head bounds. Path latencies and shared-node contention are non-negative and dropped, so the result is a valid lower bound on `lp_bound` and `tpot`.

2. **Unconstrained closed form (`unconstrained_hal_layer` / `try_unconstrained_stage`).**
   Ignoring capacity, each unique layer type's HAL placement decouples. For each non-empty active path mask `M ⊆ {0..np-1}`, each class uses its fastest allowed tier on each active path, and the convex bottleneck `max(t_comp, max_{p ∈ M} (lat_p + bytes_p / bw_p))` is minimized in closed form by water-filling class fractions inversely proportional to path read costs (accounting for single-path shared nodes and IMC resident weights). The LM head takes its fastest allowed weight tier; the embedding (if separate) takes remaining free weight-tier capacity slowest-to-fastest. The solution is accepted only if post-sliver timing matches the unconstrained optimum within `1e-10` relative (+ `1e-9` µs) and every tier's post-sliver usage stays `<= 1 - 1e-6`. (Tightened from `1e-7` after the equivalence sweep; no benchmark regression.)

3. **Aggregated Balas disjunctive LP (`try_hal_balas_lp_stage`).**
   Relaxes the `HalAgg` integer path-mask counts `n_{t,M} ∈ [0, count]` with disaggregated flows `y_{t,M,c,k} = n_{t,M} · x_{t,M,c,k}` (the Balas disjunctive convex hull of the `2^np` path-activation polyhedra, strictly tighter than the naive per-layer LP relaxation). If all `n_{t,M}` are integral (within `1e-6`), each mask group is decoded directly; otherwise classes are union-averaged across active masks (preserving exact stage tier storage). The primal is accepted only if exact post-sliver tier usage is `<= 1.0` and `z_primal <= obj_lp · (1 + 1e-10) + 1e-9` (certifying a zero-gap optimum against the Balas LP lower bound, far tighter than HiGHS's `1e-6` MIP gap).

4. **Aggregated stage MILP and direct fallback (`solve_stage_milp_highs`).**
   - `HalAgg` restores integrality on `n_{t,M}` (masks ordered to match `0008`'s `u[m, p0] >= u[l, p0]` symmetry breaking).
   - `EngineAgg` aggregates identical layers over discrete `(t_w, t_e, kv_mask)` configurations in ascending `(t_w, t_e)` order (matching `0008`'s Engine symmetry breaking).
   - When `nt > 8`, `np > 5`, or Engine configurations exceed the bound, the solver falls back to the exact `0008` per-layer binary formulation scoped to one stage (preserving per-stage memoization and symmetry-breaking rows).

## Consequences

- **Exactness:** every fast path certifies its primal against a proven lower bound within `1e-10` (tighter than HiGHS's `1e-6` MIP gap and the `1e-9` reference parity target). On equal-cost optima, layer placements within a stage may permute or average identical layers at identical stage time (to `1e-14`), which can occasionally shift the heuristic `rebalance` cut (`--even-stages` isolates pure placement/search equivalence).
- **Tied embeddings (`tied_shared`):** when `model.tied && pp == 1`, `step()` checks stage-0 capacity on `"embedding"` and skips `"lm_head"`, whereas the MILP constrains `head_bytes` via `xh` and omits `xe` from capacity. `tied_embedding_frac` resolves `"embedding"` to `head_frac` (or remaining free weight-tier capacity if multimodal `vision_bytes > 0` overflows), which is a valid zero-gap optimum of the MILP and avoids presolve assigning an unconstrained `xe` to Tier 0.
- **Verification:** `experiments/hackathon/planner_equivalence.py` sweeps every shipped model × machine (HAL and engine modes, multiple `(concurrency, context)` points) plus validated synthetic fallback machines (`> 8` tiers, `> 5` paths, shared nodes spanning paths) against `main`.
- **Revisit if:** future machines routinely exceed 5 paths or 8 tiers (lift the stack-array limits or add column generation over path masks).
