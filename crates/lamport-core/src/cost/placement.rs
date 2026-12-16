//! Placement MILP (`architecture.md` §4.3): tier fractions per layer for one split.
//!
//! Port of `python/lamport/reference/placement.py`; the parity test compares objectives. For a
//! fixed split and state, minimise `Σ_l z_l + z_head` subject to
//! `z_l ≥ t_comp_l`, `z_l ≥ Σ_{t on p} bytes_{l,t}/bw_t + lat_p·u_{l,p}` per path,
//! `z_l ≥ sharers·Σ_{t via n} bytes_{l,t}/bw_n` per shared node, and per-stage capacity, with
//! binary path-use indicators `u`. Exact for the cost model up to the MIP gap (1e-6).
//! Capacity rows are normalised to tier limits (byte-scaled rows next to microsecond rows break
//! the solver's numerics). Classes per layer are `[weights, expert, kv]`.
//!
//! In the continuous LP relaxation (`placement_relaxation`), stages share no capacity or rows and
//! identical layers within a stage are symmetric, so the LP decomposes into independent per-stage
//! LPs aggregated to one representative per distinct layer type, with identical stages cached.
//! Exact placement (`place`) keeps the full MILP formulation unchanged so solver tie-breaking on
//! degenerate optima matches `main` bit-for-bit, while reusing precomputed layer terms and
//! rejecting provably capacity-infeasible splits before constructing a solver problem.

use std::collections::{BTreeMap, HashMap};

use highs::{HighsModelStatus, RowProblem, Sense};

use super::inventory::Shard;
use super::step::StepLoad;
use super::{CostError, CostModel, Fractions, LayerTerms, Plan, State, StepResult};
use crate::machine::{TierKind, Use};

/// Seconds → microseconds, for conditioning.
const US: f64 = 1e6;

/// Capacity right-hand side used in the LP/MILP (matches the reference).
const CAP_RHS: f64 = 1.0 - 1e-6;

/// Slightly looser capacity pre-check threshold so rounding can never reject a feasible split.
const PRECHECK_CAP_RHS: f64 = 1.0 - 1e-7;

/// Placement mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// HAL L1+: fractions are realised exactly.
    Hal,
    /// vLLM/SGLang: whole layers per tier; active KV off host unless the machine decodes from host.
    Engine,
}

/// The placed plan, its evaluation, and the solver's objective (one group's loop time without
/// host time; equals `step.cycle − step.t_cpu` with one group in flight).
#[derive(Clone, Debug)]
pub struct Placed {
    /// Plan with per-layer placement.
    pub plan: Plan,
    /// Cost-model evaluation of the placed plan.
    pub step: StepResult,
    /// Solver objective, seconds.
    pub objective_s: f64,
}

/// Canonical key for a pipeline stage's aggregated LP (per-type counts + boundary roles).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct StageLpKey {
    counts: Vec<usize>,
    has_emb: bool,
    has_head: bool,
}

/// Precomputed placement context for one `(plan_split, padded_state, mode)`, reused across
/// capacity bounds, LP relaxation, MILP placement, and `rebalance` rounds.
pub(crate) struct PlacementContext<'c, 'a> {
    cm: &'c CostModel<'a>,
    plan: Plan,
    mode: Mode,
    tiers: Vec<String>,
    tier_path: Vec<usize>,
    tier_limits: Vec<f64>,
    tier_read_cost: Vec<[f64; 3]>,
    tier_hi: Vec<[f64; 3]>,
    weight_hi: Vec<f64>,
    path_lat_us: Vec<f64>,
    node_k_us: Vec<f64>,
    node_tiers: Vec<Vec<usize>>,
    type_terms: Vec<LayerTerms>,
    head_bytes: f64,
    emb_bytes: f64,
    head_comp: f64,
    max_tokens: f64,
    tied_shared: bool,
    first_slow_path: Option<usize>,
}

impl<'c, 'a> PlacementContext<'c, 'a> {
    pub(crate) fn new(
        cm: &'c CostModel<'a>,
        plan: &Plan,
        padded_state: &State,
        mode: Mode,
    ) -> Result<Self, CostError> {
        let mv = &cm.mv;
        let nt = mv.num_tiers();
        let np = mv.num_paths();
        let engine = mode == Mode::Engine;
        let no_host_kv = engine && !mv.m.capabilities.decode_from_host;
        let weights_bound = mv.weights_bound();

        let tiers: Vec<String> = mv.tier_order().map(str::to_owned).collect();
        let tier_path: Vec<usize> = (0..nt).map(|t| mv.tier_path_idx(t)).collect();
        let tier_limits = cm.tier_limits_slice().to_vec();

        let mut tier_read_cost = Vec::with_capacity(nt);
        let mut tier_hi = Vec::with_capacity(nt);
        let mut weight_hi = Vec::with_capacity(nt);
        for t in 0..nt {
            let tr = &mv.m.device.tiers[t];
            let inv_bw = 1.0 / mv.tier_bw_idx(t);
            let w_rc = if weights_bound && t == 0 { 0.0 } else { inv_bw };
            tier_read_cost.push([w_rc, w_rc, inv_bw]);

            let w_ok = if tr.uses.contains(&Use::Weights) {
                1.0
            } else {
                0.0
            };
            let kv_ok = if !tr.uses.contains(&Use::Kv)
                || (no_host_kv
                    && matches!(
                        tr.kind,
                        TierKind::Host | TierKind::Nvme | TierKind::RemoteStore
                    )) {
                0.0
            } else {
                1.0
            };
            tier_hi.push([w_ok, w_ok, kv_ok]);
            weight_hi.push(w_ok);
        }

        let path_lat_us: Vec<f64> = (0..np).map(|p| mv.path_latency_idx(p) * US).collect();
        let node_k_us: Vec<f64> =
            mv.m.shared_nodes
                .iter()
                .map(|node| mv.node_sharers(node, plan.devices()) / node.bytes_per_s.get() * US)
                .collect();
        let node_tiers: Vec<Vec<usize>> =
            mv.m.shared_nodes
                .iter()
                .enumerate()
                .map(|(ni, _)| {
                    (0..nt)
                        .filter(|&t| mv.path_via_idx(tier_path[t]).contains(&ni))
                        .collect()
                })
                .collect();

        let load = StepLoad::new(padded_state, plan);
        let mut type_terms = Vec::with_capacity(cm.unique_layers().len());
        for &u in cm.unique_layers() {
            type_terms.push(cm.layer_terms_with_load(
                &cm.model.layers[u],
                plan,
                padded_state,
                &load,
            )?);
        }
        let (head_bytes, head_comp, max_tokens) = cm.head_terms_with_load(plan, &load);
        let emb_bytes = cm.embedding_bytes(plan);
        let tied_shared = cm.tied_shared(plan);
        let first_path = tier_path[0];
        let first_slow_path = (0..np).find(|&p| p != first_path);

        Ok(Self {
            cm,
            plan: plan.clone(),
            mode,
            tiers,
            tier_path,
            tier_limits,
            tier_read_cost,
            tier_hi,
            weight_hi,
            path_lat_us,
            node_k_us,
            node_tiers,
            type_terms,
            head_bytes,
            emb_bytes,
            head_comp,
            max_tokens,
            tied_shared,
            first_slow_path,
        })
    }

    /// Fast necessary condition for stage capacity feasibility. Returns `false` only when no
    /// fractional placement can satisfy the stage's capacity rows (using the looser
    /// `PRECHECK_CAP_RHS` margin).
    fn stage_feasible_precheck(&self, types: &[usize], has_emb: bool, has_head: bool) -> bool {
        let mut w_bytes = 0.0;
        let mut kv_bytes = 0.0;
        for &tid in types {
            let lt = &self.type_terms[tid];
            w_bytes += lt.stored[0] + lt.stored[1];
            kv_bytes += lt.stored[2];
        }
        if has_head {
            w_bytes += self.head_bytes;
        }
        if has_emb && !self.tied_shared {
            w_bytes += self.emb_bytes;
        }
        let mut cap_w = 0.0;
        let mut cap_kv = 0.0;
        let mut cap_any = 0.0;
        for (t, &lim) in self.tier_limits.iter().enumerate() {
            let allow_w = self.tier_hi[t][0] > 0.0;
            let allow_kv = self.tier_hi[t][2] > 0.0;
            if allow_w {
                cap_w += lim;
            }
            if allow_kv {
                cap_kv += lim;
            }
            if allow_w || allow_kv {
                cap_any += lim;
            }
        }
        !(w_bytes > cap_w * PRECHECK_CAP_RHS
            || kv_bytes > cap_kv * PRECHECK_CAP_RHS
            || (w_bytes + kv_bytes) > cap_any * PRECHECK_CAP_RHS)
    }

    /// Analytical lower bound on the total stage compute+read time (seconds, plus `t_const`),
    /// proven `<= placement_relaxation`. Returns `None` if capacity pre-check proves infeasibility.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn capacity_lower_bound(&self, sizes: &[u32]) -> Option<f64> {
        let mv = &self.cm.mv;
        let np = mv.num_paths();
        let all_bw = mv.all_paths_bw();
        let weights_bound = mv.weights_bound();
        let last = sizes.len() - 1;
        let layer_types = self.cm.layer_types();

        // Precompute per-path max effective tier bandwidth (capped by shared nodes on that path).
        let mut path_bw = Vec::with_capacity(np);
        for p in 0..np {
            let mut bw = 0.0_f64;
            for (t, &tp) in self.tier_path.iter().enumerate() {
                if tp == p {
                    bw = bw.max(mv.tier_bw_idx(t));
                }
            }
            for &ni in mv.path_via_idx(p) {
                let node = &mv.m.shared_nodes[ni];
                let nbw = node.bytes_per_s.get() / mv.node_sharers(node, self.plan.devices());
                bw = bw.min(nbw);
            }
            path_bw.push(bw);
        }

        let mut bw_levels: Vec<f64> = path_bw.iter().copied().filter(|&b| b > 0.0).collect();
        bw_levels.sort_by(|a, b| b.total_cmp(a));
        bw_levels.dedup();

        let type_roof: Vec<f64> = self
            .type_terms
            .iter()
            .map(|lt| {
                let read = lt.read[2]
                    + if weights_bound {
                        0.0
                    } else {
                        lt.read[0] + lt.read[1]
                    };
                lt.t_comp.max(read / all_bw)
            })
            .collect();
        let head_roof = {
            let hr = if weights_bound {
                0.0
            } else {
                self.head_bytes / all_bw
            };
            self.head_comp.max(hr)
        };

        let mut total_s = 0.0;
        let mut start = 0usize;
        let mut items: Vec<(f64, f64)> = Vec::new();
        for (s, &n) in sizes.iter().enumerate() {
            let slice = &layer_types[start..start + n as usize];
            start += n as usize;
            let has_emb = s == 0;
            let has_head = s == last;
            if !self.stage_feasible_precheck(slice, has_emb, has_head) {
                return None;
            }
            let mut stage_roof = if has_head { head_roof } else { 0.0 };
            let mut stage_const = 0.0;
            let mut w_stored = 0.0;
            let mut kv_stored = 0.0;
            for &tid in slice {
                stage_roof += type_roof[tid];
                let lt = &self.type_terms[tid];
                stage_const += lt.t_const;
                w_stored += lt.stored[0] + lt.stored[1];
                kv_stored += lt.stored[2];
            }
            if has_head {
                w_stored += self.head_bytes;
            }
            if has_emb && !self.tied_shared {
                w_stored += self.emb_bytes;
            }

            let mut stage_lb = stage_roof;
            if bw_levels.len() > 1 {
                items.clear();
                for &tid in slice {
                    let lt = &self.type_terms[tid];
                    for c in 0..3 {
                        if lt.stored[c] > 0.0 {
                            items.push((lt.read[c] / lt.stored[c], lt.stored[c]));
                        }
                    }
                }
                if has_head && self.head_bytes > 0.0 {
                    items.push((1.0, self.head_bytes));
                }
                if has_emb && !self.tied_shared && self.emb_bytes > 0.0 {
                    items.push((0.0, self.emb_bytes));
                }
                items.sort_by(|a, b| a.0.total_cmp(&b.0));

                for &thr in &bw_levels {
                    let mut fast_cap = 0.0;
                    let mut slow_bw_sum = 0.0;
                    for &bw in &path_bw {
                        if bw < thr {
                            slow_bw_sum += bw;
                        }
                    }
                    if slow_bw_sum <= 0.0 {
                        continue;
                    }
                    for (t, &lim) in self.tier_limits.iter().enumerate() {
                        if path_bw[self.tier_path[t]] >= thr
                            && (self.tier_hi[t][0] > 0.0 || self.tier_hi[t][2] > 0.0)
                        {
                            fast_cap += lim * PRECHECK_CAP_RHS;
                        }
                    }
                    let excess = (w_stored + kv_stored) - fast_cap;
                    if excess <= 0.0 {
                        continue;
                    }
                    let mut rem = excess;
                    let mut forced_read = 0.0;
                    for &(ratio, bytes) in &items {
                        let take = rem.min(bytes);
                        forced_read += take * ratio;
                        rem -= take;
                        if rem <= 0.0 {
                            break;
                        }
                    }
                    stage_lb = stage_lb.max(forced_read / slow_bw_sum);
                }
            }
            total_s += stage_lb + stage_const;
        }
        Some(total_s)
    }

    /// Solve the continuous LP relaxation of one stage by aggregating identical layer types.
    /// Mathematically identical to the unaggregated continuous LP relaxation of that stage.
    #[allow(
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::too_many_lines
    )]
    fn solve_stage_lp(&self, key: &StageLpKey) -> Result<Option<f64>, CostError> {
        let mv = &self.cm.mv;
        let nt = self.tiers.len();
        let np = mv.num_paths();
        let mut pb = RowProblem::default();

        let active: Vec<(usize, f64)> = key
            .counts
            .iter()
            .enumerate()
            .filter_map(|(tid, &cnt)| (cnt > 0).then_some((tid, cnt as f64)))
            .collect();
        let nk = active.len();

        let mut x = Vec::with_capacity(nk * 3 * nt);
        for _ in 0..nk {
            for c in 0..3 {
                for t in 0..nt {
                    x.push(pb.add_column(0.0, 0.0..=self.tier_hi[t][c]));
                }
            }
        }
        let z: Vec<_> = active
            .iter()
            .map(|&(_, cnt)| pb.add_column(cnt, 0.0..))
            .collect();
        let u: Vec<_> = (0..nk * np)
            .map(|_| pb.add_column(0.0, 0.0..=1.0))
            .collect();
        let xh: Vec<_> = if key.has_head {
            (0..nt)
                .map(|t| pb.add_column(0.0, 0.0..=self.weight_hi[t]))
                .collect()
        } else {
            Vec::new()
        };
        let zh = key.has_head.then(|| pb.add_column(1.0, 0.0..));
        let xe: Vec<_> = if key.has_emb {
            (0..nt)
                .map(|t| pb.add_column(0.0, 0.0..=self.weight_hi[t]))
                .collect()
        } else {
            Vec::new()
        };
        let xi = |k: usize, c: usize, t: usize| x[(k * 3 + c) * nt + t];

        let mut row = Vec::with_capacity(3 * nt + 2);
        for (k, &(tid, _)) in active.iter().enumerate() {
            let lt = &self.type_terms[tid];
            for c in 0..3 {
                row.clear();
                for t in 0..nt {
                    row.push((xi(k, c, t), 1.0));
                }
                pb.add_row(1.0..=1.0, &row);
            }
            pb.add_row(lt.t_comp * US.., [(z[k], 1.0)]);
            for pi in 0..np {
                let lat = self.path_lat_us[pi];
                row.clear();
                row.push((z[k], 1.0));
                row.push((u[k * np + pi], -lat));
                for t in 0..nt {
                    if self.tier_path[t] != pi {
                        continue;
                    }
                    for c in 0..3 {
                        let coef = lt.read[c] * self.tier_read_cost[t][c] * US;
                        if coef != 0.0 {
                            row.push((xi(k, c, t), -coef));
                            pb.add_row(0.0.., [(u[k * np + pi], 1.0), (xi(k, c, t), -1.0)]);
                        }
                    }
                }
                pb.add_row(0.0.., &row);
            }
            for (ni, &k_us) in self.node_k_us.iter().enumerate() {
                if self.node_tiers[ni].is_empty() {
                    continue;
                }
                row.clear();
                row.push((z[k], 1.0));
                for &t in &self.node_tiers[ni] {
                    for c in 0..3 {
                        row.push((xi(k, c, t), -lt.read[c] * k_us));
                    }
                }
                pb.add_row(0.0.., &row);
            }
        }
        if key.has_head {
            let zh = zh.expect("has_head");
            row.clear();
            for &c in &xh {
                row.push((c, 1.0));
            }
            pb.add_row(1.0..=1.0, &row);
            pb.add_row(self.head_comp * US.., [(zh, 1.0)]);
            row.clear();
            row.push((zh, 1.0));
            for (t, &c) in xh.iter().enumerate() {
                row.push((c, -self.head_bytes * self.tier_read_cost[t][0] * US));
            }
            pb.add_row(0.0.., &row);
        }
        if key.has_emb {
            row.clear();
            for &c in &xe {
                row.push((c, 1.0));
            }
            pb.add_row(1.0..=1.0, &row);
        }
        for t in 0..nt {
            let limit = self.tier_limits[t];
            row.clear();
            for (k, &(tid, cnt)) in active.iter().enumerate() {
                let lt = &self.type_terms[tid];
                for c in 0..3 {
                    let v = cnt * lt.stored[c] / limit;
                    if v != 0.0 {
                        row.push((xi(k, c, t), v));
                    }
                }
            }
            if key.has_head {
                row.push((xh[t], self.head_bytes / limit));
            }
            if key.has_emb && !self.tied_shared {
                row.push((xe[t], self.emb_bytes / limit));
            }
            pb.add_row(..=CAP_RHS, &row);
        }
        Ok(solve_problem(pb, false)?.map(|(_, obj)| obj))
    }

    /// Stage-decomposed continuous LP relaxation for `sizes`, returning per-stage lower-bound
    /// times (seconds, including each stage's `t_const`).
    pub(crate) fn relaxation_stage_times(
        &self,
        sizes: &[u32],
    ) -> Result<Option<Vec<f64>>, CostError> {
        let layer_types = self.cm.layer_types();
        let n_types = self.type_terms.len();
        let last = sizes.len() - 1;
        let mut cache: HashMap<StageLpKey, Option<f64>> = HashMap::new();
        let mut stage_times = Vec::with_capacity(sizes.len());
        let mut start = 0usize;
        for (s, &n) in sizes.iter().enumerate() {
            let slice = &layer_types[start..start + n as usize];
            start += n as usize;
            let has_emb = s == 0;
            let has_head = s == last;
            if !self.stage_feasible_precheck(slice, has_emb, has_head) {
                return Ok(None);
            }
            let mut counts = vec![0usize; n_types];
            let mut stage_const = 0.0;
            for &tid in slice {
                counts[tid] += 1;
                stage_const += self.type_terms[tid].t_const;
            }
            let key = StageLpKey {
                counts,
                has_emb,
                has_head,
            };
            let stage_obj = if let Some(&cached) = cache.get(&key) {
                cached
            } else {
                let res = self.solve_stage_lp(&key)?;
                cache.insert(key, res);
                res
            };
            let Some(obj) = stage_obj else {
                return Ok(None);
            };
            stage_times.push(obj / US + stage_const);
        }
        Ok(Some(stage_times))
    }

    /// Stage-decomposed continuous LP relaxation for `sizes` (summed across all stages).
    pub(crate) fn relaxation_for_stages(&self, sizes: &[u32]) -> Result<Option<f64>, CostError> {
        Ok(self
            .relaxation_stage_times(sizes)?
            .map(|times| times.into_iter().sum()))
    }

    /// Build the exact full-model MILP (`RowProblem`) identical in layout and coefficients to
    /// the reference formulation so HiGHS produces identical solutions on degenerate optima.
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::cast_precision_loss
    )]
    fn build_full_milp(&self, sizes: &[u32]) -> RowProblem {
        let mv = &self.cm.mv;
        let layer_types = self.cm.layer_types();
        let (nl, nt, np) = (layer_types.len(), self.tiers.len(), mv.num_paths());
        let engine = self.mode == Mode::Engine;
        let mut pb = RowProblem::default();

        let mut x = Vec::with_capacity(nl * 3 * nt);
        for _ in 0..nl {
            for c in 0..3 {
                let int = engine && c < 2;
                for t in 0..nt {
                    x.push(pb.add_column_with_integrality(0.0, 0.0..=self.tier_hi[t][c], int));
                }
            }
        }
        let z: Vec<_> = (0..nl).map(|_| pb.add_column(1.0, 0.0..)).collect();
        let u: Vec<_> = (0..nl * np)
            .map(|_| pb.add_column_with_integrality(0.0, 0.0..=1.0, true))
            .collect();
        let xh: Vec<_> = (0..nt)
            .map(|t| pb.add_column_with_integrality(0.0, 0.0..=self.weight_hi[t], engine))
            .collect();
        let zh = pb.add_column(1.0, 0.0..);
        let xe: Vec<_> = (0..nt)
            .map(|t| pb.add_column_with_integrality(0.0, 0.0..=self.weight_hi[t], engine))
            .collect();
        let xi = |l: usize, c: usize, t: usize| x[(l * 3 + c) * nt + t];

        let mut row = Vec::with_capacity(3 * nt + 2);
        for (l, &tid) in layer_types.iter().enumerate() {
            let lt = &self.type_terms[tid];
            for c in 0..3 {
                row.clear();
                for t in 0..nt {
                    row.push((xi(l, c, t), 1.0));
                }
                pb.add_row(1.0..=1.0, &row);
            }
            pb.add_row(lt.t_comp * US.., [(z[l], 1.0)]);
            for pi in 0..np {
                let lat = self.path_lat_us[pi];
                row.clear();
                row.push((z[l], 1.0));
                row.push((u[l * np + pi], -lat));
                for t in 0..nt {
                    if self.tier_path[t] != pi {
                        continue;
                    }
                    for c in 0..3 {
                        let coef = lt.read[c] * self.tier_read_cost[t][c] * US;
                        if coef != 0.0 {
                            row.push((xi(l, c, t), -coef));
                            pb.add_row(0.0.., [(u[l * np + pi], 1.0), (xi(l, c, t), -1.0)]);
                        }
                    }
                }
                pb.add_row(0.0.., &row);
            }
            for (ni, &k_us) in self.node_k_us.iter().enumerate() {
                if self.node_tiers[ni].is_empty() {
                    continue;
                }
                row.clear();
                row.push((z[l], 1.0));
                for &t in &self.node_tiers[ni] {
                    for c in 0..3 {
                        row.push((xi(l, c, t), -lt.read[c] * k_us));
                    }
                }
                pb.add_row(0.0.., &row);
            }
        }

        // Symmetry breaking between identical layers of one stage.
        let n_types = self.type_terms.len();
        let mut prev: Vec<Option<usize>> = vec![None; n_types];
        let mut start = 0usize;
        for &n in sizes {
            prev.fill(None);
            let end = start + n as usize;
            for (l, &tid) in layer_types.iter().enumerate().take(end).skip(start) {
                if let Some(m) = prev[tid] {
                    if engine {
                        row.clear();
                        for t in 1..nt {
                            let w = t as f64;
                            row.push((xi(l, 0, t), w * nt as f64));
                            row.push((xi(l, 1, t), w));
                            row.push((xi(m, 0, t), -w * nt as f64));
                            row.push((xi(m, 1, t), -w));
                        }
                        pb.add_row(0.0.., &row);
                    } else if let Some(p0) = self.first_slow_path {
                        pb.add_row(0.0.., [(u[m * np + p0], 1.0), (u[l * np + p0], -1.0)]);
                    }
                }
                prev[tid] = Some(l);
            }
            start = end;
        }

        // LM head and embedding rows.
        row.clear();
        for &c in &xh {
            row.push((c, 1.0));
        }
        pb.add_row(1.0..=1.0, &row);
        row.clear();
        for &c in &xe {
            row.push((c, 1.0));
        }
        pb.add_row(1.0..=1.0, &row);
        pb.add_row(self.head_comp * US.., [(zh, 1.0)]);
        row.clear();
        row.push((zh, 1.0));
        for (t, &c) in xh.iter().enumerate() {
            row.push((c, -self.head_bytes * self.tier_read_cost[t][0] * US));
        }
        pb.add_row(0.0.., &row);

        // Capacity per stage and tier.
        let last = sizes.len() - 1;
        let mut stage_start = 0usize;
        for (s, &n) in sizes.iter().enumerate() {
            let stage_end = stage_start + n as usize;
            for t in 0..nt {
                let limit = self.tier_limits[t];
                row.clear();
                for (l, &tid) in layer_types
                    .iter()
                    .enumerate()
                    .take(stage_end)
                    .skip(stage_start)
                {
                    let lt = &self.type_terms[tid];
                    for c in 0..3 {
                        row.push((xi(l, c, t), lt.stored[c] / limit));
                    }
                }
                if s == last {
                    row.push((xh[t], self.head_bytes / limit));
                }
                if s == 0 && !self.tied_shared {
                    row.push((xe[t], self.emb_bytes / limit));
                }
                pb.add_row(..=CAP_RHS, &row);
            }
            stage_start = stage_end;
        }
        pb
    }

    fn constant(&self) -> Result<f64, CostError> {
        let mut c: f64 = self
            .cm
            .layer_types()
            .iter()
            .map(|&tid| self.type_terms[tid].t_const)
            .sum();
        if self.plan.pp > 1 {
            let (alpha, beta) = self.cm.mv.level_for(2 * self.plan.tp * self.plan.dp)?;
            #[allow(clippy::cast_precision_loss)]
            let h = self.cm.model.hidden as f64;
            c += f64::from(self.plan.pp)
                * (alpha + self.max_tokens * h * self.plan.act_format.bits() / 8.0 / beta);
            // Each extra stage's engine step overhead (decision 0013): placement-independent.
            c += f64::from(self.plan.pp - 1)
                * self.cm.stage_overhead(&self.plan, self.mode == Mode::Hal);
        }
        Ok(c)
    }

    /// Place `plan_override` (same split as `self.plan`, possibly different `stage_layers`)
    /// evaluating the resulting plan on `eval_state`.
    pub(crate) fn place_for_stages(
        &self,
        plan_override: &Plan,
        eval_state: &State,
    ) -> Result<Option<Placed>, CostError> {
        let nl = self.cm.model.layers.len();
        let nt = self.tiers.len();
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan_override.stages(nl as u32)?;
        let layer_types = self.cm.layer_types();
        let last = sizes.len() - 1;

        let mut start = 0usize;
        for (s, &n) in sizes.iter().enumerate() {
            let slice = &layer_types[start..start + n as usize];
            start += n as usize;
            if !self.stage_feasible_precheck(slice, s == 0, s == last) {
                return Ok(None);
            }
        }

        let pb = self.build_full_milp(&sizes);
        let Some((xs, fun)) = solve_problem(pb, true)? else {
            return Ok(None);
        };
        let frac = |vals: &[f64]| -> Fractions {
            let v: Vec<f64> = vals
                .iter()
                .map(|x| if *x < 1e-6 { 0.0 } else { *x })
                .collect();
            let s: f64 = v.iter().sum();
            self.tiers
                .iter()
                .zip(&v)
                .filter(|(_, x)| **x > 0.0)
                .map(|(t, x)| (t.clone(), x / s))
                .collect()
        };
        let mut layer_placement = BTreeMap::new();
        for (l, layer) in self.cm.model.layers.iter().enumerate() {
            let get = |c: usize| frac(&xs[(l * 3 + c) * nt..(l * 3 + c + 1) * nt]);
            let (w, e, kv) = (get(0), get(1), get(2));
            let mut classes: BTreeMap<String, Fractions> = BTreeMap::new();
            for t in &layer.tensors {
                if t.shard != Shard::Expert {
                    classes.insert(super::step::class_name(t.class).to_owned(), w.clone());
                }
            }
            classes.insert("expert".into(), e);
            classes.insert("kv".into(), kv);
            layer_placement.insert(layer.index.to_string(), classes);
        }
        let base = nl * 3 * nt + nl + nl * self.cm.mv.num_paths();
        let mut placement = plan_override.placement.clone();
        placement.insert("lm_head".into(), frac(&xs[base..base + nt]));
        placement.insert(
            "embedding".into(),
            frac(&xs[(base + nt + 1)..=(base + 2 * nt)]),
        );
        let placed = Plan {
            layer_placement,
            placement,
            default_placement: Some([(self.tiers[0].clone(), 1.0)].into_iter().collect()),
            expert_tiers: None,
            ..plan_override.clone()
        };
        let step = self.cm.step(&placed, eval_state, self.mode == Mode::Hal)?;
        let objective_s = fun / US + self.constant()?;
        Ok(Some(Placed {
            plan: placed,
            step,
            objective_s,
        }))
    }
}

fn solve_problem(pb: RowProblem, mip: bool) -> Result<Option<(Vec<f64>, f64)>, CostError> {
    let mut model = pb.optimise(Sense::Minimise);
    model.make_quiet();
    if mip {
        model.set_option("mip_rel_gap", 1e-6);
        model.set_option("time_limit", 60.0);
    }
    let solved = model.solve();
    match solved.status() {
        HighsModelStatus::Optimal => Ok(Some((
            solved.get_solution().columns().to_vec(),
            solved.objective_value(),
        ))),
        HighsModelStatus::Infeasible => Ok(None),
        other => Err(CostError::Plan(format!(
            "placement solver failed: {other:?}"
        ))),
    }
}

impl CostModel<'_> {
    /// LP relaxation: a lower bound on the summed layer and head time of `plan`'s split over
    /// every placement; `None` if nothing fits even fractionally.
    ///
    /// # Errors
    /// If the plan is inconsistent or the solver fails.
    pub fn placement_relaxation(
        &self,
        plan: &Plan,
        state: &State,
        mode: Mode,
    ) -> Result<Option<f64>, CostError> {
        let padded = self.padded(state)?;
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(self.model.layers.len() as u32)?;
        let ctx = PlacementContext::new(self, plan, &padded, mode)?;
        ctx.relaxation_for_stages(&sizes)
    }

    /// Optimal per-layer placement for `plan`'s split; `None` if nothing fits.
    ///
    /// # Errors
    /// If the plan is inconsistent or the solver fails (never silently: a solver error is not
    /// "infeasible").
    pub fn place(
        &self,
        plan: &Plan,
        state: &State,
        mode: Mode,
    ) -> Result<Option<Placed>, CostError> {
        // Coefficients at the compiled (padded) shape; the placed plan is evaluated on `state`.
        let padded = self.padded(state)?;
        let ctx = PlacementContext::new(self, plan, &padded, mode)?;
        ctx.place_for_stages(plan, state)
    }
}
