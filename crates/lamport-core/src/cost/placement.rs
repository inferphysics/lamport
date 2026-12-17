//! Placement MILP (`architecture.md` §4.3): tier fractions per layer for one split.
//!
//! Port of `python/lamport/reference/placement.py`; the parity test compares objectives. For a
//! fixed split and state, minimise `Σ_l z_l + z_head` subject to
//! `z_l ≥ t_comp_l`, `z_l ≥ Σ_{t on p} bytes_{l,t}/bw_t + lat_p·u_{l,p}` per path,
//! `z_l ≥ sharers·Σ_{t via n} bytes_{l,t}/bw_n` per shared node, and per-stage capacity, with
//! binary path-use indicators `u`. Exact for the cost model up to the MIP gap (1e-6).
//! Capacity rows are normalised to tier limits (byte-scaled rows next to microsecond rows break
//! the solver's numerics). Classes per layer are `[weights, expert, kv]`. Size: O(L·(3T + P)) columns for L layers, T tiers, P paths.

use std::collections::BTreeMap;

use highs::{HighsModelStatus, RowProblem, Sense};

use super::inventory::Shard;
use super::{CostError, CostModel, Fractions, LayerTerms, Plan, State, StepResult};
use crate::machine::{TierKind, Use};

/// Seconds → microseconds, for conditioning.
const US: f64 = 1e6;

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

struct Builder<'c, 'a> {
    cm: &'c CostModel<'a>,
    plan: &'c Plan,
    mode: Mode,
    tiers: Vec<String>,
    paths: Vec<String>,
    stage_of: Vec<usize>,
    terms: Vec<LayerTerms>,
    /// Stored bytes per layer and tier, `[weights, expert, kv]`: `terms[l].stored` for a tier
    /// of the device's own, once per copy for a pooled tier (`cost-model.md` §14).
    stored: Vec<Vec<[f64; 3]>>,
    head_bytes: f64,
    /// Embedding plus vision encoder bytes, stored on the first stage.
    emb_bytes: f64,
    head_comp: f64,
    max_tokens: f64,
}

impl<'c, 'a> Builder<'c, 'a> {
    fn new(
        cm: &'c CostModel<'a>,
        plan: &'c Plan,
        state: &State,
        mode: Mode,
    ) -> Result<Self, CostError> {
        let tiers: Vec<String> = cm.mv.tier_order().map(str::to_owned).collect();
        let paths: Vec<String> = cm.mv.m.device.paths.iter().map(|p| p.id.clone()).collect();
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(cm.model.layers.len() as u32)?;
        let stage_of: Vec<usize> = sizes
            .iter()
            .enumerate()
            .flat_map(|(s, n)| std::iter::repeat_n(s, *n as usize))
            .collect();
        let mut cache: Vec<(super::Layer, LayerTerms)> = Vec::new();
        let mut terms = Vec::with_capacity(cm.model.layers.len());
        for layer in &cm.model.layers {
            let key = super::Layer {
                index: 0,
                ..layer.clone()
            };
            if let Some((_, t)) = cache.iter().find(|(k, _)| *k == key) {
                terms.push(*t);
            } else {
                let t = cm.layer_terms(layer, plan, state)?;
                cache.push((key, t));
                terms.push(t);
            }
        }
        let (head_bytes, head_comp, max_tokens) = cm.head_terms(plan, state);
        // Pooled tiers: the per-layer stored bytes depend on the tier's sharers; memoised per
        // distinct layer and sharer count.
        let sharers: Vec<u32> = tiers.iter().map(|t| cm.tier_sharers(t, plan)).collect();
        let mut memo: Vec<(super::Layer, u32, [f64; 3])> = Vec::new();
        let mut stored = Vec::with_capacity(terms.len());
        for (layer, lt) in cm.model.layers.iter().zip(&terms) {
            let mut row = Vec::with_capacity(tiers.len());
            for &s in &sharers {
                if s == 1 {
                    row.push(lt.stored);
                    continue;
                }
                let key = super::Layer {
                    index: 0,
                    ..layer.clone()
                };
                if let Some((_, _, v)) = memo.iter().find(|(k, ks, _)| *ks == s && *k == key) {
                    row.push(*v);
                } else {
                    let v = cm.layer_stored(layer, plan, state, s);
                    memo.push((key, s, v));
                    row.push(v);
                }
            }
            stored.push(row);
        }
        Ok(Self {
            cm,
            plan,
            mode,
            tiers,
            paths,
            stage_of,
            terms,
            stored,
            head_bytes,
            emb_bytes: cm.embedding_bytes(plan),
            head_comp,
            max_tokens,
        })
    }

    /// Seconds per byte of class `c` read from tier `t` (0 for resident weights in IMC).
    fn read_cost(&self, c: usize, t: usize) -> f64 {
        if self.cm.mv.weights_bound() && c < 2 && t == 0 {
            return 0.0;
        }
        let tier = self.cm.mv.tier(&self.tiers[t]).expect("machine tier");
        1.0 / self.cm.mv.tier_bw(tier)
    }

    // `c` indexes both the class terms and the column layout, so range loops are clearer.
    #[allow(clippy::too_many_lines, clippy::needless_range_loop)]
    fn problem(&self, integral: bool) -> (RowProblem, Vars) {
        let mv = &self.cm.mv;
        let (nl, nt, np) = (self.terms.len(), self.tiers.len(), self.paths.len());
        let engine = self.mode == Mode::Engine;
        let no_host_kv = engine && !mv.m.capabilities.decode_from_host;
        let mut pb = RowProblem::default();
        let tier = |t: usize| mv.tier(&self.tiers[t]).expect("machine tier");
        let mut x = Vec::with_capacity(nl * 3 * nt);
        for _ in 0..nl {
            for c in 0..3 {
                for t in 0..nt {
                    let tr = tier(t);
                    let hi = if c < 2 {
                        if tr.uses.contains(&Use::Weights) {
                            1.0
                        } else {
                            0.0
                        }
                    } else if !tr.uses.contains(&Use::Kv)
                        || (no_host_kv
                            && matches!(
                                tr.kind,
                                TierKind::Host | TierKind::Nvme | TierKind::RemoteStore
                            ))
                    {
                        0.0
                    } else {
                        1.0
                    };
                    let int = integral && engine && c < 2;
                    x.push(pb.add_column_with_integrality(0.0, 0.0..=hi, int));
                }
            }
        }
        let z: Vec<_> = (0..nl).map(|_| pb.add_column(1.0, 0.0..)).collect();
        let u: Vec<_> = (0..nl * np)
            .map(|_| pb.add_column_with_integrality(0.0, 0.0..=1.0, integral))
            .collect();
        let weight_hi = |t: usize| {
            if tier(t).uses.contains(&Use::Weights) {
                1.0
            } else {
                0.0
            }
        };
        let xh: Vec<_> = (0..nt)
            .map(|t| pb.add_column_with_integrality(0.0, 0.0..=weight_hi(t), integral && engine))
            .collect();
        let zh = pb.add_column(1.0, 0.0..);
        let xe: Vec<_> = (0..nt)
            .map(|t| pb.add_column_with_integrality(0.0, 0.0..=weight_hi(t), integral && engine))
            .collect();
        let xi = |l: usize, c: usize, t: usize| x[(l * 3 + c) * nt + t];

        for (l, lt) in self.terms.iter().enumerate() {
            for c in 0..3 {
                let row: Vec<_> = (0..nt).map(|t| (xi(l, c, t), 1.0)).collect();
                pb.add_row(1.0..=1.0, &row);
            }
            pb.add_row(lt.t_comp * US.., [(z[l], 1.0)]);
            for (pi, pid) in self.paths.iter().enumerate() {
                let lat = mv.path_latency_s(pid);
                let mut row = vec![(z[l], 1.0), (u[l * np + pi], -lat * US)];
                for t in 0..nt {
                    if tier(t).path != *pid {
                        continue;
                    }
                    for c in 0..3 {
                        let coef = lt.read[c] * self.read_cost(c, t) * US;
                        if coef != 0.0 {
                            row.push((xi(l, c, t), -coef));
                            pb.add_row(0.0.., [(u[l * np + pi], 1.0), (xi(l, c, t), -1.0)]);
                        }
                    }
                }
                pb.add_row(0.0.., &row);
            }
            for node in &mv.m.shared_nodes {
                let k = mv.node_sharers(node, self.plan.devices()) / node.bytes_per_s.get() * US;
                let mut row = vec![(z[l], 1.0)];
                for t in 0..nt {
                    if mv.path(&tier(t).path).via.contains(&node.id) {
                        for c in 0..3 {
                            row.push((xi(l, c, t), -lt.read[c] * k));
                        }
                    }
                }
                if row.len() > 1 {
                    pb.add_row(0.0.., &row);
                }
            }
        }
        // Symmetry breaking between identical layers of one stage (every row is symmetric under
        // permuting them, so ordering each class's members loses no optimum). Engine mode orders
        // the whole-layer tier choice, `Σ_t t·(nt·x_w + x_e)`, which is the configuration index
        // of the one-hot binaries; otherwise the first slow path's use (see the reference).
        let first_path = &tier(0).path;
        let p0 = self.paths.iter().position(|p| p != first_path);
        let mut prev: Vec<(super::Layer, usize, usize)> = Vec::new();
        for l in 0..nl {
            let key = super::Layer {
                index: 0,
                ..self.cm.model.layers[l].clone()
            };
            let s = self.stage_of[l];
            let pos = prev.iter().position(|(k, ps, _)| *ps == s && *k == key);
            if let Some(i) = pos {
                let m = prev[i].2;
                if engine {
                    let mut row = Vec::with_capacity(4 * nt);
                    #[allow(clippy::cast_precision_loss)]
                    for t in 1..nt {
                        let w = t as f64;
                        row.push((xi(l, 0, t), w * nt as f64));
                        row.push((xi(l, 1, t), w));
                        row.push((xi(m, 0, t), -w * nt as f64));
                        row.push((xi(m, 1, t), -w));
                    }
                    pb.add_row(0.0.., &row);
                } else if let Some(p0) = p0 {
                    pb.add_row(0.0.., [(u[m * np + p0], 1.0), (u[l * np + p0], -1.0)]);
                }
                prev[i].2 = l;
            } else {
                prev.push((key, s, l));
            }
        }
        // LM head (read every step on the last stage) and embedding (stored on the first stage).
        pb.add_row(1.0..=1.0, xh.iter().map(|c| (*c, 1.0)).collect::<Vec<_>>());
        pb.add_row(1.0..=1.0, xe.iter().map(|c| (*c, 1.0)).collect::<Vec<_>>());
        pb.add_row(self.head_comp * US.., [(zh, 1.0)]);
        let mut row = vec![(zh, 1.0)];
        for (t, c) in xh.iter().enumerate() {
            row.push((*c, -self.head_bytes * self.read_cost(0, t) * US));
        }
        pb.add_row(0.0.., &row);
        // Capacity per stage and tier, in units of the tier's usable limit.
        let last = self.plan.pp as usize - 1;
        let tied_shared = self.cm.tied_shared(self.plan);
        for s in 0..self.plan.pp as usize {
            for t in 0..nt {
                let tr = tier(t);
                let kind = serde_json::to_value(tr.kind)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_default();
                let limit = tr.capacity_bytes.get()
                    * (1.0
                        - self
                            .cm
                            .calib
                            .reserve_fraction
                            .get(&kind)
                            .copied()
                            .unwrap_or(0.0));
                let mut row = Vec::new();
                for (l, st) in self.stored.iter().enumerate() {
                    if self.stage_of[l] == s {
                        for c in 0..3 {
                            row.push((xi(l, c, t), st[t][c] / limit));
                        }
                    }
                }
                if s == last {
                    row.push((xh[t], self.head_bytes / limit));
                }
                if s == 0 && !tied_shared {
                    row.push((xe[t], self.emb_bytes / limit));
                }
                pb.add_row(..=1.0 - 1e-6, &row);
            }
        }
        (pb, Vars { nl, nt })
    }

    fn constant(&self) -> Result<f64, CostError> {
        let mut c: f64 = self.terms.iter().map(|t| t.t_const).sum();
        if self.plan.pp > 1 {
            let (alpha, beta) = self.cm.mv.level_for(2 * self.plan.tp * self.plan.dp)?;
            #[allow(clippy::cast_precision_loss)]
            let h = self.cm.model.hidden as f64;
            c += f64::from(self.plan.pp)
                * (alpha + self.max_tokens * h * self.plan.act_format.bits() / 8.0 / beta);
            // Each extra stage's engine step overhead (decision 0013): placement-independent.
            c += f64::from(self.plan.pp - 1)
                * self.cm.stage_overhead(self.plan, self.mode == Mode::Hal);
        }
        Ok(c)
    }
}

struct Vars {
    nl: usize,
    nt: usize,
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
        let b = Builder::new(self, plan, &self.padded(state)?, mode)?;
        let (pb, _) = b.problem(false);
        Ok(match solve_problem(pb, false)? {
            Some((_, fun)) => Some(fun / US + b.terms.iter().map(|t| t.t_const).sum::<f64>()),
            None => None,
        })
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
        let b = Builder::new(self, plan, &self.padded(state)?, mode)?;
        let (pb, vars) = b.problem(true);
        let Some((xs, fun)) = solve_problem(pb, true)? else {
            return Ok(None);
        };
        let nt = vars.nt;
        let frac = |vals: &[f64]| -> Fractions {
            // Drop slivers below the MIP tolerance (see the reference).
            let v: Vec<f64> = vals
                .iter()
                .map(|x| if *x < 1e-6 { 0.0 } else { *x })
                .collect();
            let s: f64 = v.iter().sum();
            b.tiers
                .iter()
                .zip(&v)
                .filter(|(_, x)| **x > 0.0)
                .map(|(t, x)| (t.clone(), x / s))
                .collect()
        };
        let mut layer_placement = BTreeMap::new();
        for (l, layer) in self.model.layers.iter().enumerate() {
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
        let base = vars.nl * 3 * nt + vars.nl + vars.nl * b.paths.len();
        let mut placement = plan.placement.clone();
        placement.insert("lm_head".into(), frac(&xs[base..base + nt]));
        placement.insert(
            "embedding".into(),
            frac(&xs[(base + nt + 1)..=(base + 2 * nt)]),
        );
        let placed = Plan {
            layer_placement,
            placement,
            default_placement: Some([(b.tiers[0].clone(), 1.0)].into_iter().collect()),
            expert_tiers: None,
            ..plan.clone()
        };
        let step = self.step(&placed, state, b.mode == Mode::Hal)?;
        let objective_s = fun / US + b.constant()?;
        Ok(Some(Placed {
            plan: placed,
            step,
            objective_s,
        }))
    }
}
