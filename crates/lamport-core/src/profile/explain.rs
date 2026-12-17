//! Explanations (`engine-profiles.md` §8): for every split of a device count, the engine's
//! verdict, the rules a refused split breaks, the nearest legal split, and model counterfactuals.
//! These are the value of a head count or width, below and above the model's, at which the
//! failing rule would hold. Everything comes from the same rule evaluation the search uses.

use serde::Serialize;

use super::{EngineTarget, Override, Profile, Refusal, check_rule, expr};
use crate::cost::{Inventory, Plan};
use crate::model::facts::CheckpointFacts;
use crate::model::sharding::Descriptor;

/// A split: devices = `tp·dp·pp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Split {
    /// Tensor parallelism.
    pub tp: u32,
    /// Data parallelism.
    pub dp: u32,
    /// Pipeline stages.
    pub pp: u32,
    /// Expert parallelism.
    pub ep: bool,
}

impl Split {
    /// Devices the split uses.
    #[must_use]
    pub fn devices(&self) -> u32 {
        self.tp * self.dp * self.pp
    }

    fn plan(&self) -> Plan {
        Plan {
            tp: self.tp,
            dp: self.dp,
            pp: self.pp,
            expert_parallel: self.ep,
            ..Plan::default()
        }
    }

    fn distance(&self, o: &Self) -> (u32, bool, u32) {
        (
            self.tp.abs_diff(o.tp) + self.dp.abs_diff(o.dp) + self.pp.abs_diff(o.pp),
            self.ep != o.ep,
            o.tp,
        )
    }
}

/// A value of one descriptor field at which a failing rule would hold.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Counterfactual {
    /// The rule.
    pub rule: String,
    /// The module it failed on.
    pub module: String,
    /// The field varied: `heads.q`, `heads.kv`, `part` or `in_dim`.
    pub field: String,
    /// The model's value.
    pub value: u64,
    /// The nearest passing value below, if any in `[1, value)`.
    pub below: Option<u64>,
    /// The nearest passing value above, if any in `(value, 4·value]`.
    pub above: Option<u64>,
}

/// One split's verdict for one engine.
#[derive(Clone, Debug, Serialize)]
pub struct Verdict {
    /// The split.
    pub split: Split,
    /// Rules it breaks (empty = legal), one per rule id.
    pub refusals: Vec<RefusalOut>,
    /// The nearest legal split, if refused and one exists nearby.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nearest: Option<Split>,
    /// Model values at which each failing rule would hold.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub counterfactuals: Vec<Counterfactual>,
    /// Launch knobs that alone make the engine accept the split.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub knob_fixes: Vec<KnobFix>,
}

/// A launch knob that would make a refused split legal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct KnobFix {
    /// Knob name.
    pub knob: String,
    /// The engine argv it adds.
    pub flag: Vec<String>,
    /// Same service (`true`), or it changes what the engine accepts (opt-in only).
    pub transparent: bool,
    /// What it does and costs.
    pub note: String,
}

/// A refusal, serialised.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RefusalOut {
    /// Rule id (`hand_coded` for an engine without a profile).
    pub rule: String,
    /// Module it failed on.
    pub module: String,
    /// Source in the engine, or the hand-coded message.
    pub source: String,
}

/// The splits of `n` devices in the search's default space: `tp·dp·pp = n`, `pp` at most the
/// layer count, and an EP variant for MoE models when `tp·dp > 1`.
#[must_use]
pub fn domain(model: &Inventory, n: u32) -> Vec<Split> {
    let moe = model.layers.iter().any(|l| l.moe.is_some());
    let layers = u32::try_from(model.layers.len()).unwrap_or(u32::MAX);
    let mut out = Vec::new();
    for tp in (1..=n).filter(|d| n.is_multiple_of(*d)) {
        let rest = n / tp;
        for dp in (1..=rest).filter(|d| rest.is_multiple_of(*d)) {
            let pp = rest / dp;
            if pp > layers {
                continue;
            }
            out.push(Split {
                tp,
                dp,
                pp,
                ep: false,
            });
            if moe && tp * dp > 1 {
                out.push(Split {
                    tp,
                    dp,
                    pp,
                    ep: true,
                });
            }
        }
    }
    out
}

impl Profile {
    /// Model counterfactuals for one refusal: for each head count or width the failing rule
    /// reads, the nearest values below and above (within `[1, 4·value]`) at which it holds on
    /// that module, all else equal.
    #[must_use]
    pub fn counterfactuals(
        &self,
        descriptors: &[Descriptor],
        facts: &CheckpointFacts,
        plan: &Plan,
        knobs: &std::collections::BTreeSet<String>,
        refusal: &Refusal,
    ) -> Vec<Counterfactual> {
        let (cfg, sizes, _) = self.group_sizes(plan, knobs);
        let Some(rule) = self.active_rules(facts).find(|r| r.id == refusal.rule) else {
            return Vec::new();
        };
        let Some(&group) = sizes.get(rule.group.as_str()) else {
            return Vec::new();
        };
        let Some(d) = descriptors
            .iter()
            .find(|d| d.module == refusal.module && self.applies(rule, d))
        else {
            return Vec::new();
        };
        let mut names = Vec::new();
        expr::names(&rule.check, &mut names);
        let mut out = Vec::new();
        for field in ["heads.q", "heads.kv", "part", "in_dim"] {
            if !names.iter().any(|n| n == field) {
                continue;
            }
            let value = match field {
                "heads.q" => u64::from(d.heads.q),
                "heads.kv" => u64::from(d.heads.kv),
                "part" => d.parts[0],
                _ => d.in_dim,
            };
            if value == 0 {
                continue;
            }
            let holds = |v: u64| {
                let ov = match field {
                    "heads.q" => Override {
                        heads_q: Some(v),
                        ..Override::default()
                    },
                    "heads.kv" => Override {
                        heads_kv: Some(v),
                        ..Override::default()
                    },
                    "part" => Override {
                        part: Some(v),
                        ..Override::default()
                    },
                    _ => Override {
                        in_dim: Some(v),
                        ..Override::default()
                    },
                };
                check_rule(rule, d, group, &cfg, knobs, &ov) == Ok(true)
            };
            out.push(Counterfactual {
                rule: rule.id.clone(),
                module: d.module.clone(),
                field: field.to_owned(),
                value,
                below: (1..value).rev().find(|v| holds(*v)),
                above: (value + 1..=value.saturating_mul(4)).find(|v| holds(*v)),
            });
        }
        out
    }
}

impl EngineTarget {
    fn records(&self, model: &Inventory, plan: &Plan) -> Vec<RefusalOut> {
        let Some(p) = &self.profile else {
            let mut out: Vec<RefusalOut> = model
                .tp_units
                .iter()
                .filter(|u| !u.admits(plan.tp, plan.expert_parallel))
                .map(|u| RefusalOut {
                    rule: "whole_units".to_owned(),
                    module: u.what.to_owned(),
                    source: format!("{} {} don't split over TP {}", u.count, u.what, plan.tp),
                })
                .collect();
            out.extend(
                crate::engine::refusals(model, plan, self.engine)
                    .into_iter()
                    .map(|m| RefusalOut {
                        rule: "hand_coded".to_owned(),
                        module: String::new(),
                        source: m,
                    }),
            );
            return out;
        };
        let mut seen = std::collections::BTreeSet::new();
        p.refusals_with(&self.descriptors, &self.facts, plan, &self.knobs)
            .into_iter()
            .filter(|r| seen.insert(r.rule.clone()))
            .map(|r| RefusalOut {
                rule: r.rule,
                module: r.module,
                source: r.source,
            })
            .collect()
    }

    /// Every split of `n` devices with this engine's verdict, the nearest legal split for each
    /// refused one (same device count first, then up to `n` devices either side), and model
    /// counterfactuals. O(splits × rules × descriptors), plus the outward search.
    #[must_use]
    pub fn explain(&self, model: &Inventory, n: u32) -> Vec<Verdict> {
        let verdicts: Vec<(Split, Vec<RefusalOut>)> = domain(model, n)
            .into_iter()
            .map(|s| (s, self.records(model, &s.plan())))
            .collect();
        let legal_at = |m: u32| -> Vec<Split> {
            domain(model, m)
                .into_iter()
                .filter(|s| self.records(model, &s.plan()).is_empty())
                .collect()
        };
        let here: Vec<Split> = verdicts
            .iter()
            .filter(|v| v.1.is_empty())
            .map(|v| v.0)
            .collect();
        let mut around: Option<Vec<Split>> = None;
        verdicts
            .iter()
            .map(|(split, refusals)| {
                let mut nearest = None;
                let mut counterfactuals = Vec::new();
                let mut knob_fixes = Vec::new();
                if !refusals.is_empty() {
                    nearest = here.iter().min_by_key(|o| split.distance(o)).copied();
                    if nearest.is_none() {
                        let pool = around.get_or_insert_with(|| {
                            (1..=n)
                                .flat_map(|k| [n.checked_sub(k), Some(n + k)])
                                .flatten()
                                .filter(|m| *m >= 1)
                                .map(&legal_at)
                                .find(|l| !l.is_empty())
                                .unwrap_or_default()
                        });
                        nearest = pool.iter().min_by_key(|o| split.distance(o)).copied();
                    }
                    knob_fixes = self
                        .knob_fixes(&split.plan())
                        .into_iter()
                        .map(|k| KnobFix {
                            knob: k.name,
                            flag: k.flag,
                            transparent: k.transparent,
                            note: k.note,
                        })
                        .collect();
                    if let Some(p) = &self.profile {
                        let plan = split.plan();
                        let mut seen = std::collections::BTreeSet::new();
                        for r in p.refusals_with(&self.descriptors, &self.facts, &plan, &self.knobs)
                        {
                            if seen.insert((r.rule.clone(), r.module.clone())) {
                                counterfactuals.extend(p.counterfactuals(
                                    &self.descriptors,
                                    &self.facts,
                                    &plan,
                                    &self.knobs,
                                    &r,
                                ));
                            }
                        }
                        // The same rule on two modules of equal width (embedding, LM head).
                        counterfactuals.dedup_by(|a, b| {
                            (&a.rule, &a.field, a.value) == (&b.rule, &b.field, b.value)
                        });
                    }
                }
                Verdict {
                    split: *split,
                    refusals: refusals.clone(),
                    nearest,
                    counterfactuals,
                    knob_fixes,
                }
            })
            .collect()
    }
}

/// What one head count or width must be for the engine to accept every TP size asked for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CodesignField {
    /// Module the field belongs to.
    pub module: String,
    /// The field: `heads.q`, `heads.kv`, `part` or `in_dim`.
    pub field: String,
    /// The model's value.
    pub value: u64,
    /// Whether the model's value already passes.
    pub passes: bool,
    /// Every multiple of this passes (and no larger value outside them), if the passing values
    /// follow that pattern within the range searched.
    pub multiple_of: Option<u64>,
    /// Passing values below `multiple_of` (or all passing values searched when there is no
    /// pattern).
    pub also: Vec<u64>,
    /// The nearest passing values below and above the model's, when it fails.
    pub nearest: (Option<u64>, Option<u64>),
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A descriptor's value of `field`.
fn field_value(d: &Descriptor, field: &str) -> u64 {
    match field {
        "heads.q" => u64::from(d.heads.q),
        "heads.kv" => u64::from(d.heads.kv),
        "part" => d.parts[0],
        _ => d.in_dim,
    }
}

/// An override setting `field` to `v`.
fn override_field(field: &str, v: u64) -> Override {
    let mut ov = Override::default();
    match field {
        "heads.q" => ov.heads_q = Some(v),
        "heads.kv" => ov.heads_kv = Some(v),
        "part" => ov.part = Some(v),
        _ => ov.in_dim = Some(v),
    }
    ov
}

/// Summarise the passing values in `[1, limit]`: the least `m` whose multiples are exactly the
/// passing values from `m` on, and the passing values below it.
fn summarise(ok: &[u64], limit: u64) -> (Option<u64>, Vec<u64>) {
    let multiple_of = ok.iter().copied().find(|&m| {
        ok.iter().filter(|&&v| v >= m).all(|v| v % m == 0)
            && (1..=limit / m).all(|k| ok.contains(&(k * m)))
    });
    let also = match multiple_of {
        Some(m) => ok.iter().copied().filter(|&v| v < m).collect(),
        None => ok.iter().copied().take(32).collect(),
    };
    (multiple_of, also)
}

impl EngineTarget {
    /// The co-design query (`engine-profiles.md` §8): for each head count and width a rule
    /// reads, the values at which every rule reading it holds on that module for every TP size
    /// in `tps` (DP 1, PP 1, no EP), all else as in the model. Values are searched in
    /// `[1, 4·lcm(tps)]` and summarised as a multiple plus exceptions, with the nearest passing
    /// values when the model's fails. Empty for an engine without a profile.
    #[must_use]
    pub fn codesign(&self, tps: &[u32]) -> Vec<CodesignField> {
        let Some(p) = &self.profile else {
            return Vec::new();
        };
        let lcm = tps
            .iter()
            .map(|t| u64::from((*t).max(1)))
            .fold(1u64, |a, b| a / gcd(a, b) * b);
        let limit = lcm.saturating_mul(4).min(1 << 16);
        let plans: Vec<Plan> = tps
            .iter()
            .map(|&tp| {
                Split {
                    tp,
                    dp: 1,
                    pp: 1,
                    ep: false,
                }
                .plan()
            })
            .collect();
        let mut out: Vec<CodesignField> = Vec::new();
        for d in self.descriptors.iter() {
            for field in ["heads.q", "heads.kv", "part", "in_dim"] {
                let Some(f) = self.codesign_field(p, d, field, &plans, limit) else {
                    continue;
                };
                if !out
                    .iter()
                    .any(|o| o.module == f.module && o.field == f.field && o.value == f.value)
                {
                    out.push(f);
                }
            }
        }
        out
    }

    /// One field of one descriptor for [`Self::codesign`]; `None` when no rule reads it or the
    /// model has none.
    fn codesign_field(
        &self,
        p: &Profile,
        d: &Descriptor,
        field: &str,
        plans: &[Plan],
        limit: u64,
    ) -> Option<CodesignField> {
        // All else equal: only the rules that read this field.
        let reading: Vec<_> = p
            .active_rules(&self.facts)
            .filter(|r| p.applies(r, d))
            .filter(|r| {
                let mut n = Vec::new();
                expr::names(&r.check, &mut n);
                n.iter().any(|x| x == field)
            })
            .collect();
        let value = field_value(d, field);
        if reading.is_empty() || value == 0 {
            return None;
        }
        let passes = |v: u64| {
            plans.iter().all(|plan| {
                let (cfg, sizes, _) = p.group_sizes(plan, &self.knobs);
                reading.iter().all(|r| {
                    sizes.get(r.group.as_str()).is_none_or(|&group| {
                        check_rule(r, d, group, &cfg, &self.knobs, &override_field(field, v))
                            == Ok(true)
                    })
                })
            })
        };
        let ok: Vec<u64> = (1..=limit).filter(|v| passes(*v)).collect();
        let (multiple_of, also) = summarise(&ok, limit);
        let model_passes = passes(value);
        let span = value.max(limit);
        let nearest = if model_passes {
            (None, None)
        } else {
            (
                (value.saturating_sub(span).max(1)..value)
                    .rev()
                    .find(|v| passes(*v)),
                (value + 1..=value.saturating_add(span)).find(|v| passes(*v)),
            )
        };
        Some(CodesignField {
            module: d.module.clone(),
            field: field.to_owned(),
            value,
            passes: model_passes,
            multiple_of,
            also,
            nearest,
        })
    }
}
