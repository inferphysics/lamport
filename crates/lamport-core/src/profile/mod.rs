//! Engine profiles (`engine-profile-v1`, `engine-profiles.md` §6–§7): an engine version's
//! tensor-parallel legality rules as data, one YAML file per engine version, embedded in the
//! binary.
//!
//! A profile maps one engine instance's arguments ([`EngineConfig`]) to group sizes per
//! primitive class (`groups`), and states rules on sharding primitives
//! ([`crate::model::sharding`]), each with a source in the engine's code. A rule is a boolean
//! expression in the closed language of [`expr`], checked when the profile loads. A split is
//! legal for the engine when every rule holds on every descriptor it applies to. A rule that
//! fails, or can't be evaluated, refuses the split and names its source.

pub mod explain;
pub mod expr;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::Deserialize;

use crate::cost::{Inventory, Plan};
use crate::engine::{Engine, EngineConfig, launch_config};
use crate::model::ModelSpec;
use crate::model::facts::{CheckpointFacts, Quant};
use crate::model::sharding::{Descriptor, Primitive, Role, descriptors};
use expr::{Expr, Ty, Value};

/// Largest profile file accepted.
const MAX_FILE_BYTES: usize = 1 << 20;

/// vLLM 0.34.0 (`engines/vllm/0.34.0.yaml`).
pub const VLLM_0_34_0: &str = include_str!("../../../../engines/vllm/0.34.0.yaml");

/// A profile that failed to load.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    /// Not valid YAML for the schema, or too large.
    #[error("{0}")]
    Parse(String),
    /// Parsed, but inconsistent: an unknown name, a type error, a duplicate id.
    #[error("{0}")]
    Invalid(String),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileSource {
    file: String,
    symbol: String,
    cond: String,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct FileSelector {
    primitive: String,
    #[serde(default)]
    quant: Option<String>,
    #[serde(default)]
    merged: Option<bool>,
}

#[derive(Deserialize, Default, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
enum FileEffect {
    #[default]
    Refuse,
    RefuseUnchecked,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileRule {
    id: String,
    on: FileSelector,
    group: String,
    check: String,
    #[serde(default)]
    each_part: bool,
    #[serde(default)]
    effect: FileEffect,
    #[serde(default)]
    reason: Option<String>,
    source: FileSource,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct FileArch {
    #[serde(default)]
    skip: Vec<String>,
    #[serde(default)]
    extra: Vec<FileRule>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    schema: String,
    engine: String,
    version: String,
    applies_to: String,
    commit: String,
    platforms: Vec<String>,
    #[serde(default)]
    exclude_roles: Vec<String>,
    groups: BTreeMap<String, String>,
    rules: Vec<FileRule>,
    #[serde(default)]
    architectures: BTreeMap<String, FileArch>,
    #[serde(default)]
    knobs: BTreeMap<String, FileKnob>,
}

#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
enum FileKnobKind {
    Transparent,
    ServiceChanging,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileKnob {
    flag: Vec<String>,
    kind: FileKnobKind,
    #[serde(default)]
    supported: Vec<String>,
    note: String,
}

/// A launch flag that changes legality (`engine-profiles.md` §6), read by rules as
/// `knob.<name>` (true when the flag is set).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Knob {
    /// Name, as rules read it.
    pub name: String,
    /// The engine argv it adds.
    pub flag: Vec<String>,
    /// Same service (`true`), or it changes what the engine accepts (`false`: opt-in only).
    pub transparent: bool,
    /// Architectures the engine supports it for; empty = all.
    pub supported: Vec<String>,
    /// What it does and costs.
    pub note: String,
}

/// Which descriptors a rule applies to.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Selector {
    primitive: Primitive,
    /// Only descriptors with block-scaled FP8 weights.
    fp8_block: bool,
    /// Only merged (`Some(true)`) or unmerged (`Some(false)`) columns.
    merged: Option<bool>,
}

impl Selector {
    fn matches(&self, d: &Descriptor) -> bool {
        d.primitive == self.primitive
            && (!self.fp8_block || matches!(d.quant, Quant::Fp8Block { .. }))
            && self.merged.is_none_or(|m| m == (d.parts.len() > 1))
    }
}

/// One rule.
#[derive(Clone, Debug)]
pub struct Rule {
    /// Id, unique in the profile.
    pub id: String,
    selector: Selector,
    group: String,
    check: Expr,
    each_part: bool,
    /// The engine doesn't check this itself (it floor-divides and runs wrongly); Lamport refuses.
    pub unchecked: bool,
    /// Why an unchecked rule is refused.
    pub reason: Option<String>,
    /// Where the rule is in the engine's source: file, enclosing symbol, condition.
    pub source: String,
}

/// A rule a split breaks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// Rule id.
    pub rule: String,
    /// Module the rule failed on.
    pub module: String,
    /// What failed: the condition, or the evaluation error.
    pub detail: String,
    /// Source in the engine.
    pub source: String,
}

/// A loaded, validated engine profile.
#[derive(Clone, Debug)]
pub struct Profile {
    /// The engine.
    pub engine: Engine,
    /// Engine version the rules were read from.
    pub version: String,
    /// Versions the profile covers.
    pub applies_to: String,
    /// Engine commit.
    pub commit: String,
    /// SHA-256 of the profile text.
    pub sha256: String,
    groups: Vec<(String, Expr)>,
    rules: Vec<Rule>,
    excluded: BTreeSet<Role>,
    archs: BTreeMap<String, (BTreeSet<String>, Vec<Rule>)>,
    /// Launch knobs, by name.
    pub knobs: BTreeMap<String, Knob>,
}

const CONFIG_NAMES: [(&str, Ty); 6] = [
    ("tp", Ty::Int),
    ("dp", Ty::Int),
    ("pp", Ty::Int),
    ("ep", Ty::Bool),
    ("attn_dp", Ty::Int),
    ("nnodes", Ty::Int),
];
const DESCRIPTOR_NAMES: [&str; 8] = [
    "group", "part", "in_dim", "heads.q", "heads.kv", "experts", "quant.n", "quant.k",
];

fn config_ty(n: &str) -> Option<Ty> {
    CONFIG_NAMES.iter().find(|(k, _)| *k == n).map(|(_, t)| *t)
}

fn rule_ty(n: &str) -> Option<Ty> {
    config_ty(n).or_else(|| DESCRIPTOR_NAMES.contains(&n).then_some(Ty::Int))
}

fn knob_ty(n: &str, knobs: &BTreeSet<String>) -> Option<Ty> {
    n.strip_prefix("knob.")
        .filter(|k| knobs.contains(*k))
        .map(|_| Ty::Bool)
}

fn knob_value(n: &str, active: &BTreeSet<String>) -> Option<Value> {
    n.strip_prefix("knob.")
        .map(|k| Value::Bool(active.contains(k)))
}

fn primitive(name: &str) -> Result<Primitive, String> {
    Ok(match name {
        "column" => Primitive::Column,
        "row" => Primitive::Row,
        "qkv" => Primitive::Qkv,
        "fused_moe" => Primitive::FusedMoe,
        "gdn" => Primitive::Gdn,
        "mamba" => Primitive::Mamba,
        "vocab" => Primitive::Vocab,
        "vision_attn" => Primitive::VisionAttn,
        "vision_mlp" => Primitive::VisionMlp,
        "replicated" => Primitive::Replicated,
        o => return Err(format!("unknown primitive {o:?}")),
    })
}

fn config_value(c: &EngineConfig, n: &str) -> Option<Value> {
    Some(match n {
        "tp" => Value::Int(u64::from(c.tp)),
        "dp" => Value::Int(u64::from(c.dp)),
        "pp" => Value::Int(u64::from(c.pp)),
        "ep" => Value::Bool(c.ep),
        "attn_dp" => Value::Int(u64::from(c.attn_dp)),
        "nnodes" => Value::Int(u64::from(c.nnodes)),
        _ => return None,
    })
}

/// Parse the YAML with the machine-file strictness rules (`machine-file.md` §1).
fn read_file(text: &str) -> Result<File, ProfileError> {
    if text.len() > MAX_FILE_BYTES {
        return Err(ProfileError::Parse(format!(
            "profile is larger than {MAX_FILE_BYTES} bytes"
        )));
    }
    let mut budget = serde_saphyr::Budget::default();
    budget.max_reader_input_bytes = Some(MAX_FILE_BYTES);
    budget.max_depth = 16;
    budget.max_nodes = 20_000;
    budget.max_aliases = 0;
    budget.max_anchors = 0;
    budget.max_documents = 1;
    let mut options = serde_saphyr::Options::default();
    options.budget = Some(budget);
    options.reject_unsupported_tags = true;
    options.reject_tagged_field_names = true;
    serde_saphyr::from_str_with_options(text, options)
        .map_err(|e| ProfileError::Parse(e.to_string()))
}

/// Compile one rule: a unique id, a known group, a Bool check, a known selector, and a reason
/// for an unchecked rule.
fn compile(
    r: &FileRule,
    group_names: &BTreeSet<&str>,
    knob_names: &BTreeSet<String>,
    ids: &mut BTreeSet<String>,
) -> Result<Rule, ProfileError> {
    let bad = |m: String| ProfileError::Invalid(m);
    if !ids.insert(r.id.clone()) {
        return Err(bad(format!("duplicate rule id {:?}", r.id)));
    }
    let at = |m: String| bad(format!("rule {}: {m}", r.id));
    if !group_names.contains(r.group.as_str()) {
        return Err(at(format!("unknown group {:?}", r.group)));
    }
    let check = expr::parse(&r.check).map_err(at)?;
    match expr::check(&check, &|n| rule_ty(n).or_else(|| knob_ty(n, knob_names))) {
        Ok(Ty::Bool) => {}
        Ok(t) => return Err(at(format!("check is {t:?}, expected Bool"))),
        Err(m) => return Err(at(m)),
    }
    let fp8_block = match r.on.quant.as_deref() {
        None => false,
        Some("fp8_block") => true,
        Some(o) => return Err(at(format!("unknown quant selector {o:?}"))),
    };
    let unchecked = r.effect == FileEffect::RefuseUnchecked;
    if unchecked && r.reason.is_none() {
        return Err(at("refuse_unchecked needs a reason".to_owned()));
    }
    Ok(Rule {
        id: r.id.clone(),
        selector: Selector {
            primitive: primitive(&r.on.primitive).map_err(at)?,
            fp8_block,
            merged: r.on.merged,
        },
        group: r.group.clone(),
        check,
        each_part: r.each_part,
        unchecked,
        reason: r.reason.clone(),
        source: format!("{} {}: {}", r.source.file, r.source.symbol, r.source.cond),
    })
}

/// Descriptor values to use in place of the descriptor's own, for counterfactuals.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Override {
    pub(crate) part: Option<u64>,
    pub(crate) in_dim: Option<u64>,
    pub(crate) heads_q: Option<u64>,
    pub(crate) heads_kv: Option<u64>,
}

/// Evaluate one rule on one descriptor: `Ok(true)` when it holds.
pub(crate) fn check_rule(
    rule: &Rule,
    d: &Descriptor,
    group: u64,
    cfg: &EngineConfig,
    knobs: &BTreeSet<String>,
    ov: &Override,
) -> Result<bool, String> {
    let (qn, qk) = match d.quant {
        Quant::Fp8Block { n, k } => (u64::from(n), u64::from(k)),
        _ => (0, 0),
    };
    let env = |n: &str| {
        // Lazily: a name that isn't a descriptor field must fall through, not short-circuit.
        config_value(cfg, n)
            .or_else(|| knob_value(n, knobs))
            .or_else(|| {
                Some(Value::Int(match n {
                    "group" => group,
                    "part" => ov.part.unwrap_or(d.parts[0]),
                    "in_dim" => ov.in_dim.unwrap_or(d.in_dim),
                    "heads.q" => ov.heads_q.unwrap_or(u64::from(d.heads.q)),
                    "heads.kv" => ov.heads_kv.unwrap_or(u64::from(d.heads.kv)),
                    "experts" => u64::from(d.experts),
                    "quant.n" => qn,
                    "quant.k" => qk,
                    _ => return None,
                }))
            })
    };
    match expr::eval(&rule.check, &env)? {
        Value::Bool(b) => Ok(b),
        Value::Int(_) => Err("check is not a boolean".to_owned()),
    }
}

impl Profile {
    /// Load and validate a profile.
    ///
    /// # Errors
    /// [`ProfileError::Parse`] for bad YAML, an unknown field or a file over 1 MiB;
    /// [`ProfileError::Invalid`] for an unknown engine, primitive, group or name, a type error,
    /// or a duplicate rule id.
    pub fn parse(text: &str) -> Result<Self, ProfileError> {
        let f = read_file(text)?;
        let bad = |m: String| ProfileError::Invalid(m);
        if f.schema != "engine-profile-v1" {
            return Err(bad(format!(
                "schema {:?}, expected engine-profile-v1",
                f.schema
            )));
        }
        let engine = Engine::parse(&f.engine).map_err(|e| bad(e.to_string()))?;
        if f.platforms.is_empty() {
            return Err(bad("platforms: list at least one".to_owned()));
        }
        let knob_names: BTreeSet<String> = f.knobs.keys().cloned().collect();
        let mut groups = Vec::new();
        for (name, src) in &f.groups {
            let e = expr::parse(src).map_err(|m| bad(format!("groups.{name}: {m}")))?;
            match expr::check(&e, &|n| config_ty(n).or_else(|| knob_ty(n, &knob_names))) {
                Ok(Ty::Int) => groups.push((name.clone(), e)),
                Ok(t) => return Err(bad(format!("groups.{name}: is {t:?}, expected Int"))),
                Err(m) => return Err(bad(format!("groups.{name}: {m}"))),
            }
        }
        let group_names: BTreeSet<&str> = f.groups.keys().map(String::as_str).collect();
        let mut ids = BTreeSet::new();
        let mut compile = |r: &FileRule| compile(r, &group_names, &knob_names, &mut ids);
        let rules = f
            .rules
            .iter()
            .map(&mut compile)
            .collect::<Result<Vec<_>, _>>()?;
        let mut archs = BTreeMap::new();
        for (name, a) in &f.architectures {
            let extra = a
                .extra
                .iter()
                .map(&mut compile)
                .collect::<Result<Vec<_>, _>>()?;
            for s in &a.skip {
                if !rules.iter().any(|r| &r.id == s) {
                    return Err(bad(format!(
                        "architectures.{name}: skips unknown rule {s:?}"
                    )));
                }
            }
            archs.insert(name.clone(), (a.skip.iter().cloned().collect(), extra));
        }
        let excluded = f
            .exclude_roles
            .iter()
            .map(|r| match r.as_str() {
                "mtp" => Ok(Role::Mtp),
                "vision" => Ok(Role::Vision),
                o => Err(bad(format!("exclude_roles: unknown role {o:?}"))),
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            engine,
            version: f.version,
            applies_to: f.applies_to,
            commit: f.commit,
            sha256: {
                use sha2::{Digest, Sha256};
                hex::encode(Sha256::digest(text.as_bytes()))
            },
            groups,
            rules,
            excluded,
            archs,
            knobs: f
                .knobs
                .iter()
                .map(|(name, k)| {
                    (
                        name.clone(),
                        Knob {
                            name: name.clone(),
                            flag: k.flag.clone(),
                            transparent: k.kind == FileKnobKind::Transparent,
                            supported: k.supported.clone(),
                            note: k.note.clone(),
                        },
                    )
                })
                .collect(),
        })
    }

    /// The embedded vLLM 0.34.0 profile, parsed once per process.
    ///
    /// # Panics
    /// Never: a build test loads every embedded profile.
    #[must_use]
    pub fn vllm_0_34_0() -> Arc<Self> {
        static PROFILE: std::sync::OnceLock<Arc<Profile>> = std::sync::OnceLock::new();
        PROFILE
            .get_or_init(|| Arc::new(Self::parse(VLLM_0_34_0).expect("embedded profile loads")))
            .clone()
    }

    /// Profile id, `engine@version`.
    #[must_use]
    pub fn id(&self) -> String {
        let e = match self.engine {
            Engine::Vllm => "vllm",
            Engine::Sglang => "sglang",
        };
        format!("{e}@{}", self.version)
    }

    /// The rules `plan` breaks on this engine for a model with these descriptors and facts;
    /// empty when the engine accepts the split. O(rules × descriptors).
    #[must_use]
    pub fn refusals(
        &self,
        descriptors: &[Descriptor],
        facts: &CheckpointFacts,
        plan: &Plan,
    ) -> Vec<Refusal> {
        self.refusals_with(descriptors, facts, plan, &BTreeSet::new())
    }

    /// [`Self::refusals`] with the launch knobs in `knobs` set.
    #[must_use]
    pub fn refusals_with(
        &self,
        descriptors: &[Descriptor],
        facts: &CheckpointFacts,
        plan: &Plan,
        knobs: &BTreeSet<String>,
    ) -> Vec<Refusal> {
        let (cfg, sizes, mut out) = self.group_sizes(plan, knobs);
        for rule in self.active_rules(facts) {
            let Some(&group) = sizes.get(rule.group.as_str()) else {
                continue;
            };
            for d in descriptors {
                if !self.applies(rule, d) {
                    continue;
                }
                let parts: &[u64] = if rule.each_part {
                    &d.parts
                } else {
                    &d.parts[..1]
                };
                for &part in parts {
                    let ov = Override {
                        part: Some(part),
                        ..Override::default()
                    };
                    let detail = match check_rule(rule, d, group, &cfg, knobs, &ov) {
                        Ok(true) => continue,
                        Ok(false) => format!("{} fails", rule.id),
                        Err(m) => format!("{} cannot be evaluated: {m}", rule.id),
                    };
                    out.push(Refusal {
                        rule: rule.id.clone(),
                        module: d.module.clone(),
                        detail,
                        source: rule.source.clone(),
                    });
                }
            }
        }
        out
    }

    /// One instance's config and the group sizes for `plan`; refusals for any group size that
    /// can't be evaluated.
    fn group_sizes(
        &self,
        plan: &Plan,
        knobs: &BTreeSet<String>,
    ) -> (EngineConfig, BTreeMap<&str, u64>, Vec<Refusal>) {
        let (_, cfg) = launch_config(plan, self.engine, None);
        let mut sizes = BTreeMap::new();
        let mut out = Vec::new();
        for (name, e) in &self.groups {
            match expr::eval(e, &|n: &str| {
                config_value(&cfg, n).or_else(|| knob_value(n, knobs))
            }) {
                Ok(Value::Int(n)) => {
                    sizes.insert(name.as_str(), n);
                }
                Ok(Value::Bool(_)) | Err(_) => out.push(Refusal {
                    rule: format!("groups.{name}"),
                    module: String::new(),
                    detail: "group size could not be evaluated".to_owned(),
                    source: String::new(),
                }),
            }
        }
        (cfg, sizes, out)
    }

    /// The rules that apply to a checkpoint's architecture: the common ones it doesn't skip, then
    /// its extras.
    fn active_rules<'a>(&'a self, facts: &CheckpointFacts) -> impl Iterator<Item = &'a Rule> {
        let (skip, extra) = self
            .archs
            .get(&facts.architecture)
            .map_or((None, &[][..]), |(s, e)| (Some(s), e.as_slice()));
        self.rules
            .iter()
            .filter(move |r| skip.is_none_or(|s| !s.contains(&r.id)))
            .chain(extra)
    }

    fn applies(&self, rule: &Rule, d: &Descriptor) -> bool {
        !self.excluded.contains(&d.role) && rule.selector.matches(d)
    }
}

/// One engine a plan must launch on, with what the search needs to judge a split for it: the
/// engine's newest embedded profile and the model's sharding descriptors and checkpoint facts.
/// An engine without a profile yet (SGLang, until rollout step R4) falls back to the hand-coded
/// [`crate::engine::refusals`].
#[derive(Clone, Debug)]
pub struct EngineTarget {
    /// The engine.
    pub engine: Engine,
    profile: Option<Arc<Profile>>,
    descriptors: Arc<Vec<Descriptor>>,
    facts: Arc<CheckpointFacts>,
    /// Launch knobs set for this plan (opted in; none by default).
    knobs: BTreeSet<String>,
}

impl PartialEq for EngineTarget {
    fn eq(&self, o: &Self) -> bool {
        self.engine == o.engine
            && self.knobs == o.knobs
            && self.profile_id() == o.profile_id()
            && self.descriptors == o.descriptors
            && self.facts == o.facts
    }
}

impl Eq for EngineTarget {}

impl EngineTarget {
    /// `engine` for the model `spec` with checkpoint `facts`, on the engine's newest embedded
    /// profile (vLLM 0.34.0; none yet for SGLang).
    #[must_use]
    pub fn new(engine: Engine, spec: &ModelSpec, facts: CheckpointFacts) -> Self {
        let profile = match engine {
            Engine::Vllm => Some(Profile::vllm_0_34_0()),
            Engine::Sglang => None,
        };
        Self {
            engine,
            profile,
            descriptors: Arc::new(descriptors(spec, &facts)),
            facts: Arc::new(facts),
            knobs: BTreeSet::new(),
        }
    }

    /// This target with the launch knobs `names` set.
    ///
    /// # Errors
    /// A knob the profile doesn't declare, or doesn't support for this architecture, or any
    /// knob on an engine without a profile.
    pub fn with_knobs(mut self, names: &[String]) -> Result<Self, String> {
        for n in names {
            let k = self
                .profile
                .as_ref()
                .and_then(|p| p.knobs.get(n))
                .ok_or_else(|| {
                    format!(
                        "{}: no launch knob {n:?}",
                        self.profile_id().unwrap_or_default()
                    )
                })?;
            if !k.supported.is_empty() && !k.supported.contains(&self.facts.architecture) {
                return Err(format!(
                    "knob {n:?} isn't supported for {}",
                    self.facts.architecture
                ));
            }
            self.knobs.insert(n.clone());
        }
        Ok(self)
    }

    /// The knobs set, with their flags and notes, for the launch settings.
    #[must_use]
    pub fn active_knobs(&self) -> Vec<Knob> {
        self.profile.as_ref().map_or_else(Vec::new, |p| {
            self.knobs
                .iter()
                .filter_map(|n| p.knobs.get(n).cloned())
                .collect()
        })
    }

    /// Knobs, not yet set, that this architecture supports and that alone make the engine
    /// accept `plan`.
    #[must_use]
    pub fn knob_fixes(&self, plan: &Plan) -> Vec<Knob> {
        let Some(p) = &self.profile else {
            return Vec::new();
        };
        p.knobs
            .values()
            .filter(|k| !self.knobs.contains(&k.name))
            .filter(|k| k.supported.is_empty() || k.supported.contains(&self.facts.architecture))
            .filter(|k| {
                let mut with = self.knobs.clone();
                with.insert(k.name.clone());
                p.refusals_with(&self.descriptors, &self.facts, plan, &with)
                    .is_empty()
            })
            .cloned()
            .collect()
    }

    /// The profile's id (`vllm@0.34.0`), if the engine has one.
    #[must_use]
    pub fn profile_id(&self) -> Option<String> {
        self.profile.as_ref().map(|p| p.id())
    }

    /// Why the engine refuses `plan`, one message per broken rule (first module it fails on,
    /// and the rule's source); empty when the engine accepts it. `model` serves the hand-coded
    /// fallback of an engine without a profile.
    #[must_use]
    pub fn refusals(&self, model: &Inventory, plan: &Plan) -> Vec<String> {
        let Some(p) = &self.profile else {
            return crate::engine::refusals(model, plan, self.engine);
        };
        let mut seen = BTreeSet::new();
        p.refusals_with(&self.descriptors, &self.facts, plan, &self.knobs)
            .into_iter()
            .filter(|r| seen.insert(r.rule.clone()))
            .map(|r| {
                format!(
                    "{} refuses ({}) on {}: {}",
                    p.id(),
                    r.rule,
                    r.module,
                    r.source
                )
            })
            .collect()
    }

    /// Whether the engine runs `plan`.
    #[must_use]
    pub fn accepts(&self, model: &Inventory, plan: &Plan) -> bool {
        match &self.profile {
            Some(p) => p
                .refusals_with(&self.descriptors, &self.facts, plan, &self.knobs)
                .is_empty(),
            None => crate::engine::refusals(model, plan, self.engine).is_empty(),
        }
    }
}

impl EngineTarget {
    /// This engine's verdict on `plan`, for the plan IR's `targets` map.
    #[must_use]
    pub fn verdict(&self, model: &Inventory, plan: &Plan) -> crate::plan::TargetVerdict {
        let rules: Vec<String> = match &self.profile {
            Some(p) => {
                let mut seen = BTreeSet::new();
                p.refusals_with(&self.descriptors, &self.facts, plan, &self.knobs)
                    .into_iter()
                    .filter_map(|r| seen.insert(r.rule.clone()).then_some(r.rule))
                    .collect()
            }
            None => self
                .refusals(model, plan)
                .iter()
                .map(|_| "hand_coded".to_owned())
                .collect(),
        };
        crate::plan::TargetVerdict {
            legal: rules.is_empty(),
            rules,
            profile_id: self.profile_id(),
            profile_sha256: self.profile.as_ref().map(|p| p.sha256.clone()),
        }
    }
}
