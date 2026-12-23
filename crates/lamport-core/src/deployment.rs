//! Deployment record (`deployment-v2`, decisions 0015 and 0018): every role of a deployment, the
//! pool of machines it runs on, and the links between machines.
//!
//! A *pool* is a number of identical machines (one machine file). A deployment is one or more
//! roles. Each role is a set of identical instances running one plan (`plan-v1`, unchanged, so a
//! role's machine, calibration, split and placement are in its plan's provenance), on machines
//! of one pool. Roles on different machines exchange data over a link, which is an input rather
//! than read from either machine file, because it depends on the cabling.
//!
//! A role's instances fill machines in order: from machine `machine` of its pool, each machine
//! holds `per_machine` instances (by default as many as fit from `first_device` on), starting at
//! `first_device`, then the next machine. `deployment-v1` records (no pools) are read as one pool
//! of one machine per machine file ([`Deployment::parse`]).
//!
//! [`Deployment::validate`] checks that the record is consistent: one model across roles,
//! distinct role names, known pools and links; [`Deployment::check_devices`] that no machine's
//! devices are oversubscribed.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::engine::{EngineLaunch, PdRole};
use crate::machine::NumFormat;
use crate::plan::PlanIr;

/// Schema tag of the deployment record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum DeploymentSchema {
    /// Version 1: no pools; read and converted to version 2.
    #[serde(rename = "deployment-v1")]
    DeploymentV1,
    /// Version 2: roles run on pools of machines (decision 0018).
    #[serde(rename = "deployment-v2")]
    DeploymentV2,
}

/// A number of identical machines: one machine file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Pool {
    /// Identifier the roles refer to.
    pub id: String,
    /// Machine file path as given.
    pub machine_path: String,
    /// SHA-256 of the machine file (the roles' plans carry the same).
    pub machine_sha256: String,
    /// Number of machines.
    pub count: u32,
    /// Price file of one machine, if the deployment was sized by cost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prices: Option<String>,
    /// Cost of one machine from that price file, in `currency` (decision 0018, step 5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine_cost: Option<f64>,
    /// Currency of `machine_cost`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub currency: Option<String>,
    /// Machines of this kind that can be had; `count` may not exceed it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available: Option<u32>,
}

/// What the deployment costs, when its pools are priced.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DeploymentCost {
    /// Currency of the price files.
    pub currency: String,
    /// Sum over pools of `count x machine_cost`. The price files say what a price means
    /// (purchase, rental, or a relative figure); Lamport adds them up.
    pub total: f64,
    /// `total` per request/s sustained, when the deployment has a request rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_request_per_s: Option<f64>,
}

/// How the roles divide the work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DeploymentKind {
    /// One role serves prefill and decode (chunked prefill).
    Colocated,
    /// Prefill and decode pools on one machine.
    Disaggregated,
    /// Prefill and decode pools on two machines.
    Paired,
    /// Attention and FFN instances, on one machine or two (`lamport afd`).
    Afd,
    /// Colocated, prefill and decode roles on any pools, each prefill role handing its KV to
    /// a decode role (`lamport pd --deployment-graph`, decision 0018).
    Graph,
}

/// What a role does (decision 0018: a role is an id and a kind).
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RoleKind {
    /// Prefill and decode on the same instances.
    Colocated,
    /// Prefill only; hands each request's KV to a decode instance.
    Prefill,
    /// Decode only.
    Decode,
    /// Attention half of attention-FFN disaggregation (`lamport afd`).
    Attention,
    /// FFN half (dense MLP or experts) of attention-FFN disaggregation.
    Ffn,
}

impl RoleKind {
    /// The kind a role of this name has when the record gives none (records before the kind
    /// field, whose names were the kinds).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "colocated" => Self::Colocated,
            "prefill" => Self::Prefill,
            "decode" => Self::Decode,
            "attention" => Self::Attention,
            "ffn" => Self::Ffn,
            _ => return None,
        })
    }
}

/// One pool of identical instances.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Role {
    /// The role's id: unique in the deployment; links and the prediction refer to it.
    pub name: String,
    /// What the role does (records without it read it from `name`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<RoleKind>,
    /// Machine file path as given (its name and SHA-256 are in `plan.provenance`).
    pub machine_path: String,
    /// Number of instances.
    pub instances: u32,
    /// Devices per instance (`tp · dp · pp` of the plan).
    pub devices_per_instance: u32,
    /// Pool the role runs on (`deployment-v2`; set from the machine file for v1 records).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pool: Option<String>,
    /// First machine of the pool the role uses (0-based).
    #[serde(default)]
    pub machine: u32,
    /// Instances on each machine, filled in order from `machine`; by default as many as fit
    /// from `first_device` on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_machine: Option<u32>,
    /// First device of the role on each of its machines; roles sharing a machine don't
    /// overlap.
    pub first_device: u32,
    /// Requests per second one instance sustains within the targets (every kind but `afd`'s
    /// halves, which share one batch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests_per_s_per_instance: Option<f64>,
    /// Decode batch the plan was searched for (decode and colocated roles).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<u32>,
    /// The plan every instance of the role runs.
    pub plan: PlanIr,
    /// Launch settings per engine (`engine-launch-v1`, keyed by engine), for the engines the
    /// role's machine runs. Empty for a plan-only role: one whose engine Lamport has no
    /// profile for, or that wasn't asked for (`lamport pd --engine`, `--decode-engine`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub launch: BTreeMap<String, EngineLaunch>,
    /// Prompt tokens per second one instance prefills, for routers that estimate time to
    /// first token from queued tokens (prefill and colocated roles): the prefill chunk over
    /// its predicted time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tokens_per_s: Option<f64>,
}

/// What crosses a link.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Carries {
    /// Each request's KV cache (and recurrent state), prefill to decode.
    Kv,
    /// Each layer's activations, between attention and FFN instances (`lamport afd`).
    Activations,
}

/// Where a link's figures come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LinkSource {
    /// Given by the user (between machines).
    Given,
    /// The slowest topology level spanning the machine (within one machine).
    MachineTopology,
}

/// A link between two roles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Link {
    /// Identifier (`deployment-v2`; records without one get `{from}-{to}`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// Sending role (its id).
    pub from: String,
    /// Receiving role (its id).
    pub to: String,
    /// What crosses it.
    pub carries: Carries,
    /// Bandwidth per device, bytes/s: a hand-off moves over `min(p, d)` devices at this rate.
    pub bytes_per_s: f64,
    /// The whole link's bandwidth, bytes/s: all the deployment's hand-offs share it (#283).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity_bytes_per_s: Option<f64>,
    /// Latency, seconds.
    pub latency_s: f64,
    /// Where the figures come from.
    pub source: LinkSource,
    /// The connector's fixed cost per request, seconds (measured; 0 when not modelled).
    #[serde(default)]
    pub overhead_s: f64,
    /// The receiver re-blocks the KV on arrival (page size or head layout differ).
    #[serde(default)]
    pub relayout: bool,
    /// The KV streams layer by layer while the sender prefills, overlapping it.
    #[serde(default)]
    pub layerwise: bool,
    /// KV format change on arrival, when the roles keep their KV in different formats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_conversion: Option<KvConversion>,
    /// The physical link it runs over, when several role-to-role links share one: their
    /// traffic together fits its `capacity_bytes_per_s`, which they all give.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fabric: Option<String>,
}

/// The KV crosses in the sender's format and is converted by the receiver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KvConversion {
    /// Format on the link (the sending role's KV format).
    pub from: NumFormat,
    /// Format the receiving role keeps.
    pub to: NumFormat,
}

/// Targets the deployment was sized for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Targets {
    /// Mean TTFT target, seconds.
    pub ttft_s: f64,
    /// TPOT target, seconds, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tpot_s: Option<f64>,
}

/// What the deployment as a whole sustains.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DeploymentPrediction {
    /// Requests per second, within the targets (every kind but `afd`, which sizes one batch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests_per_s: Option<f64>,
    /// The role whose capacity sets the prediction, or, with `binding_link`, the role with the
    /// least capacity.
    pub binding_role: String,
    /// Requests decoding together (`afd`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
    /// Context of each request, tokens (`afd`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<f64>,
    /// Decode step time at that batch, seconds (`afd`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tpot_s: Option<f64>,
    /// The link whose capacity sets `requests_per_s`, when a link rather than a role does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binding_link: Option<String>,
}

/// A deployment: its roles, the links between them, and what it sustains.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Deployment {
    /// `deployment-v2` (a `deployment-v1` record is converted when parsed).
    pub schema: DeploymentSchema,
    /// Lamport version that wrote it.
    pub lamport_version: String,
    /// How the roles divide the work.
    pub kind: DeploymentKind,
    /// Workload file the deployment was sized for (every kind but `afd`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workload: Option<String>,
    /// SHA-256 of the workload file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workload_sha256: Option<String>,
    /// Targets (every kind but `afd`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub targets: Option<Targets>,
    /// The machines, in pools (`deployment-v2`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pools: Vec<Pool>,
    /// The roles.
    pub roles: Vec<Role>,
    /// Links between roles.
    pub links: Vec<Link>,
    /// What the deployment sustains.
    pub prediction: DeploymentPrediction,
    /// What it costs (decision 0018, step 5), when its pools are priced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<DeploymentCost>,
}

/// Devices a role uses on one machine: first device, end (exclusive), role.
type Span<'a> = (u32, u32, &'a str);

/// Why a deployment record is inconsistent.
#[derive(Debug, thiserror::Error)]
pub enum DeploymentError {
    /// Not valid JSON for the schema.
    #[error("deployment: {0}")]
    Parse(String),
    /// Parsed, but inconsistent.
    #[error("deployment: {0}")]
    Invalid(String),
}

impl Role {
    /// The role's kind: as given, or read from its name.
    #[must_use]
    pub fn kind(&self) -> Option<RoleKind> {
        self.kind.or_else(|| RoleKind::from_name(&self.name))
    }

    /// Each launch runs this role: keyed by its engine, the same P/D role, the same first
    /// device, and replicas covering exactly the role's devices on one machine. A role on
    /// several machines (`instances` above `per_machine`) runs the same launch on each, so it
    /// fills them: `instances` is a whole number of machines' `per_machine`, and the launch
    /// has `per_machine` replicas.
    fn validate_launch(&self) -> Result<(), String> {
        let want = match self.kind() {
            Some(RoleKind::Prefill) => Some(PdRole::Prefill),
            Some(RoleKind::Decode) => Some(PdRole::Decode),
            Some(RoleKind::Attention | RoleKind::Ffn) if !self.launch.is_empty() => {
                return Err(format!(
                    "role {:?}: launches for attention and FFN roles aren't modelled",
                    self.name
                ));
            }
            _ => None,
        };
        for (key, l) in &self.launch {
            let at = format!("role {:?} launch {key:?}", self.name);
            if l.engine.key() != key {
                return Err(format!("{at}: launches engine {:?}", l.engine.key()));
            }
            if l.role != want {
                return Err(format!("{at}: is for role {:?}, not {want:?}", l.role));
            }
            if l.first_device != self.first_device {
                return Err(format!(
                    "{at}: starts at device {}, the role at {}",
                    l.first_device, self.first_device
                ));
            }
            let per = self.per_machine.filter(|&m| self.instances > m);
            if let Some(m) = per {
                if !self.instances.is_multiple_of(m) {
                    return Err(format!(
                        "{at}: the role spans machines with {} instances, not a whole number \
                         of {m} per machine; one launch per machine needs them filled",
                        self.instances
                    ));
                }
            }
            let (got, devices) = (
                u64::from(l.replicas) * u64::from(l.devices_per_replica),
                u64::from(per.unwrap_or(self.instances)) * u64::from(self.devices_per_instance),
            );
            if got != devices {
                let on = if per.is_some() { " per machine" } else { "" };
                return Err(format!(
                    "{at}: {} replicas x {} devices, but the role has {devices} devices{on}",
                    l.replicas, l.devices_per_replica
                ));
            }
        }
        Ok(())
    }
}

/// `a` matches `b` to 1e-9 relative (absolute below 1); false when either is NaN.
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b.abs().max(1.0)
}

impl Deployment {
    /// The JSON Schema of the deployment record.
    #[must_use]
    pub fn json_schema() -> serde_json::Value {
        let s = schemars::generate::SchemaSettings::draft2020_12()
            .into_generator()
            .into_root_schema_for::<Self>();
        serde_json::to_value(s).unwrap_or(serde_json::Value::Null)
    }

    /// Parse and validate a record.
    ///
    /// # Errors
    /// If the JSON doesn't match the schema, or the record is inconsistent
    /// ([`Deployment::validate`]).
    pub fn parse(text: &str) -> Result<Self, DeploymentError> {
        let mut d: Self =
            serde_json::from_str(text).map_err(|e| DeploymentError::Parse(e.to_string()))?;
        d.upgrade();
        d.validate()?;
        Ok(d)
    }

    /// Convert a `deployment-v1` record to `deployment-v2`: one pool of one machine per machine
    /// file, named after the file (a suffix tells apart two files of one name). A v2 record is
    /// left as it is.
    pub fn upgrade(&mut self) {
        for r in &mut self.roles {
            if r.kind.is_none() {
                r.kind = RoleKind::from_name(&r.name);
            }
        }
        for l in &mut self.links {
            if l.id.is_empty() {
                l.id = format!("{}-{}", l.from, l.to);
            }
        }
        if self.schema == DeploymentSchema::DeploymentV2 {
            return;
        }
        let mut pools: Vec<Pool> = Vec::new();
        for r in &mut self.roles {
            let sha = &r.plan.provenance.machine_sha256;
            let id = if let Some(p) = pools.iter().find(|p| &p.machine_sha256 == sha) {
                p.id.clone()
            } else {
                let stem = std::path::Path::new(&r.machine_path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("machine")
                    .to_owned();
                let mut id = stem.clone();
                let mut n = 2;
                while pools.iter().any(|p| p.id == id) {
                    id = format!("{stem}-{n}");
                    n += 1;
                }
                pools.push(Pool {
                    id: id.clone(),
                    machine_path: r.machine_path.clone(),
                    machine_sha256: sha.clone(),
                    count: 1,
                    prices: None,
                    machine_cost: None,
                    currency: None,
                    available: None,
                });
                id
            };
            r.pool = Some(id);
            r.machine = 0;
        }
        self.pools = pools;
        self.schema = DeploymentSchema::DeploymentV2;
    }

    /// Check the record is consistent.
    ///
    /// # Errors
    /// - no roles, or two roles with one name;
    /// - the roles don't fit the kind (colocated: one `colocated` role; otherwise `prefill` and
    ///   `decode`), or a paired deployment's roles share a machine, or an unpaired one's don't;
    /// - roles plan different models;
    /// - a role has no instances, or its instances' devices don't match its plan's split;
    /// - roles on one machine overlap or exceed its devices (`device_count` per machine
    ///   SHA-256, from `device_counts`);
    /// - a link names a role that isn't there, or has a non-positive bandwidth or negative
    ///   latency; prefill and decode roles without a KV link from prefill to decode;
    /// - the binding role isn't a role, or the rate isn't finite and non-negative.
    pub fn validate(&self) -> Result<(), DeploymentError> {
        let bad = |m: String| Err(DeploymentError::Invalid(m));
        if self.roles.is_empty() {
            return bad("no roles".into());
        }
        let names: BTreeSet<&str> = self.roles.iter().map(|r| r.name.as_str()).collect();
        if names.len() != self.roles.len() {
            return bad("two roles with the same name".into());
        }
        let mut kinds = Vec::with_capacity(self.roles.len());
        for r in &self.roles {
            let Some(k) = r.kind() else {
                return bad(format!("role {:?} has no kind", r.name));
            };
            kinds.push(k);
        }
        kinds.sort_unstable();
        let want: Vec<RoleKind> = match self.kind {
            DeploymentKind::Colocated => vec![RoleKind::Colocated],
            DeploymentKind::Disaggregated | DeploymentKind::Paired => {
                vec![RoleKind::Prefill, RoleKind::Decode]
            }
            DeploymentKind::Afd => vec![RoleKind::Attention, RoleKind::Ffn],
            DeploymentKind::Graph => {
                let allowed = [RoleKind::Colocated, RoleKind::Prefill, RoleKind::Decode];
                kinds
                    .iter()
                    .copied()
                    .filter(|k| allowed.contains(k))
                    .collect()
            }
        };
        if kinds != want {
            return bad(format!(
                "{:?} needs roles of kinds {want:?}, got {kinds:?}",
                self.kind
            ));
        }
        let afd = self.kind == DeploymentKind::Afd;
        if !afd && (self.workload.is_none() || self.targets.is_none()) {
            return bad(format!("{:?} needs its workload and targets", self.kind));
        }
        let models: BTreeSet<&str> = self
            .roles
            .iter()
            .map(|r| r.plan.provenance.config_sha256.as_str())
            .collect();
        if models.len() != 1 {
            return bad("roles plan different models".into());
        }
        let machines: BTreeSet<&str> = self
            .roles
            .iter()
            .map(|r| r.plan.provenance.machine_sha256.as_str())
            .collect();
        match self.kind {
            DeploymentKind::Paired if machines.len() != 2 => {
                return bad("a paired deployment's roles run on two different machines".into());
            }
            DeploymentKind::Disaggregated if machines.len() != 1 => {
                return bad("a disaggregated deployment's roles share one machine".into());
            }
            _ => {}
        }
        self.validate_pools()?;
        for r in &self.roles {
            let s = &r.plan.split;
            let per = s.tp * s.dp * s.pp;
            if r.instances == 0 {
                return bad(format!("role {:?} has no instances", r.name));
            }
            if r.devices_per_instance != per {
                return bad(format!(
                    "role {:?}: {} devices per instance, but its plan's split uses {per}",
                    r.name, r.devices_per_instance
                ));
            }
            match r.requests_per_s_per_instance {
                None if !afd => return bad(format!("role {:?} needs its rate", r.name)),
                Some(v) if !(v.is_finite() && v >= 0.0) => {
                    return bad(format!("role {:?}: rate must be finite and >= 0", r.name));
                }
                _ => {}
            }
            if r.prefill_tokens_per_s
                .is_some_and(|t| !(t.is_finite() && t > 0.0))
            {
                return bad(format!(
                    "role {:?}: prefill_tokens_per_s must be > 0",
                    r.name
                ));
            }
            r.validate_launch().map_err(DeploymentError::Invalid)?;
        }
        self.validate_links(&names)?;
        self.validate_prediction(&names)
    }

    /// The binding role is a role; the rate is finite (required except for `afd`, which
    /// gives its batch, context and step time instead).
    fn validate_prediction(&self, names: &BTreeSet<&str>) -> Result<(), DeploymentError> {
        let bad = |m: String| Err(DeploymentError::Invalid(m));
        let p = &self.prediction;
        if !names.contains(p.binding_role.as_str()) {
            return bad("the binding role isn't one of the roles".into());
        }
        match p.requests_per_s {
            Some(r) if !(r.is_finite() && r >= 0.0) => {
                return bad("requests_per_s must be finite and >= 0".into());
            }
            None if self.kind != DeploymentKind::Afd => {
                return bad("the prediction needs requests_per_s".into());
            }
            _ => {}
        }
        if self.kind == DeploymentKind::Afd
            && !(p.concurrency.is_some_and(|c| c > 0)
                && p.context_tokens.is_some_and(|c| c.is_finite() && c >= 0.0)
                && p.tpot_s.is_some_and(|t| t.is_finite() && t > 0.0))
        {
            return bad("an afd prediction needs its concurrency, context and tpot_s".into());
        }
        Ok(())
    }

    /// Pools have distinct ids and at least one machine; every role names a pool whose machine
    /// file is its plan's, and starts on a machine the pool has.
    fn validate_pools(&self) -> Result<(), DeploymentError> {
        let bad = |m: String| Err(DeploymentError::Invalid(m));
        if self.schema != DeploymentSchema::DeploymentV2 {
            return bad("a deployment-v1 record must be converted before it is checked".into());
        }
        if self.pools.is_empty() {
            return bad("no pools".into());
        }
        let ids: BTreeSet<&str> = self.pools.iter().map(|p| p.id.as_str()).collect();
        if ids.len() != self.pools.len() {
            return bad("two pools with the same id".into());
        }
        if let Some(p) = self.pools.iter().find(|p| p.count == 0) {
            return bad(format!("pool {:?} has no machines", p.id));
        }
        if let Some(p) = self
            .pools
            .iter()
            .find(|p| p.available.is_some_and(|a| p.count > a))
        {
            return bad(format!(
                "pool {:?} uses {} machines, but only {} are available",
                p.id,
                p.count,
                p.available.unwrap_or(0)
            ));
        }
        self.validate_cost()?;
        for r in &self.roles {
            let Some(id) = &r.pool else {
                return bad(format!("role {:?} names no pool", r.name));
            };
            let Some(p) = self.pools.iter().find(|p| &p.id == id) else {
                return bad(format!("role {:?} names a missing pool {id:?}", r.name));
            };
            if p.machine_sha256 != r.plan.provenance.machine_sha256 {
                return bad(format!(
                    "role {:?} runs on pool {id:?}, but its plan is for another machine file",
                    r.name
                ));
            }
            if r.machine >= p.count {
                return bad(format!(
                    "role {:?} starts on machine {} of pool {id:?}, which has {}",
                    r.name, r.machine, p.count
                ));
            }
            if r.per_machine == Some(0) {
                return bad(format!("role {:?}: per_machine must be > 0", r.name));
            }
        }
        Ok(())
    }

    /// Priced pools have a finite cost >= 0 and a currency; the deployment's cost is in that
    /// currency, priced only when every pool is, and adds up the pools.
    fn validate_cost(&self) -> Result<(), DeploymentError> {
        let bad = |m: String| Err(DeploymentError::Invalid(m));
        let priced: Vec<&Pool> = self
            .pools
            .iter()
            .filter(|p| p.machine_cost.is_some())
            .collect();
        for p in &priced {
            if !p.machine_cost.is_some_and(|c| c.is_finite() && c >= 0.0) || p.currency.is_none() {
                return bad(format!(
                    "pool {:?}: machine_cost must be finite and >= 0, with a currency",
                    p.id
                ));
            }
        }
        let Some(cost) = &self.cost else {
            return Ok(());
        };
        if priced.len() != self.pools.len() {
            return bad("a deployment cost needs every pool priced".into());
        }
        if priced
            .iter()
            .any(|p| p.currency.as_deref() != Some(cost.currency.as_str()))
        {
            return bad("pools are priced in another currency than the deployment".into());
        }
        let total: f64 = priced
            .iter()
            .map(|p| f64::from(p.count) * p.machine_cost.unwrap_or(0.0))
            .sum();
        if !close(cost.total, total) {
            return bad(format!(
                "the deployment's cost {} isn't its pools' {total}",
                cost.total
            ));
        }
        if let (Some(per), Some(rate)) = (cost.per_request_per_s, self.prediction.requests_per_s)
            && !close(per * rate, total)
        {
            return bad("cost per request/s doesn't match the total and the rate".into());
        }
        Ok(())
    }

    /// Links name roles that exist, have usable figures, convert KV exactly when the roles'
    /// KV formats differ, and a prefill role sends its KV to decode.
    fn validate_links(&self, names: &BTreeSet<&str>) -> Result<(), DeploymentError> {
        let bad = |m: String| Err(DeploymentError::Invalid(m));
        let ids: BTreeSet<&str> = self.links.iter().map(|l| l.id.as_str()).collect();
        if ids.len() != self.links.len() || ids.contains("") {
            return bad("links need distinct, non-empty ids".into());
        }
        if let Some(b) = &self.prediction.binding_link
            && !ids.contains(b.as_str())
        {
            return bad(format!("the binding link {b:?} isn't one of the links"));
        }
        for l in &self.links {
            if !names.contains(l.from.as_str()) || !names.contains(l.to.as_str()) {
                return bad(format!(
                    "link {:?} -> {:?} names a missing role",
                    l.from, l.to
                ));
            }
            if l.capacity_bytes_per_s
                .is_some_and(|c| !(c.is_finite() && c > 0.0))
            {
                return bad(format!("link {:?}: its capacity must be > 0", l.id));
            }
            if !(l.overhead_s.is_finite() && l.overhead_s >= 0.0) {
                return bad("a link's connector overhead must be finite and >= 0".into());
            }
            if !(l.bytes_per_s.is_finite()
                && l.bytes_per_s > 0.0
                && l.latency_s.is_finite()
                && l.latency_s >= 0.0)
            {
                return bad("a link needs a positive bandwidth and a non-negative latency".into());
            }
        }
        let kv_of = |n: &str| {
            self.roles
                .iter()
                .find(|r| r.name == n)
                .map(|r| r.plan.formats.kv)
        };
        for l in self.links.iter().filter(|l| l.carries == Carries::Kv) {
            let (from, to) = (kv_of(&l.from), kv_of(&l.to));
            match &l.kv_conversion {
                Some(c) if Some(c.from) != from || Some(c.to) != to || c.from == c.to => {
                    return bad(format!(
                        "link {:?} -> {:?}: its KV conversion doesn't match the roles' KV formats",
                        l.from, l.to
                    ));
                }
                None if l.carries == Carries::Kv && from != to => {
                    return bad(format!(
                        "link {:?} -> {:?}: the roles keep KV in different formats, but the link \
                         has no KV conversion",
                        l.from, l.to
                    ));
                }
                _ => {}
            }
        }
        let kind_of = |n: &str| self.roles.iter().find(|r| r.name == n).and_then(Role::kind);
        let joins = |from: RoleKind, to: RoleKind, what: Carries| {
            self.links.iter().any(|l| {
                kind_of(&l.from) == Some(from) && kind_of(&l.to) == Some(to) && l.carries == what
            })
        };
        let has = |k: RoleKind| self.roles.iter().any(|r| r.kind() == Some(k));
        if has(RoleKind::Prefill) && !joins(RoleKind::Prefill, RoleKind::Decode, Carries::Kv) {
            return bad("prefill and decode roles need a KV link from prefill to decode".into());
        }
        let sends_kv = |n: &str| {
            self.links.iter().any(|l| {
                l.from == n && l.carries == Carries::Kv && kind_of(&l.to) == Some(RoleKind::Decode)
            })
        };
        if let Some(r) =
            (self.roles.iter()).find(|r| r.kind() == Some(RoleKind::Prefill) && !sends_kv(&r.name))
        {
            return bad(format!(
                "prefill role {:?} needs a KV link to a decode role",
                r.name
            ));
        }
        self.validate_fabrics()?;
        if has(RoleKind::Attention)
            && !(joins(RoleKind::Attention, RoleKind::Ffn, Carries::Activations)
                && joins(RoleKind::Ffn, RoleKind::Attention, Carries::Activations))
        {
            return bad(
                "attention and FFN roles need an activations link each way between them".into(),
            );
        }
        Ok(())
    }

    /// Links sharing a fabric all give its capacity, the same one.
    fn validate_fabrics(&self) -> Result<(), DeploymentError> {
        let mut cap: BTreeMap<&str, Option<f64>> = BTreeMap::new();
        for l in &self.links {
            let Some(f) = l.fabric.as_deref() else {
                continue;
            };
            if f.is_empty() || l.capacity_bytes_per_s.is_none() {
                return Err(DeploymentError::Invalid(format!(
                    "link {:?}: a fabric needs a name and the link's capacity",
                    l.id
                )));
            }
            if *cap.entry(f).or_insert(l.capacity_bytes_per_s) != l.capacity_bytes_per_s {
                return Err(DeploymentError::Invalid(format!(
                    "the links over fabric {f:?} give different capacities"
                )));
            }
        }
        Ok(())
    }

    /// Check that every role's instances fit its pool's machines, and that roles sharing a
    /// machine don't overlap. `device_counts` maps a machine file's SHA-256 to its
    /// `device_count`.
    ///
    /// # Errors
    /// If a pool's machine is missing from `device_counts`, an instance doesn't fit a machine,
    /// a role needs more machines than its pool has, or two roles overlap on one machine.
    pub fn check_devices(
        &self,
        device_counts: &BTreeMap<String, u32>,
    ) -> Result<(), DeploymentError> {
        let bad = |m: String| Err(DeploymentError::Invalid(m));
        let mut by_machine: BTreeMap<(&str, u32), Vec<Span>> = BTreeMap::new();
        for r in &self.roles {
            let Some(pool) = r
                .pool
                .as_deref()
                .and_then(|id| self.pools.iter().find(|p| p.id == id))
            else {
                return bad(format!("role {:?} names no known pool", r.name));
            };
            let Some(&n) = device_counts.get(&pool.machine_sha256) else {
                return bad(format!(
                    "no device count for machine {}",
                    pool.machine_sha256
                ));
            };
            let fit = n.saturating_sub(r.first_device) / r.devices_per_instance.max(1);
            let per = r.per_machine.unwrap_or(fit);
            if per == 0 || per > fit {
                return bad(format!(
                    "role {:?}: {per} instances of {} devices from device {} don't fit a machine \
                     of {n}",
                    r.name, r.devices_per_instance, r.first_device
                ));
            }
            let mut left = r.instances;
            let mut m = r.machine;
            while left > 0 {
                if m >= pool.count {
                    return bad(format!(
                        "role {:?} needs more than the {} machines of pool {:?}",
                        r.name, pool.count, pool.id
                    ));
                }
                let k = left.min(per);
                by_machine.entry((pool.id.as_str(), m)).or_default().push((
                    r.first_device,
                    r.first_device + k * r.devices_per_instance,
                    r.name.as_str(),
                ));
                left -= k;
                m += 1;
            }
        }
        for ((pool, m), mut spans) in by_machine {
            spans.sort_unstable();
            for w in spans.windows(2) {
                if w[1].0 < w[0].1 {
                    return bad(format!(
                        "roles {:?} and {:?} overlap on machine {m} of pool {pool:?}",
                        w[0].2, w[1].2
                    ));
                }
            }
        }
        Ok(())
    }
}
