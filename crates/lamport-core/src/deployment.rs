//! Deployment record (`deployment-v1`, decision 0015): every role of a deployment, the machine
//! it runs on, and the links between machines.
//!
//! A deployment is one or more roles. Each role is a pool of identical instances running one
//! plan (`plan-v1`, unchanged, so a role's machine, calibration, split and placement are in its
//! plan's provenance). Roles on different machines exchange data over a link, which is an
//! input rather than read from either machine file, because it depends on the cabling.
//!
//! [`Deployment::validate`] checks that the record is consistent: one model across roles,
//! distinct role names, known links, and no machine whose devices the roles oversubscribe.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::engine::{EngineLaunch, PdRole};
use crate::machine::NumFormat;
use crate::plan::PlanIr;

/// Schema tag of the deployment record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum DeploymentSchema {
    /// Version 1.
    #[serde(rename = "deployment-v1")]
    DeploymentV1,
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
}

/// What a role does.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RoleName {
    /// Prefill and decode on the same instances.
    Colocated,
    /// Prefill only; hands each request's KV to a decode instance.
    Prefill,
    /// Decode only.
    Decode,
}

/// One pool of identical instances.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Role {
    /// What the role does.
    pub name: RoleName,
    /// Machine file path as given (its name and SHA-256 are in `plan.provenance`).
    pub machine_path: String,
    /// Number of instances.
    pub instances: u32,
    /// Devices per instance (`tp · dp · pp` of the plan).
    pub devices_per_instance: u32,
    /// First device of the role on its machine; roles sharing a machine don't overlap.
    pub first_device: u32,
    /// Requests per second one instance sustains within the targets.
    pub requests_per_s_per_instance: f64,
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
    /// Sending role.
    pub from: RoleName,
    /// Receiving role.
    pub to: RoleName,
    /// What crosses it.
    pub carries: Carries,
    /// Bandwidth per device, bytes/s.
    pub bytes_per_s: f64,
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
    /// Requests per second, within the targets.
    pub requests_per_s: f64,
    /// The role whose capacity sets `requests_per_s`.
    pub binding_role: RoleName,
}

/// A deployment: its roles, the links between them, and what it sustains.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Deployment {
    /// Always `deployment-v1`.
    pub schema: DeploymentSchema,
    /// Lamport version that wrote it.
    pub lamport_version: String,
    /// How the roles divide the work.
    pub kind: DeploymentKind,
    /// Workload file the deployment was sized for, and its SHA-256.
    pub workload: String,
    /// SHA-256 of the workload file.
    pub workload_sha256: String,
    /// Targets.
    pub targets: Targets,
    /// The roles.
    pub roles: Vec<Role>,
    /// Links between roles.
    pub links: Vec<Link>,
    /// What the deployment sustains.
    pub prediction: DeploymentPrediction,
}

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
    /// Each launch runs this role: keyed by its engine, the same P/D role, the same first
    /// device, and replicas covering exactly the role's devices.
    fn validate_launch(&self) -> Result<(), String> {
        let want = match self.name {
            RoleName::Colocated => None,
            RoleName::Prefill => Some(PdRole::Prefill),
            RoleName::Decode => Some(PdRole::Decode),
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
            let (got, devices) = (
                u64::from(l.replicas) * u64::from(l.devices_per_replica),
                u64::from(self.instances) * u64::from(self.devices_per_instance),
            );
            if got != devices {
                return Err(format!(
                    "{at}: {} replicas x {} devices, but the role has {devices} devices",
                    l.replicas, l.devices_per_replica
                ));
            }
        }
        Ok(())
    }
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
        let d: Self =
            serde_json::from_str(text).map_err(|e| DeploymentError::Parse(e.to_string()))?;
        d.validate()?;
        Ok(d)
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
        let names: BTreeSet<RoleName> = self.roles.iter().map(|r| r.name).collect();
        if names.len() != self.roles.len() {
            return bad("two roles with the same name".into());
        }
        let want: BTreeSet<RoleName> = match self.kind {
            DeploymentKind::Colocated => [RoleName::Colocated].into(),
            _ => [RoleName::Prefill, RoleName::Decode].into(),
        };
        if names != want {
            return bad(format!(
                "{:?} needs roles {want:?}, got {names:?}",
                self.kind
            ));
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
            if !(r.requests_per_s_per_instance.is_finite() && r.requests_per_s_per_instance >= 0.0)
            {
                return bad(format!("role {:?}: rate must be finite and >= 0", r.name));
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
        if !names.contains(&self.prediction.binding_role) {
            return bad("the binding role isn't one of the roles".into());
        }
        let rps = self.prediction.requests_per_s;
        if !(rps.is_finite() && rps >= 0.0) {
            return bad("requests_per_s must be finite and >= 0".into());
        }
        Ok(())
    }

    /// Links name roles that exist, have usable figures, convert KV exactly when the roles'
    /// KV formats differ, and a prefill role sends its KV to decode.
    fn validate_links(&self, names: &BTreeSet<RoleName>) -> Result<(), DeploymentError> {
        let bad = |m: String| Err(DeploymentError::Invalid(m));
        for l in &self.links {
            if !names.contains(&l.from) || !names.contains(&l.to) {
                return bad(format!(
                    "link {:?} -> {:?} names a missing role",
                    l.from, l.to
                ));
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
        let kv_of = |n: RoleName| {
            self.roles
                .iter()
                .find(|r| r.name == n)
                .map(|r| r.plan.formats.kv)
        };
        for l in &self.links {
            let (from, to) = (kv_of(l.from), kv_of(l.to));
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
        if names.contains(&RoleName::Prefill)
            && !self.links.iter().any(|l| {
                l.from == RoleName::Prefill && l.to == RoleName::Decode && l.carries == Carries::Kv
            })
        {
            return bad("prefill and decode roles need a KV link from prefill to decode".into());
        }
        Ok(())
    }

    /// Check that roles sharing a machine fit it without overlapping. `device_counts` maps a
    /// machine file's SHA-256 to its `device_count`.
    ///
    /// # Errors
    /// If a machine is missing from `device_counts`, or its roles overlap or exceed it.
    pub fn check_devices(
        &self,
        device_counts: &BTreeMap<String, u32>,
    ) -> Result<(), DeploymentError> {
        let mut by_machine: BTreeMap<&str, Vec<(u32, u32, RoleName)>> = BTreeMap::new();
        for r in &self.roles {
            let span = r.instances * r.devices_per_instance;
            by_machine
                .entry(r.plan.provenance.machine_sha256.as_str())
                .or_default()
                .push((r.first_device, r.first_device + span, r.name));
        }
        for (sha, mut spans) in by_machine {
            let Some(&n) = device_counts.get(sha) else {
                return Err(DeploymentError::Invalid(format!(
                    "no device count for machine {sha}"
                )));
            };
            spans.sort_unstable();
            for w in spans.windows(2) {
                if w[1].0 < w[0].1 {
                    return Err(DeploymentError::Invalid(format!(
                        "roles {:?} and {:?} overlap on one machine",
                        w[0].2, w[1].2
                    )));
                }
            }
            if let Some(&(_, end, name)) = spans.last()
                && end > n
            {
                return Err(DeploymentError::Invalid(format!(
                    "role {name:?} ends at device {end}, but its machine has {n}"
                )));
            }
        }
        Ok(())
    }
}
