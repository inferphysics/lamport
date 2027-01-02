//! Serving profiles (`serving-v1`): how a machine is served (#565).
//!
//! A machine file (`machine-v1`) describes hardware; the plan depends only on it. A serving
//! profile describes the software stack that runs a plan on that hardware: the engine and any
//! platform plugin, the versions the profile was checked against, the Kubernetes device
//! resource, and the connector that moves KV between prefill and decode. One machine can have
//! several profiles (vLLM and SGLang on the same GPUs), and adding one changes no plan and no
//! machine hash. Exporters (`lamport export`) read the profile instead of assuming NVIDIA.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::provenance::Source;

/// Largest serving profile accepted, bytes.
pub const MAX_FILE_BYTES: u64 = 256 * 1024;

/// Errors loading a serving profile.
#[derive(Debug, thiserror::Error)]
pub enum ServingError {
    /// File could not be read.
    #[error("{path}: {source}")]
    Io {
        /// Path.
        path: String,
        /// Cause.
        source: std::io::Error,
    },
    /// Parse or schema error.
    #[error("{0}")]
    Parse(String),
    /// Values that parse but make no sense.
    #[error("invalid serving profile: {0}")]
    Invalid(String),
}

/// Schema tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ServingSchema {
    /// Version 1.
    #[serde(rename = "serving-v1")]
    ServingV1,
}

/// How the stack takes a plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum Family {
    /// Upstream vLLM or SGLang: `engine-launch-v1` as `lamport plan --engine` writes it.
    Upstream,
    /// vLLM with an out-of-tree platform plugin (`plugin` names it).
    VllmPlugin,
    /// A vendor engine that runs in Kubernetes and exposes metrics, with its own knobs.
    OwnEngine,
    /// A managed API: only capacity and route weights can be set.
    Managed,
}

/// The connector that moves KV from prefill to decode workers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KvConnector {
    /// The engine's connector name (vLLM `kv_connector`), e.g. `NixlConnector`.
    pub name: String,
    /// Where the connector stages KV (vLLM `kv_buffer_device`), e.g. `cuda`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buffer_device: Option<String>,
    /// Transport backends, in order of preference (NIXL `backends`), e.g. `UCX`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub backends: Vec<String>,
}

/// A serving profile (`serving-v1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Serving {
    /// Always `serving-v1`.
    pub schema: ServingSchema,
    /// Unique name, matching the file name (lower case, digits and `-`).
    pub name: String,
    /// Free text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The machine files (names, as in `machines/<name>.yaml`) this profile serves.
    pub machines: Vec<String>,
    /// How the stack takes a plan.
    pub family: Family,
    /// The engine: `vllm` or `sglang` (upstream and vllm-plugin), or the vendor engine's name.
    pub engine: String,
    /// The platform plugin (vllm-plugin only), e.g. `vllm-rbln`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin: Option<String>,
    /// Versions the profile was checked against, by component (e.g. `vllm: 0.30.0`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub checked: BTreeMap<String, String>,
    /// Container image the workers run, if the stack ships one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// The Kubernetes extended resource a worker requests per device, e.g. `nvidia.com/gpu`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_resource: Option<String>,
    /// How KV moves from prefill to decode; none means the stack has no P/D.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_connector: Option<KvConnector>,
    /// Where the profile's facts come from.
    pub source: Source,
}

/// A loaded serving profile and the SHA-256 of its bytes.
#[derive(Clone, Debug)]
pub struct LoadedServing {
    /// The profile.
    pub serving: Serving,
    /// SHA-256 of the file bytes (provenance).
    pub sha256: String,
}

fn slug(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 63
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !s.starts_with('-')
        && !s.ends_with('-')
}

/// A Kubernetes extended resource name: `domain/name` with a DNS subdomain prefix.
fn resource_name(s: &str) -> bool {
    let Some((domain, name)) = s.split_once('/') else {
        return false;
    };
    let label = |l: &str| {
        !l.is_empty()
            && l.len() <= 63
            && l.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    };
    domain.contains('.')
        && domain.len() <= 253
        && domain.split('.').all(label)
        && !name.is_empty()
        && name.len() <= 63
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

impl Serving {
    /// Parse and validate a serving profile from YAML (strict: unknown fields, tags and
    /// anchors are rejected).
    ///
    /// # Errors
    /// On a parse error or invalid values.
    pub fn from_yaml_str(text: &str) -> Result<Self, ServingError> {
        if text.len() as u64 > MAX_FILE_BYTES {
            return Err(ServingError::Parse(format!(
                "serving profile is larger than {MAX_FILE_BYTES} bytes"
            )));
        }
        let mut budget = serde_saphyr::Budget::default();
        budget.max_reader_input_bytes = usize::try_from(MAX_FILE_BYTES).ok();
        budget.max_depth = 8;
        budget.max_nodes = 10_000;
        budget.max_aliases = 0;
        budget.max_anchors = 0;
        budget.max_documents = 1;
        let mut options = serde_saphyr::Options::default();
        options.budget = Some(budget);
        options.reject_unsupported_tags = true;
        options.reject_tagged_field_names = true;
        options.non_finite_float_policy = serde_saphyr::options::NonFiniteFloatPolicy::Reject;
        let s: Self = serde_saphyr::from_str_with_options(text, options)
            .map_err(|e| ServingError::Parse(e.to_string()))?;
        s.validate()?;
        Ok(s)
    }

    /// Load a serving profile.
    ///
    /// # Errors
    /// On I/O, parse or validation errors.
    pub fn load(path: impl AsRef<Path>) -> Result<LoadedServing, ServingError> {
        let path = path.as_ref();
        let shown = path.display().to_string();
        let io = |source| ServingError::Io {
            path: shown.clone(),
            source,
        };
        if fs::metadata(path).map_err(io)?.len() > MAX_FILE_BYTES {
            return Err(ServingError::Parse(format!(
                "{shown}: larger than {MAX_FILE_BYTES} bytes"
            )));
        }
        let bytes = fs::read(path).map_err(io)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| ServingError::Parse(format!("{shown}: not UTF-8: {e}")))?;
        let serving =
            Self::from_yaml_str(text).map_err(|e| ServingError::Parse(format!("{shown}: {e}")))?;
        if path.file_stem().and_then(|s| s.to_str()) != Some(serving.name.as_str()) {
            return Err(ServingError::Invalid(format!(
                "{shown}: name {:?} doesn't match the file name",
                serving.name
            )));
        }
        Ok(LoadedServing {
            serving,
            sha256: hex::encode(Sha256::digest(&bytes)),
        })
    }

    fn validate(&self) -> Result<(), ServingError> {
        let bad = |m: String| Err(ServingError::Invalid(m));
        if !slug(&self.name) {
            return bad(format!(
                "name {:?}: lower case letters, digits and '-'",
                self.name
            ));
        }
        if self.machines.is_empty() {
            return bad("machines: name at least one machine file".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for m in &self.machines {
            if m.trim().is_empty() || m.contains(['/', '\\']) {
                return bad(format!(
                    "machines: {m:?} is not a machine name (a file stem under machines/)"
                ));
            }
            if !seen.insert(m) {
                return bad(format!("machines: {m} is listed twice"));
            }
        }
        if self.engine.trim().is_empty() {
            return bad("engine must not be empty".into());
        }
        match self.family {
            Family::Upstream => {
                if !matches!(self.engine.as_str(), "vllm" | "sglang") {
                    return bad(format!(
                        "family upstream runs vllm or sglang, not {:?}",
                        self.engine
                    ));
                }
                if self.plugin.is_some() {
                    return bad("family upstream has no plugin; use vllm-plugin".into());
                }
            }
            Family::VllmPlugin => {
                if self.engine != "vllm" {
                    return bad("family vllm-plugin runs engine vllm".into());
                }
                if self.plugin.as_deref().is_none_or(|p| p.trim().is_empty()) {
                    return bad("family vllm-plugin names its plugin".into());
                }
            }
            Family::OwnEngine => {
                if self.plugin.is_some() {
                    return bad("family own-engine has no vLLM plugin".into());
                }
            }
            Family::Managed => {
                if self.plugin.is_some()
                    || self.device_resource.is_some()
                    || self.kv_connector.is_some()
                    || self.image.is_some()
                {
                    return bad(
                        "family managed sets no plugin, image, device_resource or kv_connector: \
                         the provider runs the workers"
                            .into(),
                    );
                }
            }
        }
        if let Some(r) = &self.device_resource
            && !resource_name(r)
        {
            return bad(format!(
                "device_resource {r:?} is not a Kubernetes extended resource (domain/name)"
            ));
        }
        if let Some(k) = &self.kv_connector
            && (k.name.trim().is_empty() || k.backends.iter().any(|b| b.trim().is_empty()))
        {
            return bad("kv_connector: name and backends must not be empty".into());
        }
        for (k, v) in &self.checked {
            if k.trim().is_empty() || v.trim().is_empty() {
                return bad("checked: components and versions must not be empty".into());
            }
        }
        Ok(())
    }

    /// The JSON Schema of the format.
    #[must_use]
    pub fn json_schema() -> serde_json::Value {
        let s = schemars::generate::SchemaSettings::draft2020_12()
            .into_generator()
            .into_root_schema_for::<Self>();
        serde_json::to_value(s).unwrap_or(serde_json::Value::Null)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NVIDIA: &str = "schema: serving-v1
name: nvidia-vllm
machines: [h100x8-nvlink]
family: upstream
engine: vllm
device_resource: nvidia.com/gpu
kv_connector: {name: NixlConnector, buffer_device: cuda, backends: [UCX]}
source: {ref: llm-d v1.1.0 P/D guide, confidence: vendor_doc}
";

    #[test]
    fn a_profile_parses() {
        let s = Serving::from_yaml_str(NVIDIA).unwrap();
        assert_eq!(s.family, Family::Upstream);
        assert_eq!(s.kv_connector.unwrap().backends, vec!["UCX".to_string()]);
    }

    #[test]
    fn bad_profiles_are_refused() {
        for (change, why) in [
            (("engine: vllm", "engine: tgi"), "vllm or sglang"),
            (
                ("family: upstream", "family: vllm-plugin"),
                "names its plugin",
            ),
            (("nvidia.com/gpu", "gpu"), "extended resource"),
            (
                ("machines: [h100x8-nvlink]", "machines: []"),
                "at least one",
            ),
            (
                ("machines: [h100x8-nvlink]", "machines: [a, a]"),
                "listed twice",
            ),
            (("name: nvidia-vllm", "name: Nvidia_vLLM"), "lower case"),
        ] {
            let text = NVIDIA.replace(change.0, change.1);
            let e = Serving::from_yaml_str(&text).unwrap_err().to_string();
            assert!(e.contains(why), "{change:?}: {e}");
        }
        let managed = NVIDIA.replace("family: upstream", "family: managed");
        assert!(
            Serving::from_yaml_str(&managed)
                .unwrap_err()
                .to_string()
                .contains("provider runs")
        );
        assert!(Serving::from_yaml_str(&format!("{NVIDIA}extra: 1\n")).is_err());
    }
}
