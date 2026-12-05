//! Machine files: devices of one type plus their topology (`docs/design/machine-file.md`).
//!
//! Loading is strict: a bounded, safe YAML parse (no custom tags, duplicate keys rejected, input
//! size capped), unknown fields rejected, and every quantity parsed with exact unit rules
//! ([`crate::units`]). Semantic checks are in [`validate`].

mod types;
pub mod validate;

use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};

pub use types::*;

/// Largest machine file accepted, in bytes. Real files are a few KiB.
pub const MAX_FILE_BYTES: u64 = 1 << 20;

/// Schema identifier for this version of the format.
pub const SCHEMA_ID: &str = "machine-v1";

/// Errors from loading a machine file.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// The file could not be read.
    #[error("cannot read {path}: {source}")]
    Io {
        /// File path.
        path: String,
        /// Underlying error.
        source: std::io::Error,
    },
    /// The file is larger than [`MAX_FILE_BYTES`].
    #[error("{path} is {size} bytes; the limit is {MAX_FILE_BYTES}")]
    TooLarge {
        /// File path.
        path: String,
        /// Actual size.
        size: u64,
    },
    /// YAML syntax, schema or unit error.
    #[error("{0}")]
    Parse(String),
}

/// A parsed machine together with the hash of the exact bytes it came from (N13 provenance).
#[derive(Clone, Debug)]
pub struct LoadedMachine {
    /// The machine.
    pub machine: Machine,
    /// SHA-256 of the file bytes, lowercase hex.
    pub sha256: String,
}

impl Machine {
    /// Parse a machine from YAML text.
    ///
    /// # Errors
    /// [`LoadError::Parse`] on any syntax, schema or unit error, or if the input exceeds
    /// [`MAX_FILE_BYTES`].
    pub fn from_yaml_str(text: &str) -> Result<Self, LoadError> {
        if text.len() as u64 > MAX_FILE_BYTES {
            return Err(LoadError::TooLarge {
                path: "<string>".into(),
                size: text.len() as u64,
            });
        }
        let mut budget = serde_saphyr::Budget::default();
        budget.max_reader_input_bytes = usize::try_from(MAX_FILE_BYTES).ok();
        budget.max_depth = 16;
        budget.max_nodes = 20_000;
        budget.max_aliases = 0;
        budget.max_anchors = 0;
        budget.max_documents = 1;
        let mut options = serde_saphyr::Options::default();
        options.budget = Some(budget);
        options.reject_unsupported_tags = true;
        options.reject_tagged_field_names = true;
        options.non_finite_float_policy = serde_saphyr::options::NonFiniteFloatPolicy::Reject;
        let machine: Machine = serde_saphyr::from_str_with_options(text, options)
            .map_err(|e| LoadError::Parse(e.to_string()))?;
        Ok(machine)
    }

    /// Load a machine file from disk.
    ///
    /// # Errors
    /// [`LoadError`] if the file can't be read, is too large, or doesn't parse.
    pub fn load(path: impl AsRef<Path>) -> Result<LoadedMachine, LoadError> {
        let path = path.as_ref();
        let shown = path.display().to_string();
        let io = |source| LoadError::Io {
            path: shown.clone(),
            source,
        };
        let size = fs::metadata(path).map_err(io)?.len();
        if size > MAX_FILE_BYTES {
            return Err(LoadError::TooLarge { path: shown, size });
        }
        let bytes = fs::read(path).map_err(io)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| LoadError::Parse(format!("{shown}: not UTF-8: {e}")))?;
        let machine =
            Self::from_yaml_str(text).map_err(|e| LoadError::Parse(format!("{shown}: {e}")))?;
        Ok(LoadedMachine {
            machine,
            sha256: hex::encode(Sha256::digest(&bytes)),
        })
    }

    /// Number of devices in the machine: the product of the topology level counts.
    pub fn topology_devices(&self) -> u64 {
        self.topology.iter().map(|l| u64::from(l.devices)).product()
    }

    /// Devices inside one unit of the named topology level (`"device"` = 1), or `None` if no
    /// level has that name.
    pub fn devices_per(&self, level: &str) -> Option<u64> {
        if level == "device" {
            return Some(1);
        }
        let mut n = 1u64;
        for l in &self.topology {
            n *= u64::from(l.devices);
            if l.level == level {
                return Some(n);
            }
        }
        if level == "machine" { Some(n) } else { None }
    }

    /// Path by id.
    pub fn path(&self, id: &str) -> Option<&AccessPath> {
        self.device.paths.iter().find(|p| p.id == id)
    }

    /// Effective read bandwidth of a tier: the lower of its own cap and its path's bandwidth.
    pub fn tier_read_bw(&self, tier: &Tier) -> Option<f64> {
        let path = self.path(&tier.path)?.read_bytes_per_s.get();
        Some(
            tier.read_bytes_per_s
                .map_or(path, |cap| cap.get().min(path)),
        )
    }

    /// The JSON Schema of the machine file format.
    pub fn json_schema() -> serde_json::Value {
        let schema = schemars::generate::SchemaSettings::draft2020_12()
            .into_generator()
            .into_root_schema_for::<Machine>();
        serde_json::to_value(schema).unwrap_or(serde_json::Value::Null)
    }
}
