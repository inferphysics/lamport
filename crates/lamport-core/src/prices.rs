//! Price files (`prices-v1`): what each machine resource costs, for inverse sizing
//! (`lamport size --tpot-target-ms`, `docs/design/sizing.md`).
//!
//! Lamport does not know what silicon, memory or links cost; the vendor does. A price file gives
//! a linear price per device for each priced machine parameter (e.g. per GB of SRAM, per TB/s of
//! a memory path), plus a fixed price per device. A machine's cost is
//! `device_count x (per_device + sum over priced parameters of price x value / per)`.
//!
//! This module checks the file's structure. Parameter names and `per` quantities depend on the
//! machine and are checked where the price file is applied (`lamport.sizing`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::provenance::Source;

/// Largest price file accepted, bytes.
pub const MAX_FILE_BYTES: u64 = 1024 * 1024;

/// Errors loading a price file.
#[derive(Debug, thiserror::Error)]
pub enum PricesError {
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
    #[error("invalid price file: {0}")]
    Invalid(String),
}

/// Schema tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum PricesSchema {
    /// Version 1.
    #[serde(rename = "prices-v1")]
    PricesV1,
}

/// A fixed price per device.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FixedPrice {
    /// Price per device, in the file's currency (>= 0).
    pub price: f64,
    /// Where the figure comes from.
    pub source: Source,
}

/// A linear price for one machine parameter, per device.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Price {
    /// Price per `per` of the parameter, per device, in the file's currency (>= 0).
    pub price: f64,
    /// The quantity the price is for, in the parameter's machine-file units (e.g. `1GB`,
    /// `1TB/s`, or a plain number of FLOPS for a peak).
    pub per: String,
    /// Where the figure comes from.
    pub source: Source,
}

/// A price file (`prices-v1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Prices {
    /// Always `prices-v1`.
    pub schema: PricesSchema,
    /// What the prices describe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Unit of every price: a currency (`USD`) or a relative unit (`relative`).
    pub currency: String,
    /// Fixed price per device (logic, packaging, board share), if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_device: Option<FixedPrice>,
    /// Linear prices by machine parameter path, e.g. `tier.sram.capacity_bytes`,
    /// `tier.lpddr.read_bytes_per_s`, `level.bridge.bytes_per_s`, `peak.mxint4`.
    pub prices: BTreeMap<String, Price>,
}

/// A loaded price file and the SHA-256 of its bytes.
#[derive(Clone, Debug)]
pub struct LoadedPrices {
    /// The prices.
    pub prices: Prices,
    /// SHA-256 of the file bytes (provenance).
    pub sha256: String,
}

impl Prices {
    /// Parse and validate a price file from YAML (strict: unknown fields, tags and anchors are
    /// rejected).
    ///
    /// # Errors
    /// On a parse error or invalid values.
    pub fn from_yaml_str(text: &str) -> Result<Self, PricesError> {
        if text.len() as u64 > MAX_FILE_BYTES {
            return Err(PricesError::Parse(format!(
                "price file is larger than {MAX_FILE_BYTES} bytes"
            )));
        }
        let mut budget = serde_saphyr::Budget::default();
        budget.max_reader_input_bytes = usize::try_from(MAX_FILE_BYTES).ok();
        budget.max_depth = 8;
        budget.max_nodes = 100_000;
        budget.max_aliases = 0;
        budget.max_anchors = 0;
        budget.max_documents = 1;
        let mut options = serde_saphyr::Options::default();
        options.budget = Some(budget);
        options.reject_unsupported_tags = true;
        options.reject_tagged_field_names = true;
        options.non_finite_float_policy = serde_saphyr::options::NonFiniteFloatPolicy::Reject;
        let p: Self = serde_saphyr::from_str_with_options(text, options)
            .map_err(|e| PricesError::Parse(e.to_string()))?;
        p.validate()?;
        Ok(p)
    }

    /// Load a price file.
    ///
    /// # Errors
    /// On I/O, parse or validation errors.
    pub fn load(path: impl AsRef<Path>) -> Result<LoadedPrices, PricesError> {
        let path = path.as_ref();
        let shown = path.display().to_string();
        let io = |source| PricesError::Io {
            path: shown.clone(),
            source,
        };
        if fs::metadata(path).map_err(io)?.len() > MAX_FILE_BYTES {
            return Err(PricesError::Parse(format!(
                "{shown}: larger than {MAX_FILE_BYTES} bytes"
            )));
        }
        let bytes = fs::read(path).map_err(io)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| PricesError::Parse(format!("{shown}: not UTF-8: {e}")))?;
        let prices =
            Self::from_yaml_str(text).map_err(|e| PricesError::Parse(format!("{shown}: {e}")))?;
        Ok(LoadedPrices {
            prices,
            sha256: hex::encode(Sha256::digest(&bytes)),
        })
    }

    fn validate(&self) -> Result<(), PricesError> {
        let bad = |m: String| Err(PricesError::Invalid(m));
        if self.currency.trim().is_empty() {
            return bad("currency must not be empty".into());
        }
        if let Some(f) = &self.per_device
            && !(f.price.is_finite() && f.price >= 0.0)
        {
            return bad("per_device.price must be >= 0".into());
        }
        if self.prices.is_empty() && self.per_device.is_none() {
            return bad("give per_device or at least one entry in prices".into());
        }
        for (name, p) in &self.prices {
            if !(p.price.is_finite() && p.price >= 0.0) {
                return bad(format!("prices.{name}.price must be >= 0"));
            }
            if p.per.trim().is_empty() {
                return bad(format!("prices.{name}.per must not be empty"));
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
