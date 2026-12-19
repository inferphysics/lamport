//! Checkpoint facts (`engine-profiles.md` §4): what an engine's legality rules need from a
//! checkpoint beyond the cost model's structure. They cover the architecture, the weight
//! quantization and the modules it leaves unconverted, and the vision tower's widths, read from
//! the config even for towers [`ModelSpec`](super::ModelSpec) doesn't model.
//!
//! These are kept beside the inventory, not in it: the inventory is the cost model's input,
//! the facts are legality's.

use std::path::Path;

use serde_json::Value;

use super::hf::SpecError;

/// Largest config accepted, as for [`super::ModelSpec::from_hf_config_str`].
const MAX_CONFIG_BYTES: usize = 1 << 20;

/// How a checkpoint's weights are quantized (`quantization_config.quant_method`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Quant {
    /// Not quantized (the model's dtype).
    None,
    /// FP8 with block scales of `n × k` elements (`weight_block_size`).
    Fp8Block {
        /// Output-dimension block.
        n: u32,
        /// Input-dimension block.
        k: u32,
    },
    /// FP8 with per-tensor or per-channel scales.
    Fp8,
    /// MXFP4 (32-element blocks with a shared exponent).
    Mxfp4,
    /// Another method, by name.
    Other(String),
}

/// A vision tower's widths, from `vision_config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionFacts {
    /// Attention heads.
    pub heads: u32,
    /// Hidden width.
    pub hidden: u32,
    /// MLP intermediate width.
    pub intermediate: u32,
}

/// What legality rules read from a checkpoint's config.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointFacts {
    /// `architectures[0]` (empty if absent).
    pub architecture: String,
    /// Weight quantization.
    pub quant: Quant,
    /// Module patterns the quantization leaves unconverted (`modules_to_not_convert`,
    /// `ignore`, `ignored_layers`), as written: `*` matches one path segment.
    pub not_converted: Vec<String>,
    /// The vision tower, if the config has one.
    pub vision: Option<VisionFacts>,
}

fn uint(v: &Value, key: &str) -> Option<u32> {
    v.get(key)?.as_u64().and_then(|n| u32::try_from(n).ok())
}

impl CheckpointFacts {
    /// Read the facts from a config's text.
    ///
    /// # Errors
    /// [`SpecError::Parse`] if it is larger than 1 MiB or not valid JSON.
    pub fn from_hf_config_str(text: &str) -> Result<Self, SpecError> {
        if text.len() > MAX_CONFIG_BYTES {
            return Err(SpecError::Parse(format!(
                "config is larger than {MAX_CONFIG_BYTES} bytes"
            )));
        }
        let c: Value = serde_json::from_str(text).map_err(|e| SpecError::Parse(e.to_string()))?;
        let architecture = c
            .get("architectures")
            .and_then(|a| a.get(0))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let q = c.get("quantization_config").cloned().unwrap_or(Value::Null);
        let method = q.get("quant_method").and_then(Value::as_str).unwrap_or("");
        let block = q
            .get("weight_block_size")
            .and_then(Value::as_array)
            .map(|b| {
                b.iter()
                    .filter_map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()))
            });
        let quant = match method {
            "" => Quant::None,
            "fp8" => match block.map(Iterator::collect::<Vec<_>>).as_deref() {
                Some(&[n, k]) => Quant::Fp8Block { n, k },
                _ => Quant::Fp8,
            },
            "mxfp4" => Quant::Mxfp4,
            other => Quant::Other(other.to_owned()),
        };
        let not_converted = ["modules_to_not_convert", "ignore", "ignored_layers"]
            .iter()
            .filter_map(|k| q.get(*k).and_then(Value::as_array))
            .flatten()
            .filter_map(|x| x.as_str().map(str::to_owned))
            .collect();
        let vision = c.get("vision_config").and_then(|v| {
            Some(VisionFacts {
                heads: uint(v, "num_attention_heads").or_else(|| uint(v, "num_heads"))?,
                hidden: uint(v, "hidden_size")?,
                intermediate: uint(v, "intermediate_size")?,
            })
        });
        Ok(Self {
            architecture,
            quant,
            not_converted,
            vision,
        })
    }

    /// Read the facts from a `config.json` file.
    ///
    /// # Errors
    /// [`SpecError::Io`] if it can't be read, else as [`Self::from_hf_config_str`].
    pub fn from_hf_config_path(path: impl AsRef<Path>) -> Result<Self, SpecError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| SpecError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_hf_config_str(&text)
    }

    /// The quantization that applies to the module at `path` (dotted, e.g.
    /// `model.layers.*.self_attn.qkv_proj`): [`Quant::None`] when a pattern in
    /// [`Self::not_converted`] covers it, else [`Self::quant`]. A pattern covers a path when it
    /// matches the path's leading segments, `*` matching any one segment.
    #[must_use]
    pub fn quant_for(&self, path: &str) -> Quant {
        let segments: Vec<&str> = path.split('.').collect();
        let covered = self.not_converted.iter().any(|p| {
            let pat: Vec<&str> = p.split('.').collect();
            pat.len() <= segments.len()
                && pat
                    .iter()
                    .zip(&segments)
                    .all(|(a, b)| *a == "*" || *b == "*" || a == b)
        });
        if covered {
            Quant::None
        } else {
            self.quant.clone()
        }
    }
}
