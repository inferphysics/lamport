//! The cost model (`docs/design/cost-model.md` v3, interpretations in §14).
//!
//! Production implementation of the decode step. The NumPy reference
//! (`python/lamport/reference/costmodel.py`) is the oracle: `golden/costmodel-v1.json` holds its
//! outputs, and `tests/golden.rs` requires this module to match them within 1e-9 relative.

pub mod experts;
pub mod inventory;
mod machine_view;
pub mod stats;
mod step;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::machine::NumFormat;
pub use inventory::{Inventory, Layer, Part, Shard, Tensor};
pub use machine_view::MachineView;
pub use step::{CostModel, LayerTerms, TierMap};
pub mod placement;
pub mod search;

/// Tier fractions for one class: tier name → fraction (sums to 1).
pub type Fractions = BTreeMap<String, f64>;

/// Calibrated parameters (`cost-model.md` §11). Defaults are uncalibrated assumptions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Calib {
    /// Per-layer overhead (launches, synchronisation), seconds.
    pub overhead_layer_s: f64,
    /// Host scheduler time per micro-batch, seconds.
    pub c0_s: f64,
    /// Host scheduler time per request, seconds.
    pub c1_s: f64,
    /// Routing correlation: `T_eff = ρ·T`.
    pub rho: f64,
    /// Capacity reserve by tier kind (e.g. `hbm` → 0.10).
    pub reserve_fraction: BTreeMap<String, f64>,
}

impl Default for Calib {
    fn default() -> Self {
        Self {
            overhead_layer_s: 5e-6,
            c0_s: 5e-4,
            c1_s: 5e-6,
            rho: 1.0,
            reserve_fraction: [
                ("hbm", 0.10),
                ("gddr", 0.10),
                ("sram", 0.05),
                ("stacked_dram", 0.05),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect(),
        }
    }
}

/// A split plus placement (`cost-model.md` §1). Field names match the reference `Plan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Plan {
    /// Tensor parallel degree.
    pub tp: u32,
    /// Pipeline stages.
    pub pp: u32,
    /// Attention data-parallel ranks per stage.
    pub dp: u32,
    /// Routed experts split as whole experts over the `tp·dp` devices of a stage.
    pub expert_parallel: bool,
    /// Layers per stage; even split (remainder first) when absent.
    pub stage_layers: Option<Vec<u32>>,
    /// Weight format.
    pub weight_format: NumFormat,
    /// Routed-expert weight format when it differs (e.g. MXFP4 experts with BF16 attention, as
    /// gpt-oss ships); the weight format when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_format: Option<NumFormat>,
    /// KV format.
    pub kv_format: NumFormat,
    /// Recurrent SSM-state format of linear-attention layers (Gated DeltaNet); BF16 when absent,
    /// vLLM's default (the model dtype). SGLang defaults to FP32; its launch sets the plan's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_format: Option<NumFormat>,
    /// Activation format (collectives).
    pub act_format: NumFormat,
    /// Compute format; the weight format if the device lists it, else BF16.
    pub compute_format: Option<NumFormat>,
    /// Class → tier fractions (`attn_qkv`, `mlp`, `expert`, `kv`, `lm_head`, `embedding`, ...).
    pub placement: BTreeMap<String, Fractions>,
    /// Fractions for classes not listed; the first tier when absent.
    pub default_placement: Option<Fractions>,
    /// Tier of each routed expert (cold-expert tiering, HAL only).
    pub expert_tiers: Option<Vec<String>>,
    /// In-flight groups (pipeline micro-batches).
    pub groups_in_flight: u32,
    /// Per-layer overrides: layer index (as a string key) → class → fractions.
    pub layer_placement: BTreeMap<String, BTreeMap<String, Fractions>>,
    /// Extra replicas of the hottest experts, with EP load balancing ([`experts`]); 0 keeps
    /// experts in contiguous blocks (vLLM's default `linear` placement).
    pub redundant_experts: u32,
    /// LoRA adapter slots kept loaded (vLLM `--max-loras`) and their rank; `None` without LoRA.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora: Option<Lora>,
}

/// LoRA serving (C1): `adapters` slots of rank `rank`, preallocated in every targeted layer
/// (`inventory::LoraDims`), in BF16 (the model dtype engines default to).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Lora {
    /// Adapter slots on the device (vLLM `--max-loras`).
    pub adapters: u32,
    /// Maximum adapter rank (vLLM and SGLang `--max-lora-rank`).
    pub rank: u32,
}

impl Plan {
    /// The routed-expert weight format.
    pub fn experts_format(&self) -> NumFormat {
        self.expert_format.unwrap_or(self.weight_format)
    }

    /// The recurrent SSM-state format.
    pub fn states_format(&self) -> NumFormat {
        self.state_format.unwrap_or(NumFormat::Bf16)
    }
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            tp: 1,
            pp: 1,
            dp: 1,
            expert_parallel: false,
            stage_layers: None,
            weight_format: NumFormat::Bf16,
            expert_format: None,
            kv_format: NumFormat::Bf16,
            state_format: None,
            act_format: NumFormat::Bf16,
            compute_format: None,
            placement: BTreeMap::new(),
            default_placement: None,
            expert_tiers: None,
            groups_in_flight: 1,
            layer_placement: BTreeMap::new(),
            redundant_experts: 0,
            lora: None,
        }
    }
}

impl Plan {
    /// Devices the plan uses.
    pub fn devices(&self) -> u32 {
        self.tp * self.dp * self.pp
    }

    /// Layers per stage.
    ///
    /// # Errors
    /// If `stage_layers` doesn't have `pp` entries summing to `n_layers`.
    pub fn stages(&self, n_layers: u32) -> Result<Vec<u32>, CostError> {
        if let Some(s) = &self.stage_layers {
            if s.len() != self.pp as usize || s.iter().sum::<u32>() != n_layers {
                return Err(CostError::Plan(
                    "stage_layers must have pp entries summing to the layer count".into(),
                ));
            }
            return Ok(s.clone());
        }
        let (base, rem) = (n_layers / self.pp, n_layers % self.pp);
        Ok((0..self.pp).map(|s| base + u32::from(s < rem)).collect())
    }
}

/// The decode state of one in-flight group (`cost-model.md` §1).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct State {
    /// Context length of each request in the group.
    pub contexts: Vec<f64>,
    /// Prefill tokens in this step (chunked prefill).
    pub prefill_tokens: u64,
    /// Context already processed for the prefilling request.
    pub prefill_context: u64,
    /// Images the vision encoder processes in this step (vision-language models; normally the
    /// prefilling request's images, encoded with its first chunk).
    pub prefill_images: f64,
    /// Draft length.
    pub spec_k: u32,
    /// Per-position acceptance rates (`spec_k` entries).
    pub acceptance: Vec<f64>,
    /// Per-expert popularity `p_e` summing to `top_k`; uniform when absent.
    pub expert_popularity: Option<Vec<f64>>,
}

impl State {
    /// Requests in the group.
    pub fn batch(&self) -> usize {
        self.contexts.len()
    }

    /// `1 + Σ_j Π_{i≤j} a_i` (§5).
    ///
    /// # Errors
    /// If `acceptance` doesn't have `spec_k` entries.
    pub fn tokens_per_step(&self) -> Result<f64, CostError> {
        if self.acceptance.len() != self.spec_k as usize {
            return Err(CostError::State(
                "acceptance must have spec_k entries".into(),
            ));
        }
        let mut prod = 1.0;
        let mut sum = 0.0;
        for a in &self.acceptance {
            prod *= a;
            sum += prod;
        }
        Ok(1.0 + sum)
    }
}

/// Cost of one layer on the slowest device of its stage (§3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerCost {
    /// Layer index.
    pub index: u32,
    /// Read time.
    pub t_read: f64,
    /// Compute time.
    pub t_comp: f64,
    /// Collective time.
    pub t_sync: f64,
    /// Cold-expert miss time.
    pub t_cold: f64,
    /// Total layer time.
    pub t_layer: f64,
    /// What bounds the layer (`read:<path>`, `node:<id>`, `compute`, `cold_expert`, `none`).
    pub bottleneck: String,
}

/// Decode step of one plan and state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepResult {
    /// All tiers within capacity.
    pub feasible: bool,
    /// Tokens per request per step.
    pub tokens_per_step: f64,
    /// Host time per step.
    pub t_cpu: f64,
    /// Time of each stage.
    pub stage_times: Vec<f64>,
    /// Pipeline cycle.
    pub cycle: f64,
    /// Mean time per output token.
    pub tpot: f64,
    /// Tokens per second over all groups.
    pub throughput: f64,
    /// Draft time per step.
    pub t_draft: f64,
    /// Per-layer costs.
    pub layers: Vec<LayerCost>,
    /// Bytes per device per tier on the fullest stage.
    pub capacity_used: BTreeMap<String, f64>,
    /// Usable bytes per tier.
    pub capacity_limit: BTreeMap<String, f64>,
    /// False if the plan uses HAL-only features (cold-expert tiering).
    pub realisable_engine: bool,
    /// Padded share of token positions under shape buckets (0 without buckets).
    #[serde(default)]
    pub padding_waste: f64,
    /// Vision encoder time in this step, on the first stage (included in `stage_times`).
    #[serde(default)]
    pub t_encoder: f64,
}

/// Errors from the cost model.
#[derive(Debug, thiserror::Error)]
pub enum CostError {
    /// The plan is inconsistent with the model or machine.
    #[error("plan: {0}")]
    Plan(String),
    /// The state is inconsistent with the model.
    #[error("state: {0}")]
    State(String),
    /// The placement solver failed (never treated as "infeasible").
    #[error("solver: {0}")]
    Solver(String),
}
