//! The cost model (`docs/design/cost-model.md` v3, interpretations in §14).
//!
//! Production implementation of the decode step. The NumPy reference
//! (`python/lamport/reference/costmodel.py`) is the oracle: `golden/costmodel-v1.json` holds its
//! outputs, and `tests/golden.rs` requires this module to match them within 1e-9 relative.

mod activation;
pub mod experts;
pub mod inventory;
mod machine_view;
pub mod stats;
mod step;

use std::collections::BTreeMap;
use std::num::NonZeroU16;

use serde::{Deserialize, Serialize};

use crate::machine::NumFormat;
pub use activation::{PrefillProfile, PrefillShape};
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
    /// Optional prefill operator profile. Never enabled by launch output settings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_profile: Option<PrefillProfile>,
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
    /// Expert dispatch per MoE layer (#358): seconds per routed-expert slot the device holds, for
    /// kernels that visit every slot whether or not a token routes to it (tt-metal's
    /// dynamic-count `sparse_matmul`). Zero for indexed kernels, which skip idle slots.
    pub expert_slot_s: f64,
    /// Expert dispatch per MoE layer: seconds per active routed expert on the busiest device.
    pub expert_active_s: f64,
}

impl Default for Calib {
    fn default() -> Self {
        Self {
            prefill_profile: None,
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
            expert_slot_s: 0.0,
            expert_active_s: 0.0,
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
    /// Physical matrix alignment, in elements, for routed experts (per TP shard).
    /// None costs the logical checkpoint dimensions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_alignment: Option<NonZeroU16>,
    /// Compute rate relative to the fallback format when a weight format is narrower than the
    /// fallback compute format and absent from `peak_flops_per_s` (software-unpacked GEMMs,
    /// e.g. vLLM Marlin on SM90 or Triton W4A16 on gfx942). In `(0, 1]`; `None` means 1.0.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub software_dequant: Option<f64>,
    /// Per-expert M-dimension row padding for grouped MoE GEMMs (`marlin` for vLLM SM90 Marlin
    /// MoE `block_size_m` rounding); `None` bills unpadded routed tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_row_padding: Option<ExpertRowPadding>,
    /// Measured excess time of a particular routed decode kernel. None by default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_decode_penalty: Option<ExpertDecodePenalty>,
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

/// Routed-expert GEMM M-dimension row padding for grouped MoE kernels that round each expert's
/// routed token count up to a tile size `block_size_m`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertRowPadding {
    /// vLLM Marlin MoE (`marlin_moe.py`): selects `block_size_m` from `{8, 16, 32, 48, 64}`
    /// (floored at 16) and pads each expert's routed tokens up to `block_size_m`.
    Marlin,
}

/// Extra serial work relative to a better tiled implementation of the same two GEMMs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertDecodePenalty {
    /// The pre-tuning CDNA3 BF16 × MXFP4 `matmul_ogs` path (triton-lang/triton#13066).
    Gfx942Ogs,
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
            expert_alignment: None,
            software_dequant: None,
            expert_row_padding: None,
            expert_decode_penalty: None,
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
    /// Engine of an external measurement. A planner leaves this unset. A known source
    /// can exclude an incompatible prefill profile, but can never turn one on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_engine: Option<String>,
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
    /// Chance-constrained KV capacity: when present, each rank's stored KV is the quantile of
    /// a batch of independent requests drawn from this distribution, not the batch above.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_reserve: Option<KvReserve>,
}

/// One request's steady-state context distribution, for sizing KV capacity so that a batch's
/// KV fits with a given probability (`State::kv_reserve`, `workload::Workload::kv_reserve`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvReserve {
    /// Equal-mass quantiles of one request's context, tokens.
    pub contexts: Vec<f64>,
    /// Standard normal quantile of the probability that a step's KV fits (2.326 for 0.99).
    pub z: f64,
    /// Exact mean and central second, third and fourth moments of one request's context, for
    /// layers that store every token (`Workload::kv_reserve`); the quantiles otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moments: Option<[f64; 4]>,
}

impl KvReserve {
    /// Quantile of `sum_{i<n} f(C_i)` for `n` independent contexts `C_i` from this
    /// distribution: the normal approximation with the second-order Cornish-Fisher correction
    /// for the sum's skewness and excess kurtosis, clamped to `[n·min f, n·max f]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn sum_quantile(&self, n: f64, f: impl Fn(f64) -> f64) -> f64 {
        if n <= 0.0 || self.contexts.is_empty() {
            return 0.0;
        }
        let x: Vec<f64> = self.contexts.iter().map(|&c| f(c)).collect();
        let k = x.len() as f64;
        let mean = x.iter().sum::<f64>() / k;
        let moment = |p: i32| x.iter().map(|v| (v - mean).powi(p)).sum::<f64>() / k;
        let (lo, hi) = x
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            });
        Self::quantile_from(n, self.z, mean, moment(2), moment(3), moment(4)).clamp(n * lo, n * hi)
    }

    /// As [`Self::sum_quantile`] for layers that store every token, from the exact moments
    /// when present (the tail beyond the quantile grid keeps its variance); bounded below by
    /// the grid's answer.
    #[must_use]
    pub fn context_sum_quantile(&self, n: f64) -> f64 {
        let grid = self.sum_quantile(n, |c| c);
        match self.moments {
            Some([mean, m2, m3, m4]) if n > 0.0 => {
                grid.max(Self::quantile_from(n, self.z, mean, m2, m3, m4))
            }
            _ => grid,
        }
    }

    fn quantile_from(n: f64, z: f64, mean: f64, m2: f64, m3: f64, m4: f64) -> f64 {
        if m2 <= 0.0 {
            return n * mean;
        }
        let sd = m2.sqrt();
        let g1 = m3 / (m2 * sd) / n.sqrt();
        let g2 = (m4 / (m2 * m2) - 3.0) / n;
        let zcf = z + (z * z - 1.0) * g1 / 6.0 + (z.powi(3) - 3.0 * z) * g2 / 24.0
            - (2.0 * z.powi(3) - 5.0 * z) * g1 * g1 / 36.0;
        n * mean + zcf * n.sqrt() * sd
    }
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
