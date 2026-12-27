//! Plan IR (`plan-v1`, `architecture.md` §4.4) and the vendor-neutral export (`plan-export-v1`,
//! `hal.md` §7).
//!
//! The IR is structured, with no strings to parse: stages are layer ranges plus device ranges,
//! placement is a list of layer-group ranges with class → tier fractions. Realisability is stated
//! per target. Minor versions add optional fields and readers ignore unknown fields
//! (`architecture.md` §9), so the IR types are not `deny_unknown_fields`.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cost::{CostError, CostModel, Fractions, Plan, State, StepResult};
use crate::machine::NumFormat;

/// Schema tag of the plan IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum PlanSchema {
    /// Version 1.
    #[serde(rename = "plan-v1")]
    PlanV1,
}

/// Schema tag of the vendor-neutral export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ExportSchema {
    /// Version 1.
    #[serde(rename = "plan-export-v1")]
    PlanExportV1,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(x: &u32) -> bool {
    *x == 0
}

/// A half-open range `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Range {
    /// First index.
    pub start: u32,
    /// One past the last index.
    pub end: u32,
}

/// How a target can realise a placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Realisation {
    /// Exactly as planned (HAL L1+).
    Exact,
    /// Rounded to whole layers or named parameters (engines' offload controls).
    Layer,
    /// Not realisable on this target (e.g. cold-expert tiering under vLLM/SGLang).
    None,
    /// Advisory only (external compilers via `lower_to`).
    Advisory,
}

/// One engine's verdict on a plan's split.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TargetVerdict {
    /// The engine accepts the split.
    pub legal: bool,
    /// Ids of the rules it breaks (empty when legal).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rules: Vec<String>,
    /// The engine profile used (`vllm@0.34.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_id: Option<String>,
    /// SHA-256 of the profile file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_sha256: Option<String>,
}

/// Where a plan came from (N13).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Provenance {
    /// Lamport version.
    pub lamport_version: String,
    /// Machine name.
    pub machine: String,
    /// SHA-256 of the machine file.
    pub machine_sha256: String,
    /// Model name.
    pub model: String,
    /// SHA-256 of the model config.
    pub config_sha256: String,
    /// Calibration file hash, or `uncalibrated`.
    pub calibration: String,
    /// Engine name and version, if planned for an engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// Workload the plan was optimised for.
    pub workload: Workload,
    /// The declared split space, in words (e.g. `tp x dp x pp over 16 devices, G in {1,2,4}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_space: Option<String>,
    /// Lower bound on TPOT at the same state, seconds, and the gap to the prediction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<BoundGap>,
}

/// The workload cell a plan is for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Workload {
    /// Concurrent requests (all groups).
    pub concurrency: u32,
    /// Mean context of those requests, tokens.
    pub mean_context: f64,
    /// TPOT target, seconds, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tpot_target_s: Option<f64>,
    /// SHA-256 of the workload file the state came from, if any (`workload-v1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_sha256: Option<String>,
}

/// A bound and the plan's gap to it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoundGap {
    /// Lower bound on TPOT, seconds.
    pub tpot_bound_s: f64,
    /// `prediction / bound`.
    pub gap: f64,
    /// When the placement's MILP stopped at its node limit before proving optimality: its
    /// relative gap, so the placement may be up to this fraction slower than the best one
    /// (#416). Absent when proven optimal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_mip_gap: Option<f64>,
}

/// One pipeline stage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Stage {
    /// Decoder layers of the stage.
    pub layers: Range,
    /// Global device indices of the stage (TP innermost, then DP).
    pub devices: Range,
}

/// The split.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Split {
    /// Tensor parallel degree.
    pub tp: u32,
    /// Attention data-parallel ranks per stage.
    pub dp: u32,
    /// Pipeline stages.
    pub pp: u32,
    /// Expert parallel over the `tp·dp` devices of a stage.
    pub expert_parallel: bool,
    /// In-flight groups.
    pub groups_in_flight: u32,
    /// Redundant expert replicas over the EP group (balanced expert placement); 0 = contiguous.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub redundant_experts: u32,
    /// Stages.
    pub stages: Vec<Stage>,
}

/// Placement of a run of consecutive layers with identical placement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GroupPlacement {
    /// Layers.
    pub layers: Range,
    /// Tensor class (`attn_qkv`, `mlp`, `expert`, `kv`, ...) → tier → fraction.
    pub classes: BTreeMap<String, Fractions>,
}

/// Formats.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Formats {
    /// Weights.
    pub weights: NumFormat,
    /// Routed experts, when they differ from `weights`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experts: Option<NumFormat>,
    /// KV cache.
    pub kv: NumFormat,
    /// Activations.
    pub activations: NumFormat,
    /// Compute.
    pub compute: Option<NumFormat>,
}

/// Speculative decoding the plan was made for (`cost-model.md` §5). The acceptance rates are
/// inputs, not predictions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Speculative {
    /// Draft tokens per step.
    pub draft_tokens: u32,
    /// Per-position conditional acceptance rates, as given.
    pub acceptance: Vec<f64>,
    /// Tokens per step they imply, `1 + Σ_j Π_{i≤j} a_i`.
    pub tokens_per_step: f64,
    /// `"mtp"` (the model's MTP layers) or the draft model's name.
    pub drafter: String,
    /// SHA-256 of the draft model's `config.json`, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_config_sha256: Option<String>,
    /// Tier fractions of the drafter's weights and KV, on the last pipeline stage.
    pub placement: Fractions,
}

/// The cost model's prediction for the plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Prediction {
    /// Time per output token, seconds.
    pub tpot_s: f64,
    /// Pipeline cycle, seconds.
    pub cycle_s: f64,
    /// Tokens per second over all groups.
    pub throughput_tok_s: f64,
    /// Time per stage, seconds.
    pub stage_times_s: Vec<f64>,
    /// Fits every tier.
    pub feasible: bool,
}

/// The plan IR.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanIr {
    /// Always `plan-v1`.
    pub schema: PlanSchema,
    /// Provenance.
    pub provenance: Provenance,
    /// Formats.
    pub formats: Formats,
    /// Split; binding on every target.
    pub split: Split,
    /// Placement per layer group, plus the LM head and embedding.
    pub placement: Vec<GroupPlacement>,
    /// LM head tier fractions.
    pub lm_head: Fractions,
    /// Embedding tier fractions.
    pub embedding: Fractions,
    /// Routed expert → tier, if experts are tiered individually (HAL only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_tiers: Option<Vec<String>>,
    /// LoRA adapter slots and rank the plan reserves memory for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<crate::cost::Lora>,
    /// How each target realises the placement.
    pub realisable: BTreeMap<String, Realisation>,
    /// Per engine the plan was checked against (`plan --engine`): whether it accepts this split,
    /// the rules it breaks, and the profile used (engine profiles §9). Additive beside
    /// `realisable`, which stays.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub targets: BTreeMap<String, TargetVerdict>,
    /// Prediction.
    pub prediction: Prediction,
    /// What the prediction is made of (bottlenecks, streaming bounds, TTFT, goodput, cost).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis: Option<crate::analysis::Analysis>,
    /// Speculative decoding, when planned for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative: Option<Speculative>,
}

impl PlanIr {
    /// Build the IR for a plan and its evaluated step. O(layers × classes).
    ///
    /// # Errors
    /// If the plan is inconsistent with the model or machine.
    #[allow(clippy::too_many_lines)]
    pub fn build(
        cm: &CostModel<'_>,
        plan: &Plan,
        step: &StepResult,
        provenance: Provenance,
    ) -> Result<Self, CostError> {
        #[allow(clippy::cast_possible_truncation)]
        let n_layers = cm.model.layers.len() as u32;
        let sizes = plan.stages(n_layers)?;
        let per_stage = plan.tp * plan.dp;
        let mut stages = Vec::with_capacity(sizes.len());
        let mut start = 0;
        for (s, n) in (0u32..).zip(&sizes) {
            stages.push(Stage {
                layers: Range {
                    start,
                    end: start + n,
                },
                devices: Range {
                    start: s * per_stage,
                    end: (s + 1) * per_stage,
                },
            });
            start += n;
        }
        let mut placement: Vec<GroupPlacement> = Vec::new();
        for layer in &cm.model.layers {
            let classes = cm.layer_placement(layer, plan);
            match placement.last_mut() {
                Some(g) if g.classes == classes && g.layers.end == layer.index => g.layers.end += 1,
                _ => placement.push(GroupPlacement {
                    layers: Range {
                        start: layer.index,
                        end: layer.index + 1,
                    },
                    classes,
                }),
            }
        }
        let frac = |c: &str| -> Fractions {
            plan.placement
                .get(c)
                .or(plan.default_placement.as_ref())
                .cloned()
                .unwrap_or_else(|| [(cm.mv.first_tier().to_owned(), 1.0)].into_iter().collect())
        };
        // Engines decode only from device-resident KV (no decode from host memory), and can't
        // tier experts individually.
        let fast = cm.mv.first_tier();
        let kv_on_device = placement.iter().all(|g| {
            g.classes
                .get("kv")
                .is_none_or(|f| f.iter().all(|(t, v)| t == fast || *v == 0.0))
        });
        let engine_ok = step.realisable_engine && kv_on_device;
        let mut realisable = BTreeMap::new();
        realisable.insert("hal_l1".to_owned(), Realisation::Exact);
        realisable.insert(
            "vllm".to_owned(),
            if engine_ok {
                Realisation::Layer
            } else {
                Realisation::None
            },
        );
        realisable.insert(
            "sglang".to_owned(),
            if engine_ok {
                Realisation::Layer
            } else {
                Realisation::None
            },
        );
        realisable.insert("lower_to".to_owned(), Realisation::Advisory);
        Ok(Self {
            schema: PlanSchema::PlanV1,
            provenance,
            formats: Formats {
                weights: plan.weight_format,
                experts: plan.expert_format.filter(|f| *f != plan.weight_format),
                kv: plan.kv_format,
                activations: plan.act_format,
                compute: plan.compute_format,
            },
            split: Split {
                tp: plan.tp,
                dp: plan.dp,
                pp: plan.pp,
                expert_parallel: plan.expert_parallel,
                groups_in_flight: plan.groups_in_flight,
                redundant_experts: plan.redundant_experts,
                stages,
            },
            placement,
            lm_head: frac("lm_head"),
            embedding: frac("embedding"),
            expert_tiers: plan.expert_tiers.clone(),
            lora: plan.lora,
            realisable,
            targets: BTreeMap::new(),
            prediction: Prediction {
                tpot_s: step.tpot,
                cycle_s: step.cycle,
                throughput_tok_s: step.throughput,
                stage_times_s: step.stage_times.clone(),
                feasible: step.feasible,
            },
            analysis: None,
            speculative: None,
        })
    }

    /// The JSON Schema of the plan IR.
    pub fn json_schema() -> serde_json::Value {
        let s = schemars::generate::SchemaSettings::draft2020_12()
            .into_generator()
            .into_root_schema_for::<Self>();
        serde_json::to_value(s).unwrap_or(serde_json::Value::Null)
    }
}

/// Per-tier budget of one layer group, per device.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Budget {
    /// Weight bytes per tier.
    pub weights_bytes: BTreeMap<String, f64>,
    /// KV bytes per tier (all in-flight groups at the planned concurrency).
    pub kv_bytes: BTreeMap<String, f64>,
}

/// KV storage on one tier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KvTier {
    /// Tier name.
    pub tier: String,
    /// KV format.
    pub format: NumFormat,
    /// Page size in tokens, if the tier pages KV.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_tokens: Option<u32>,
}

/// One layer group in the export.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExportGroup {
    /// Layers.
    pub layers: Range,
    /// Stage the group belongs to (first stage if it spans several).
    pub stage: u32,
    /// Budget per device for one layer of the group.
    pub per_layer: Budget,
}

/// The vendor-neutral export (`hal.md` §7).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanExport {
    /// Always `plan-export-v1`.
    pub schema: ExportSchema,
    /// Machine and device count used.
    pub machine: String,
    /// Devices used.
    pub devices: u32,
    /// Parallelism per level and the stages.
    pub split: Split,
    /// Per-layer-group memory budgets.
    pub groups: Vec<ExportGroup>,
    /// Scratch reserved per tier (bytes per device), from the calibration's reserve.
    pub scratch_bytes: BTreeMap<String, f64>,
    /// KV format and paging per tier holding KV.
    pub kv: Vec<KvTier>,
    /// Routed expert → tier, if tiered individually.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_tiers: Option<Vec<String>>,
    /// Predicted time per stage, seconds, for comparison with the vendor's own estimate.
    pub predicted_stage_times_s: Vec<f64>,
    /// Plan IR provenance, unchanged.
    pub provenance: Provenance,
}

impl PlanExport {
    /// Derive the export from a plan IR. O(layer groups × tiers).
    ///
    /// # Errors
    /// If the plan is inconsistent with the model or machine.
    pub fn from_ir(
        cm: &CostModel<'_>,
        ir: &PlanIr,
        plan: &Plan,
        state: &State,
    ) -> Result<Self, CostError> {
        let stage_of = |layer: u32| -> u32 {
            ir.split
                .stages
                .iter()
                .position(|s| s.layers.start <= layer && layer < s.layers.end)
                .and_then(|p| u32::try_from(p).ok())
                .unwrap_or(0)
        };
        let mut groups = Vec::with_capacity(ir.placement.len());
        for g in &ir.placement {
            let layer = &cm.model.layers[g.layers.start as usize];
            let (w, k) = cm.layer_bytes(layer, plan, state)?;
            groups.push(ExportGroup {
                layers: g.layers,
                stage: stage_of(g.layers.start),
                per_layer: Budget {
                    weights_bytes: w,
                    kv_bytes: k,
                },
            });
        }
        let mut scratch = BTreeMap::new();
        let mut kv = Vec::new();
        for t in &cm.mv.m.device.tiers {
            let r = cm
                .calib
                .reserve_fraction
                .get(t.kind.as_str())
                .copied()
                .unwrap_or(0.0);
            scratch.insert(t.name.clone(), t.capacity_bytes.get() * r);
            let holds_kv = ir
                .placement
                .iter()
                .any(|g| g.classes.get("kv").is_some_and(|f| f.contains_key(&t.name)));
            if holds_kv {
                kv.push(KvTier {
                    tier: t.name.clone(),
                    format: ir.formats.kv,
                    page_tokens: t.kv_page_tokens,
                });
            }
        }
        Ok(Self {
            schema: ExportSchema::PlanExportV1,
            machine: cm.mv.m.name.clone(),
            devices: plan.devices(),
            split: ir.split.clone(),
            groups,
            scratch_bytes: scratch,
            kv,
            expert_tiers: ir.expert_tiers.clone(),
            predicted_stage_times_s: ir.prediction.stage_times_s.clone(),
            provenance: ir.provenance.clone(),
        })
    }

    /// The JSON Schema of the export.
    pub fn json_schema() -> serde_json::Value {
        let s = schemars::generate::SchemaSettings::draft2020_12()
            .into_generator()
            .into_root_schema_for::<Self>();
        serde_json::to_value(s).unwrap_or(serde_json::Value::Null)
    }
}
