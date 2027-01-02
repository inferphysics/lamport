//! What a plan's prediction is made of (requirements P6, P7): the bottleneck breakdown of the
//! slowest stage, the streaming bounds per slow path (`cost-model.md` §8), unloaded TTFT,
//! goodput at the TPOT target and cost per token.
//!
//! Everything is derived from the same cost model as the plan, at the plan's state, and says
//! what it is conditioned on. p50/p99 TTFT under load need the trace simulator (P9) and are not
//! reported here.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cost::{CostError, CostModel, Plan, State, StepResult};

/// Memory left for the KV cache on one device of the stage with the least room, on the tier
/// that holds most of the KV: the tier's usable bytes less the weights (embedding, head and
/// vision encoder included) and the preallocated LoRA slots there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KvRoom {
    /// The tier.
    pub tier: String,
    /// Pipeline stage with the least room.
    pub stage: u32,
    /// Usable bytes of the tier per device.
    pub limit_bytes: f64,
    /// Weights there, LoRA slots excluded.
    pub weights_bytes: f64,
    /// Preallocated LoRA adapter slots there (0 without LoRA).
    pub lora_bytes: f64,
    /// What is left for the KV cache (negative: the weights alone don't fit).
    pub kv_room_bytes: f64,
}

/// [`KvRoom`] of `plan`. O(layers x tiers).
///
/// # Errors
/// If the plan is invalid for the model or machine.
pub fn kv_room(cm: &CostModel<'_>, plan: &Plan) -> Result<KvRoom, CostError> {
    let weights = cm.stage_weight_bytes(plan)?;
    let tier = cm
        .fractions(plan, "kv", None)
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
        .map(|(t, _)| t.clone())
        .ok_or_else(|| CostError::Plan("no tier holds the KV cache".into()))?;
    let limit = cm
        .tier_limits()
        .into_iter()
        .find(|(t, _)| *t == tier)
        .map_or(0.0, |(_, l)| l);
    #[allow(clippy::cast_possible_truncation)]
    let sizes = plan.stages(cm.model.layers.len() as u32)?;
    let mut best: Option<KvRoom> = None;
    let mut start = 0usize;
    for (s, (n, w)) in (0u32..).zip(sizes.iter().zip(&weights)) {
        let mut lora = 0.0;
        for layer in &cm.model.layers[start..start + *n as usize] {
            let f = cm
                .fractions(plan, "attn_qkv", Some(layer.index))
                .get(&tier)
                .copied()
                .unwrap_or(0.0);
            lora += CostModel::lora_stored_bytes(layer, plan) * f;
        }
        start += *n as usize;
        let used = w.get(&tier).copied().unwrap_or(0.0);
        let room = KvRoom {
            tier: tier.clone(),
            stage: s,
            limit_bytes: limit,
            weights_bytes: used - lora,
            lora_bytes: lora,
            kv_room_bytes: limit - used,
        };
        if best
            .as_ref()
            .is_none_or(|b| room.kv_room_bytes < b.kv_room_bytes)
        {
            best = Some(room);
        }
    }
    best.ok_or_else(|| CostError::Plan("plan has no stages".into()))
}

/// Prefill chunk used for unloaded TTFT, tokens (a common engine token budget).
pub const TTFT_CHUNK_TOKENS: u64 = 2048;

/// Where the slowest stage's time goes, seconds per step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Breakdown {
    /// Index of the slowest pipeline stage (it sets the cycle).
    pub critical_stage: u32,
    /// Layers whose time is set by memory reads: their read time.
    pub memory_bound_s: f64,
    /// Layers whose time is set by compute: their compute time.
    pub compute_bound_s: f64,
    /// Collectives (TP all-reduce, EP dispatch and combine).
    pub sync_s: f64,
    /// Cold-expert misses on the critical path (HAL mode).
    pub cold_expert_s: f64,
    /// Fixed per-layer overhead.
    pub overhead_s: f64,
    /// LM head (last stage only).
    pub head_s: f64,
    /// Vision encoder for the step's images (first stage only).
    #[serde(default)]
    pub encoder_s: f64,
    /// Speculative draft model (last stage only).
    #[serde(default)]
    pub draft_s: f64,
    /// Host time per step (scheduling, sampling).
    pub host_s: f64,
    /// Layers per bottleneck over the whole model (a read tier, `compute`, `cold_expert`).
    pub bottlenecks: BTreeMap<String, u32>,
}

/// Bytes a slow path can stream per decode step and still meet a TPOT (`cost-model.md` §8).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StreamingBound {
    /// Access path.
    pub path: String,
    /// `X_max^overlap`: streaming fully overlapped with fast reads and compute (used to prune).
    pub overlap_bytes: f64,
    /// `X_max^serial`: streaming after fast reads and compute (pessimistic).
    pub serial_bytes: f64,
}

/// Analysis of a plan at its state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Analysis {
    /// Bottleneck breakdown of the slowest stage.
    pub breakdown: Breakdown,
    /// TPOT the streaming bounds are stated at: the target if given, else the plan's TPOT.
    pub streaming_at_tpot_s: f64,
    /// Streaming bounds for every path other than the first tier's.
    pub streaming: Vec<StreamingBound>,
    /// Prompt length the TTFT is stated for (the workload's mean context), tokens.
    pub ttft_prompt_tokens: u64,
    /// Time to first token for one prompt alone, prefilled in `TTFT_CHUNK_TOKENS` chunks.
    pub ttft_unloaded_s: f64,
    /// Images in that prompt (the workload's `images_per_request`), encoded with its first
    /// chunk; 0 for text-only prompts.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub ttft_images: f64,
    /// Memory left for the KV cache after weights and LoRA slots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_room: Option<KvRoom>,
    /// Throughput if TPOT meets the target, else 0. Present when a target is given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goodput_tok_s: Option<f64>,
    /// Dollars per million output tokens at the planned throughput. Present when a device price
    /// is given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usd_per_mtok: Option<f64>,
    /// Weight bytes per device outside the first tier on the fullest stage: what an engine
    /// launch offloads (`--cpu-offload-gb`). 0 for a resident plan (#376).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub offloaded_weight_bytes: f64,
}

/// Weight bytes per device outside the device's first tier, on the fullest stage: what an
/// engine launch offloads to host memory. 0 when every weight is resident.
///
/// # Errors
/// If the plan is invalid for the model or machine.
pub fn offloaded_weight_bytes(cm: &CostModel<'_>, plan: &Plan) -> Result<f64, CostError> {
    let fast = cm.mv.first_tier();
    Ok(cm
        .stage_weight_bytes(plan)?
        .iter()
        .map(|t| {
            t.iter()
                .filter(|(k, _)| *k != fast)
                .map(|(_, b)| b)
                .sum::<f64>()
        })
        .fold(0.0, f64::max))
}

/// What an analysis needs besides the plan and its step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Options {
    /// TPOT target, seconds (goodput; streaming bounds at it).
    pub tpot_target_s: Option<f64>,
    /// Device price, for $ per million tokens.
    pub usd_per_device_hour: Option<f64>,
    /// Mean images per request (vision-language models), encoded in the TTFT prompt.
    pub images_per_request: f64,
}

impl Analysis {
    /// Analyse `plan` (evaluated as `step` at `state`). O(layers) plus one step per streaming
    /// evaluation and per prefill chunk.
    ///
    /// # Errors
    /// If the plan is invalid for the model or machine.
    #[allow(clippy::cast_precision_loss)]
    pub fn build(
        cm: &CostModel<'_>,
        plan: &Plan,
        state: &State,
        step: &StepResult,
        hal: bool,
        opts: Options,
    ) -> Result<Self, CostError> {
        let Options {
            tpot_target_s,
            usd_per_device_hour,
            images_per_request,
        } = opts;
        let breakdown = breakdown(cm, plan, step)?;
        let at = tpot_target_s.unwrap_or(step.tpot);
        let streaming = streaming_bounds(cm, plan, state, hal, at)?;
        let n = state.contexts.len().max(1) as f64;
        let mean = state.contexts.iter().sum::<f64>() / n;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let prompt = mean.round().max(1.0) as u64;
        let ttft = unloaded_ttft(cm, plan, prompt, images_per_request, hal)?;
        let goodput = tpot_target_s.map(|t| if step.tpot <= t { step.throughput } else { 0.0 });
        let usd = usd_per_device_hour.map(|p| {
            if step.throughput > 0.0 {
                p * f64::from(plan.devices()) / 3600.0 / step.throughput * 1e6
            } else {
                f64::INFINITY
            }
        });
        Ok(Self {
            breakdown,
            streaming_at_tpot_s: at,
            streaming,
            ttft_prompt_tokens: prompt,
            ttft_unloaded_s: ttft,
            ttft_images: images_per_request,
            kv_room: Some(kv_room(cm, plan)?),
            goodput_tok_s: goodput,
            usd_per_mtok: usd,
            offloaded_weight_bytes: offloaded_weight_bytes(cm, plan)?,
        })
    }
}

fn breakdown(cm: &CostModel<'_>, plan: &Plan, step: &StepResult) -> Result<Breakdown, CostError> {
    #[allow(clippy::cast_possible_truncation)]
    let sizes = plan.stages(cm.model.layers.len() as u32)?;
    let critical = step
        .stage_times
        .iter()
        .enumerate()
        .fold(
            (0, f64::NEG_INFINITY),
            |b, (i, &t)| if t > b.1 { (i, t) } else { b },
        )
        .0;
    let start: usize = sizes[..critical].iter().map(|&n| n as usize).sum();
    let end = start + sizes[critical] as usize;
    let (mut mem, mut comp, mut sync, mut cold, mut over, mut layers_total) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for lc in &step.layers[start..end] {
        if lc.t_read >= lc.t_comp {
            mem += lc.t_read;
        } else {
            comp += lc.t_comp;
        }
        sync += lc.t_sync;
        cold += lc.t_cold;
        over += lc.t_layer - lc.t_read.max(lc.t_comp) - lc.t_sync - lc.t_cold;
        layers_total += lc.t_layer;
    }
    // A stage's time is its layers, plus the vision encoder on the first stage and the head
    // and draft on the last (`step`); the head is what remains on the last stage.
    let last = critical + 1 == sizes.len();
    let encoder = if critical == 0 { step.t_encoder } else { 0.0 };
    let draft = if last { step.t_draft } else { 0.0 };
    let head = if last {
        (step.stage_times[critical] - layers_total - encoder - draft).max(0.0)
    } else {
        0.0
    };
    let mut bottlenecks = BTreeMap::new();
    for lc in &step.layers {
        *bottlenecks.entry(lc.bottleneck.clone()).or_insert(0) += 1;
    }
    Ok(Breakdown {
        critical_stage: u32::try_from(critical).unwrap_or(0),
        memory_bound_s: mem,
        compute_bound_s: comp,
        sync_s: sync,
        cold_expert_s: cold,
        overhead_s: over.max(0.0),
        head_s: head,
        encoder_s: encoder,
        draft_s: draft,
        host_s: step.t_cpu,
        bottlenecks,
    })
}

/// `X_max` per path other than the first tier's, for `plan`'s split at `state` (reference
/// `bounds.streaming_bounds`): the same split with everything in the first tier (capacity
/// ignored) gives the fast reads and compute that streaming must hide behind.
///
/// # Errors
/// If the plan is invalid for the model or machine.
pub fn streaming_bounds(
    cm: &CostModel<'_>,
    plan: &Plan,
    state: &State,
    hal: bool,
    tpot_target_s: f64,
) -> Result<Vec<StreamingBound>, CostError> {
    let first = cm.mv.first_tier();
    let fast = Plan {
        placement: BTreeMap::new(),
        layer_placement: BTreeMap::new().into(),
        default_placement: Some([(first.to_owned(), 1.0)].into_iter().collect()),
        expert_tiers: None,
        ..plan.clone()
    };
    let r = cm.step(&fast, state, hal)?;
    let t_fill = r.layers.first().map_or(0.0, |l| l.t_layer);
    let first_path = &cm.mv.tier(first)?.path;
    Ok(cm
        .mv
        .m
        .device
        .paths
        .iter()
        .filter(|p| &p.id != first_path)
        .map(|p| {
            let bw = p.read_bytes_per_s.get();
            StreamingBound {
                path: p.id.clone(),
                overlap_bytes: bw * (tpot_target_s - r.t_cpu - t_fill).max(0.0),
                serial_bytes: bw * (tpot_target_s - r.tpot).max(0.0),
            }
        })
        .collect())
}

/// Prefill of one `prompt`-token request alone, in `TTFT_CHUNK_TOKENS` chunks (the same method
/// as the Q3 experiments), its `images` encoded with the first chunk (vision-language models;
/// `prompt` counts the image tokens, as engines do).
///
/// # Errors
/// If the plan is invalid for the model or machine.
pub fn unloaded_ttft(
    cm: &CostModel<'_>,
    plan: &Plan,
    prompt: u64,
    images: f64,
    hal: bool,
) -> Result<f64, CostError> {
    let (mut total, mut done) = (0.0, 0);
    while done < prompt {
        let chunk = TTFT_CHUNK_TOKENS.min(prompt - done);
        let s = State {
            contexts: vec![1.0],
            prefill_tokens: chunk,
            prefill_context: done,
            prefill_images: if done == 0 { images } else { 0.0 },
            ..State::default()
        };
        total += cm.step(plan, &s, hal)?.cycle;
        done += chunk;
    }
    Ok(total)
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde's skip_serializing_if passes a reference
fn is_zero(x: &f64) -> bool {
    *x == 0.0
}
