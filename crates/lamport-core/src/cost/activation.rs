//! Serial activation work between projections on prefill. The layer inventory supplies
//! widths and branches; neither model names nor the requested launch outputs are inputs.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{Inventory, Layer, Plan, State};
use crate::machine::{CostKind, Machine, NumFormat, TierKind, Use};
use crate::model::{Ffn, LayerGroup};

/// Fraction of peak bandwidth from Vidur's A100/H100 Llama 2 70B operator sweeps.
/// The median across eight GPU/TP pairs is 0.54063. Reproduce from the pinned
/// measurements with `experiments/public_calibration/activation_bandwidth.py`.
const VIDUR_ACTIVATION_BW_FRACTION: f64 = 0.54;

/// Execution assumptions for uncached prompt tokens, explicitly selected by calibration.
/// An end-to-end prefill efficiency supersedes the profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PrefillProfile {
    /// One activation pass per listed stream. No separate routed-expert buffers assumed.
    Vllm,
    /// Also materialize the MXFP4 Marlin expert activation and reduction buffers.
    VllmMarlin,
}

/// Activation dimensions that cannot be recovered from weight counts (e.g. bias and gating).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PrefillShape {
    /// Hidden-width activation reads and writes, excluding embedding and head norms.
    pub norm_streams: u64,
    /// Dense intermediate, or the total always-on shared-expert intermediate.
    pub intermediate: u32,
    /// Gate and up before the activation, as opposed to a single up projection.
    pub gated: bool,
}

impl PrefillShape {
    pub(super) fn from_group(group: &LayerGroup) -> Self {
        let (intermediate, gated) = match group.ffn {
            Ffn::Dense {
                intermediate,
                gated,
                ..
            } => (intermediate, gated),
            Ffn::Moe {
                shared_intermediate,
                gated,
                ..
            } => (shared_intermediate, gated),
            Ffn::None => (0, false),
        };
        Self {
            // Read and write hidden states and residuals. Affine biases add no passes.
            norm_streams: 4 * group.norms() / (1 + u64::from(group.norm_bias)),
            intermediate,
            gated,
        }
    }
}

/// Once per input/output stage, independent of the placement of weights.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct OuterNorms {
    pub(super) embedding: f64,
    pub(super) head: f64,
}

impl OuterNorms {
    pub(super) fn stage(self, first: bool, last: bool) -> f64 {
        (if first { self.embedding } else { 0.0 }) + (if last { self.head } else { 0.0 })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PrefillCost {
    profile: PrefillProfile,
    bandwidth: f64,
}

impl PrefillCost {
    pub(super) fn new(profile: Option<PrefillProfile>, machine: &Machine) -> Option<Self> {
        let profile = profile?;
        if machine.cost_kind != CostKind::Layerwise {
            return None;
        }
        let tier = machine
            .device
            .tiers
            .iter()
            .rev()
            .filter(|t| {
                matches!(t.kind, TierKind::Hbm | TierKind::Gddr) && t.uses.contains(&Use::Weights)
            })
            .max_by(|a, b| a.capacity_bytes.get().total_cmp(&b.capacity_bytes.get()))?;
        // The Vidur estimate is a fraction of the physical path's nominal rate. A fitted
        // tier rate describes weight reads and must not be discounted a second time.
        let peak = machine.path(&tier.path)?.read_bytes_per_s.get();
        let bandwidth = peak * VIDUR_ACTIVATION_BW_FRACTION;
        (bandwidth.is_finite() && bandwidth > 0.0).then_some(Self { profile, bandwidth })
    }

    /// Ordinary plans inherit their calibration. When transferring it to measured
    /// workloads, require the source engine to match the profile's kernel family.
    pub(super) fn applies(self, state: &State) -> bool {
        state.prefill_tokens > 0
            && match self.profile {
                PrefillProfile::Vllm | PrefillProfile::VllmMarlin => {
                    matches!(state.source_engine.as_deref(), None | Some("vllm"))
                }
            }
    }

    /// Extra FLOPs per prior key position for a single decode query sharing a
    /// prompt's attention call. The regular pair cost already covers the first row.
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn mixed_extra(self, layer: &Layer, state: &State, tp: u32) -> f64 {
        if state.prefill_tokens <= 1 || state.spec_k > 0 || layer.kv_heads == 0 {
            return 0.0;
        }
        let dim = layer
            .kv_elements_per_token
            .div_ceil(2 * u64::from(layer.kv_heads));
        let tile = match dim {
            1..=96 => 192.0,
            97..=256 => 128.0,
            _ => return 0.0,
        };
        let rows = match self.profile {
            PrefillProfile::Vllm => tile,
            // The SM90 profile assumes FA3 packs a GQA group into one tile.
            // A rank keeps at least one KV head even when TP replicates KV.
            // See experiments/public_calibration/mixed_attention.md.
            PrefillProfile::VllmMarlin => {
                let heads = layer.attn_flops_decode / (4 * dim);
                let per_kv = heads / u64::from(layer.kv_heads.max(tp));
                (tile / per_kv.max(1) as f64).max(1.0)
            }
        };
        (rows.min(state.prefill_tokens as f64) - 1.0) * layer.attn_flops_decode as f64
    }

    /// The embedding norm (if present) has no residual. The final norm reads/writes
    /// hidden states and residuals. Keep both with their owning stage, as for LM head time.
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn outer_norms(self, model: &Inventory, plan: &Plan, tokens: u64) -> OuterNorms {
        let stream =
            model.hidden as f64 * (plan.act_format.bits() / 8.0) * tokens as f64 / self.bandwidth;
        let mut times = OuterNorms::default();
        if model.holds_embedding {
            times.embedding = 2.0 * stream * f64::from(model.outer_norms.saturating_sub(1));
        }
        if model.holds_head && model.outer_norms > 0 {
            times.head = 4.0 * stream;
        }
        times
    }

    /// Seconds per rank. Only prompt tokens just admitted to this step do the extra work.
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn layer(self, l: &Layer, hidden: u64, plan: &Plan, state: &State) -> f64 {
        let h = hidden as f64;
        let tp = f64::from(plan.tp);
        let ab = plan.act_format.bits() / 8.0;
        let kb = plan.kv_format.bits() / 8.0;
        let shape = l.prefill;
        let mut bytes = ab * h * shape.norm_streams as f64;
        let mut pack = 0.0;

        // A headed layer prepares local Q and K, then scatters K and V into the cache.
        // Its prefill pair cost is 4 FLOPs per query channel. Latent caches are
        // replicated and recurrent layers have no KV stream.
        let width = if l.compressed.is_some() {
            l.main_kv() // compressed indexer keys are written only at group boundaries
        } else {
            l.kv_elements_per_token
        };
        let kv = width as f64 * l.kv_share(plan.tp);
        bytes += (ab + kb) * kv;
        if l.kv_heads > 0 && kv > 0.0 {
            let q = l.attn_flops_prefill as f64 / (4.0 * tp);
            bytes += 2.0 * ab * (q + kv / 2.0);
            pack += h + q;
        }

        // Always-on feed-forward channels are separate from routed experts.
        let passes = if shape.gated { 3.0 } else { 2.0 };
        if shape.intermediate > 0 {
            let wide = f64::from(shape.intermediate) / tp;
            bytes += passes * ab * wide;
            pack += h + wide;
        }
        if matches!(
            plan.weight_format,
            NumFormat::Fp8 | NumFormat::Nvfp4 | NumFormat::Mxfp4
        ) {
            bytes += (ab + plan.weight_format.bits() / 8.0) * pack;
        }
        if self.profile == PrefillProfile::VllmMarlin
            && !plan.expert_parallel
            && plan.experts_format() == NumFormat::Mxfp4
            && let Some(moe) = l.moe
        {
            let k = f64::from(moe.top_k);
            bytes += ab * (passes * k * f64::from(moe.intermediate) / tp + (k + 1.0) * h);
        }
        let n = state.prefill_tokens as f64;
        // A compressed cache receives an entry only on a complete group, including
        // a group begun in a preceding (possibly cached) chunk.
        let start = state.prefill_context as f64;
        let entries = l.compressed_entries(start + n) - l.compressed_entries(start);
        (bytes * n + entries * l.compressed_entry as f64 * (ab + kb)) / self.bandwidth
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cost::{Calib, CostModel, Part};
    use crate::model::ModelSpec;
    use std::path::{Path, PathBuf};

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn gpu() -> Machine {
        Machine::load(root().join("machines/h100x8-nvlink.yaml"))
            .unwrap()
            .machine
    }

    fn inventory(name: &str) -> Inventory {
        let cfg = root().join("models").join(name).join("config.json");
        Inventory::from_spec(&ModelSpec::from_hf_config_path(cfg).unwrap())
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }

    #[test]
    fn serialized_profile_is_opt_in_and_never_stacks_with_a_fit() {
        use crate::calibrate::{Calibration, Fitted, apply};
        let m = gpu();
        let mut c: Calibration = serde_json::from_value(serde_json::json!({
            "schema": "calib-v1", "machine": m.name, "data_sha256": "0".repeat(64),
            "environment": "public calibration: vllm; 1 points from 1 sources",
            "tier_read_bytes_per_s": {}, "efficiency": {}, "alpha_s": {}, "beta_bytes_per_s": {}
        }))
        .unwrap();
        assert_eq!(apply(&m, &c).unwrap().1.prefill_profile, None);
        c.environment = String::new();
        c.prefill_profile = Some(PrefillProfile::Vllm);
        assert_eq!(apply(&m, &c).unwrap().1.prefill_profile, c.prefill_profile);
        let mut raw = serde_json::to_value(&c).unwrap();
        assert_eq!(raw["prefill_profile"], "vllm");
        raw["prefill_profile"] = "other".into();
        assert!(serde_json::from_value::<Calibration>(raw).is_err());
        c.efficiency.insert(
            "prefill".into(),
            Fitted {
                value: 0.75,
                lo: 0.70,
                hi: 0.8,
                n: 10,
            },
        );
        assert_eq!(apply(&m, &c).unwrap().1.prefill_profile, None);
    }

    #[test]
    fn packed_query_heads_share_a_tile_on_each_rank() {
        let packed = PrefillCost::new(Some(PrefillProfile::VllmMarlin), &gpu()).unwrap();
        let layer = inventory("llama-3.1-8b").layers[0].clone();
        let mut state = State {
            prefill_tokens: 512,
            ..State::default()
        };
        // 32 query heads, eight KV heads, width 128. Replication halves
        // the local group at TP16. A short prompt caps the cost per head.
        for (tp, tokens, rows) in [(1, 512, 32), (8, 512, 32), (16, 512, 64), (8, 9, 9)] {
            state.prefill_tokens = tokens;
            close(
                packed.mixed_extra(&layer, &state, tp),
                f64::from((rows - 1) * 4 * 128 * 32),
            );
        }
    }

    #[test]
    fn mixed_tiles_follow_the_kv_width_and_skip_unsupported_paths() {
        let profile = PrefillCost::new(Some(PrefillProfile::Vllm), &gpu()).unwrap();
        let mut layer = inventory("llama-3.1-8b").layers[0].clone();
        let mut state = State {
            prefill_tokens: 512,
            ..State::default()
        };
        // Normalize the pair cost so the result counts extra rows.
        layer.attn_flops_decode = 1;
        for (width, extra) in [(0, 0.0), (96, 191.0), (97, 127.0), (256, 127.0), (257, 0.0)] {
            layer.kv_elements_per_token = 2 * u64::from(layer.kv_heads) * width;
            close(profile.mixed_extra(&layer, &state, 1), extra);
        }
        layer.kv_elements_per_token = 2 * u64::from(layer.kv_heads) * 128;
        state.spec_k = 1;
        close(profile.mixed_extra(&layer, &state, 1), 0.0);
        state.spec_k = 0;
        layer.kv_heads = 0;
        close(profile.mixed_extra(&layer, &state, 1), 0.0);
    }

    #[test]
    fn every_decoder_has_a_cost_and_its_halves_partition_the_streams() {
        let profile = PrefillCost::new(Some(PrefillProfile::VllmMarlin), &gpu()).unwrap();
        let plan = Plan {
            weight_format: NumFormat::Fp8,
            expert_format: Some(NumFormat::Mxfp4),
            ..Plan::default()
        };
        let state = State {
            prefill_tokens: 97,
            prefill_context: 63,
            ..State::default()
        };
        let mut models = 0;
        for entry in std::fs::read_dir(root().join("models")).unwrap() {
            let path = entry.unwrap().path().join("config.json");
            if !path.is_file() {
                continue;
            }
            let model = Inventory::from_spec(&ModelSpec::from_hf_config_path(path).unwrap());
            models += 1;
            for layer in &model.layers {
                let time = |l: &Layer| profile.layer(l, model.hidden, &plan, &state);
                assert!(time(layer) > 0.0);
                close(
                    time(layer),
                    time(&layer.part(Part::Attention)) + time(&layer.part(Part::Ffn)),
                );
            }
        }
        assert!(models > 0);
    }

    #[test]
    fn a_profile_changes_only_admitted_prompt_work() {
        let m = gpu();
        let mut model = inventory("llama-3.1-8b");
        model.model_type = "unseen".into();
        let base = CostModel::new(&model, &m, Calib::default());
        let cm = CostModel::new(
            &model,
            &m,
            Calib {
                prefill_profile: Some(PrefillProfile::Vllm),
                ..Calib::default()
            },
        );
        let plan = Plan {
            weight_format: NumFormat::Fp8,
            kv_format: NumFormat::Fp8,
            ..Plan::default()
        };
        let mut st = State {
            contexts: vec![101.0, 207.0],
            ..State::default()
        };
        assert_eq!(
            base.step(&plan, &st, false).unwrap(),
            cm.step(&plan, &st, false).unwrap()
        );
        // Two residual norms, Q/K preparation, KV scatter, SwiGLU and four input packs.
        let layer = 16. * 4096.
            + 4. * (4096. + 1024.)
            + 2. * 1024. * 3.
            + 6. * 14336.
            + 3. * (2. * 4096. + 4096. + 14336.);
        let expected = 97. * (32. * layer + 4. * 4096.) / (3.35e12 * 0.54);
        st.prefill_tokens = 97;
        for context in [0, 512, 4096] {
            st.prefill_context = context;
            let a = base.step(&plan, &st, false).unwrap();
            let b = cm.step(&plan, &st, false).unwrap();
            assert_eq!(a.capacity_used, b.capacity_used);
            close(b.tpot - a.tpot, expected);
            close(
                cm.sampled_step(&plan, &st, 1).unwrap().tpot
                    - base.sampled_step(&plan, &st, 1).unwrap().tpot,
                expected,
            );
            let l = &model.layers[0];
            close(
                cm.layer_terms(l, &plan, &st).unwrap().t_const
                    - base.layer_terms(l, &plan, &st).unwrap().t_const,
                97. * (layer - 4. * 4096.) / (3.35e12 * 0.54),
            );
            assert!(cm.split_bound(&plan, &st).unwrap() <= b.tpot);
        }
    }

    #[test]
    fn pipeline_norms_belong_to_their_stages_in_steps_slices_and_placement() {
        use crate::cost::placement::Mode;

        let m = gpu();
        let st = State {
            contexts: vec![64.],
            prefill_tokens: 97,
            ..State::default()
        };
        let on = Calib {
            prefill_profile: Some(PrefillProfile::Vllm),
            ..Calib::default()
        };
        // BF16 norm, Q/K preparation, K/V scatter, then gated or ungated FFN.
        let llama = 16. * 4096. + 4. * (4096. + 1024.) + 8. * 1024. + 6. * 14336.;
        let bloom = (16. + 8. + 8. + 16.) * 1024.;
        let scale = 97. / (3.35e12 * 0.54);
        for (name, layer, first, last) in [
            ("llama-3.1-8b", llama, -4. * 4096., 8. * 4096.),
            // BLOOM also normalizes the input embedding, offsetting the missing residual.
            ("bloom-560m", bloom, 0., 8. * 1024.),
        ] {
            let model = inventory(name);
            let n = model.layers.len();
            let middle = u32::try_from(n - 2).unwrap();
            let plan = Plan {
                pp: 3,
                stage_layers: Some(vec![1, middle, 1]),
                ..Plan::default()
            };
            let a = CostModel::new(&model, &m, Calib::default());
            let b = CostModel::new(&model, &m, on.clone());
            let step = a.step(&plan, &st, false).unwrap();
            let priced = b.step(&plan, &st, false).unwrap();
            let delta = [layer + first, f64::from(middle) * layer, layer + last];
            for (i, range) in [0..1, 1..n - 1, n - 1..n].into_iter().enumerate() {
                close(
                    priced.stage_times[i] - step.stage_times[i],
                    delta[i] * scale,
                );
                let part = model.stage(range, i == 0, i == 2);
                let stage = |cal| {
                    let cm = CostModel::new(&part, &m, cal);
                    cm.step(&Plan::default(), &st, false).unwrap().stage_times[0]
                };
                close(
                    stage(on.clone()) - stage(Calib::default()),
                    delta[i] * scale,
                );
            }
            let expected = delta.iter().sum::<f64>() * scale;
            let objective = |cm: &CostModel<'_>| {
                cm.place(&plan, &st, Mode::Engine)
                    .unwrap()
                    .unwrap()
                    .objective_s
            };
            let relaxed = |cm: &CostModel<'_>| {
                cm.placement_relaxation(&plan, &st, Mode::Engine)
                    .unwrap()
                    .unwrap()
            };
            close(objective(&b) - objective(&a), expected);
            close(relaxed(&b) - relaxed(&a), expected);
            assert!(b.split_bound(&plan, &st).unwrap() <= priced.tpot);
        }
    }

    #[test]
    fn shared_experts_use_their_own_width_once_even_with_ep() {
        let profile = PrefillCost::new(Some(PrefillProfile::VllmMarlin), &gpu()).unwrap();
        let state = State {
            prefill_tokens: 13,
            ..State::default()
        };
        let plan = Plan {
            tp: 2,
            expert_parallel: true,
            expert_format: Some(NumFormat::Mxfp4),
            ..Plan::default()
        };
        for (name, width, streams) in [
            ("nemotron-3-nano-30b-a3b", 3712., 2.),
            ("deepseek-v3", 2048., 3.),
        ] {
            let model = inventory(name);
            let mut layer = model
                .layers
                .iter()
                .find(|l| l.moe.is_some())
                .unwrap()
                .part(Part::Ffn);
            let t = |l: &Layer| profile.layer(l, model.hidden, &plan, &state);
            close(t(&layer), 13. * streams * width / (3.35e12 * 0.54));
            layer.prefill.intermediate = 0;
            close(t(&layer), 0.);
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn compressed_index_is_written_once_per_new_entry() {
        let model = inventory("deepseek-v4-flash");
        let l = model
            .layers
            .iter()
            .find(|l| l.compressed.is_some() && l.index_kv > 0)
            .unwrap();
        let span = u64::from(l.compressed.unwrap().ratio);
        let cost = PrefillCost::new(Some(PrefillProfile::Vllm), &gpu()).unwrap();
        let bytes = |start, kv_format| {
            let state = State {
                prefill_tokens: 1,
                prefill_context: start,
                ..State::default()
            };
            let plan = Plan {
                kv_format,
                ..Plan::default()
            };
            cost.layer(l, model.hidden, &plan, &state) * cost.bandwidth
        };
        // Changing only the KV format saves one byte per written element.
        for (start, extra) in [(0, 0), (span - 1, l.compressed_entry), (span, 0)] {
            let saved = bytes(start, NumFormat::Bf16) - bytes(start, NumFormat::Fp8);
            assert!((saved - (l.main_kv() + extra) as f64).abs() < 1e-6);
        }
    }

    #[test]
    fn only_explicit_marlin_bills_the_routed_workspace() {
        let model = inventory("gpt-oss-120b");
        let plan = Plan {
            tp: 2,
            expert_format: Some(NumFormat::Mxfp4),
            ..Plan::default()
        };
        let step = State {
            prefill_tokens: 8,
            ..State::default()
        };
        let price = |profile| {
            PrefillCost::new(Some(profile), &gpu()).unwrap().layer(
                &model.layers[0],
                model.hidden,
                &plan,
                &step,
            )
        };
        close(
            price(PrefillProfile::VllmMarlin) - price(PrefillProfile::Vllm),
            8. * (6. * 4. * 1440. + 2. * 5. * 2880.) / (3.35e12 * 0.54),
        );
    }
}
