//! Sharding descriptors and checkpoint facts (engine profiles §4, rollout step R1b).

use std::path::{Path, PathBuf};

use lamport_core::cost::Inventory;
use lamport_core::model::ModelSpec;
use lamport_core::model::facts::{CheckpointFacts, Quant};
use lamport_core::model::sharding::{Descriptor, Primitive, Role, descriptors};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load(model: &str) -> (ModelSpec, CheckpointFacts) {
    let path = root().join("models").join(model).join("config.json");
    (
        ModelSpec::from_hf_config_path(&path).unwrap(),
        CheckpointFacts::from_hf_config_path(&path).unwrap(),
    )
}

/// The whole-unit TP dimensions read off the descriptors, in `Inventory::tp_units` form.
fn units(ds: &[Descriptor]) -> Vec<(&'static str, u32, bool, bool)> {
    let mut out = Vec::new();
    for d in ds.iter().filter(|d| d.role != Role::Vision) {
        let width = u32::try_from(d.parts[0]).unwrap();
        if d.heads.groups > 0 {
            out.push(("output groups", d.heads.groups, false, false));
        }
        match d.primitive {
            Primitive::Qkv => {
                out.push(("query heads", d.heads.q, false, false));
                out.push(("KV heads", d.heads.kv, true, false));
            }
            Primitive::Column if d.heads.kv > 0 => {
                out.push(("output groups", d.heads.kv, false, false));
            }
            Primitive::Column if d.heads.q > 0 => {
                out.push(("query heads", d.heads.q, false, false));
            }
            Primitive::Column if d.module.ends_with("shared_experts.gate_up_proj") => {
                out.push(("shared-expert intermediate", width, false, false));
            }
            Primitive::Column if d.module.contains(".mlp.") => {
                out.push(("MLP intermediate", width, false, false));
            }
            Primitive::Gdn | Primitive::Kda => {
                out.push(("linear-attention key heads", d.heads.q, false, false));
                out.push(("linear-attention value heads", d.heads.kv, false, false));
            }
            Primitive::Mamba => {
                out.push(("Mamba-2 heads", d.heads.q, false, false));
                out.push(("Mamba-2 groups", d.heads.kv, d.heads.kv == 1, false));
            }
            Primitive::FusedMoe => out.push(("expert intermediate", width, false, true)),
            _ => {}
        }
    }
    out.retain(|u| u.1 > 0);
    out.sort_unstable();
    out.dedup();
    out
}

#[test]
fn descriptor_units_equal_tp_units_for_every_model() {
    for entry in std::fs::read_dir(root().join("models")).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.join("config.json").exists() {
            continue;
        }
        let name = dir.file_name().unwrap().to_str().unwrap().to_owned();
        let (spec, facts) = load(&name);
        let inv = Inventory::from_spec(&spec);
        let want: Vec<_> = inv
            .tp_units
            .iter()
            .map(|u| (u.what, u.count, u.replicable, u.without_ep))
            .collect();
        assert_eq!(units(&descriptors(&spec, &facts)), want, "{name}");
    }
}

#[test]
fn opt_only_shards_the_token_table() {
    let (spec, facts) = load("opt-350m");
    let ds = descriptors(&spec, &facts);
    let outside: Vec<_> = ds
        .iter()
        .filter(|d| d.group.is_none())
        .map(|d| (d.module.as_str(), d.primitive, d.parts[0], d.in_dim))
        .collect();
    assert_eq!(
        outside,
        [
            ("model.embed_tokens", Primitive::Vocab, 50_272, 512),
            ("model.embed_positions", Primitive::Replicated, 2050, 1024),
            ("model.project_in", Primitive::Replicated, 1024, 512),
            ("model.project_out", Primitive::Replicated, 512, 1024),
        ]
    );
}

#[test]
fn fp8_block_checkpoints() {
    for model in ["deepseek-v3", "kimi-k2"] {
        let (spec, facts) = load(model);
        assert_eq!(facts.quant, Quant::Fp8Block { n: 128, k: 128 }, "{model}");
        let ds = descriptors(&spec, &facts);
        let down = ds
            .iter()
            .find(|d| d.module.ends_with("mlp.down_proj"))
            .unwrap();
        assert_eq!(
            (down.primitive, down.in_dim),
            (Primitive::Row, 18432),
            "{model}"
        );
        assert_eq!(down.quant, Quant::Fp8Block { n: 128, k: 128 });
    }
}

#[test]
fn gpt_oss_leaves_attention_and_embeddings_unconverted() {
    let (spec, facts) = load("gpt-oss-120b");
    assert_eq!(facts.quant, Quant::Mxfp4);
    let ds = descriptors(&spec, &facts);
    let q = |m: &str| ds.iter().find(|d| d.module == m).unwrap().quant.clone();
    assert_eq!(q("model.layers.*.self_attn.qkv_proj"), Quant::None);
    assert_eq!(q("model.embed_tokens"), Quant::None);
    assert_eq!(q("lm_head"), Quant::None);
    assert_eq!(q("model.layers.*.mlp.experts"), Quant::Mxfp4);
}

#[test]
fn vision_towers_come_from_the_config() {
    for (model, heads, inter) in [
        ("gemma-3-27b", 16, 4304),
        ("qwen3.5-27b", 16, 4304),
        ("llama-4-scout", 16, 5632),
    ] {
        let (spec, facts) = load(model);
        let v = facts.vision.unwrap();
        assert_eq!((v.heads, v.intermediate), (heads, inter), "{model}");
        let ds = descriptors(&spec, &facts);
        assert!(
            ds.iter()
                .any(|d| d.primitive == Primitive::VisionAttn && d.heads.q == heads)
        );
    }
    assert_eq!(load("llama-3.1-8b").1.vision, None);
}

#[test]
fn tied_models_have_no_lm_head_descriptor() {
    let (spec, facts) = load("gemma-3-1b");
    assert!(spec.tied_embeddings);
    assert!(
        !descriptors(&spec, &facts)
            .iter()
            .any(|d| d.module == "lm_head")
    );
}
