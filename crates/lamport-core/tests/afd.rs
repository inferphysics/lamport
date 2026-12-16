//! Attention-FFN disaggregation: the attention and FFN halves partition every layer, and
//! costing a half changes nothing for whole layers.

use std::path::{Path, PathBuf};

use lamport_core::cost::{Calib, CostModel, Inventory, Part, Plan, State};
use lamport_core::machine::Machine;
use lamport_core::model::{ModelSpec, TensorClass};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn inventory(model: &str) -> Inventory {
    let spec =
        ModelSpec::from_hf_config_path(root().join(format!("models/{model}/config.json"))).unwrap();
    Inventory::from_spec(&spec)
}

#[test]
fn halves_partition_every_layer() {
    for model in [
        "llama-3.1-8b",
        "qwen3-30b-a3b",
        "deepseek-v3",
        "qwen3-next-80b-a3b",
        "qwen3.5-27b",
        "qwen3.5-35b-a3b",
        "glm-4.5",
        "glm-4.7-flash",
    ] {
        let inv = inventory(model);
        let (a, f) = (inv.part(Part::Attention), inv.part(Part::Ffn));
        assert_eq!(a.layers.len(), inv.layers.len());
        assert_eq!(f.vocab, 0, "{model}: the head stays on the attention side");
        assert_eq!(a.vocab, inv.vocab);
        for ((full, at), ff) in inv.layers.iter().zip(&a.layers).zip(&f.layers) {
            let mut both: Vec<_> = at.tensors.iter().chain(&ff.tensors).copied().collect();
            let mut whole = full.tensors.clone();
            let key = |t: &lamport_core::cost::Tensor| (t.class as u8, t.params, t.count);
            both.sort_by_key(key);
            whole.sort_by_key(key);
            assert_eq!(
                both, whole,
                "{model} layer {}: tensors split exactly",
                full.index
            );
            assert!(ff.tensors.iter().all(|t| matches!(
                t.class,
                TensorClass::Mlp
                    | TensorClass::Expert
                    | TensorClass::SharedExpert
                    | TensorClass::Router
            )));
            assert_eq!(at.kv_elements_per_token, full.kv_elements_per_token);
            assert_eq!(ff.kv_elements_per_token, 0);
            assert_eq!((ff.ssm_state, ff.attn_flops_decode), (0, 0));
            assert_eq!(at.moe, None);
            assert_eq!(ff.moe, full.moe);
            assert!(full.has_attention() && full.has_ffn());
            assert!(at.has_attention() && !at.has_ffn());
            assert!(!ff.has_attention() && ff.has_ffn());
        }
    }
}

#[test]
fn halves_store_the_whole_model() {
    // Same plan, same state: the two halves' bytes per tier add up to the whole model's.
    let m = Machine::load(root().join("machines/h100x8-nvlink.yaml"))
        .unwrap()
        .machine;
    let state = State {
        contexts: vec![2048.0; 8],
        ..State::default()
    };
    for model in ["llama-3.1-8b", "qwen3-30b-a3b"] {
        let inv = inventory(model);
        let (a, f) = (inv.part(Part::Attention), inv.part(Part::Ffn));
        let plan = Plan {
            tp: 8,
            ..Plan::default()
        };
        let used = |i: &Inventory| {
            CostModel::new(i, &m, Calib::default())
                .step(&plan, &state, true)
                .unwrap()
                .capacity_used
        };
        let (whole, at, ff) = (used(&inv), used(&a), used(&f));
        for (tier, w) in &whole {
            let sum = at.get(tier).unwrap_or(&0.0) + ff.get(tier).unwrap_or(&0.0);
            assert!(
                (sum - w).abs() <= 1e-6 * w.max(1.0),
                "{model} {tier}: {sum} vs {w}"
            );
        }
    }
}
