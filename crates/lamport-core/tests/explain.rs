//! `profile::explain` (engine profiles §8): verdicts, nearest legal splits and counterfactuals.

use std::path::{Path, PathBuf};

use lamport_core::cost::Inventory;
use lamport_core::engine::Engine;
use lamport_core::model::ModelSpec;
use lamport_core::model::facts::CheckpointFacts;
use lamport_core::profile::EngineTarget;
use lamport_core::profile::explain::{Split, Verdict};

fn explain(model: &str, engine: Engine, n: u32) -> Vec<Verdict> {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("models").join(model).join("config.json");
    let spec = ModelSpec::from_hf_config_path(&path).unwrap();
    let facts = CheckpointFacts::from_hf_config_path(&path).unwrap();
    EngineTarget::new(engine, &spec, facts).explain(&Inventory::from_spec(&spec), n)
}

fn at(v: &[Verdict], tp: u32, dp: u32, pp: u32) -> &Verdict {
    v.iter()
        .find(|x| (x.split.tp, x.split.dp, x.split.pp, x.split.ep) == (tp, dp, pp, false))
        .unwrap()
}

#[test]
fn qwen35_27b_tp3_names_kv_heads_with_a_way_out() {
    let v = explain("qwen3.5-27b", Engine::Vllm, 3);
    let tp3 = at(&v, 3, 1, 1);
    assert!(
        tp3.refusals
            .iter()
            .any(|r| r.rule == "kv_heads" && r.source.contains("linear.py"))
    );
    let near = tp3.nearest.unwrap();
    assert_eq!(near.devices(), 3);
    assert_eq!(at(&v, near.tp, near.dp, near.pp).refusals.len(), 0);
    let kv = tp3
        .counterfactuals
        .iter()
        .find(|c| c.rule == "kv_heads")
        .unwrap();
    assert_eq!(
        (kv.field.as_str(), kv.value, kv.below, kv.above),
        ("heads.kv", 4, Some(3), Some(6))
    );
    assert_eq!(at(&v, 1, 3, 1).refusals.len(), 0);
}

#[test]
fn query_heads_counterfactual_gives_both_sides() {
    // 24 query heads at TP16: legal at 16 or 32.
    let v = explain("qwen3.5-27b", Engine::Vllm, 16);
    let q = at(&v, 16, 1, 1)
        .counterfactuals
        .iter()
        .find(|c| c.rule == "q_heads")
        .unwrap()
        .clone();
    assert_eq!((q.value, q.below, q.above), (24, Some(16), Some(32)));
}

#[test]
fn sglang_explains_with_its_profile() {
    // Gemma 3 1B has 4 query heads: TP8 is refused by the SGLang profile, with a source, a
    // counterfactual and a legal split at the same device count.
    let v = explain("gemma-3-1b", Engine::Sglang, 8);
    let tp8 = at(&v, 8, 1, 1);
    assert!(
        tp8.refusals
            .iter()
            .any(|r| r.rule == "q_heads" && r.source.contains("models/llama.py"))
    );
    assert!(tp8.counterfactuals.iter().any(|c| c.rule == "q_heads"));
    assert!(tp8.nearest.is_some_and(|s: Split| s.devices() == 8));
}
