//! Launch knobs and the co-design query (engine profiles R3b).

use std::path::{Path, PathBuf};

use lamport_core::cost::Plan;
use lamport_core::engine::Engine;
use lamport_core::model::ModelSpec;
use lamport_core::model::facts::CheckpointFacts;
use lamport_core::model::sharding::descriptors;
use lamport_core::profile::{EngineTarget, Profile, VLLM_0_34_0};

fn target(model: &str) -> (ModelSpec, CheckpointFacts, EngineTarget) {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("models").join(model).join("config.json");
    let spec = ModelSpec::from_hf_config_path(&path).unwrap();
    let facts = CheckpointFacts::from_hf_config_path(&path).unwrap();
    let t = EngineTarget::new(Engine::Vllm, &spec, facts.clone());
    (spec, facts, t)
}

fn tp(n: u32) -> Plan {
    Plan {
        tp: n,
        ..Plan::default()
    }
}

#[test]
fn gemma3_vision_is_fixed_only_by_text_only() {
    let (_, _, t) = target("gemma-3-27b");
    let fixes: Vec<String> = t.knob_fixes(&tp(32)).into_iter().map(|k| k.name).collect();
    assert_eq!(fixes, ["text_only"]);
    // Gemma 3 has no data-parallel encoder mode in vLLM.
    assert!(
        t.clone()
            .with_knobs(&["vision_data_parallel".to_owned()])
            .is_err()
    );
    let with = t.with_knobs(&["text_only".to_owned()]).unwrap();
    assert_eq!(with.active_knobs()[0].flag[0], "--limit-mm-per-prompt");
}

#[test]
fn data_parallel_encoder_lifts_the_vision_rules() {
    let (_, _, t) = target("qwen3.5-27b");
    let has_vision = |t: &EngineTarget| {
        let inv = lamport_core::cost::Inventory::from_spec(&target("qwen3.5-27b").0);
        t.refusals(&inv, &tp(32))
            .iter()
            .any(|r| r.contains("vision_"))
    };
    assert!(has_vision(&t));
    let dp = t.with_knobs(&["vision_data_parallel".to_owned()]).unwrap();
    assert!(!has_vision(&dp));
}

#[test]
fn codesign_answers_the_design_example() {
    let (_, _, t) = target("llama-3.1-8b");
    let c = t.codesign(&[6, 12, 24]);
    let q = c.iter().find(|f| f.field == "heads.q").unwrap();
    assert_eq!(
        (q.multiple_of, q.also.as_slice(), q.passes),
        (Some(24), &[][..], false)
    );
    assert_eq!(q.nearest, (Some(24), Some(48)));
    let kv = c.iter().find(|f| f.field == "heads.kv").unwrap();
    assert_eq!(
        (kv.multiple_of, kv.also.as_slice()),
        (Some(24), &[1, 2, 3, 6, 12][..])
    );
}

#[test]
fn rules_may_read_config_names_directly() {
    // Regression: a name lookup once short-circuited, so a rule reading `tp` always failed.
    let text = VLLM_0_34_0.replacen(
        "check: \"heads.q % group == 0\"",
        "check: \"tp == group && heads.q % group == 0\"",
        1,
    );
    let p = Profile::parse(&text).unwrap();
    let (spec, facts, _) = target("llama-3.1-8b");
    assert_eq!(
        p.refusals(&descriptors(&spec, &facts), &facts, &tp(8)),
        vec![]
    );
}
