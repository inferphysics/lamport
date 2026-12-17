//! Engine targets (`profile::EngineTarget`): each engine is judged by its profile (vLLM 0.34.0,
//! SGLang 1.0.0); the search skips splits a target refuses, and the launch settings report them.

use std::path::{Path, PathBuf};

use lamport_core::cost::search::{SplitSpace, candidates};
use lamport_core::cost::{Inventory, Plan};
use lamport_core::engine::Engine;
use lamport_core::model::ModelSpec;
use lamport_core::model::facts::CheckpointFacts;
use lamport_core::profile::EngineTarget;

fn load(model: &str, engine: Engine) -> (Inventory, EngineTarget) {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("models").join(model).join("config.json");
    let spec = ModelSpec::from_hf_config_path(&path).unwrap();
    let facts = CheckpointFacts::from_hf_config_path(&path).unwrap();
    (
        Inventory::from_spec(&spec),
        EngineTarget::new(engine, &spec, facts),
    )
}

fn split(tp: u32, dp: u32, ep: bool) -> Plan {
    Plan {
        tp,
        dp,
        pp: 1,
        expert_parallel: ep,
        ..Plan::default()
    }
}

#[test]
fn gpt_oss_world_size_on_vllm() {
    let (_, t) = load("gpt-oss-120b", Engine::Vllm);
    assert_eq!(t.profile_id(), "vllm@0.34.0");
    // One engine with DP 7: torch world 7, and 2880 % 7 != 0.
    let r = t.refusals(&split(1, 7, true));
    assert_eq!(r.len(), 1, "{r:?}");
    assert!(
        r[0].contains("gpt_oss_world") && r[0].contains("gpt_oss.py"),
        "{r:?}"
    );
    // Seven independent replicas: each engine's world is 1.
    assert_eq!(t.refusals(&split(1, 7, false)), Vec::<String>::new());
    // Not a vLLM rule for other models.
    let (_, t) = load("qwen3-30b-a3b", Engine::Vllm);
    assert_eq!(t.refusals(&split(1, 7, true)), Vec::<String>::new());
}

#[test]
fn fp8_and_vision_refusals_now_reach_the_search() {
    // Closed by R2b: these were admitted until the profile drove the search.
    for (model, n) in [("deepseek-v3", 32), ("kimi-k2", 64), ("gemma-3-27b", 32)] {
        let (inv, t) = load(model, Engine::Vllm);
        let space = SplitSpace {
            targets: vec![t.clone()],
            ..SplitSpace::new(n)
        };
        let tps: Vec<u32> = candidates(&inv, &Plan::default(), &space, 64)
            .iter()
            .map(|p| p.tp)
            .collect();
        assert!(!tps.contains(&n), "{model} TP{n} admitted");
        let r = t.refusals(&split(n, 1, false));
        assert!(
            r.iter()
                .any(|m| m.contains("fp8_") || m.contains("vision_")),
            "{model}: {r:?}"
        );
    }
}

#[test]
fn sglang_experts_divide_over_ep() {
    let (_, t) = load("gpt-oss-120b", Engine::Sglang);
    assert_eq!(t.profile_id(), "sglang@1.0.0");
    // One engine with --tp-size 7 --ep-size 7: 128 experts don't divide over 7 EP ranks.
    let r = t.refusals(&split(1, 7, true));
    assert!(
        r.iter()
            .any(|m| m.contains("moe_experts") && m.contains("fused_moe_triton/layer.py")),
        "{r:?}"
    );
    assert_eq!(t.refusals(&split(1, 8, true)), Vec::<String>::new());
}

#[test]
fn search_for_an_engine_skips_its_refusals() {
    for engine in [Engine::Vllm, Engine::Sglang] {
        let (inv, t) = load("gpt-oss-120b", engine);
        let all = candidates(&inv, &Plan::default(), &SplitSpace::new(7), 64);
        assert!(all.iter().any(|p| p.dp == 7 && p.expert_parallel));
        let space = SplitSpace {
            targets: vec![t.clone()],
            ..SplitSpace::new(7)
        };
        let legal = candidates(&inv, &Plan::default(), &space, 64);
        assert_ne!(legal.len(), 0);
        for p in &legal {
            assert_eq!(t.refusals(p), Vec::<String>::new(), "{engine:?} {p:?}");
        }
    }
}
