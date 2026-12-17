//! The SGLang 1.0.0 profile (`engines/sglang/1.0.0.yaml`, engine profiles R4): what the
//! legality table can't show on its own. Its per-architecture group overrides are masked on the
//! shipped models at 1–64 devices (experts must divide over EP, and vision heads equal text
//! heads), so they are checked here by rule id, with redundant experts where that unmasks them.
//! Also: launch flags, knob support, and load-time validation of overrides.

use std::path::{Path, PathBuf};

use lamport_core::cost::Plan;
use lamport_core::engine::Engine;
use lamport_core::model::ModelSpec;
use lamport_core::model::facts::CheckpointFacts;
use lamport_core::profile::{EngineTarget, Profile, ProfileError, SGLANG_1_0_0};

fn target(model: &str, engine: Engine) -> EngineTarget {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("models").join(model).join("config.json");
    let spec = ModelSpec::from_hf_config_path(&path).unwrap();
    let facts = CheckpointFacts::from_hf_config_path(&path).unwrap();
    EngineTarget::new(engine, &spec, facts)
}

fn ep(tp: u32, dp: u32, redundant: u32) -> Plan {
    Plan {
        tp,
        dp,
        pp: 1,
        expert_parallel: true,
        redundant_experts: redundant,
        ..Plan::default()
    }
}

fn rules(t: &EngineTarget, plan: &Plan) -> Vec<String> {
    t.verdict(plan).rules
}

#[test]
fn every_embedded_profile_loads() {
    for (engine, id) in [
        (Engine::Vllm, "vllm@0.34.0"),
        (Engine::Sglang, "sglang@1.0.0"),
    ] {
        assert_eq!(Profile::newest(engine).id(), id);
    }
}

#[test]
fn gemma4_attention_is_on_the_full_tp_group() {
    // EP over tp 2 · dp 16: SGLang runs --tp-size 32 --attn-dp-size 16. Gemma 4 divides its 16
    // query heads by the full 32, not by attention TP 2 (gemma4_causal.py).
    let r = rules(&target("gemma-4-26b-a4b", Engine::Sglang), &ep(2, 16, 0));
    assert!(r.contains(&"q_heads".to_owned()), "{r:?}");
    // Qwen3 MoE uses attention TP: 64 heads over 2 pass under the same split.
    let r = rules(&target("qwen3-30b-a3b", Engine::Sglang), &ep(2, 16, 0));
    assert!(!r.contains(&"q_heads".to_owned()), "{r:?}");
}

#[test]
fn qwen3_next_shared_expert_shards_with_the_moe() {
    // tp 8 · dp 9 with 64 redundant experts: 576 slots over EP 72. The shared expert (512 wide)
    // is fused into the MoE, so it isn't split over the TP group of 72.
    let t = target("qwen3-next-80b-a3b", Engine::Sglang);
    let r = rules(&t, &ep(8, 9, 64));
    assert!(!r.contains(&"column_out".to_owned()), "{r:?}");
    assert!(!r.contains(&"moe_experts".to_owned()), "{r:?}");
    // Qwen3.5 MoE doesn't fuse it on CUDA: 512 over 72 fails.
    let r = rules(&target("qwen3.5-35b-a3b", Engine::Sglang), &ep(8, 9, 32));
    assert!(r.contains(&"column_out".to_owned()), "{r:?}");
}

#[test]
fn qwen3_5_vision_mlp_is_on_attention_tp() {
    // tp 4 · dp 8: the vision MLP (4304) splits over attention TP 4, not 32.
    let r = rules(&target("qwen3.5-35b-a3b", Engine::Sglang), &ep(4, 8, 0));
    assert!(!r.contains(&"vision_mlp".to_owned()), "{r:?}");
    // Llama 4's vision MLP is on the full group: 5632 over 96 (192 expert slots) fails, over 64
    // it passes.
    let t = target("llama-4-maverick", Engine::Sglang);
    assert!(rules(&t, &ep(1, 96, 64)).contains(&"vision_mlp".to_owned()));
    assert!(!rules(&t, &ep(1, 64, 0)).contains(&"vision_mlp".to_owned()));
}

#[test]
fn dense_layers_of_moe_models_shard_over_the_whole_ep_group() {
    // DeepSeek-V3 with EP over tp 8 · dp 4: vLLM keeps dense layers at TP 8; SGLang shards them
    // over 32, and the FP8 down_proj (18432 / 32 = 576) breaks its 128 blocks.
    let plan = ep(8, 4, 0);
    assert_eq!(
        rules(&target("deepseek-v3", Engine::Vllm), &plan),
        Vec::<String>::new()
    );
    let r = rules(&target("deepseek-v3", Engine::Sglang), &plan);
    assert!(r.contains(&"fp8_row_ffn".to_owned()), "{r:?}");
}

#[test]
fn multimodal_flag_for_gemma3_and_llama4() {
    let flags = |t: &EngineTarget| t.launch_flags().concat();
    assert_eq!(
        flags(&target("gemma-3-27b", Engine::Sglang)),
        ["--enable-multimodal"]
    );
    let llama = target("llama-4-scout", Engine::Sglang);
    assert_eq!(flags(&llama), ["--enable-multimodal"]);
    // Text-only: the flag goes, the tower isn't built and the vision rules lift.
    let text = llama.clone().with_knobs(&["text_only".to_owned()]).unwrap();
    assert_eq!(flags(&text), Vec::<String>::new());
    assert_eq!(text.active_knobs()[0].flag, ["--language-model-only"]);
    // Neither engine needs it elsewhere; vLLM serves images by default.
    assert_eq!(
        flags(&target("qwen3.5-27b", Engine::Sglang)),
        Vec::<String>::new()
    );
    assert_eq!(
        flags(&target("gemma-3-27b", Engine::Vllm)),
        Vec::<String>::new()
    );
}

#[test]
fn knobs_follow_what_sglang_supports() {
    // Gemma 3 always builds SigLIP and has no DP encoder in SGLang: no knob fixes TP32.
    let gemma = target("gemma-3-27b", Engine::Sglang);
    for k in ["text_only", "vision_data_parallel"] {
        let e = gemma.clone().with_knobs(&[k.to_owned()]).unwrap_err();
        assert!(
            e.contains("isn't supported") && e.contains("sglang@1.0.0"),
            "{e}"
        );
    }
    let tp32 = Plan {
        tp: 32,
        ..Plan::default()
    };
    assert_eq!(gemma.knob_fixes(&tp32).len(), 0);
    // Qwen3.5 has both.
    let qwen = target("qwen3.5-27b", Engine::Sglang)
        .with_knobs(&["vision_data_parallel".to_owned()])
        .unwrap();
    assert_eq!(qwen.active_knobs()[0].flag, ["--mm-enable-dp-encoder"]);
}

fn invalid(text: &str) -> String {
    match Profile::parse(text) {
        Err(ProfileError::Invalid(m) | ProfileError::Parse(m)) => m,
        Ok(_) => panic!("loaded"),
    }
}

#[test]
fn broken_overrides_are_rejected_when_they_load() {
    let base = SGLANG_1_0_0;
    let group = base.replacen("      attn: \"tp\"\n", "      atn: \"tp\"\n", 1);
    assert!(
        invalid(&group).contains("unknown group"),
        "{}",
        invalid(&group)
    );
    let typed = base.replacen("      attn: \"tp\"\n", "      attn: \"ep\"\n", 1);
    assert!(
        invalid(&typed).contains("expected Int"),
        "{}",
        invalid(&typed)
    );
    let knob = base.replacen("unless: text_only", "unless: text_onli", 1);
    assert!(
        invalid(&knob).contains("unknown knob"),
        "{}",
        invalid(&knob)
    );
    let part = base.replacen("part_of: ffn}", "part_of: mlp}", 1);
    assert!(
        invalid(&part).contains("unknown part_of"),
        "{}",
        invalid(&part)
    );
    let anchor = base.replacen(
        "- id: deepseek_tp_le_experts",
        "- &a\n        id: deepseek_tp_le_experts",
        1,
    );
    assert!(Profile::parse(&anchor).is_err());
}
