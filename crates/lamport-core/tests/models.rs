//! Model specs from the pinned HF configs in `models/` match the published checkpoint sizes.
#![allow(clippy::cast_precision_loss)]

use std::path::{Path, PathBuf};

use lamport_core::model::{AttnMode, Ffn, LayerRole, ModelSpec, TensorClass};

fn config(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(name)
        .join("config.json")
}

fn spec(name: &str) -> ModelSpec {
    ModelSpec::from_hf_config_path(config(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Exact parameter counts: tensor bytes from the pinned checkpoint's index or single-file
/// header, divided by 2 bytes (BF16 or FP16 checkpoints).
#[test]
fn dense_and_moe_totals_are_exact() {
    for (name, total_size_bytes) in [
        ("llama-3.1-8b", 16_060_522_496_u64),
        ("llama-3.1-70b", 141_107_412_992),
        ("qwen-7b-chat", 15_442_649_088),
        ("qwen2-57b-a14b-instruct", 114_817_317_888),
        // Single safetensors file, with no separate output weight for the tied head.
        ("qwen3-0.6b-base", 1_192_099_840),
        ("qwen3-1.7b-base", 3_441_149_952),
        ("qwen3-30b-a3b", 61_064_245_248),
        ("qwen3-4b", 8_044_936_192),
        ("qwen3-8b", 16_381_470_720),
        ("qwen3-14b", 29_536_614_400),
        ("qwen3-32b", 65_524_246_528),
        ("qwen3-235b-a22b", 470_187_269_120),
        // Hermes-3 fine-tune: identical architecture to Llama-3.1-405B (Meta's repo is gated).
        ("llama-3.1-405b", 811_706_777_600),
        ("mistral-7b-v0.1", 14_483_464_192),
        ("granite-3.1-8b-instruct", 16_341_696_512),
        ("smollm3-3b", 6_150_197_248),
        ("bloom-560m", 1_118_429_184),
        ("bloom-7b1", 14_138_032_128),
        ("bloom-176b", 352_494_542_848),
        // OPT-350M uses a single PyTorch archive (see models/README.md).
        ("opt-350m", 662_392_832),
        ("opt-13b", 25_706_946_560),
        ("opt-30b", 59_949_080_576),
        // Float16 PyTorch archive, excluding the two shared buffers (models/README.md).
        ("gpt-j-6b", 12_101_765_568),
        ("olmo-2-0425-1b-instruct", 2_969_833_472),
        ("olmo-2-1124-7b-instruct", 14_597_234_688),
        ("olmo-2-1124-13b-instruct", 27_432_396_800),
        ("olmo-2-0325-32b-instruct", 64_468_559_872),
        // Phi-3 family (`phi3`): fused QKV and gate/up, no biases; Phi-4-mini ties its head.
        ("phi-4", 29_319_014_400),
        ("phi-4-mini-instruct", 7_672_043_520),
        ("phi-3-mini-4k-instruct", 7_642_159_104),
        ("phi-3-medium-4k-instruct", 27_920_476_160),
        // Same shapes as Phi-3-mini-4k, but a 262,144-token window and longrope scaling.
        ("phi-3.5-mini-instruct", 7_642_159_104),
    ] {
        let s = spec(name).summary();
        assert_eq!(s.total_params, total_size_bytes / 2, "{name}");
    }
}

/// FP32 tensor bytes from each pinned safetensors header. Each archived
/// attention mask is a buffer, distinct from the learned QKV bias.
#[test]
fn gpt2_checkpoint_inventories() {
    for (name, bytes, learned) in [
        ("distilgpt2", 352_816_128_u64, 81_912_576),
        ("gpt2", 548_090_880, 124_439_808),
        ("gpt2-medium", 1_519_955_968, 354_823_168),
        ("gpt2-large", 3_247_115_264, 774_030_080),
        ("gpt2-xl", 6_431_771_392, 1_557_611_200),
    ] {
        let m = spec(name);
        let s = m.summary();
        let h = u64::from(m.hidden);
        let n = u64::from(s.layers);
        let v = u64::from(m.vocab);
        let p = u64::from(m.learned_embeddings.unwrap().position_rows);
        assert!(m.tied_embeddings && !m.lm_head_bias);
        assert_eq!(s.total_params, learned, "{name}");
        assert_eq!(4 * (s.total_params + n * p * p), bytes, "{name}");
        assert_eq!(m.params_by_class()[&TensorClass::Embedding], v * h);
        assert_eq!(m.params_by_class()[&TensorClass::PositionEmbedding], p * h);
        assert_eq!(m.learned_embeddings.unwrap().word_dim, m.hidden);
        assert_eq!(m.params_by_class()[&TensorClass::Norm], (4 * n + 2) * h);
        assert_eq!(s.active_matmul_params, v * h + n * (12 * h * h + 9 * h));
        assert_eq!(s.kv_elements_per_token, n * 2 * h);
    }
}

#[test]
fn learned_positions_are_replicated_only_on_the_input_stage() {
    use lamport_core::cost::{Calib, CostModel, Inventory, Plan};
    use lamport_core::machine::Machine;

    let m = spec("gpt2");
    let mut shorter = m.clone();
    shorter.learned_embeddings.as_mut().unwrap().position_rows = 512;
    let full = Inventory::from_spec(&m);
    let half = Inventory::from_spec(&shorter);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../machines/a100x8-nvlink.yaml");
    let machine = Machine::load(path).unwrap().machine;
    for tp in [1, 2, 4] {
        for pp in [1, 2] {
            let plan = Plan {
                tp,
                pp,
                ..Plan::default()
            };
            let bytes = |inv| {
                CostModel::new(inv, &machine, Calib::default())
                    .stage_weight_bytes(&plan)
                    .unwrap()
            };
            let (a, b) = (bytes(&full), bytes(&half));
            // Half the learned position table, BF16. No division by TP.
            assert!((a[0]["hbm"] - b[0]["hbm"] - 512.0 * 768.0 * 2.0).abs() < 0.5);
            assert_eq!(a[1..], b[1..]);
        }
    }
}

#[test]
fn opt_position_lookup_is_stored_only_on_the_first_stage() {
    use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
    use lamport_core::machine::{Machine, NumFormat};

    let inv = Inventory::from_spec(&spec("opt-350m"));
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../machines/a100x8-nvlink.yaml");
    let machine = Machine::load(path).unwrap().machine;
    let cm = CostModel::new(&inv, &machine, Calib::default());
    let plan = Plan {
        tp: 4,
        pp: 2,
        weight_format: NumFormat::Fp16,
        ..Plan::default()
    };
    let state = State {
        contexts: vec![128.0],
        ..State::default()
    };
    let first = cm.layer_terms(&inv.layers[0], &plan, &state).unwrap();
    let last = cm.layer_terms(&inv.layers[23], &plan, &state).unwrap();
    let table = 2.0 * 2050.0 * 1024.0;
    assert!((first.stored[0] - first.read[0] - table).abs() < 1e-9);
    assert_eq!(first.read, last.read);
    // Equal halves each hold one token shard and one unsharded projection.
    let stages = cm.stage_weight_bytes(&plan).unwrap();
    assert!((stages[0]["hbm"] - stages[1]["hbm"] - table).abs() < 1e-9);
}

#[test]
fn gptj_has_one_affine_norm_per_block_and_an_output_bias() {
    use lamport_core::cost::{Calib, CostModel, Inventory, Plan};
    use lamport_core::machine::Machine;
    use lamport_core::model::Attention;

    let m = spec("gpt-j-6b");
    assert!(!m.tied_embeddings && m.lm_head_bias);
    let [g] = &m.groups[..] else {
        panic!("expected one group")
    };
    assert_eq!((g.start, g.end, g.role), (0, 28, LayerRole::Decoder));
    assert!(g.single_norm && g.norm_bias);
    assert!(matches!(
        g.attention,
        Attention::Gqa {
            heads: 16,
            kv_heads: 16,
            head_dim: 256,
            qkv_bias: false,
            out_bias: false,
            ..
        }
    ));
    assert!(matches!(
        g.ffn,
        Ffn::Dense {
            intermediate: 16_384,
            bias: true,
            gated: false,
        }
    ));
    let counts = m.params_by_class();
    assert_eq!(counts[&TensorClass::Norm], 2 * 4096 * 29);
    assert_eq!(counts[&TensorClass::Embedding], 50_400 * 4096);
    assert_eq!(counts[&TensorClass::LmHead], 50_400 * 4097);
    assert_eq!(m.summary().kv_elements_per_token, 28 * 2 * 4096);

    // Equal stages, untied matrices. The only difference is the output bias:
    // 50,400 FP16/BF16 scalars shared over two tensor-parallel ranks.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../machines/a100x8-nvlink.yaml");
    let machine = Machine::load(path).unwrap().machine;
    let inv = Inventory::from_spec(&m);
    let cm = CostModel::new(&inv, &machine, Calib::default());
    let plan = Plan {
        tp: 2,
        pp: 2,
        ..Plan::default()
    };
    let stages = cm.stage_weight_bytes(&plan).unwrap();
    assert!((stages[1]["hbm"] - stages[0]["hbm"] - 50_400.0).abs() < 0.5);
}

#[test]
fn bloom_affine_norms_include_both_ends() {
    use lamport_core::model::Attention;
    let m = spec("bloom-176b");
    assert!(m.tied_embeddings);
    assert_eq!(m.groups.len(), 1);
    let g = &m.groups[0];
    assert_eq!((g.start, g.end, g.role), (0, 70, LayerRole::Decoder));
    assert!(matches!(
        g.attention,
        Attention::Gqa {
            heads: 112,
            kv_heads: 112,
            head_dim: 128,
            qkv_bias: true,
            out_bias: true,
            qk_norm: false,
            qk_norm_full: false,
            sinks: false,
            gate: false,
        }
    ));
    assert!(matches!(
        g.ffn,
        Ffn::Dense {
            intermediate: 57_344,
            gated: false,
            bias: true,
        }
    ));
    let h = 14_336;
    assert_eq!(g.layer_params(h)[&TensorClass::Norm], 4 * h);
    assert_eq!(
        m.summary().params_by_class[&TensorClass::Norm],
        (70 * 4 + 4) * h
    );
    assert_eq!(m.summary().kv_elements_per_token, 70 * 2 * h);
    let restored: ModelSpec = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
    assert_eq!(restored, m);
}

/// The original 7B chat checkpoint has a separate head, biases on c_attn only,
/// and both w1 and w2 project to half of the configured intermediate_size.
#[test]
fn qwen_original_has_biased_mha_and_two_half_width_branches() {
    use lamport_core::model::Attention;
    let m = spec("qwen-7b-chat");
    assert!(!m.tied_embeddings);
    assert_eq!(m.groups.len(), 1);
    let g = &m.groups[0];
    assert_eq!((g.start, g.end, g.role), (0, 32, LayerRole::Decoder));
    assert!(matches!(
        g.attention,
        Attention::Gqa {
            heads: 32,
            kv_heads: 32,
            head_dim: 128,
            qkv_bias: true,
            out_bias: false,
            qk_norm: false,
            qk_norm_full: false,
            sinks: false,
            gate: false
        }
    ));
    assert!(matches!(
        g.ffn,
        Ffn::Dense {
            intermediate: 11_008,
            gated: true,
            bias: false
        }
    ));
    assert_eq!(m.summary().kv_elements_per_token, 32 * 2 * 32 * 128);
}

#[test]
fn deepseek_v3_matches_published_sizes() {
    let m = spec("deepseek-v3");
    let s = m.summary();
    // Exact: the index's total_size / 2 counts every stored element. The FP8 checkpoint stores
    // our parameters, the MTP layer's own copies of the embedding and head, and one FP32 scale per
    // 128x128 block of each FP8 matrix: 41,540,496 scales for this config (eh_proj stays BF16).
    let index_elements: u64 = 1_369_062_772_000 / 2;
    let block_scales: u64 = 41_540_496;
    let emb_head = 2 * u64::from(m.vocab) * u64::from(m.hidden);
    assert_eq!(
        s.total_params + s.mtp_params + emb_head + block_scales,
        index_elements
    );
    assert_eq!(s.total_params, 671_026_419_200); // "671B" in the DeepSeek-V3 report
    let rel = |a: u64, b: f64| ((a as f64) - b).abs() / b;
    // Active: 37B includes the embedding; ours counts the LM head but not the embedding lookup.
    let active_with_emb = s.active_matmul_params + u64::from(m.vocab) * u64::from(m.hidden);
    assert!(
        rel(active_with_emb, 37e9) < 0.03,
        "active {active_with_emb}"
    );
    assert_eq!(m.groups.len(), 3); // 3 dense, 58 MoE, 1 MTP
    assert_eq!((m.groups[0].start, m.groups[0].end), (0, 3));
    assert_eq!((m.groups[1].start, m.groups[1].end), (3, 61));
    assert_eq!(m.groups[2].role, LayerRole::Mtp);
    // MLA caches kv_lora_rank + rope dim per token per layer.
    assert_eq!(s.kv_elements_per_token, 61 * (512 + 64));
}

/// Kimi-K2 (`kimi_k2`, DeepseekV3ForCausalLM, no MTP layer). Unlike DeepSeek-V3's index, its
/// `total_size` counts real bytes: FP8 matrices 1 byte, BF16 embedding/head/norms/router 2 bytes,
/// one FP32 scale per 128x128 block (62,495,192 for this config), and the router's score bias in
/// FP32 (+2 bytes on each of 60 x 384). That leaves 6,832 bytes (112 per layer, 6.6e-9 of the
/// total) unexplained, so the check is to 1e-8 rather than exact.
#[test]
fn kimi_k2_matches_checkpoint_bytes() {
    use TensorClass::{
        AttnOut, AttnQkv, Embedding, Expert, LmHead, Mlp, Norm, Router, SharedExpert,
    };
    let m = spec("kimi-k2");
    let s = m.summary();
    let c = |k: TensorClass| *s.params_by_class.get(&k).unwrap_or(&0);
    let fp8 = c(AttnQkv) + c(AttnOut) + c(Mlp) + c(Expert) + c(SharedExpert);
    let bf16 = c(Embedding) + c(LmHead) + c(Router) + c(Norm);
    assert_eq!(fp8 + bf16, s.total_params);
    let bytes = fp8 + 2 * bf16 + 4 * 62_495_192 + 2 * 60 * 384;
    let index: u64 = 1_029_173_256_720;
    assert_eq!(index.checked_sub(bytes), Some(6_832));
    assert_eq!(s.mtp_params, 0);
    assert_eq!(m.groups.len(), 2); // 1 dense, 60 MoE
    assert!(s.total_params > 1_000_000_000_000);
}

#[test]
fn qwen2_moe_shared_gate_and_active_weights() {
    use TensorClass::{AttnOut, AttnQkv, Expert, Router, SharedExpert};
    let m = spec("qwen2-57b-a14b-instruct");
    let s = m.summary();
    let (h, n) = (3584_u64, 28_u64);
    // Each expert has three SwiGLU matrices. The shared one is eight times as wide
    // as a routed one and has a separate h -> 1 sigmoid gate on every layer.
    let expert = 3 * h * 2560;
    assert_eq!(s.params_by_class[&Expert], n * 64 * expert);
    assert_eq!(s.params_by_class[&SharedExpert], n * 3 * h * 20_480);
    assert_eq!(s.params_by_class[&Router], n * h * (64 + 1));
    assert_eq!(
        s.params_by_class[&AttnQkv],
        n * (h + 1) * (28 + 2 * 4) * 128
    );
    assert_eq!(s.params_by_class[&AttnOut], n * h * h);
    assert_eq!(s.kv_elements_per_token, n * 2 * 4 * 128);
    assert_eq!(m.groups.len(), 1);
    assert_eq!(m.groups[0].window, None);
    // Lamport counts the output projection and QKV biases, excluding the embedding
    // lookup, the RMSNorm scales and the 56 experts that each token skips.
    let inactive = 151_936 * h + (2 * n + 1) * h + n * (64 - 8) * expert;
    assert_eq!(s.active_matmul_params, 57_408_658_944 - inactive);
}

#[test]
fn qwen3_moe_active_params() {
    let m = spec("qwen3-30b-a3b");
    let s = m.summary();
    // Model card: 3.3B activated (including the embedding).
    let active = s.active_matmul_params + u64::from(m.vocab) * u64::from(m.hidden);
    assert!(
        (active as f64 - 3.3e9).abs() / 3.3e9 < 0.03,
        "active {active}"
    );
    assert_eq!(s.kv_elements_per_token, 48 * 2 * 4 * 128);
    assert!(
        s.params_by_class[&TensorClass::Expert] > 29 * s.params_by_class[&TensorClass::AttnQkv]
    );
}

#[test]
fn llama_kv_and_attention_flops() {
    let m = spec("llama-3.1-8b");
    let s = m.summary();
    assert_eq!(s.kv_elements_per_token, 32 * 2 * 8 * 128); // 128 KiB/token in BF16
    assert_eq!(m.groups.len(), 1);
    assert_eq!(
        m.groups[0]
            .attention
            .flops_per_context_token(AttnMode::Decode),
        4 * 32 * 128
    );
}

#[test]
fn rejects_unsupported_and_incomplete_configs() {
    assert!(ModelSpec::from_hf_config_str("x", r#"{"model_type": "gpt2"}"#).is_err());
    let missing = r#"{"model_type": "llama", "hidden_size": 4096, "vocab_size": 10,
        "num_hidden_layers": 2, "num_attention_heads": 32}"#;
    let err = ModelSpec::from_hf_config_str("x", missing)
        .unwrap_err()
        .to_string();
    assert!(err.contains("intermediate_size"), "{err}");
    assert!(ModelSpec::from_hf_config_str("x", "not json").is_err());
}

#[test]
fn granite_counts_the_tied_head_once_and_runs_it_on_every_token() {
    let model = spec("granite-3.1-8b-instruct");
    let s = model.summary();
    assert!(model.tied_embeddings);
    assert!(!s.params_by_class.contains_key(&TensorClass::LmHead));
    assert_eq!(s.params_by_class[&TensorClass::Embedding], 49_155 * 4096);
    // Two RMSNorms per block and a final RMSNorm. The four scalar multipliers
    // in GraniteConfig are constants, not checkpoint tensors.
    assert_eq!(s.params_by_class[&TensorClass::Norm], 81 * 4096);
    assert_eq!(s.active_matmul_params, s.total_params - 81 * 4096);
    assert_eq!(s.kv_elements_per_token, 40 * 2 * 8 * 128);
}

/// Sliding windows follow HF's own rules (`layer_types`; Mistral's `sliding_window`; Qwen's
/// `use_sliding_window` + `max_window_layers`) and split layer groups where they change.
#[test]
fn smollm3_tied_head_and_nope_windows() {
    let model = spec("smollm3-3b");
    assert!(model.tied_embeddings);
    // All 36 layers attend to the full context, including the nine without RoPE.
    assert!(
        model
            .groups
            .iter()
            .all(|g| g.window.is_none() && g.chunk.is_none())
    );
    assert_eq!(model.summary().kv_elements_per_token, 36 * 2 * 4 * 128);
    let with = |extra: &str| {
        let text = format!(
            r#"{{"model_type":"smollm3","hidden_size":64,"vocab_size":10,
            "num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,
            "intermediate_size":128,"use_sliding_window":true,"sliding_window":512{extra}}}"#
        );
        ModelSpec::from_hf_config_str("test", &text)
    };
    let spans = |m: ModelSpec| {
        m.groups
            .into_iter()
            .map(|g| (g.start, g.end, g.window))
            .collect::<Vec<_>>()
    };
    let default = with("").unwrap();
    assert!(default.tied_embeddings);
    assert_eq!(spans(default), [(0, 3, None), (3, 4, Some(512))]);
    let flags = with(r#", "no_rope_layers":[0,0,1,1], "tie_word_embeddings":false"#).unwrap();
    assert!(!flags.tied_embeddings);
    assert_eq!(spans(flags), [(0, 2, Some(512)), (2, 4, None)]);
    assert!(with(r#", "no_rope_layers":[1]"#).is_err());
}

/// Phi-3 / Phi-4: dense GQA with fused, unbiased projections. A positive sliding window
/// applies to every layer; `partial_rotary_factor` changes neither parameters nor KV.
#[test]
fn phi3_family_shapes_windows_and_tying() {
    use lamport_core::model::Attention;
    // (name, tied, window, heads, kv_heads, kv elements per token)
    for (name, tied, window, heads, kv_heads, kv) in [
        ("phi-4", false, None, 40, 10, 40 * 2 * 10 * 128),
        (
            "phi-4-mini-instruct",
            true,
            Some(262_144),
            24,
            8,
            32 * 2 * 8 * 128,
        ),
        (
            "phi-3-mini-4k-instruct",
            false,
            Some(2047),
            32,
            32,
            32 * 2 * 32 * 96,
        ),
        (
            "phi-3-medium-4k-instruct",
            false,
            Some(2047),
            40,
            10,
            40 * 2 * 10 * 128,
        ),
        (
            "phi-3.5-mini-instruct",
            false,
            Some(262_144),
            32,
            32,
            32 * 2 * 32 * 96,
        ),
    ] {
        let m = spec(name);
        assert_eq!(m.tied_embeddings, tied, "{name}");
        assert_eq!(m.groups.len(), 1, "{name}");
        let g = &m.groups[0];
        assert_eq!(g.window, window, "{name}");
        assert!(
            matches!(
                g.attention,
                Attention::Gqa {
                    heads: h,
                    kv_heads: k,
                    qkv_bias: false,
                    out_bias: false,
                    qk_norm: false,
                    ..
                } if h == heads && k == kv_heads
            ),
            "{name}"
        );
        assert!(
            matches!(
                g.ffn,
                Ffn::Dense {
                    gated: true,
                    bias: false,
                    ..
                }
            ),
            "{name}"
        );
        assert_eq!(m.summary().kv_elements_per_token, kv, "{name}");
    }

    let phi3 = |extra: &str| {
        let text = format!(
            r#"{{"model_type": "phi3", "architectures": ["Phi3ForCausalLM"],
            "hidden_size": 64, "vocab_size": 10, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2,
            "intermediate_size": 128{extra}}}"#
        );
        ModelSpec::from_hf_config_str("p", &text)
    };
    // Untied by default; partial rotary leaves the summary untouched.
    let plain = phi3("").unwrap();
    assert!(!plain.tied_embeddings);
    let partial = phi3(r#", "partial_rotary_factor": 0.75"#).unwrap();
    assert_eq!(partial.summary(), plain.summary());
    // The standard Phi-3 auto_map is read as data, never executed; other remote code is refused.
    assert!(
        phi3(r#", "auto_map": {"AutoModelForCausalLM": "modeling_phi3.Phi3ForCausalLM"}"#).is_ok()
    );
    let remote = phi3(r#", "auto_map": {"AutoModelForCausalLM": "evil.Model"}"#)
        .unwrap_err()
        .to_string();
    assert!(remote.contains("auto_map"), "{remote}");
    for extra in [
        r#", "attention_bias": true"#,
        r#", "mlp_bias": true"#,
        r#", "lm_head_bias": true"#,
        r#", "hidden_act": "gelu""#,
        r#", "partial_rotary_factor": 1.5"#,
        r#", "full_attn_mod": 4"#,
    ] {
        assert!(phi3(extra).is_err(), "{extra}");
    }
}

/// Ministral 3 (14B and 3B: `mistral3`, Pixtral vision) and Devstral 2 (flat `ministral3`). The
/// text elements split by the dtype the FP8 checkpoints store them in: attention and MLP in
/// `F8_E4M3`; embedding, head and norms in BF16. With the unmodelled vision tower and projector
/// and the BF16 quantization scales (14 scalars a layer, not parameters) they are every element
/// in the safetensors headers of each pinned revision.
#[test]
fn ministral3_matches_checkpoint_elements() {
    const TOWER: u64 = 403_305_472;
    const PROJECTOR_14B: u64 = 35_652_608;
    const PROJECTOR_3B: u64 = 16_778_240;
    // (name, F8 text, BF16 text, vision, scales, header total, tied, KV elements per token)
    for (name, f8, bf16, vision, scales, checkpoint, tied, kv) in [
        (
            "ministral-3-14b",
            12_163_481_600,
            1_342_592_000,
            TOWER + PROJECTOR_14B,
            560,
            13_945_032_240,
            false,
            40 * 2 * 8 * 128,
        ),
        (
            "ministral-3-3b",
            3_026_190_336,
            402_816_000,
            TOWER + PROJECTOR_3B,
            364,
            3_849_090_412,
            true,
            26 * 2 * 8 * 128,
        ),
        (
            "devstral-2-123b",
            121_802_588_160_u64,
            3_223_400_448_u64,
            0,
            1_232,
            125_025_989_840_u64,
            false,
            88 * 2 * 8 * 128,
        ),
    ] {
        let m = spec(name);
        let s = m.summary();
        let class = |c| s.params_by_class.get(&c).copied().unwrap_or(0);
        let matrices =
            class(TensorClass::AttnQkv) + class(TensorClass::AttnOut) + class(TensorClass::Mlp);
        assert_eq!(matrices, f8, "{name}");
        assert_eq!(s.total_params - matrices, bf16, "{name}");
        assert_eq!(s.total_params + vision + scales, checkpoint, "{name}");
        assert_eq!(m.tied_embeddings, tied, "{name}");
        assert_eq!(s.kv_elements_per_token, kv, "{name}");
        assert!(m.groups.iter().all(|g| g.window.is_none()), "{name}");
    }
}

#[test]
fn ministral3_tying_windows_and_refusals() {
    let text = |extra: &str| {
        format!(
            r#"{{"model_type": "ministral3", "hidden_size": 64, "vocab_size": 10,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "intermediate_size": 128{extra}}}"#
        )
    };
    let nest = |outer: &str, inner: String| {
        format!(r#"{{"model_type": "mistral3"{outer}, "text_config": {inner}}}"#)
    };
    let load = |config: String| ModelSpec::from_hf_config_str("m", &config);
    let (yes, no) = (
        r#", "tie_word_embeddings": true"#,
        r#", "tie_word_embeddings": false"#,
    );
    // The text value, else the outer one, else false.
    for (config, tied) in [
        (text(""), false),
        (text(yes), true),
        (nest("", text("")), false),
        (nest(yes, text("")), true),
        (nest(yes, text(no)), false),
        (nest("", text(yes)), true),
    ] {
        assert_eq!(
            load(config.clone()).unwrap().tied_embeddings,
            tied,
            "{config}"
        );
    }
    // A positive sliding window windows every layer.
    let window = r#", "sliding_window": 8"#;
    for config in [text(window), nest("", text(window))] {
        let m = load(config).unwrap();
        assert_eq!(m.groups.len(), 1);
        assert_eq!(m.groups[0].window, Some(8));
    }
    let refusal = |config: String| load(config).unwrap_err().to_string();
    for field in ["attention_bias", "mlp_bias"] {
        let bias = format!(r#", "{field}": true"#);
        for config in [text(&bias), nest("", text(&bias))] {
            let err = refusal(config);
            assert!(err.contains(&format!("config field {field}")), "{err}");
        }
    }
    for other in ["mistral", "llama"] {
        let err = refusal(nest("", text("").replace("ministral3", other)));
        assert!(
            err.contains("text_config.model_type") && err.contains(&format!("got \"{other}\"")),
            "{err}"
        );
    }
    assert!(refusal(r#"{"model_type": "mistral3"}"#.into()).contains("text_config"));
}

#[test]
fn sliding_windows() {
    let m = spec("mistral-7b-v0.1");
    assert_eq!(m.groups.len(), 1);
    assert_eq!(m.groups[0].window, Some(4096));
    assert!(
        spec("llama-3.1-8b")
            .groups
            .iter()
            .all(|g| g.window.is_none())
    );
    assert!(
        spec("qwen3-30b-a3b")
            .groups
            .iter()
            .all(|g| g.window.is_none())
    );

    let qwen = |extra: &str| {
        let text = format!(
            r#"{{"model_type": "qwen2", "hidden_size": 64, "vocab_size": 10,
            "num_hidden_layers": 4, "num_attention_heads": 4, "intermediate_size": 128,
            "sliding_window": 1024, "max_window_layers": 2{extra}}}"#
        );
        ModelSpec::from_hf_config_str("q", &text).unwrap()
    };
    // Qwen2.5 ships sliding_window with use_sliding_window false: no windows.
    assert!(qwen("").groups.iter().all(|g| g.window.is_none()));
    let on = qwen(r#", "use_sliding_window": true"#);
    let spans: Vec<_> = on
        .groups
        .iter()
        .map(|g| (g.start, g.end, g.window))
        .collect();
    assert_eq!(spans, [(0, 2, None), (2, 4, Some(1024))]);

    let alt = qwen(
        r#", "layer_types": ["sliding_attention", "full_attention",
        "sliding_attention", "full_attention"]"#,
    );
    let w: Vec<_> = alt.groups.iter().map(|g| g.window).collect();
    assert_eq!(w, [Some(1024), None, Some(1024), None]);

    let bad = |extra: &str| {
        let text = format!(
            r#"{{"model_type": "llama", "hidden_size": 64, "vocab_size": 10,
            "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 128{extra}}}"#
        );
        ModelSpec::from_hf_config_str("b", &text)
            .unwrap_err()
            .to_string()
    };
    assert!(bad(r#", "layer_types": ["full_attention"]"#).contains("1 entries for 2"));
    let unknown = r#", "layer_types": ["linear_attention", "full_attention"]"#;
    assert!(bad(unknown).contains("unsupported layer type"));
    let no_width = r#", "layer_types": ["sliding_attention", "full_attention"]"#;
    assert!(bad(no_width).contains("sliding_window"));
}

/// gpt-oss: `total_size` counts real bytes. Expert matrices are MXFP4 (4 bits + one 8-bit scale
/// per 32 elements = 4.25 bits); everything else (attention, sinks, router, expert biases,
/// embeddings, norms) is BF16. Windows alternate (128 tokens, then full).
#[test]
fn gpt_oss_matches_checkpoint_bytes() {
    for (name, layers, experts, total_size_bytes) in [
        ("gpt-oss-20b", 24_u64, 32_u64, 13_761_264_768_u64),
        ("gpt-oss-120b", 36, 128, 65_248_815_744),
    ] {
        let m = spec(name);
        let s = m.summary();
        let (h, i) = (2880_u64, 2880_u64);
        let mxfp4 = layers * experts * 3 * h * i;
        let bytes = 2 * (s.total_params - mxfp4) + mxfp4 * 17 / 32; // 4.25 bits = 17/32 byte
        assert_eq!(bytes, total_size_bytes, "{name}");
        let w: Vec<_> = m.groups.iter().map(|g| g.window).collect();
        assert_eq!(
            w.len(),
            usize::try_from(layers).unwrap(),
            "{name}: alternating groups"
        );
        assert!(w.iter().step_by(2).all(|x| *x == Some(128)), "{name}");
        assert!(w.iter().skip(1).step_by(2).all(Option::is_none), "{name}");
    }
}

/// DeepSeek-V3.2 (DeepSeek Sparse Attention): DeepSeek-V3 plus a lightning indexer per layer.
/// Its index's `total_size` also counts every stored element twice, as V3's does. Per layer the
/// indexer adds `wq_b` (FP8, 8192 x 1536), `wk` (FP8, 128 x 7168), `weights_proj` (BF16,
/// 64 x 7168) and `k_norm` (F32 weight and bias), plus the FP8 matrices' block scales
/// (64 x 12 and 1 x 56), read from the checkpoint's safetensors headers.
#[test]
fn deepseek_v32_matches_checkpoint_elements() {
    let m = spec("deepseek-v3.2");
    let s = m.summary();
    let index_elements: u64 = 1_370_793_842_752 / 2;
    let indexer_scales: u64 = 62 * (64 * 12 + 56); // 61 layers and the MTP layer
    let block_scales: u64 = 41_540_496 + indexer_scales;
    let emb_head = 2 * u64::from(m.vocab) * u64::from(m.hidden);
    assert_eq!(
        s.total_params + s.mtp_params + emb_head + block_scales,
        index_elements
    );
    // The latent and rope key, plus one 128-element indexer key, per token per layer.
    assert_eq!(s.kv_elements_per_token, 61 * (512 + 64 + 128));
    let v3 = spec("deepseek-v3").summary();
    let per_layer = 8192 * 1536 + 128 * 7168 + 64 * 7168 + 2 * 128;
    assert_eq!(s.total_params - v3.total_params, 61 * per_layer);
}

/// Llama 4 Scout and Maverick (multimodal `llama4`; the language model is `text_config`). The
/// checkpoints are BF16; `total_size / 2` is the language model plus the vision encoder and
/// projector, whose 871,932,416 elements (summed from the safetensors headers) Lamport does not
/// model. Scout: every layer MoE (16 experts); Maverick: alternate layers MoE (128 experts), the
/// rest dense with `intermediate_size_mlp`. Every fourth layer is global (NoPE); the others use
/// 8,192-token chunked attention.
#[test]
fn llama4_matches_checkpoint_elements() {
    const VISION: u64 = 871_932_416;
    for (name, total_size_bytes, moe_groups) in [
        ("llama-4-scout", 217_283_587_072_u64, 48_usize),
        ("llama-4-maverick", 803_167_562_752, 24),
    ] {
        let m = spec(name);
        let s = m.summary();
        assert_eq!(s.total_params + VISION, total_size_bytes / 2, "{name}");
        assert_eq!(s.layers, 48);
        let mut chunked = 0;
        let mut moe = 0;
        for g in &m.groups {
            assert!(g.window.is_none());
            for i in g.start..g.end {
                assert_eq!(g.chunk.is_none(), (i + 1) % 4 == 0, "{name} layer {i}");
                chunked += u32::from(g.chunk == Some(8192));
                moe += usize::from(matches!(g.ffn, lamport_core::model::Ffn::Moe { .. }));
            }
        }
        assert_eq!((chunked, moe), (36, moe_groups), "{name}");
    }
    // 17B active: one routed and one shared expert per MoE layer (LM head counted, embedding not).
    let active = spec("llama-4-scout").summary().active_matmul_params;
    let emb = 202_048_u64 * 5120;
    assert!(
        (active + emb).abs_diff(17_000_000_000) < 300_000_000,
        "{active}"
    );
}

/// Chunked attention outside Llama 4: `layer_types` with `chunked_attention` needs a chunk size.
#[test]
fn chunked_layer_types() {
    let cfg = |extra: &str| {
        format!(
            r#"{{"model_type": "llama", "hidden_size": 256, "num_hidden_layers": 2,
            "num_attention_heads": 4, "intermediate_size": 512, "vocab_size": 1000,
            "layer_types": ["chunked_attention", "full_attention"]{extra}}}"#
        )
    };
    let m = ModelSpec::from_hf_config_str("t", &cfg(r#", "attention_chunk_size": 64"#)).unwrap();
    let c: Vec<_> = m.groups.iter().map(|g| (g.chunk, g.window)).collect();
    assert_eq!(c, [(Some(64), None), (None, None)]);
    let e = ModelSpec::from_hf_config_str("t", &cfg("")).unwrap_err();
    assert!(e.to_string().contains("attention_chunk_size"), "{e}");
}

/// Gemma 2 and 3: four hidden-size norms per layer, Gemma 3's QK norm, tied embeddings. The
/// multimodal Gemma 3 checkpoints add a SigLIP vision tower and a projector, modelled as the
/// spec's `vision` (`vision_params`): with them every checkpoint matches exactly. Gemma 3 1B ships
/// one `model.safetensors` and no index: its 999,885,952 elements are summed from that file's
/// header. The vision tower alone is 416,866,032 elements there (also from the headers).
#[test]
fn gemma_matches_checkpoint_elements() {
    for (name, elements, multimodal) in [
        ("gemma-2-9b", 18_483_411_968_u64 / 2, false),
        ("gemma-2-27b", 54_454_256_640 / 2, false),
        ("gemma-3-1b", 999_885_952, false),
        ("gemma-3-4b", 8_600_158_944 / 2, true),
        ("gemma-3-27b", 54_864_813_280 / 2, true),
    ] {
        let m = spec(name);
        assert!(m.tied_embeddings, "{name}");
        let s = m.summary();
        assert_eq!(s.total_params + s.vision_params, elements, "{name}");
        assert_eq!(m.vision.is_some(), multimodal, "{name}");
        if let Some(v) = m.vision {
            let projector = 1152 * u64::from(m.hidden) + 1152;
            assert_eq!(s.vision_params - projector, 416_866_032, "{name}");
            assert_eq!((v.patches(), v.tokens_per_image), (4096, 256));
        }
    }
}

/// Gemma 2 windows the even layers; Gemma 3 all but every sixth.
#[test]
fn gemma_sliding_layers() {
    for (name, window, global) in [
        ("gemma-2-9b", 4096, (|i: u32| i % 2 == 1) as fn(u32) -> bool),
        ("gemma-3-27b", 1024, |i: u32| (i + 1).is_multiple_of(6)),
    ] {
        let m = spec(name);
        for g in &m.groups {
            for i in g.start..g.end {
                let want = if global(i) { None } else { Some(window) };
                assert_eq!(g.window, want, "{name} layer {i}");
            }
        }
    }
}

/// Qwen3.5 dense (`qwen3_5`) and MoE (`qwen3_5_moe`): Gated DeltaNet on 3 of 4 layers, gated full
/// attention on every fourth, dense SwiGLU MLP or 256/512-expert MoE with a gated shared expert,
/// and one MTP layer matching the FFN kind. The checkpoints are BF16 except each linear-attention
/// layer's `A_log` (`value_heads`) and `norm.weight` (`value_head_dim`), which are stored in FP32
/// (+2 bytes each). The dynamic-resolution ViT and 2x2 spatial merger are not modelled; their exact
/// element counts (summed from the safetensors headers and matching `vision_config`) are added to
/// verify `total_size` to the byte.
#[test]
#[allow(clippy::too_many_lines)] // a table of checkpoint cases
fn qwen35_matches_checkpoint_bytes() {
    struct Case {
        name: &'static str,
        total_size_bytes: u64,
        vision_elements: u64,
        tied: bool,
        linear_layers: u64,
        full_layers: u64,
        v_heads: u64,
        kv_heads: u64,
        expected_active_approx: Option<f64>,
        /// Qwen3.5 stores `A_log` and the gated norm in FP32; Qwen3.6 stores everything in BF16.
        fp32_linear: bool,
    }
    let cases = [
        Case {
            name: "qwen3.5-4b",
            total_size_bytes: 9_319_737_856,
            vision_elements: 333_514_240,
            tied: true,
            linear_layers: 24,
            full_layers: 8,
            v_heads: 32,
            kv_heads: 4,
            expected_active_approx: None,
            fp32_linear: true,
        },
        Case {
            name: "qwen3.5-27b",
            total_size_bytes: 55_562_872_800,
            vision_elements: 460_730_096,
            tied: false,
            linear_layers: 48,
            full_layers: 16,
            v_heads: 48,
            kv_heads: 4,
            expected_active_approx: None,
            fp32_linear: true,
        },
        Case {
            name: "qwen3.5-35b-a3b",
            total_size_bytes: 71_903_655_008,
            vision_elements: 446_571_248,
            tied: false,
            linear_layers: 30,
            full_layers: 10,
            v_heads: 32,
            kv_heads: 2,
            expected_active_approx: Some(3.0e9),
            fp32_linear: true,
        },
        Case {
            name: "qwen3.5-397b-a17b",
            total_size_bytes: 806_795_875_168,
            vision_elements: 456_010_480,
            tied: false,
            linear_layers: 45,
            full_layers: 15,
            v_heads: 64,
            kv_heads: 2,
            expected_active_approx: Some(17.0e9),
            fp32_linear: true,
        },
        // Qwen3.6 (#136 follow-up): the Qwen3.5 architecture and shapes with new weights, every
        // tensor in BF16 (element counts from the safetensors headers; same as Qwen3.5's).
        Case {
            name: "qwen3.6-27b",
            total_size_bytes: 55_562_855_904,
            vision_elements: 460_730_096,
            tied: false,
            linear_layers: 48,
            full_layers: 16,
            v_heads: 48,
            kv_heads: 4,
            expected_active_approx: None,
            fp32_linear: false,
        },
        Case {
            name: "qwen3.6-35b-a3b",
            total_size_bytes: 71_903_645_408,
            vision_elements: 446_571_248,
            tied: false,
            linear_layers: 30,
            full_layers: 10,
            v_heads: 32,
            kv_heads: 2,
            expected_active_approx: Some(3.0e9),
            fp32_linear: false,
        },
    ];
    for c in cases {
        let m = spec(c.name);
        let s = m.summary();
        assert_eq!(m.tied_embeddings, c.tied, "{}", c.name);
        // Every element is BF16 (2 B), plus FP32 A_log (v_heads) and norm (128) on linear layers.
        let f32_extra_bytes = if c.fp32_linear {
            2 * c.linear_layers * (c.v_heads + 128)
        } else {
            0
        };
        let bytes = 2 * (s.total_params + s.mtp_params + c.vision_elements) + f32_extra_bytes;
        assert_eq!(bytes, c.total_size_bytes, "{}", c.name);
        assert_eq!(
            u64::from(s.layers),
            c.linear_layers + c.full_layers,
            "{}",
            c.name
        );
        assert_eq!(
            s.kv_elements_per_token,
            c.full_layers * 2 * c.kv_heads * 256,
            "{}",
            c.name
        );
        assert_eq!(
            s.ssm_state_elements,
            c.linear_layers * c.v_heads * 128 * 128,
            "{}",
            c.name
        );
        assert!(s.mtp_params > 0, "{}: one MTP layer", c.name);
        if let Some(target) = c.expected_active_approx {
            // Model card reports active parameters without double-counting untied embed + lm_head;
            // `active_matmul_params` counts the LM head once and excludes the embedding lookup.
            assert!(
                ((s.active_matmul_params as f64) - target).abs() / target < 0.05,
                "{}: active {} vs {target}",
                c.name,
                s.active_matmul_params
            );
        }
    }
}

/// Text-only Qwen3.5 configs (`qwen3_5_text`, `qwen3_5_moe_text`), `full_attention_interval`,
/// `attn_output_gate: false`, zero MTP layers, and missing `text_config` rejection.
#[test]
fn qwen35_text_only_and_options() {
    let dense = r#"{
        "model_type": "qwen3_5_text", "hidden_size": 256, "vocab_size": 1000,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 64, "intermediate_size": 512, "full_attention_interval": 4,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 32, "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4, "attn_output_gate": false
    }"#;
    let m = ModelSpec::from_hf_config_str("d", dense).unwrap();
    let s = m.summary();
    assert_eq!(s.mtp_params, 0);
    assert_eq!(s.kv_elements_per_token, 2 * 2 * 64);
    assert_eq!(s.ssm_state_elements, 3 * 4 * 32 * 32);
    // With attn_output_gate false, the full-attention query projection is not doubled.
    let gated = dense.replace("false", "true");
    let mg = ModelSpec::from_hf_config_str("dg", &gated).unwrap();
    assert_eq!(mg.summary().total_params - s.total_params, 256 * 4 * 64);

    let moe = r#"{
        "model_type": "qwen3_5_moe_text", "hidden_size": 256, "vocab_size": 1000,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 64, "num_experts": 8, "num_experts_per_tok": 2,
        "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
        "full_attention_interval": 4, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 32, "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4, "mtp_num_hidden_layers": 1
    }"#;
    let mm = ModelSpec::from_hf_config_str("m", moe).unwrap();
    assert!(mm.summary().mtp_params > 0);

    let bad = ModelSpec::from_hf_config_str("bad", r#"{"model_type": "qwen3_5"}"#)
        .unwrap_err()
        .to_string();
    assert!(bad.contains("text_config"), "{bad}");
}

/// Gemma 4 (`gemma4`, `gemma4_unified`): sliding layers at `head_dim` 256, full-attention layers
/// at `global_head_dim` 512 with `num_global_key_value_heads`, QK norm and sandwich norms, and on
/// 26B-A4B a dense MLP beside 128 routed experts (top 8) with Gemma 4's scaled router.
///
/// Full-attention layers have `attention_k_eq_v`: the checkpoint has no value projection there,
/// but vLLM loads the key weights into both halves of its fused projection and caches K and V
/// (`vllm/model_executor/models/gemma4.py`), so the spec counts that projection. The checkpoint
/// also stores one `layer_scalar` per layer. The language-model elements below are summed from
/// the safetensors headers; the rest is the vision tower and the multimodal embedders, which
/// are not modelled. 12B ships one `model.safetensors` (no index); its size is its header's.
#[test]
fn gemma4_matches_checkpoint_bytes() {
    struct Case {
        name: &'static str,
        language_model_elements: u64,
        other_elements: u64,
        checkpoint_bytes: u64,
        sliding: u64,
        full: u64,
        kv_heads: (u64, u64), // (sliding, full)
        hidden: u64,
        moe: bool,
    }
    let cases = [
        Case {
            name: "gemma-4-31b",
            language_model_elements: 30_697_345_340,
            other_elements: 575_743_536,
            checkpoint_bytes: 62_546_177_752,
            sliding: 50,
            full: 10,
            kv_heads: (16, 4),
            hidden: 5376,
            moe: false,
        },
        Case {
            name: "gemma-4-26b-a4b",
            language_model_elements: 25_233_141_790,
            other_elements: 572_794_416,
            checkpoint_bytes: 51_611_872_412,
            sliding: 25,
            full: 5,
            kv_heads: (8, 2),
            hidden: 2816,
            moe: true,
        },
        Case {
            name: "gemma-4-12b",
            language_model_elements: 11_907_350_320,
            other_elements: 52_379_904,
            checkpoint_bytes: 2 * (11_907_350_320 + 52_379_904),
            sliding: 40,
            full: 8,
            kv_heads: (8, 1),
            hidden: 3840,
            moe: false,
        },
    ];
    for c in cases {
        let m = spec(c.name);
        let s = m.summary();
        assert!(m.tied_embeddings, "{}", c.name);
        let layers = c.sliding + c.full;
        assert_eq!(u64::from(s.layers), layers, "{}", c.name);
        // The value projection vLLM duplicates on full layers, absent from the checkpoint.
        let v_dup = c.full * c.hidden * c.kv_heads.1 * 512;
        assert_eq!(
            s.total_params - v_dup + layers,
            c.language_model_elements,
            "{}",
            c.name
        );
        assert_eq!(
            2 * (c.language_model_elements + c.other_elements),
            c.checkpoint_bytes,
            "{}",
            c.name
        );
        // K and V cached on every layer: 2 x 16 x 256 per sliding layer, 2 x 4 x 512 per full.
        assert_eq!(
            s.kv_elements_per_token,
            c.sliding * 2 * c.kv_heads.0 * 256 + c.full * 2 * c.kv_heads.1 * 512,
            "{}",
            c.name
        );
        let windows: Vec<Option<u32>> = m
            .groups
            .iter()
            .filter(|g| g.role == LayerRole::Decoder)
            .flat_map(|g| std::iter::repeat_n(g.window, g.len() as usize))
            .collect();
        assert_eq!(
            windows.iter().filter(|w| **w == Some(1024)).count() as u64,
            c.sliding
        );
        assert_eq!(
            m.groups
                .iter()
                .any(|g| matches!(g.ffn, lamport_core::model::Ffn::Moe { .. })),
            c.moe,
            "{}",
            c.name
        );
    }
}

/// Gemma 4 options that no supported checkpoint uses are refused, not mis-modelled.
#[test]
fn gemma4_refuses_unmodelled_options() {
    let base = |extra: &str| {
        format!(
            r#"{{"model_type": "gemma4_text", "hidden_size": 256, "vocab_size": 1000,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 64, "global_head_dim": 128, "num_global_key_value_heads": 1,
            "intermediate_size": 512, "sliding_window": 64,
            "layer_types": ["sliding_attention", "full_attention"]{extra}}}"#
        )
    };
    let ok = ModelSpec::from_hf_config_str("g", &base("")).unwrap();
    assert_eq!(ok.summary().kv_elements_per_token, 2 * 2 * 64 + 2 * 128);
    for extra in [
        r#", "hidden_size_per_layer_input": 64"#,
        r#", "num_kv_shared_layers": 1"#,
        r#", "use_double_wide_mlp": true"#,
    ] {
        let err = ModelSpec::from_hf_config_str("g", &base(extra)).unwrap_err();
        assert!(err.to_string().contains("not modelled"), "{err}");
    }
    let no_types = base("").replace(
        r#""layer_types": ["sliding_attention", "full_attention"]"#,
        r#""rms_norm_eps": 1e-6"#,
    );
    assert!(!no_types.contains("layer_types"));
    assert!(ModelSpec::from_hf_config_str("g", &no_types).is_err());
    // Without attention_k_eq_v, full layers keep num_key_value_heads.
    let kv = ModelSpec::from_hf_config_str("g", &base(r#", "attention_k_eq_v": false"#)).unwrap();
    assert_eq!(kv.summary().kv_elements_per_token, 2 * 2 * 64 + 2 * 2 * 128);
}

/// Nemotron-H config JSON (NVIDIA Nemotron Nano v2 fields; Mamba dims shared by 9B and 12B).
fn nemotron_h_config(hidden: u32, layers: usize, pattern: &str, inter: u32) -> String {
    format!(
        r#"{{
        "model_type": "nemotron_h", "hidden_size": {hidden}, "vocab_size": 131072,
        "tie_word_embeddings": false, "num_hidden_layers": {layers},
        "hybrid_override_pattern": "{pattern}",
        "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 128,
        "attention_bias": false, "mlp_bias": false, "mlp_hidden_act": "relu2",
        "intermediate_size": {inter},
        "mamba_num_heads": 128, "mamba_head_dim": 80, "n_groups": 8, "ssm_state_size": 128,
        "conv_kernel": 4, "use_conv_bias": true, "mamba_proj_bias": false, "use_bias": false,
        "chunk_size": 128, "time_step_rank": 256
    }}"#
    )
}

const NEMOTRON_9B_PATTERN: &str = "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-";

fn nemotron_12b_pattern() -> String {
    "M-M-M-M*-".repeat(6) + "M-M-M-M-"
}

/// Nemotron-H (Mamba-2 hybrid): exact parameter counts of NVIDIA-Nemotron-Nano-9B-v2 and
/// -12B-v2 (published safetensors element counts).
#[test]
fn nemotron_h_matches_checkpoint_elements() {
    let cfg9 = nemotron_h_config(4480, 56, NEMOTRON_9B_PATTERN, 15680);
    let s9 = ModelSpec::from_hf_config_str("nemotron-nano-9b-v2", &cfg9)
        .unwrap()
        .summary();
    assert_eq!(s9.total_params, 8_888_227_328);
    let p12 = nemotron_12b_pattern();
    assert_eq!(p12.len(), 62);
    let cfg12 = nemotron_h_config(5120, 62, &p12, 20480);
    let s12 = ModelSpec::from_hf_config_str("nemotron-nano-12b-v2", &cfg12)
        .unwrap()
        .summary();
    assert_eq!(s12.total_params, 12_310_001_152);
    // The pinned 9B config in models/ (see models/README.md) gives the same total.
    assert_eq!(
        spec("nemotron-nano-9b-v2").summary().total_params,
        17_776_454_656 / 2
    );
}

/// Issue #19: Mamba-2 state scales with batch, not context; only the 4 attention layers' KV
/// grows with context.
#[test]
fn nemotron_h_state_is_context_independent() {
    let cfg9 = nemotron_h_config(4480, 56, NEMOTRON_9B_PATTERN, 15680);
    let m = ModelSpec::from_hf_config_str("n9", &cfg9).unwrap();
    let s = m.summary();
    // 27 Mamba layers: heads × head_dim × state SSM, (inner + 2·groups·state) × (kernel − 1) conv.
    assert_eq!(s.ssm_state_elements, 27 * 128 * 80 * 128);
    assert_eq!(s.conv_state_elements, 27 * (10240 + 2 * 8 * 128) * 3);
    // KV per token only from the 4 attention layers.
    assert_eq!(s.kv_elements_per_token, 4 * 2 * 8 * 128);
    for g in &m.groups {
        match g.attention {
            lamport_core::model::Attention::Mamba2 { .. } => {
                assert_eq!(g.attention.kv_elements_per_token(), 0);
                assert_eq!(g.attention.flops_per_context_token(AttnMode::Decode), 0);
                assert!(g.attention.state_flops_per_token() > 0);
            }
            lamport_core::model::Attention::None => {
                assert_eq!(g.attention.state_elements(), (0, 0));
                assert_eq!(g.attention.kv_elements_per_token(), 0);
            }
            _ => {}
        }
        assert!(g.single_norm);
    }
    // Per-request memory: state is constant in context, KV linear in it; the whole is linear in
    // batch.
    let per_req =
        |ctx: u64| s.ssm_state_elements + s.conv_state_elements + ctx * s.kv_elements_per_token;
    assert_eq!(
        per_req(8192) - per_req(1024),
        7168 * s.kv_elements_per_token
    );
    assert_eq!(
        8 * per_req(4096),
        8 * (s.ssm_state_elements + s.conv_state_elements) + 8 * 4096 * s.kv_elements_per_token
    );
}

#[test]
fn nemotron_h_rejects_unmodelled_configs() {
    let unknown = nemotron_h_config(256, 4, "M-X*", 512);
    let e = ModelSpec::from_hf_config_str("e", &unknown)
        .unwrap_err()
        .to_string();
    assert!(e.contains("hybrid_override_pattern"), "{e}");
    // An 'E' layer needs its MoE fields, and only one routing group is modelled.
    let moe = nemotron_h_config(256, 4, "M-E*", 512);
    let e = ModelSpec::from_hf_config_str("e", &moe)
        .unwrap_err()
        .to_string();
    assert!(e.contains("n_routed_experts"), "{e}");
    for (key, field) in [
        (r#""n_group": 2"#, "n_group"),
        (r#""topk_group": 2"#, "topk_group"),
        (r#""mlp_bias": true"#, "mlp_bias"),
    ] {
        let cfg = NEMOTRON_3_NANO_30B
            .replace(&format!(r#""{field}": 1"#), key)
            .replace(&format!(r#""{field}": false"#), key);
        assert!(cfg.contains(key));
        let e = ModelSpec::from_hf_config_str("g", &cfg)
            .unwrap_err()
            .to_string();
        assert!(e.contains(field), "{e}");
    }
    let short = nemotron_h_config(256, 5, "M-M*", 512);
    let e = ModelSpec::from_hf_config_str("s", &short)
        .unwrap_err()
        .to_string();
    assert!(e.contains("hybrid_override_pattern"), "{e}");
    let biased = nemotron_h_config(256, 4, "M-M*", 512)
        .replace(r#""mamba_proj_bias": false"#, r#""mamba_proj_bias": true"#);
    let e = ModelSpec::from_hf_config_str("b", &biased)
        .unwrap_err()
        .to_string();
    assert!(e.contains("mamba_proj_bias"), "{e}");
    let silu = nemotron_h_config(256, 4, "M-M*", 512).replace(
        r#""mlp_hidden_act": "relu2""#,
        r#""mlp_hidden_act": "silu""#,
    );
    let e = ModelSpec::from_hf_config_str("a", &silu)
        .unwrap_err()
        .to_string();
    assert!(e.contains("mlp_hidden_act"), "{e}");
}

#[test]
fn nemotron_h_relu2_mlp_is_not_gated() {
    // One '-' layer, h=256, I=512: untied emb + lm_head, final norm, one layer norm, and a
    // non-gated relu² MLP of up + down = 2·h·I (a gated MLP would be 3·h·I).
    let relu2 = nemotron_h_config(256, 1, "-", 512);
    let total = ModelSpec::from_hf_config_str("r", &relu2)
        .unwrap()
        .summary()
        .total_params;
    assert_eq!(total, 2 * 131_072 * 256 + 256 + 256 + 2 * 256 * 512);
    // A missing mlp_hidden_act is the transformers default, relu2.
    let without = relu2.replace(r#""mlp_hidden_act": "relu2","#, "");
    assert!(!without.contains("mlp_hidden_act"));
    let total2 = ModelSpec::from_hf_config_str("m", &without)
        .unwrap()
        .summary()
        .total_params;
    assert_eq!(total, total2);
}

/// GLM-4 MoE (`glm4_moe`: GLM-4.5, GLM-4.5-Air, GLM-4.6, GLM-4.7) and GLM-4 MoE Lite
/// (`glm4_moe_lite`: GLM-4.7-Flash). Each checkpoint's `model.safetensors.index.json` `total_size`
/// reports the total stored element count (matching the Hugging Face safetensors headers: all
/// tensors BF16 except each MoE and MTP layer's router `e_score_correction_bias` in FP32). As in
/// DeepSeek-V3, the MTP layer of GLM-4.5, GLM-4.5-Air, GLM-4.7 and GLM-4.7-Flash stores its own
/// copies of `embed_tokens` and `shared_head.head` (`2 * vocab * hidden`), which serving engines
/// share with the main model; GLM-4.6 omits those two duplicated tensors in its MTP layer.
#[test]
#[allow(clippy::too_many_lines)] // a table of checkpoint cases
fn glm4_matches_checkpoint_elements() {
    struct Case {
        name: &'static str,
        main_elements: u64,
        mtp_elements: u64,
        checkpoint_elements: u64,
        dense_layers: u32,
        moe_layers: u32,
        kv_per_token: u64,
        expected_active_approx: f64,
        experts: u64,
        f32_router_bias_elements: u64,
    }
    let cases = [
        Case {
            name: "glm-4.5",
            main_elements: 352_797_829_024,
            mtp_elements: 3_988_069_792,
            checkpoint_elements: 358_337_791_296,
            dense_layers: 3,
            moe_layers: 89,
            kv_per_token: 92 * 2 * 8 * 128,
            expected_active_approx: 32.0e9,
            experts: 160,
            f32_router_bias_elements: 90 * 160, // 89 MoE + 1 MTP
        },
        Case {
            name: "glm-4.5-air",
            main_elements: 106_852_251_264,
            mtp_elements: 2_375_059_584,
            checkpoint_elements: 110_468_824_832,
            dense_layers: 1,
            moe_layers: 45,
            kv_per_token: 46 * 2 * 8 * 128,
            expected_active_approx: 12.0e9,
            experts: 128,
            f32_router_bias_elements: 46 * 128, // 45 MoE + 1 MTP
        },
        Case {
            name: "glm-4.7",
            main_elements: 352_797_829_024,
            mtp_elements: 3_988_069_792,
            checkpoint_elements: 358_337_791_296,
            dense_layers: 3,
            moe_layers: 89,
            kv_per_token: 92 * 2 * 8 * 128,
            expected_active_approx: 32.0e9,
            experts: 160,
            f32_router_bias_elements: 90 * 160, // 89 MoE + 1 MTP
        },
        Case {
            name: "glm-4.7-flash",
            main_elements: 29_943_393_920,
            mtp_elements: 643_706_176,
            checkpoint_elements: 31_221_488_576,
            dense_layers: 1,
            moe_layers: 46,
            kv_per_token: 47 * (512 + 64),
            expected_active_approx: 3.0e9,
            experts: 64,
            f32_router_bias_elements: 47 * 64, // 46 MoE + 1 MTP
        },
    ];
    for c in cases {
        let m = spec(c.name);
        let s = m.summary();
        assert!(!m.tied_embeddings, "{}", c.name);
        assert_eq!(s.total_params, c.main_elements, "{}", c.name);
        assert_eq!(s.mtp_params, c.mtp_elements, "{}", c.name);
        let emb_head = 2 * u64::from(m.vocab) * u64::from(m.hidden);
        assert_eq!(
            s.total_params + s.mtp_params + emb_head,
            c.checkpoint_elements,
            "{}",
            c.name
        );
        assert_eq!(s.layers, c.dense_layers + c.moe_layers, "{}", c.name);
        assert_eq!(s.kv_elements_per_token, c.kv_per_token, "{}", c.name);
        assert_eq!(m.groups.len(), 3, "{}", c.name); // dense prefix, MoE, MTP
        assert_eq!((m.groups[0].start, m.groups[0].end), (0, c.dense_layers));
        assert_eq!(
            (m.groups[1].start, m.groups[1].end),
            (c.dense_layers, c.dense_layers + c.moe_layers)
        );
        assert_eq!(m.groups[2].role, LayerRole::Mtp);
        assert_eq!(
            (u64::from(c.moe_layers) + 1) * c.experts,
            c.f32_router_bias_elements,
            "{}",
            c.name
        );
        // Non-embedding/head active parameters: Z.ai model cards report ~32B (GLM-4.5/4.7),
        // ~12B (GLM-4.5-Air), and ~3B (GLM-4.7-Flash; exact non-embedding active is 3.26B).
        let active_no_head = s.active_matmul_params - u64::from(m.vocab) * u64::from(m.hidden);
        assert!(
            ((active_no_head as f64) - c.expected_active_approx).abs() / c.expected_active_approx
                < 0.10,
            "{}: active_no_head {active_no_head} vs {}",
            c.name,
            c.expected_active_approx
        );
    }

    // GLM-4.6 (zai-org/GLM-4.6 @ be72194883d968d7923a07e2f61681ea9a2826d1) uses the exact same
    // architecture as GLM-4.7, but its MTP layer omits duplicate embed_tokens/shared_head.head:
    // main = 352,797,829,024 (index total_size), main + mtp = 356,785,898,816 (HF safetensors).
    let glm47 = spec("glm-4.7").summary();
    assert_eq!(glm47.total_params, 352_797_829_024);
    assert_eq!(glm47.total_params + glm47.mtp_params, 356_785_898_816);
}

/// GLM-4 options (`use_qk_norm`, `attention_bias` on QKV only without `o_proj` bias, zero MTP
/// layers) and invalid config rejections (`top_k > experts`, MLA `attention_bias`).
#[test]
fn glm4_options_and_rejections() {
    let base = |extra: &str| {
        format!(
            r#"{{"model_type": "glm4_moe", "hidden_size": 256, "vocab_size": 1000,
            "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2,
            "head_dim": 32, "intermediate_size": 512, "moe_intermediate_size": 128,
            "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2,
            "first_k_dense_replace": 1, "num_nextn_predict_layers": 1{extra}}}"#
        )
    };
    let plain = ModelSpec::from_hf_config_str("p", &base(""))
        .unwrap()
        .summary();
    let qk = ModelSpec::from_hf_config_str("q", &base(r#", "use_qk_norm": true"#))
        .unwrap()
        .summary();
    // QK norm adds 2 * head_dim per decoder layer and per MTP layer.
    assert_eq!(qk.total_params - plain.total_params, 4 * 2 * 32);
    assert_eq!(qk.mtp_params - plain.mtp_params, 2 * 32);

    // attention_bias adds Q/K/V biases only: (8 + 2*2) * 32 per layer, no o_proj bias.
    let biased = ModelSpec::from_hf_config_str("b", &base(r#", "attention_bias": true"#))
        .unwrap()
        .summary();
    assert_eq!(biased.total_params - plain.total_params, 4 * (8 + 4) * 32);
    assert_eq!(biased.mtp_params - plain.mtp_params, (8 + 4) * 32);

    let no_mtp = ModelSpec::from_hf_config_str(
        "n",
        &base("").replace(
            r#""num_nextn_predict_layers": 1"#,
            r#""num_nextn_predict_layers": 0"#,
        ),
    )
    .unwrap()
    .summary();
    assert_eq!(no_mtp.mtp_params, 0);

    // top_k > experts is refused.
    let bad_k = base("").replace(
        r#""num_experts_per_tok": 2"#,
        r#""num_experts_per_tok": 16"#,
    );
    let err = ModelSpec::from_hf_config_str("bad_k", &bad_k)
        .unwrap_err()
        .to_string();
    assert!(err.contains("num_experts_per_tok"), "{err}");

    // glm4_moe_lite refuses attention_bias: true (MLA biases are not modelled).
    let bad_mla = r#"{"model_type": "glm4_moe_lite", "hidden_size": 256, "vocab_size": 1000,
        "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 512,
        "moe_intermediate_size": 128, "n_routed_experts": 8, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "first_k_dense_replace": 1, "q_lora_rank": 64,
        "kv_lora_rank": 64, "qk_nope_head_dim": 32, "qk_rope_head_dim": 16,
        "v_head_dim": 32, "attention_bias": true}"#;
    let err = ModelSpec::from_hf_config_str("bad_mla", bad_mla)
        .unwrap_err()
        .to_string();
    assert!(err.contains("attention_bias"), "{err}");
}

/// `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` at bf77c3174f68ad409e1c2aa60daeb46e32d1c606.
const NEMOTRON_3_NANO_30B: &str =
    include_str!("../../../models/nemotron-3-nano-30b-a3b/config.json");

/// Nemotron-H with MoE (`E`) layers: NVIDIA-Nemotron-3-Nano-30B-A3B, 23 Mamba-2, 23 MoE and 6
/// attention layers. The count is the index's `total_parameters`, 31,577,937,344. The 13
/// safetensors shard headers hold 2,944 more elements (31,577,940,288): the 23
/// `e_score_correction_bias` vectors of 128, which the modelling code declares with
/// `register_buffer`, so they are stored in the checkpoint but are not parameters.
#[test]
fn nemotron_h_moe_matches_checkpoint_elements() {
    let m = ModelSpec::from_hf_config_str("nemotron-3-nano-30b-a3b", NEMOTRON_3_NANO_30B).unwrap();
    let s = m.summary();
    // Index `total_parameters`.
    assert_eq!(s.total_params, 31_577_937_344);
    // Shard header element sum: the parameters plus the 23 router bias buffers.
    assert_eq!(s.total_params + 23 * 128, 31_577_940_288);
    // Hand count per layer kind (h = 2688).
    let h = 2688_u64;
    let mamba = h * (2 * 4096 + 2 * 8 * 128 + 64) + 6144 * 4 + 6144 + 3 * 64 + 4096 + 4096 * h + h;
    let attn = 32 * 128 * h + 2 * (2 * 128 * h) + 32 * 128 * h + h;
    let moe = 128 * h + 128 * 2 * h * 1856 + 2 * h * 3712 + h;
    assert_eq!(moe, 1_297_468_032);
    assert_eq!(
        s.total_params,
        2 * 131_072 * h + 23 * mamba + 6 * attn + 23 * moe + h
    );
    // KV only from the 6 attention layers; Mamba state from the 23 Mamba-2 layers.
    assert_eq!(s.kv_elements_per_token, 6 * 2 * 2 * 128);
    assert_eq!(s.ssm_state_elements, 23 * 64 * 64 * 128);
    let (mut n_m, mut n_e, mut n_a) = (0, 0, 0);
    for g in &m.groups {
        let n = g.end - g.start;
        match (g.attention, g.ffn) {
            (lamport_core::model::Attention::Mamba2 { .. }, lamport_core::model::Ffn::None) => {
                n_m += n;
            }
            (
                lamport_core::model::Attention::None,
                lamport_core::model::Ffn::Moe {
                    experts: 128,
                    top_k: 6,
                    expert_intermediate: 1856,
                    shared_intermediate: 3712,
                    router_bias: false,
                    gated: false,
                    ..
                },
            ) => n_e += n,
            (lamport_core::model::Attention::Gqa { .. }, lamport_core::model::Ffn::None) => {
                n_a += n;
            }
            other => panic!("unexpected layer {other:?}"),
        }
    }
    assert_eq!((n_m, n_e, n_a), (23, 23, 6));
}

/// A non-gated MoE expert is up + down (2·h·I); the default (gated) is 3·h·I, and specs written
/// before the field existed still load as gated.
#[test]
fn moe_gated_defaults_to_true() {
    let f: lamport_core::model::Ffn = serde_json::from_str(
        r#"{"kind": "moe", "experts": 4, "top_k": 2, "expert_intermediate": 8,
            "shared_intermediate": 0, "router_bias": false}"#,
    )
    .unwrap();
    assert_eq!(f.params_per_expert(16), 3 * 16 * 8);
    assert!(!serde_json::to_string(&f).unwrap().contains("gated"));
    let lamport_core::model::Ffn::Moe { gated, .. } = f else {
        panic!()
    };
    assert!(gated);
}

/// The Llama 3.2 draft models (#271) parse to their checkpoints' parameter counts (tied
/// embeddings counted once).
#[test]
fn llama_3_2_drafts_match_their_checkpoints() {
    assert_eq!(spec("llama-3.2-1b").summary().total_params, 1_235_814_400);
    assert_eq!(
        spec("llama-3.2-3b").summary().total_params,
        6_425_499_648 / 2
    );
}

/// Kimi Linear (`kimi_linear`): a 3:1 hybrid of 20 Kimi Delta Attention (KDA) linear layers and
/// 7 NoPE MLA full-attention layers, on one dense layer followed by 26 MoE layers (256 routed
/// experts top-8 and one shared expert each). The layer lists are `linear_attn_config`:
/// `kda_layers` (20, 1-indexed), `full_attn_layers` (7: 4,8,12,16,20,24,27), with
/// `head_dim=128`, `num_heads=32`, `short_conv_kernel_size=4`; the 7 MLA layers use
/// `kv_lora_rank=512` + `qk_rope_head_dim=64` without Q projection LoRA (`q_lora_rank=null`,
/// `mla_use_nope=true`). MoE routing is per the checkpoint's `KimiMoEGate` (adapted from
/// DeepSeek-V3): `num_experts=256`, `num_experts_per_token=8`, `moe_router_activation_func=sigmoid`,
/// `moe_renormalize=true`, `routed_scaling_factor=2.446`, `num_shared_experts=1`,
/// `first_k_dense_replace=1`, `moe_layer_freq=1`, with 26 per-layer router biases. The index's
/// `total_parameters` is 49,122,681,728; each KDA layer stores A_log (32) and dt_bias (4,096)
/// in FP32, which accounts for the 165,120-byte gap between 2 × parameters and the index's
/// `total_size` (98,245,528,576 bytes).
#[test]
fn kimi_linear_matches_checkpoint_bytes() {
    use lamport_core::model::{Attention, Ffn};
    let m = spec("kimi-linear-48b-a3b-instruct");
    let s = m.summary();
    assert_eq!(s.total_params, 49_122_681_728);
    assert_eq!(2 * s.total_params + 2 * 20 * (32 + 4096), 98_245_528_576);
    assert_eq!(s.layers, 27);
    assert_eq!(m.groups.len(), 15);
    let (mut kda, mut mla, mut dense, mut moe) = (0, 0, 0, 0);
    for g in &m.groups {
        let n = g.len();
        match g.attention {
            Attention::KimiDeltaNet {
                heads: 32,
                head_dim: 128,
                conv_kernel: 4,
            } => kda += n,
            Attention::Mla {
                heads: 32,
                q_lora_rank: None,
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                out_lora: None,
                compressor: None,
                indexer: None,
            } => mla += n,
            other => panic!("unexpected attention {other:?}"),
        }
        match g.ffn {
            Ffn::Dense {
                intermediate: 9216,
                gated: true,
                ..
            } => dense += n,
            Ffn::Moe {
                experts: 256,
                top_k: 8,
                expert_intermediate: 1024,
                shared_intermediate: 1024,
                router_bias: true,
                shared_gate: false,
                gated: true,
                ..
            } => moe += n,
            other => panic!("unexpected ffn {other:?}"),
        }
    }
    assert_eq!((kda, mla, dense, moe), (20, 7, 1, 26));
    // Only the 7 MLA layers cache KV: kv_lora_rank + qk_rope_head_dim per token
    // (config: kv_lora_rank=512, qk_rope_head_dim=64).
    assert_eq!(s.kv_elements_per_token, 7 * (512 + 64));
    assert_eq!(s.kv_elements_per_token, 4_032);
    // KDA has no KV cache: each of the 20 KDA layers keeps 32 × 128 × 128 temporal state and
    // 3 × 32 × 128 × (short_conv_kernel_size - 1 = 3) convolution state per request.
    assert_eq!(s.ssm_state_elements, 20 * 32 * 128 * 128);
    assert_eq!(s.ssm_state_elements, 10_485_760);
    assert_eq!(s.conv_state_elements, 20 * 3 * 32 * 128 * 3);
    assert_eq!(s.conv_state_elements, 737_280);
    // MoE routing: 26 MoE layers, 256 routed experts top-8 plus one shared expert (width 1024)
    // and a per-layer router weight (2304 × 256) + router bias (256); parameters in classes.
    assert_eq!(
        s.params_by_class
            .get(&lamport_core::model::TensorClass::Router),
        Some(&(26 * (2304 * 256 + 256)))
    );
    assert_eq!(
        s.params_by_class
            .get(&lamport_core::model::TensorClass::Expert),
        Some(&(26 * 256 * 3 * 2304 * 1024))
    );
    assert_eq!(
        s.params_by_class
            .get(&lamport_core::model::TensorClass::SharedExpert),
        Some(&(26 * 3 * 2304 * 1024))
    );
    // Model card: 3B activated parameters (matmul parameters, LM head included, embedding excluded).
    let active = s.active_matmul_params;
    assert!(
        (active as f64 - 3.0e9).abs() / 3.0e9 < 0.05,
        "active {active}"
    );
}

/// Kimi Linear's layer schedule and unmodelled options.
#[test]
fn kimi_linear_options_and_rejections() {
    let base = |extra: &str| {
        format!(
            r#"{{"model_type": "kimi_linear", "hidden_size": 256, "vocab_size": 1000,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 4,
            "head_dim": 64, "intermediate_size": 512, "num_experts": 8,
            "num_experts_per_token": 2, "moe_intermediate_size": 64,
            "num_shared_experts": 1, "first_k_dense_replace": 1, "moe_layer_freq": 1,
            "q_lora_rank": null, "kv_lora_rank": 64, "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 8, "v_head_dim": 16, "mla_use_nope": true,
            "num_expert_group": 1, "topk_group": 1, "tie_word_embeddings": false,
            "linear_attn_config": {{"kda_layers": [1, 2, 4],
            "full_attn_layers": [3], "head_dim": 32, "num_heads": 4,
            "short_conv_kernel_size": 4}}{extra}}}"#
        )
    };
    let ok = ModelSpec::from_hf_config_str("k", &base("")).unwrap();
    assert_eq!(ok.groups.len(), 4); // KDA dense, KDA MoE, MLA MoE, KDA MoE
    let err = |cfg: &str| {
        ModelSpec::from_hf_config_str("k", cfg)
            .unwrap_err()
            .to_string()
    };
    assert!(
        err(&base("").replace(r#""kda_layers": [1, 2, 4]"#, r#""kda_layers": [1, 2]"#))
            .contains("partition")
    );
    assert!(
        err(&base("").replace(
            r#""full_attn_layers": [3]"#,
            r#""full_attn_layers": [3, 3]"#
        ))
        .contains("listed twice")
    );
}

/// DeepSeek-V4 (`deepseek_v4`, Flash and Pro): count every checkpoint parameter class from the
/// revision's safetensors headers (logical FP4 elements; weight parameters only, with the
/// storage scales and the MTP layer's shared embedding/LM head reconciled separately), the
/// compressed CSA/HCA cache widths and the token-id hash routing of the first `num_hash_layers`.
#[test]
#[allow(clippy::too_many_lines)] // a table of checkpoint cases
fn deepseek_v4_matches_checkpoint_elements() {
    struct Case {
        name: &'static str,
        main: u64,
        mtp: u64,
        main_scales: u64,
        mtp_scales: u64,
        total_logical: u64,
        mhc_main: u64,
        kv_per_token: u64,
        csa: u32,
        hca: u32,
        window_only: u32,
        experts: u32,
        hidden: u32,
        heads: u32,
        o_groups: u32,
        router: u64,
        hash_table: u64,
        norm: u64,
        attn_qkv: u64,
        attn_out: u64,
        expert: u64,
        shared: u64,
    }
    let cases = [
        Case {
            name: "deepseek-v4-flash",
            main: 284_334_567_511,
            mtp: 6_610_048_891,
            main_scales: 8_657_400_960,
            mtp_scales: 201_336_704,
            total_logical: 299_803_354_066,
            mhc_main: 33_884_439,
            kv_per_token: 4_464,
            csa: 21,
            hca: 20,
            window_only: 2,
            experts: 256,
            hidden: 4096,
            heads: 64,
            o_groups: 8,
            router: 45_099_008,
            hash_table: 2_327_040,
            norm: 1_867_072,
            attn_qkv: 2_199_126_016,
            attn_out: 2_885_681_152,
            expert: 277_025_390_592,
            shared: 1_082_130_432,
        },
        Case {
            name: "deepseek-v4-pro",
            main: 1_572_999_528_803,
            mtp: 25_840_145_979,
            main_scales: 48_357_516_352,
            mtp_scales: 792_752_064,
            total_logical: 1_647_989_943_198,
            mhc_main: 84_069_603,
            kv_per_token: 4_924,
            csa: 30,
            hca: 31,
            window_only: 0,
            experts: 384,
            hidden: 7168,
            heads: 128,
            o_groups: 16,
            router: 167_925_504,
            hash_table: 2_327_040,
            norm: 3_234_688,
            attn_qkv: 8_205_238_272,
            attn_out: 11_257_511_936,
            expert: 1_547_396_186_112,
            shared: 4_029_677_568,
        },
    ];
    for c in cases {
        let m = spec(c.name);
        let s = m.summary();
        assert!(!m.tied_embeddings, "{}", c.name);
        assert_eq!(s.total_params, c.main, "{}", c.name);
        assert_eq!(s.mtp_params, c.mtp, "{}", c.name);
        // Reconcile with the pinned revision's safetensors headers (param_audit.md): every
        // logical tensor element is a weight parameter plus a storage `.scale` tensor.
        assert_eq!(
            s.total_params + s.mtp_params + c.main_scales + c.mtp_scales,
            c.total_logical,
            "{}",
            c.name
        );
        assert_eq!(s.kv_elements_per_token, c.kv_per_token, "{}", c.name);
        let count = |k: TensorClass| *s.params_by_class.get(&k).unwrap_or(&0);
        assert_eq!(count(TensorClass::Embedding), u64::from(129_280 * c.hidden));
        assert_eq!(count(TensorClass::LmHead), u64::from(129_280 * c.hidden));
        assert_eq!(count(TensorClass::AttnQkv), c.attn_qkv, "{}", c.name);
        assert_eq!(count(TensorClass::AttnOut), c.attn_out, "{}", c.name);
        assert_eq!(count(TensorClass::Expert), c.expert, "{}", c.name);
        assert_eq!(count(TensorClass::SharedExpert), c.shared, "{}", c.name);
        assert_eq!(count(TensorClass::Router), c.router, "{}", c.name);
        assert_eq!(count(TensorClass::HashTable), c.hash_table, "{}", c.name);
        assert_eq!(count(TensorClass::Norm), c.norm, "{}", c.name);
        assert_eq!(
            s.total_params,
            s.params_by_class.values().sum::<u64>() + c.mhc_main,
            "{}: mHC head + block vectors",
            c.name
        );
        let (mut csa, mut hca, mut window_only, mut hash) = (0u32, 0u32, 0u32, 0u32);
        for g in m.groups.iter().filter(|g| g.role == LayerRole::Decoder) {
            for i in g.start..g.end {
                match g.compressed {
                    Some(comp) if comp.ratio == 4 => {
                        csa += 1;
                        assert!(comp.overlap);
                        assert_eq!(comp.width, 512);
                        assert_eq!(comp.index_width, 128);
                    }
                    Some(comp) if comp.ratio == 128 => {
                        hca += 1;
                        assert!(!comp.overlap);
                        assert_eq!(comp.width, 512);
                        assert_eq!(comp.index_width, 0);
                    }
                    None => window_only += 1,
                    Some(_) => panic!("{}: unexpected compress ratio", c.name),
                }
                if let Ffn::Moe {
                    experts,
                    top_k,
                    router_bias,
                    hash_table,
                    ..
                } = g.ffn
                {
                    assert_eq!(experts, c.experts, "{}", c.name);
                    assert_eq!(top_k, 6);
                    if i < 3 {
                        hash += 1;
                        assert!(
                            !router_bias,
                            "{} layer {i}: hash layers have no bias",
                            c.name
                        );
                        assert_eq!(hash_table, Some(129_280 * 6), "{} layer {i}", c.name);
                    } else {
                        assert!(router_bias, "{} layer {i}: score router bias", c.name);
                        assert_eq!(hash_table, None, "{} layer {i}", c.name);
                    }
                } else {
                    panic!("{} layer {i}: not MoE", c.name);
                }
            }
        }
        assert_eq!(
            (csa, hca, window_only, hash),
            (c.csa, c.hca, c.window_only, 3),
            "{}",
            c.name
        );
        let decoder_layers: u32 = m
            .groups
            .iter()
            .filter(|g| g.role == LayerRole::Decoder)
            .map(|g| g.end - g.start)
            .sum();
        assert_eq!(decoder_layers, c.csa + c.hca + c.window_only, "{}", c.name);
        let mtp: Vec<_> = m
            .groups
            .iter()
            .filter(|g| g.role == LayerRole::Mtp)
            .collect();
        assert_eq!(mtp.len(), 1, "{}", c.name);
        assert_eq!(mtp[0].compressed, None, "{}", c.name);
        assert!(matches!(
            mtp[0].ffn,
            Ffn::Moe {
                router_bias: true,
                hash_table: None,
                ..
            }
        ));
        assert_eq!(m.hidden, c.hidden);
        let _ = (c.heads, c.o_groups);
    }
}

/// The pinned DeepSeek-V4 configs are the exact Hugging Face `config.json` bytes at their
/// README revisions, and the loader refuses an inconsistent compress-ratio list.
#[test]
fn deepseek_v4_config_parse_and_rejections() {
    for name in ["deepseek-v4-flash", "deepseek-v4-pro"] {
        let m = spec(name);
        assert_eq!(m.name, name);
    }
    let cfg = include_str!("../../../models/deepseek-v4-flash/config.json");
    let bad = cfg.replace("\"compress_ratios\": [", "\"compress_ratios\": [4, ");
    assert!(bad.contains("\"compress_ratios\": [4, "));
    let err = ModelSpec::from_hf_config_str("bad", &bad)
        .unwrap_err()
        .to_string();
    assert!(err.contains("compress_ratios"), "{err}");
}

#[test]
fn olmo2_full_width_qk_norm_and_untied_head() {
    let model = spec("olmo-2-0425-1b-instruct");
    assert!(!model.tied_embeddings);
    let s = model.summary();
    assert_eq!(s.total_params, 1_484_916_736);
    // 16 layers * (q_norm 2048 + k_norm 2048 + post_attn 2048 + post_ffn 2048) + final 2048
    let expected_norm = 16 * (2048 + 2048 + 2048 + 2048) + 2048;
    assert_eq!(s.params_by_class[&TensorClass::Norm], expected_norm);
}

/// MiniMax-M2 and M2.5 (`minimax_m2`). Element counts per stored dtype, summed from all 125
/// safetensors headers at each pinned revision, FP8 block scales (`weight_scale_inv`) left out:
/// attention and experts are FP8, embeddings, LM head and norms BF16, the router gate and its
/// `e_score_correction_bias` FP32. The index's `total_size` isn't a size of these files.
#[test]
fn minimax_m2_matches_checkpoint_elements_by_dtype() {
    use TensorClass::{AttnOut, AttnQkv, Embedding, Expert, LmHead, Norm, Router};
    for name in ["minimax-m2", "minimax-m2.5"] {
        let m = spec(name);
        let s = m.summary();
        let by = |c| s.params_by_class[&c];
        assert!(!m.tied_embeddings, "{name}");
        assert_eq!(
            by(AttnQkv) + by(AttnOut) + by(Expert),
            227_410_968_576,
            "{name}: FP8"
        );
        assert_eq!(
            by(Embedding) + by(LmHead) + by(Norm),
            1_230_021_632,
            "{name}: BF16"
        );
        assert_eq!(by(Router), 48_774_656, "{name}: FP32");
        assert_eq!(s.total_params, 228_689_764_864, "{name}");
        assert_eq!(s.kv_elements_per_token, 62 * 2 * 8 * 128, "{name}");
    }
}

#[test]
fn minimax_m2_refuses_unmodelled_variants() {
    let text = std::fs::read_to_string(config("minimax-m2.5")).unwrap();
    let good: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut linear = vec![1; 62];
    linear[0] = 0;
    for (field, value) in [
        ("head_dim", serde_json::Value::Null),
        ("attn_type_list", serde_json::json!(linear)),
        ("attn_type_list", serde_json::json!([1])),
        ("layer_types", serde_json::json!(["full_attention"])),
        ("sliding_window", serde_json::json!(4096)),
        ("shared_intermediate_size", serde_json::json!(1536)),
        ("use_qk_norm", serde_json::json!(false)),
        ("qk_norm_type", serde_json::json!("per_head")),
        ("use_routing_bias", serde_json::json!(false)),
        ("attention_bias", serde_json::json!(true)),
        ("mlp_bias", serde_json::json!(true)),
        ("num_experts_per_tok", serde_json::json!(257)),
    ] {
        let mut bad = good.clone();
        bad[field] = value;
        let err = ModelSpec::from_hf_config_str("bad", &bad.to_string())
            .unwrap_err()
            .to_string();
        let named = if field == "qk_norm_type" {
            "use_qk_norm"
        } else {
            field
        };
        assert!(err.contains(named), "{field}: {err}");
    }
}

/// `baidu/ERNIE-4.5-21B-A3B-PT` at 87db95487941cb39592ee0abca3b9155a6d19c5c: layer 0 dense,
/// layers 1-27 MoE (64 routed experts and a shared expert two wide), one dense MTP layer. Every
/// tensor is BF16 except each MoE layer's router (`gate.weight` and
/// `moe_statics.e_score_correction_bias`) in FP32; the head is tied. The index's `total_size` is
/// 43,906,162,432 bytes.
#[test]
fn ernie45_moe_matches_checkpoint_bytes() {
    let m = spec("ernie-4.5-21b-a3b");
    let s = m.summary();
    assert!(m.tied_embeddings);
    assert_eq!(s.total_params, 21_825_437_888);
    assert_eq!(s.mtp_params, 123_217_920);
    let elements = s.total_params + s.mtp_params;
    assert_eq!(elements, 21_948_655_808);
    let f32_elements = s.params_by_class[&TensorClass::Router];
    assert_eq!(f32_elements, 27 * (64 * 2560 + 64));
    assert_eq!(elements - f32_elements, 21_944_230_400);
    assert_eq!(
        2 * (elements - f32_elements) + 4 * f32_elements,
        43_906_162_432
    );
    assert_eq!(s.layers, 28);
    assert_eq!(s.kv_elements_per_token, 28 * 2 * 4 * 128);

    assert_eq!(m.groups.len(), 3);
    let [dense, moe, mtp] = [m.groups[0], m.groups[1], m.groups[2]];
    assert_eq!((dense.start, dense.end), (0, 1));
    assert!(matches!(
        dense.ffn,
        Ffn::Dense {
            intermediate: 12288,
            ..
        }
    ));
    assert_eq!((moe.start, moe.end), (1, 28));
    assert!(matches!(
        moe.ffn,
        Ffn::Moe {
            experts: 64,
            top_k: 6,
            expert_intermediate: 1536,
            shared_intermediate: 3072,
            router_bias: true,
            ..
        }
    ));
    assert_eq!(mtp.role, LayerRole::Mtp);
    assert_eq!((mtp.start, mtp.end), (28, 29));
    assert_eq!(mtp.ffn, dense.ffn);
    assert_eq!(mtp.mtp_norms(), 2); // mtp_emb_norm and mtp_hidden_norm only
}

/// `baidu/ERNIE-4.5-VL-28B-A3B-PT`'s MoE field shapes (one entry per modality, under its own
/// `model_type`) are reported as unsupported, not as a type error.
#[test]
fn ernie45_vl_is_unsupported() {
    let mut c: serde_json::Value = serde_json::from_str(include_str!(
        "../../../models/ernie-4.5-21b-a3b/config.json"
    ))
    .unwrap();
    c["model_type"] = "ernie4_5_moe_vl".into();
    c["moe_intermediate_size"] = serde_json::json!([1536, 512]);
    c["moe_num_experts"] = serde_json::json!([64, 64]);
    c["moe_layer_start_index"] = serde_json::json!([1, 1]);
    c["moe_layer_end_index"] = serde_json::json!([29, 28]);
    let err = ModelSpec::from_hf_config_str("vl", &c.to_string()).unwrap_err();
    assert!(
        matches!(&err, lamport_core::model::hf::SpecError::Unsupported(t) if t == "ernie4_5_moe_vl"),
        "{err}"
    );
}

/// ERNIE's MoE layer range (end -1 = last layer, interval on `i + 1`) and the refusals.
#[test]
fn ernie45_moe_layer_range_and_rejections() {
    let base = include_str!("../../../models/ernie-4.5-21b-a3b/config.json");
    let with = |key: &str, value: serde_json::Value| {
        let mut c: serde_json::Value = serde_json::from_str(base).unwrap();
        c[key] = value;
        ModelSpec::from_hf_config_str("ernie", &c.to_string())
    };
    let moe_layers = |m: &ModelSpec| -> Vec<u32> {
        m.decoder_groups()
            .filter(|g| matches!(g.ffn, Ffn::Moe { .. }))
            .flat_map(|g| g.start..g.end)
            .collect()
    };
    let m = with("moe_layer_end_index", (-1).into()).unwrap();
    assert_eq!(moe_layers(&m), (1..28).collect::<Vec<_>>());
    let m = with("moe_layer_end_index", 3.into()).unwrap();
    assert_eq!(moe_layers(&m), vec![1, 2, 3]);
    let m = with("moe_layer_interval", 2.into()).unwrap();
    assert_eq!(moe_layers(&m), (1..28).step_by(2).collect::<Vec<_>>());

    for (field, value) in [
        ("moe_num_experts", serde_json::json!([64, 64])),
        ("moe_intermediate_size", serde_json::json!([1536, 512])),
        ("moe_layer_start_index", serde_json::json!([1, 1])),
        ("moe_layer_end_index", serde_json::json!([27, 26])),
        ("use_bias", true.into()),
        ("vision_config", serde_json::json!({})),
        ("moe_layer_end_index", (-2).into()),
        ("moe_layer_interval", 0.into()),
        ("moe_k", 65.into()),
        ("moe_num_shared_experts", serde_json::Value::Null),
        ("moe_layer_start_index", (-1).into()),
        ("moe_layer_interval", (-1).into()),
        ("moe_num_shared_experts", (-1).into()),
        ("moe_num_shared_experts", (1 << 22).into()),
    ] {
        let err = with(field, value.clone()).unwrap_err();
        assert!(
            matches!(err, lamport_core::model::hf::SpecError::Field { field: f, .. } if f == field),
            "{field} = {value}: {err}"
        );
    }
}
