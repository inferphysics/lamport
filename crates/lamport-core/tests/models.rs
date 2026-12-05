//! Model specs from the pinned HF configs in `models/` match the published checkpoint sizes.
#![allow(clippy::cast_precision_loss)]

use std::path::{Path, PathBuf};

use lamport_core::model::{AttnMode, LayerRole, ModelSpec, TensorClass};

fn config(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(name)
        .join("config.json")
}

fn spec(name: &str) -> ModelSpec {
    ModelSpec::from_hf_config_path(config(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Exact parameter counts: `total_size` from each checkpoint's `model.safetensors.index.json`
/// at the pinned revision, divided by 2 bytes (BF16 checkpoints).
#[test]
fn dense_and_moe_totals_are_exact() {
    for (name, total_size_bytes) in [
        ("llama-3.1-8b", 16_060_522_496_u64),
        ("llama-3.1-70b", 141_107_412_992),
        ("qwen3-30b-a3b", 61_064_245_248),
        // Hermes-3 fine-tune: identical architecture to Llama-3.1-405B (Meta's repo is gated).
        ("llama-3.1-405b", 811_706_777_600),
    ] {
        let s = spec(name).summary();
        assert_eq!(s.total_params, total_size_bytes / 2, "{name}");
    }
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
    assert!(
        index - bytes == 6_832,
        "residual {}",
        index as i64 - bytes as i64
    );
    assert_eq!(s.mtp_params, 0);
    assert_eq!(m.groups.len(), 2); // 1 dense, 60 MoE
    assert!(s.total_params > 1_000_000_000_000);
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
