//! Engine launch settings (`engine-launch-v1`): split mapping per engine, uneven stages, batch
//! caps, offload sizing, and refusal of what engines can't express.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::engine::{Engine, EngineLaunch, LaunchOptions};
use lamport_core::machine::{Machine, NumFormat};
use lamport_core::model::ModelSpec;
use lamport_core::model::facts::CheckpointFacts;
use lamport_core::plan::{PlanIr, Provenance, Workload};
use lamport_core::profile::EngineTarget;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fr(p: &[(&str, f64)]) -> BTreeMap<String, f64> {
    p.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect()
}

thread_local! {
    /// The model the test last loaded: launch helpers build its engine target.
    static MODEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

fn target(engine: Engine) -> EngineTarget {
    let model = MODEL.with(|m| m.borrow().clone());
    let path = root().join("models").join(model).join("config.json");
    let spec = ModelSpec::from_hf_config_path(&path).unwrap();
    EngineTarget::new(
        engine,
        &spec,
        CheckpointFacts::from_hf_config_path(&path).unwrap(),
    )
}

fn load(model: &str, machine: &str) -> (Inventory, Machine) {
    MODEL.with(|m| model.clone_into(&mut m.borrow_mut()));
    let spec =
        ModelSpec::from_hf_config_path(root().join("models").join(model).join("config.json"))
            .unwrap();
    let m = Machine::load(root().join("machines").join(format!("{machine}.yaml"))).unwrap();
    (Inventory::from_spec(&spec), m.machine)
}

fn provenance(concurrency: u32) -> Provenance {
    Provenance {
        lamport_version: lamport_core::VERSION.into(),
        machine: "test".into(),
        machine_sha256: "test".into(),
        model: "test".into(),
        config_sha256: "test".into(),
        calibration: "uncalibrated".into(),
        engine: None,
        workload: Workload {
            concurrency,
            mean_context: 2048.0,
            tpot_target_s: None,
            file_sha256: None,
        },
        split_space: None,
        bound: None,
    }
}

fn launch(cm: &CostModel<'_>, plan: &Plan, b: u32, engine: Engine) -> EngineLaunch {
    let state = State {
        contexts: vec![2048.0; b as usize],
        ..State::default()
    };
    let step = cm.step(plan, &state, false).unwrap();
    let ir = PlanIr::build(cm, plan, &step, provenance(b)).unwrap();
    let opts = LaunchOptions {
        max_model_len: Some(8192),
        ..LaunchOptions::default()
    };
    EngineLaunch::build(cm, plan, &ir, &target(engine), &opts).unwrap()
}

fn flag<'a>(l: &'a EngineLaunch, name: &str) -> Option<&'a str> {
    l.args
        .iter()
        .position(|a| a == name)
        .and_then(|i| l.args.get(i + 1))
        .map(String::as_str)
}

fn hbm_only() -> Plan {
    Plan {
        default_placement: Some(fr(&[("hbm", 1.0)])),
        placement: [("kv".to_owned(), fr(&[("hbm", 1.0)]))]
            .into_iter()
            .collect(),
        ..Plan::default()
    }
}

#[test]
fn dense_dp_becomes_replicas() {
    let (inv, m) = load("llama-3.1-8b", "h100x8-nvlink");
    let cm = CostModel::new(&inv, &m, Calib::default());
    let plan = Plan {
        tp: 2,
        dp: 4,
        ..hbm_only()
    };
    for e in [Engine::Vllm, Engine::Sglang] {
        let l = launch(&cm, &plan, 32, e);
        assert_eq!((l.replicas, l.devices_per_replica), (4, 2));
        assert!(l.realisable, "{:?}", l.unrealised);
        assert!(l.env.is_empty());
        assert!(
            !l.args
                .iter()
                .any(|a| a.contains("data-parallel") || a.contains("dp-size"))
        );
    }
    let v = launch(&cm, &plan, 32, Engine::Vllm);
    assert_eq!(flag(&v, "--tensor-parallel-size"), Some("2"));
    assert_eq!(flag(&v, "--max-num-seqs"), Some("8"));
    assert_eq!(flag(&v, "--max-model-len"), Some("8192"));
    assert_eq!(flag(&v, "--dtype"), Some("bfloat16"));
    let s = launch(&cm, &plan, 32, Engine::Sglang);
    assert_eq!(flag(&s, "--tp-size"), Some("2"));
    assert_eq!(flag(&s, "--max-running-requests"), Some("8"));
    assert_eq!(flag(&s, "--context-length"), Some("8192"));
}

#[test]
fn uneven_stages_set_the_partition_variable() {
    let (inv, m) = load("llama-3.1-70b", "h100x8-nvlink");
    let cm = CostModel::new(&inv, &m, Calib::default());
    let plan = Plan {
        tp: 2,
        pp: 4,
        groups_in_flight: 2,
        stage_layers: Some(vec![19, 20, 20, 21]),
        ..hbm_only()
    };
    let v = launch(&cm, &plan, 16, Engine::Vllm);
    assert_eq!(v.env["VLLM_PP_LAYER_PARTITION"], "19,20,20,21");
    assert_eq!(flag(&v, "--pipeline-parallel-size"), Some("4"));
    assert!(v.approximations.iter().any(|a| a.contains("in-flight")));
    let s = launch(&cm, &plan, 16, Engine::Sglang);
    assert_eq!(s.env["SGLANG_PP_LAYER_PARTITION"], "19,20,20,21");
    assert_eq!(flag(&s, "--pp-size"), Some("4"));
    // 16 requests in 2 groups in flight.
    assert_eq!(flag(&s, "--pp-max-micro-batch-size"), Some("8"));
}

#[test]
fn expert_parallel_maps_per_engine() {
    let (inv, m) = load("qwen3-30b-a3b", "h100x8-nvlink");
    let cm = CostModel::new(&inv, &m, Calib::default());
    let plan = Plan {
        tp: 2,
        dp: 4,
        expert_parallel: true,
        ..hbm_only()
    };
    let v = launch(&cm, &plan, 64, Engine::Vllm);
    assert_eq!((v.replicas, v.devices_per_replica), (1, 8));
    assert_eq!(flag(&v, "--tensor-parallel-size"), Some("2"));
    assert_eq!(flag(&v, "--data-parallel-size"), Some("4"));
    assert!(v.args.iter().any(|a| a == "--enable-expert-parallel"));
    // vLLM's max_num_seqs is per DP rank.
    assert_eq!(flag(&v, "--max-num-seqs"), Some("16"));
    let s = launch(&cm, &plan, 64, Engine::Sglang);
    assert_eq!((s.replicas, s.devices_per_replica), (1, 8));
    assert_eq!(flag(&s, "--tp-size"), Some("8"));
    assert_eq!(flag(&s, "--attn-dp-size"), Some("4"));
    assert_eq!(flag(&s, "--ep-size"), Some("8"));
    assert_eq!(flag(&s, "--max-running-requests"), Some("64"));
}

#[test]
fn offload_is_the_fullest_stage_outside_hbm() {
    let (inv, m) = load("llama-3.1-70b", "h100x8-nvlink");
    let cm = CostModel::new(&inv, &m, Calib::default());
    let plan = Plan {
        tp: 2,
        pp: 2,
        default_placement: Some(fr(&[("hbm", 0.7), ("host", 0.3)])),
        placement: [("kv".to_owned(), fr(&[("hbm", 1.0)]))]
            .into_iter()
            .collect(),
        ..Plan::default()
    };
    let want = cm
        .stage_weight_bytes(&plan)
        .unwrap()
        .iter()
        .map(|t| t["host"])
        .fold(0.0, f64::max)
        / (1024.0 * 1024.0 * 1024.0);
    let v = launch(&cm, &plan, 8, Engine::Vllm);
    let got: f64 = flag(&v, "--cpu-offload-gb").unwrap().parse().unwrap();
    assert!((got - want).abs() < 0.01, "{got} vs {want}");
    // 70B BF16 = 141 GB; 30% over 4 devices is roughly 10.6 GB per device (heads included).
    assert!((9.0..12.0).contains(&got), "{got}");
    let s = launch(&cm, &plan, 8, Engine::Sglang);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let ceil = want.ceil() as u64;
    assert_eq!(
        flag(&s, "--cpu-offload-gb"),
        Some(ceil.to_string().as_str())
    );
    assert!(v.realisable && s.realisable);
}

#[test]
fn refuses_what_engines_cannot_express() {
    let (inv, m) = load("llama-3.1-8b", "h100x8-nvlink");
    let cm = CostModel::new(&inv, &m, Calib::default());
    let host_kv = Plan {
        tp: 8,
        default_placement: Some(fr(&[("hbm", 1.0)])),
        placement: [("kv".to_owned(), fr(&[("host", 1.0)]))]
            .into_iter()
            .collect(),
        ..Plan::default()
    };
    let l = launch(&cm, &host_kv, 8, Engine::Vllm);
    assert!(!l.realisable && !l.unrealised.is_empty());
    let int4 = Plan {
        tp: 8,
        weight_format: NumFormat::Int4,
        compute_format: Some(NumFormat::Bf16),
        ..hbm_only()
    };
    let l = launch(&cm, &int4, 8, Engine::Sglang);
    assert!(!l.realisable);
    assert!(l.unrealised.iter().any(|u| u.contains("Int4")));
}

#[test]
fn every_split_accounts_for_all_devices() {
    let (inv, m) = load("qwen3-30b-a3b", "h100x8-nvlink");
    let cm = CostModel::new(&inv, &m, Calib::default());
    for (tp, dp, pp, ep) in [
        (1, 8, 1, true),
        (2, 2, 2, true),
        (4, 1, 2, false),
        (1, 4, 2, false),
        (8, 1, 1, true),
    ] {
        let plan = Plan {
            tp,
            dp,
            pp,
            expert_parallel: ep,
            ..hbm_only()
        };
        for e in [Engine::Vllm, Engine::Sglang] {
            let l = launch(&cm, &plan, 16, e);
            assert_eq!(
                l.replicas * l.devices_per_replica,
                plan.devices(),
                "{tp} {dp} {pp} {ep} {e:?}"
            );
        }
    }
}

#[test]
fn redundant_experts_enable_eplb() {
    let (inv, m) = load("qwen3-30b-a3b", "h100x8-nvlink");
    let cm = CostModel::new(&inv, &m, Calib::default());
    let plan = Plan {
        tp: 1,
        dp: 8,
        expert_parallel: true,
        redundant_experts: 16,
        ..hbm_only()
    };
    let v = launch(&cm, &plan, 64, Engine::Vllm);
    assert!(v.args.iter().any(|a| a == "--enable-eplb"));
    assert_eq!(
        flag(&v, "--eplb-config"),
        Some("{\"num_redundant_experts\": 16}")
    );
    let s = launch(&cm, &plan, 64, Engine::Sglang);
    assert_eq!(flag(&s, "--ep-num-redundant-experts"), Some("16"));
    assert!(s.args.iter().any(|a| a == "--enable-eplb"));
    assert!(v.realisable && s.realisable);
}

fn launch_opts(
    cm: &CostModel<'_>,
    plan: &Plan,
    engine: Engine,
    opts: &LaunchOptions,
) -> EngineLaunch {
    let state = State {
        contexts: vec![2048.0; 16],
        ..State::default()
    };
    let step = cm.step(plan, &state, false).unwrap();
    let ir = PlanIr::build(cm, plan, &step, provenance(16)).unwrap();
    EngineLaunch::build(cm, plan, &ir, &target(engine), opts).unwrap()
}

/// Prefill/decode pools: each engine's role flags as read from source at the verified releases,
/// a token budget instead of a batch cap on prefill, and the pool's devices, ports and size.
#[test]
fn disaggregated_roles() {
    use lamport_core::engine::PdRole;
    let (inv, m) = load("qwen3-30b-a3b", "h100x8-nvlink");
    let cm = CostModel::new(&inv, &m, Calib::default());
    let ep = Plan {
        tp: 2,
        dp: 2,
        expert_parallel: true,
        ..hbm_only()
    };
    let pre = LaunchOptions {
        role: Some(PdRole::Prefill),
        prefill_chunk: Some(4096),
        instances: 1,
        port: Some(8100),
        ..LaunchOptions::default()
    };
    let dec = LaunchOptions {
        role: Some(PdRole::Decode),
        instances: 1,
        first_device: 4,
        port: Some(8200),
        ..LaunchOptions::default()
    };

    let p = launch_opts(&cm, &ep, Engine::Vllm, &pre);
    assert_eq!(
        flag(&p, "--kv-transfer-config"),
        Some(r#"{"kv_connector": "NixlConnector", "kv_role": "kv_producer"}"#)
    );
    assert_eq!(flag(&p, "--max-num-batched-tokens"), Some("4096"));
    assert_eq!(flag(&p, "--max-num-seqs"), Some("256"));
    assert_eq!(p.env["VLLM_NIXL_SIDE_CHANNEL_PORT"], "5600");
    assert_eq!(
        (p.role, p.first_device, p.port),
        (Some(PdRole::Prefill), 0, Some(8100))
    );

    let d = launch_opts(&cm, &ep, Engine::Vllm, &dec);
    assert!(
        flag(&d, "--kv-transfer-config")
            .unwrap()
            .contains("kv_consumer")
    );
    assert_eq!(flag(&d, "--max-num-batched-tokens"), None);
    assert_eq!(flag(&d, "--max-num-seqs"), Some("8")); // 16 requests over 2 DP ranks
    assert_eq!(d.env["VLLM_NIXL_SIDE_CHANNEL_PORT"], "5700");
    assert_eq!(d.first_device, 4);

    let sp = launch_opts(&cm, &ep, Engine::Sglang, &pre);
    assert_eq!(flag(&sp, "--disaggregation-mode"), Some("prefill"));
    // SGLang divides the chunk by --attn-dp-size, so the per-rank chunk stays 4096.
    assert_eq!(flag(&sp, "--chunked-prefill-size"), Some("8192"));
    assert_eq!(flag(&sp, "--max-running-requests"), None);
    let sd = launch_opts(&cm, &ep, Engine::Sglang, &dec);
    assert_eq!(flag(&sd, "--disaggregation-mode"), Some("decode"));

    // A pool of three instances of a 2-replica plan launches six replicas.
    let dense = Plan {
        tp: 2,
        dp: 2,
        ..hbm_only()
    };
    let pool = LaunchOptions {
        instances: 3,
        ..LaunchOptions::default()
    };
    let l = launch_opts(&cm, &dense, Engine::Vllm, &pool);
    assert_eq!((l.replicas, l.devices_per_replica), (6, 2));
    assert!(l.role.is_none() && flag(&l, "--kv-transfer-config").is_none());
}
