//! `launch_config` (engine profiles §3): one engine instance's parallel arguments per split.

use std::path::{Path, PathBuf};

use lamport_core::cost::Plan;
use lamport_core::engine::{Engine, EngineConfig, launch_config};
use lamport_core::machine::Machine;

fn machine(name: &str) -> Machine {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    Machine::load(root.join("machines").join(name))
        .unwrap()
        .machine
}

fn plan(tp: u32, dp: u32, pp: u32, ep: bool) -> Plan {
    Plan {
        tp,
        dp,
        pp,
        expert_parallel: ep,
        ..Plan::default()
    }
}

#[test]
fn replicas_are_separate_engines_with_dp_one() {
    for engine in [Engine::Vllm, Engine::Sglang] {
        let (replicas, c) = launch_config(&plan(2, 4, 1, false), engine, None);
        assert_eq!(replicas, 4);
        assert_eq!((c.tp, c.dp, c.pp, c.ep, c.attn_dp), (2, 1, 1, false, 1));
        assert_eq!(c.devices(), 2);
    }
}

#[test]
fn expert_parallel_is_one_instance_per_engine_mapping() {
    let (r, c) = launch_config(&plan(2, 4, 1, true), Engine::Vllm, None);
    assert_eq!((r, c.tp, c.dp, c.attn_dp, c.devices()), (1, 2, 4, 1, 8));
    let (r, c) = launch_config(&plan(2, 4, 1, true), Engine::Sglang, None);
    assert_eq!((r, c.tp, c.dp, c.attn_dp, c.devices()), (1, 8, 1, 4, 8));
}

#[test]
fn nodes_come_from_the_node_level() {
    // 8 GPUs in one node: an 8-device instance fits one node.
    let m = machine("h100x8-nvlink.yaml");
    let (_, c): (u32, EngineConfig) = launch_config(&plan(8, 1, 1, false), Engine::Vllm, Some(&m));
    assert_eq!(c.nnodes, 1);
    // No node or server level: the whole machine counts as one node.
    let m = machine("gb200-nvl72.yaml");
    let (_, c) = launch_config(&plan(8, 4, 1, true), Engine::Vllm, Some(&m));
    assert_eq!(c.nnodes, 1);
}
