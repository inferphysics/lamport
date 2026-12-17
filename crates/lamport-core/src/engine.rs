//! Engine launch settings from a plan (`engine-launch-v1`, requirement P12): the argv and
//! environment that make vLLM or SGLang run the planned split, formats, batch caps and weight
//! offload, plus an explicit list of what the engine cannot express.
//!
//! The mapping was read from the engines' source at [`VLLM_VERIFIED`] (`vllm/engine/arg_utils.py`,
//! `vllm/config/`, `vllm/envs.py`) and [`SGLANG_VERIFIED`] (`python/sglang/srt/server_args.py`
//! and its argument groups). The two engines use the same words for different
//! things, so each is mapped from the plan, never flag-for-flag:
//!
//! - **Lamport split.** Devices = `tp · dp · pp`. TP innermost; `dp` attention-DP ranks per stage;
//!   with expert parallelism, whole experts over the `tp · dp` devices of a stage.
//! - **No EP:** the `dp` ranks are independent copies of a `tp × pp` pipeline, so the launch is
//!   `dp` replicas of one `tp × pp` engine instance (valid on both engines, any node count).
//! - **EP, vLLM:** `--tensor-parallel-size tp --data-parallel-size dp --enable-expert-parallel`;
//!   vLLM's EP group is TP × DP, PP excluded, which is exactly Lamport's.
//! - **EP, SGLang:** attention DP sits inside the TP group and adds no GPUs, so
//!   `--tp-size tp·dp --attn-dp-size dp --ep-size tp·dp`.
//! - **Uneven stages:** `VLLM_PP_LAYER_PARTITION` / `SGLANG_PP_LAYER_PARTITION`, always set when
//!   `pp > 1` because the engines' default remainder rules differ from each other and from ours.
//! - **Prefill/decode pools** (`lamport pd`): vLLM `--kv-transfer-config` with `NixlConnector`
//!   and `kv_role` `kv_producer` / `kv_consumer` (`vllm/config/kv_transfer.py`), with
//!   `VLLM_NIXL_SIDE_CHANNEL_PORT`; SGLang `--disaggregation-mode prefill|decode`
//!   (`srt/arg_groups/fields/disagg.py`). Prefill instances get a token budget per step
//!   (`--max-num-batched-tokens` / `--chunked-prefill-size`) instead of the decode batch cap.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cost::{CostError, CostModel, Plan};
use crate::machine::{Machine, NumFormat};
use crate::plan::{PlanIr, Provenance, Realisation};

/// Engine versions whose source the mapping was checked against.
pub const VLLM_VERIFIED: &str = "vLLM v0.34.0 (62d4bc3c)";
/// See [`VLLM_VERIFIED`].
pub const SGLANG_VERIFIED: &str = "SGLang v1.0.0 (168f85b3)";

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Schema tag of the launch settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum LaunchSchema {
    /// Version 1.
    #[serde(rename = "engine-launch-v1")]
    EngineLaunchV1,
}

/// A serving engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Engine {
    /// vLLM (`vllm serve <model> ARGS`).
    Vllm,
    /// SGLang (`python -m sglang.launch_server --model-path <model> ARGS`).
    Sglang,
}

impl Engine {
    /// Parse `"vllm"` or `"sglang"`.
    ///
    /// # Errors
    /// For any other name.
    pub fn parse(s: &str) -> Result<Self, CostError> {
        match s {
            "vllm" => Ok(Self::Vllm),
            "sglang" => Ok(Self::Sglang),
            o => Err(CostError::Plan(format!(
                "unknown engine {o:?} (vllm, sglang)"
            ))),
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
        }
    }
}

/// The side of a prefill/decode disaggregated deployment an instance serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PdRole {
    /// Runs prompts and sends their KV to a decode instance.
    Prefill,
    /// Receives KV and generates tokens.
    Decode,
}

/// Base of `VLLM_NIXL_SIDE_CHANNEL_PORT` per role; `lamport serve` adds an offset per replica.
pub const NIXL_SIDE_CHANNEL_PORT: [u32; 2] = [5600, 5700];

/// Settings the plan doesn't fix.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct LaunchOptions {
    /// Longest request the instance must accept, tokens (`--max-model-len` / `--context-length`).
    /// The plan only knows the mean context.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<u32>,
    /// Prefill/decode role, for disaggregated pools.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<PdRole>,
    /// Prefill tokens per step on a prefill instance.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_chunk: Option<u32>,
    /// Instances of the plan to launch (a pool); each may itself be several replicas.
    pub instances: u32,
    /// First device of the launch (pools share a machine).
    pub first_device: u32,
    /// HTTP port of the first replica; the engine's default when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u32>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            max_model_len: None,
            role: None,
            prefill_chunk: None,
            instances: 1,
            first_device: 0,
            port: None,
        }
    }
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// One engine instance's parallel arguments, as written to its argv (`engine-profiles.md` §3).
/// Legality is evaluated on this, not on Lamport's split, so the two can't disagree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    /// The engine.
    pub engine: Engine,
    /// `--tensor-parallel-size` (vLLM) / `--tp-size` (SGLang).
    pub tp: u32,
    /// DP ranks inside this instance (vLLM `--data-parallel-size`); 1 for independent replicas.
    pub dp: u32,
    /// Pipeline stages.
    pub pp: u32,
    /// Expert parallelism enabled.
    pub ep: bool,
    /// SGLang `--attn-dp-size` (attention DP inside the TP group); 1 otherwise.
    pub attn_dp: u32,
    /// Nodes the instance spans.
    pub nnodes: u32,
}

impl EngineConfig {
    /// Devices one instance occupies. SGLang's attention DP sits inside its TP group.
    #[must_use]
    pub fn devices(&self) -> u32 {
        match self.engine {
            Engine::Vllm => self.tp * self.dp * self.pp,
            Engine::Sglang => self.tp * self.pp,
        }
    }
}

/// The engine instances that run `plan`: how many identical replicas, and each one's
/// [`EngineConfig`]. Without expert parallelism the plan's `dp` ranks are independent replicas,
/// each launched with DP 1; with it, one instance holds them: vLLM `tp, dp`, SGLang `tp·dp` with
/// attention DP `dp` (EP over `tp·dp` either way). `nnodes` counts the machine's `node` or
/// `server` topology units the instance spans, and is 1 when the file has no such level or no
/// machine is given.
#[must_use]
pub fn launch_config(
    plan: &Plan,
    engine: Engine,
    machine: Option<&Machine>,
) -> (u32, EngineConfig) {
    let (tp, dp, pp) = (plan.tp.max(1), plan.dp.max(1), plan.pp.max(1));
    let one = |tp, dp, ep, attn_dp| EngineConfig {
        engine,
        tp,
        dp,
        pp,
        ep,
        attn_dp,
        nnodes: 1,
    };
    let (replicas, mut c) = match (plan.expert_parallel, engine) {
        (false, _) => (dp, one(tp, 1, false, 1)),
        (true, Engine::Vllm) => (1, one(tp, dp, true, 1)),
        (true, Engine::Sglang) => (1, one(tp * dp, 1, true, dp)),
    };
    if let Some(m) = machine {
        c.nnodes = c.devices().div_ceil(devices_per_node(m));
    }
    (replicas, c)
}

/// Devices per host: the product of topology units up to the first `node` or `server` level;
/// the whole machine when it has none.
fn devices_per_node(m: &Machine) -> u32 {
    let mut n = 1u32;
    for level in &m.topology {
        n = n.saturating_mul(level.devices.max(1));
        if matches!(level.level.as_str(), "node" | "server") {
            return n;
        }
    }
    n
}

/// Hand-coded refusals for an engine without a profile yet (SGLang, until the engine profiles'
/// step R4), beyond whole-unit sharding ([`crate::cost::Inventory::tp_units`], checked for
/// every engine by the search); one message per broken rule, empty when the engine accepts the
/// split. vLLM's rules are in its profile (`engines/vllm/`, [`crate::profile`]).
///
/// - SGLang's fused MoE requires the expert slots to divide over the EP group
///   (`layers/moe/fused_moe_triton/layer.py`); vLLM places uneven experts.
#[must_use]
pub fn refusals(model: &crate::cost::Inventory, plan: &Plan, engine: Engine) -> Vec<String> {
    let (_, c) = launch_config(plan, engine, None);
    let mut out = Vec::new();
    if engine == Engine::Sglang {
        let experts = model.layers.iter().find_map(|l| l.moe.map(|m| m.experts));
        if let Some(e) = experts.filter(|_| c.ep) {
            let slots = e + plan.redundant_experts;
            if !slots.is_multiple_of(c.tp) {
                out.push(format!(
                    "experts: SGLang requires {slots} expert slots to divide over EP {}",
                    c.tp
                ));
            }
        }
    }
    out
}

/// Launch settings for one engine (`engine-launch-v1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EngineLaunch {
    /// Always `engine-launch-v1`.
    pub schema: LaunchSchema,
    /// Target engine.
    pub engine: Engine,
    /// Engine version the flag mapping was verified against.
    pub verified_against: String,
    /// Identical instances to launch (each with `args` and `env`), behind one router.
    pub replicas: u32,
    /// Devices per instance.
    pub devices_per_replica: u32,
    /// Prefill/decode role (disaggregated pools only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<PdRole>,
    /// Device of replica 0; replica `i` uses `[first_device + i·d, first_device + (i+1)·d)`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub first_device: u32,
    /// HTTP port of replica 0 (replica `i` uses `port + i`); the engine's default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<u32>,
    /// Arguments after the model (`vllm serve <model> ...`; SGLang: after `--model-path <model>`).
    pub args: Vec<String>,
    /// Environment for every worker of the instance.
    pub env: BTreeMap<String, String>,
    /// Whether the engine can run the plan as planned (possibly rounded, see `approximations`).
    pub realisable: bool,
    /// What the engine rounds (realised, but not exactly as planned).
    pub approximations: Vec<String>,
    /// What the engine cannot express. Non-empty means `realisable` may be false.
    pub unrealised: Vec<String>,
    /// Plan IR provenance, unchanged.
    pub provenance: Provenance,
}

/// Ranks vLLM accepts for `--max-lora-rank` (`vllm/config/lora.py`, `MaxLoRARanks`).
pub const VLLM_LORA_RANKS: [u32; 9] = [1, 8, 16, 32, 64, 128, 256, 320, 512];

/// LoRA serving flags: slots, rank and the target modules the cost model charges for
/// (`inventory::LoraDims`). `Err` names what the engine can't express.
fn lora_args(
    engine: Engine,
    l: crate::cost::Lora,
    targets: &[&str],
    args: &mut Vec<String>,
    approximations: &mut Vec<String>,
) -> Result<(), String> {
    if targets.is_empty() {
        return Err("LoRA: the model has no attention or MLP modules to target".to_owned());
    }
    args.push("--enable-lora".to_owned());
    match engine {
        Engine::Vllm => {
            if !VLLM_LORA_RANKS.contains(&l.rank) {
                return Err(format!(
                    "LoRA rank {}: vLLM accepts --max-lora-rank in {VLLM_LORA_RANKS:?}",
                    l.rank
                ));
            }
            arg(args, "--max-loras", &l.adapters);
        }
        Engine::Sglang => {
            arg(args, "--max-loras-per-batch", &l.adapters);
            approximations.push(
                "SGLang counts base-model requests as one of its --max-loras-per-batch slots: \
                 with base requests in the batch, one fewer adapter is resident"
                    .to_owned(),
            );
        }
    }
    arg(args, "--max-lora-rank", &l.rank);
    args.push("--lora-target-modules".to_owned());
    args.extend(targets.iter().map(|t| (*t).to_owned()));
    approximations.push(format!(
        "LoRA: {} adapter slots of rank {} preallocated in BF16 on the attention{} modules; \
         the engine loads adapters at run time (--lora-modules / --lora-paths or its API)",
        l.adapters,
        l.rank,
        if targets.contains(&"gate_proj") {
            " and MLP"
        } else {
            ""
        }
    ));
    Ok(())
}

fn arg(args: &mut Vec<String>, flag: &str, value: &dyn std::fmt::Display) {
    args.push(flag.to_owned());
    args.push(value.to_string());
}

impl EngineLaunch {
    /// Build the launch settings for `target`'s engine from a plan and its IR. O(layers × tensors).
    ///
    /// # Errors
    /// If the plan is invalid for the cost model's model or machine.
    #[allow(clippy::too_many_lines)]
    pub fn build(
        cm: &CostModel<'_>,
        plan: &Plan,
        ir: &PlanIr,
        target: &crate::profile::EngineTarget,
        opts: &LaunchOptions,
    ) -> Result<Self, CostError> {
        let engine = target.engine;
        let (tp, dp, pp) = (plan.tp, plan.dp, plan.pp);
        let mut args = Vec::new();
        let mut env = BTreeMap::new();
        let mut approximations = Vec::new();
        let mut unrealised = Vec::new();
        let mut realisable = !matches!(ir.realisable.get(engine.key()), Some(Realisation::None));
        if !realisable {
            unrealised.push(
                "placement keeps active KV outside GPU memory or tiers experts individually; \
                 engines decode only from device-resident KV"
                    .to_owned(),
            );
        }

        let refused = target.refusals(cm.model, plan);
        if !refused.is_empty() {
            realisable = false;
            unrealised.extend(refused);
        }

        // Split: one instance's argv from `launch_config`, the same mapping legality uses.
        let (plan_replicas, cfg) = launch_config(plan, engine, Some(cm.mv.m));
        let devices_per_replica = cfg.devices();
        match engine {
            Engine::Vllm => {
                arg(&mut args, "--tensor-parallel-size", &cfg.tp);
                if cfg.dp > 1 {
                    arg(&mut args, "--data-parallel-size", &cfg.dp);
                }
                if cfg.ep {
                    args.push("--enable-expert-parallel".to_owned());
                }
            }
            Engine::Sglang => {
                arg(&mut args, "--tp-size", &cfg.tp);
                if cfg.attn_dp > 1 {
                    arg(&mut args, "--attn-dp-size", &cfg.attn_dp);
                    if cm.model.layers.iter().any(|l| l.moe.is_none()) {
                        approximations.push(format!(
                            "dense (non-MoE) layers: SGLang shards them over the TP group of {} \
                             devices; the plan costs them as {dp} replicas of TP {tp}",
                            cfg.tp
                        ));
                    }
                }
                if cfg.ep {
                    arg(&mut args, "--ep-size", &cfg.tp);
                }
            }
        }
        let replicas = plan_replicas * opts.instances.max(1);
        if pp > 1 {
            match engine {
                Engine::Vllm => arg(&mut args, "--pipeline-parallel-size", &pp),
                Engine::Sglang => arg(&mut args, "--pp-size", &pp),
            }
            let parts: Vec<String> = ir
                .split
                .stages
                .iter()
                .map(|s| (s.layers.end - s.layers.start).to_string())
                .collect();
            let var = match engine {
                Engine::Vllm => "VLLM_PP_LAYER_PARTITION",
                Engine::Sglang => "SGLANG_PP_LAYER_PARTITION",
            };
            env.insert(var.to_owned(), parts.join(","));
        }

        // Batch caps: the planned concurrency, per engine scheduler.
        let total = ir.provenance.workload.concurrency.max(1);
        let per_rank = total.div_ceil(if engine == Engine::Vllm && cfg.ep {
            cfg.dp
        } else {
            plan_replicas
        });
        if opts.role == Some(PdRole::Prefill) {
            // A prefill instance is sized by tokens per step, not by a decode batch.
            let chunk = opts.prefill_chunk.unwrap_or(8192).max(1);
            match engine {
                Engine::Vllm => {
                    arg(&mut args, "--max-num-batched-tokens", &chunk);
                    // vLLM requires max_num_batched_tokens >= max_num_seqs.
                    arg(&mut args, "--max-num-seqs", &chunk.min(256));
                }
                Engine::Sglang => {
                    // SGLang divides the chunk by the attention-DP size (server_args hook).
                    let attn_dp = cfg.attn_dp;
                    arg(&mut args, "--chunked-prefill-size", &(chunk * attn_dp));
                }
            }
        } else {
            match engine {
                Engine::Vllm => arg(&mut args, "--max-num-seqs", &per_rank),
                Engine::Sglang => arg(&mut args, "--max-running-requests", &per_rank),
            }
        }
        if let Some(role) = opts.role {
            match engine {
                Engine::Vllm => {
                    let kv_role = match role {
                        PdRole::Prefill => "kv_producer",
                        PdRole::Decode => "kv_consumer",
                    };
                    arg(
                        &mut args,
                        "--kv-transfer-config",
                        &format!(
                            "{{\"kv_connector\": \"NixlConnector\", \"kv_role\": \"{kv_role}\"}}"
                        ),
                    );
                    let base = NIXL_SIDE_CHANNEL_PORT[usize::from(role == PdRole::Decode)];
                    env.insert("VLLM_NIXL_SIDE_CHANNEL_PORT".to_owned(), base.to_string());
                    approximations.push(
                        "KV moves from prefill to decode over NIXL (UCX); vLLM has no built-in \
                         P/D router, so requests go through a proxy that sends each to a \
                         prefill instance and then a decode instance"
                            .to_owned(),
                    );
                }
                Engine::Sglang => {
                    let mode = match role {
                        PdRole::Prefill => "prefill",
                        PdRole::Decode => "decode",
                    };
                    arg(&mut args, "--disaggregation-mode", &mode);
                    approximations.push(
                        "KV moves with SGLang's default transfer backend (mooncake); requests \
                         go through sgl-router, which reads each server's role"
                            .to_owned(),
                    );
                }
            }
        }
        let g = plan.groups_in_flight;
        if pp > 1 {
            match engine {
                Engine::Sglang => {
                    // SGLang keeps micro-batches of this size in flight (pp + async depth).
                    arg(
                        &mut args,
                        "--pp-max-micro-batch-size",
                        &per_rank.div_ceil(g).max(1),
                    );
                    if g > pp {
                        arg(&mut args, "--pp-async-batch-depth", &(g - pp));
                    }
                }
                Engine::Vllm if g != pp => approximations.push(format!(
                    "{g} in-flight groups planned; vLLM has no flag for pipeline micro-batches"
                )),
                Engine::Vllm => {}
            }
        }
        if let Some(len) = opts.max_model_len {
            match engine {
                Engine::Vllm => arg(&mut args, "--max-model-len", &len),
                Engine::Sglang => arg(&mut args, "--context-length", &len),
            }
        }

        // Launch knobs the plan opted into (engine profiles): their flags, and what they change.
        for k in target.active_knobs() {
            args.extend(k.flag.iter().cloned());
            if !k.transparent {
                approximations.push(format!("{}: {}", k.name, k.note));
            }
        }

        // Formats.
        match plan.weight_format {
            NumFormat::Bf16 => arg(&mut args, "--dtype", &"bfloat16"),
            NumFormat::Fp16 => arg(&mut args, "--dtype", &"float16"),
            NumFormat::Fp8 => arg(&mut args, "--quantization", &"fp8"),
            f => {
                realisable = false;
                unrealised.push(format!(
                    "weight format {f:?}: no engine flag; needs a checkpoint pre-quantized to it"
                ));
            }
        }
        if let Some(f) = plan.expert_format.filter(|f| *f != plan.weight_format) {
            approximations.push(format!(
                "routed experts in {f:?}: no engine flag; {} reads them from the checkpoint's \
                 own quantization_config, so the checkpoint must store experts in {f:?}",
                engine.key()
            ));
        }
        let kv = match (engine, plan.kv_format) {
            (Engine::Vllm | Engine::Sglang, NumFormat::Bf16) => Some("bfloat16"),
            (Engine::Vllm, NumFormat::Fp16) => Some("float16"),
            (_, NumFormat::Fp8) => Some("fp8_e4m3"),
            (Engine::Vllm | Engine::Sglang, NumFormat::Nvfp4) => Some("nvfp4"),
            _ => None,
        };
        if cm.model.layers.iter().any(|l| l.ssm_state > 0) {
            // Linear-attention state: vLLM defaults to the model dtype, SGLang to FP32; set the
            // plan's explicitly on both.
            let flag = match engine {
                Engine::Vllm => "--mamba-ssm-cache-dtype",
                Engine::Sglang => "--mamba-ssm-dtype",
            };
            match plan.states_format() {
                NumFormat::Bf16 => arg(&mut args, flag, &"bfloat16"),
                NumFormat::Fp32 => arg(&mut args, flag, &"float32"),
                NumFormat::Fp16 => arg(&mut args, flag, &"float16"),
                f => {
                    realisable = false;
                    unrealised.push(format!(
                        "recurrent state format {f:?} has no {} {flag} value",
                        engine.key()
                    ));
                }
            }
        }
        if let Some(l) = plan.lora {
            lora_args(
                engine,
                l,
                &cm.model.lora_targets,
                &mut args,
                &mut approximations,
            )
            .unwrap_or_else(|why| {
                realisable = false;
                unrealised.push(why);
            });
        }
        if let Some(v) = kv {
            arg(&mut args, "--kv-cache-dtype", &v);
        } else {
            realisable = false;
            unrealised.push(format!(
                "KV format {:?} has no {} --kv-cache-dtype value",
                plan.kv_format,
                engine.key()
            ));
        }

        // Weight offload: bytes outside the device's first tier on the fullest stage.
        let fast = cm.mv.first_tier();
        let offload = cm
            .stage_weight_bytes(plan)?
            .iter()
            .map(|t| {
                t.iter()
                    .filter(|(k, _)| *k != fast)
                    .map(|(_, b)| b)
                    .sum::<f64>()
            })
            .fold(0.0, f64::max);
        if offload > 0.0 {
            let gib = offload / GIB;
            match engine {
                // GiB per GPU, read zero-copy every forward pass.
                Engine::Vllm => arg(&mut args, "--cpu-offload-gb", &format!("{gib:.2}")),
                // Integer GB; rounded up so the planned bytes fit.
                Engine::Sglang => arg(&mut args, "--cpu-offload-gb", &format!("{:.0}", gib.ceil())),
            }
            approximations.push(format!(
                "weight placement realised as {gib:.2} GiB per device offloaded to host memory; \
                 the engine chooses which parameters, not the planned per-class fractions"
            ));
        }
        if plan.redundant_experts > 0 {
            let r = plan.redundant_experts;
            match engine {
                Engine::Vllm => {
                    args.push("--enable-eplb".to_owned());
                    arg(
                        &mut args,
                        "--eplb-config",
                        &format!("{{\"num_redundant_experts\": {r}}}"),
                    );
                }
                Engine::Sglang => {
                    arg(&mut args, "--ep-num-redundant-experts", &r);
                    args.push("--enable-eplb".to_owned());
                }
            }
            approximations.push(format!(
                "{r} redundant experts: the engine's EPLB rebalances from observed expert load; \
                 the plan assumes a static balanced placement from the workload's expert skew"
            ));
        }
        if plan.expert_tiers.is_some() {
            realisable = false;
            unrealised.push("per-expert tiers (cold-expert tiering is HAL-only)".to_owned());
        }

        Ok(Self {
            schema: LaunchSchema::EngineLaunchV1,
            engine,
            verified_against: match engine {
                Engine::Vllm => VLLM_VERIFIED,
                Engine::Sglang => SGLANG_VERIFIED,
            }
            .to_owned(),
            replicas,
            devices_per_replica,
            role: opts.role,
            first_device: opts.first_device,
            port: opts.port,
            args,
            env,
            realisable,
            approximations,
            unrealised,
            provenance: ir.provenance.clone(),
        })
    }

    /// The JSON Schema of the launch settings.
    pub fn json_schema() -> serde_json::Value {
        let s = schemars::generate::SchemaSettings::draft2020_12()
            .into_generator()
            .into_root_schema_for::<Self>();
        serde_json::to_value(s).unwrap_or(serde_json::Value::Null)
    }
}
