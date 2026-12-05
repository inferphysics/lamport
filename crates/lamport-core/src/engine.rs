//! Engine launch settings from a plan (`engine-launch-v1`, requirement P12): the argv and
//! environment that make vLLM or SGLang run the planned split, formats, batch caps and weight
//! offload, plus an explicit list of what the engine cannot express.
//!
//! The mapping was read from source (`research_notes/Lamport engine flags/flags.md`) for
//! [`VLLM_VERIFIED`] and [`SGLANG_VERIFIED`]. The two engines use the same words for different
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

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cost::{CostError, CostModel, Plan};
use crate::machine::NumFormat;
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

/// Settings the plan doesn't fix.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LaunchOptions {
    /// Longest request the instance must accept, tokens (`--max-model-len` / `--context-length`).
    /// The plan only knows the mean context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<u32>,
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

fn arg(args: &mut Vec<String>, flag: &str, value: &dyn std::fmt::Display) {
    args.push(flag.to_owned());
    args.push(value.to_string());
}

impl EngineLaunch {
    /// Build the launch settings for `engine` from a plan and its IR. O(layers × tensors).
    ///
    /// # Errors
    /// If the plan is invalid for the cost model's model or machine.
    #[allow(clippy::too_many_lines)]
    pub fn build(
        cm: &CostModel<'_>,
        plan: &Plan,
        ir: &PlanIr,
        engine: Engine,
        opts: &LaunchOptions,
    ) -> Result<Self, CostError> {
        let (tp, dp, pp) = (plan.tp, plan.dp, plan.pp);
        let ep = plan.expert_parallel;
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

        // Split.
        let (replicas, devices_per_replica) = if ep {
            match engine {
                Engine::Vllm => {
                    arg(&mut args, "--tensor-parallel-size", &tp);
                    if dp > 1 {
                        arg(&mut args, "--data-parallel-size", &dp);
                    }
                    args.push("--enable-expert-parallel".to_owned());
                }
                Engine::Sglang => {
                    arg(&mut args, "--tp-size", &(tp * dp));
                    if dp > 1 {
                        arg(&mut args, "--attn-dp-size", &dp);
                    }
                    if dp > 1 && cm.model.layers.iter().any(|l| l.moe.is_none()) {
                        approximations.push(format!(
                            "dense (non-MoE) layers: SGLang shards them over the TP group of {} \
                             devices; the plan costs them as {dp} replicas of TP {tp}",
                            tp * dp
                        ));
                    }
                    arg(&mut args, "--ep-size", &(tp * dp));
                }
            }
            (1, tp * dp * pp)
        } else {
            match engine {
                Engine::Vllm => arg(&mut args, "--tensor-parallel-size", &tp),
                Engine::Sglang => arg(&mut args, "--tp-size", &tp),
            }
            (dp, tp * pp)
        };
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
        let per_rank = total.div_ceil(if ep && engine == Engine::Vllm {
            dp
        } else {
            replicas
        });
        match engine {
            Engine::Vllm => arg(&mut args, "--max-num-seqs", &per_rank),
            Engine::Sglang => arg(&mut args, "--max-running-requests", &per_rank),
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
                "{r} redundant experts: the engine's EPLB rebalances from observed expert load;                  the plan assumes a static balanced placement from the workload's expert skew"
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
