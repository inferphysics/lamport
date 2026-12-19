//! Machine file data types (schema `machine-v1`). Field meanings are in `machine-file.md` §2.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::provenance::Source;
use crate::units::{Bytes, BytesPerS, FlopsPerS, Nanos};

/// Schema tag; only `machine-v1` is accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum SchemaTag {
    /// Version 1.
    #[serde(rename = "machine-v1")]
    MachineV1,
}

/// Which step model the cost model uses (`cost-model.md` §4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CostKind {
    /// Layers run one after another on each device (GPUs, most accelerators).
    Layerwise,
    /// Layers mapped to on-chip stages that run concurrently (SN40L-style).
    Dataflow,
    /// Weights resident in compute memory have no read cost (Corsair-style).
    InMemoryCompute,
}

/// A machine: devices of one type, and their topology.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Machine {
    /// Always `machine-v1`.
    pub schema: SchemaTag,
    /// Unique name, matching the file name.
    pub name: String,
    /// Free text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Step model.
    pub cost_kind: CostKind,
    /// Total devices; must equal the product of the topology level counts.
    pub device_count: u32,
    /// Vendor-published totals, checked against devices × per-device figures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vendor_totals: Option<VendorTotals>,
    /// One device (the unit of `topology[0]`).
    pub device: Device,
    /// Interconnect levels, innermost first.
    pub topology: Vec<TopologyLevel>,
    /// Nodes that cap the combined traffic of several devices (host DRAM, PCIe switch, NIC).
    #[serde(default)]
    pub shared_nodes: Vec<SharedNode>,
    /// Remote KV stores reachable by all devices.
    #[serde(default)]
    pub shared_stores: Vec<SharedStore>,
    /// What the target can realise (HAL `describe()` overrides these).
    #[serde(default)]
    pub capabilities: Capabilities,
    /// The vendor's own placement and split rules (baseline B1), each with a source.
    #[serde(default)]
    pub vendor_rules: Vec<VendorRule>,
    /// Electrical power, for requests/s per kW and joules per token. Without it, energy is
    /// not reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power: Option<Power>,
    /// Default source for figures that don't name their own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
}

/// Electrical power of the machine. A device draws `device_idle_w` when idle and
/// `device_max_w` when busy, linearly in between; the rest of the machine draws `host_w`
/// whenever it is on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Power {
    /// Watts per device, powered with no work.
    pub device_idle_w: f64,
    /// Watts per device at full rate (its board power limit, or measured).
    pub device_max_w: f64,
    /// Watts for everything else in the machine: CPUs, NICs, switches, fans. Zero for a bare
    /// accelerator.
    #[serde(default)]
    pub host_w: f64,
    /// Source of these figures (required: power is often unpublished, so say how it was got).
    pub source: Source,
}

/// Vendor-published totals per some topology unit (e.g. per card).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VendorTotals {
    /// Topology level the totals are for (`device`, a level name, or `machine`).
    pub per: String,
    /// Per tier name.
    #[serde(default)]
    pub tiers: BTreeMap<String, TierTotals>,
    /// Peak compute per number format.
    #[serde(default)]
    pub peak_flops_per_s: BTreeMap<NumFormat, FlopsPerS>,
    /// Where the totals come from.
    pub source: Source,
}

/// Totals for one tier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TierTotals {
    /// Total capacity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity_bytes: Option<Bytes>,
    /// Total read bandwidth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_bytes_per_s: Option<BytesPerS>,
}

/// One device.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Device {
    /// Access paths. Tiers on one path share its bandwidth; different paths run in parallel.
    pub paths: Vec<AccessPath>,
    /// Memory tiers, fastest first.
    pub tiers: Vec<Tier>,
    /// Compute.
    pub compute: Compute,
    /// Weights in compute memory are bound to compute (no read cost), as on Corsair.
    #[serde(default)]
    pub weights_bound_to_compute: bool,
    /// Dataflow reconfiguration time between graphs (`cost_kind: dataflow`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconfig_ns: Option<Nanos>,
    /// How the device holds several models, if it keeps only the active one in a fast tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_model: Option<MultiModel>,
}

/// A device that keeps the weights of the active model in one tier and the others in another
/// (SN40L: HBM and DDR). Without this, models share the weight tiers and stay resident while
/// they fit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MultiModel {
    /// Tier that holds the active model's weights only.
    pub hot_tier: String,
    /// Tier that holds every model; a switch loads the next model from it into `hot_tier`.
    pub store_tier: String,
    /// Where the rule comes from.
    pub source: String,
}

/// Link duplex mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Duplex {
    /// Reads and writes share one budget.
    #[default]
    Half,
    /// Separate read and write budgets.
    Full,
}

/// A path that one or more tiers are read through.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AccessPath {
    /// Identifier referenced by tiers.
    pub id: String,
    /// Read bandwidth (into the device).
    pub read_bytes_per_s: BytesPerS,
    /// Write bandwidth (out of the device); defaults to the read bandwidth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_bytes_per_s: Option<BytesPerS>,
    /// Duplex mode.
    #[serde(default)]
    pub duplex: Duplex,
    /// Latency of one dependent access.
    #[serde(default)]
    pub latency_ns: Nanos,
    /// Shared nodes this path passes through, by id.
    #[serde(default)]
    pub via: Vec<String>,
    /// Source of these figures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
}

/// Memory technology of a tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TierKind {
    /// On-chip SRAM.
    Sram,
    /// High-bandwidth memory.
    Hbm,
    /// GDDR.
    Gddr,
    /// LPDDR.
    Lpddr,
    /// DDR attached to the accelerator.
    Ddr,
    /// Stacked DRAM bonded to the die.
    StackedDram,
    /// Host memory.
    Host,
    /// Local NVMe.
    Nvme,
    /// A remote store over the network.
    RemoteStore,
}

impl TierKind {
    /// Canonical snake_case name matching the JSON/YAML schema and calibration keys.
    pub const fn as_str(self) -> &'static str {
        match self {
            TierKind::Sram => "sram",
            TierKind::Hbm => "hbm",
            TierKind::Gddr => "gddr",
            TierKind::Lpddr => "lpddr",
            TierKind::Ddr => "ddr",
            TierKind::StackedDram => "stacked_dram",
            TierKind::Host => "host",
            TierKind::Nvme => "nvme",
            TierKind::RemoteStore => "remote_store",
        }
    }
}

/// What a tier may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Use {
    /// Model weights.
    Weights,
    /// KV cache.
    Kv,
    /// Activations and workspace.
    Scratch,
}

/// Number formats for weights, KV and compute.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NumFormat {
    /// IEEE float32.
    Fp32,
    /// TensorFloat-32.
    Tf32,
    /// bfloat16.
    Bf16,
    /// IEEE float16.
    Fp16,
    /// 8-bit float (E4M3/E5M2).
    Fp8,
    /// 4-bit float.
    Fp4,
    /// 8-bit integer.
    Int8,
    /// 4-bit integer.
    Int4,
    /// Block-scaled 8-bit integer (OCP MX).
    Mxint8,
    /// Block-scaled 4-bit integer (OCP MX).
    Mxint4,
    /// Block-scaled 8-bit float (OCP MX).
    Mxfp8,
    /// Block-scaled 4-bit float (OCP MX).
    Mxfp4,
    /// NVIDIA block-scaled 4-bit float.
    Nvfp4,
}

impl NumFormat {
    /// Storage bits per element, including amortised block-scale overhead (MX: one 8-bit scale per
    /// 32 elements; NVFP4: one 8-bit scale per 16 elements).
    pub fn bits(self) -> f64 {
        match self {
            NumFormat::Fp32 | NumFormat::Tf32 => 32.0,
            NumFormat::Bf16 | NumFormat::Fp16 => 16.0,
            NumFormat::Fp8 | NumFormat::Int8 => 8.0,
            NumFormat::Fp4 | NumFormat::Int4 => 4.0,
            NumFormat::Mxint8 | NumFormat::Mxfp8 => 8.0 + 8.0 / 32.0,
            NumFormat::Mxint4 | NumFormat::Mxfp4 => 4.0 + 8.0 / 32.0,
            NumFormat::Nvfp4 => 4.0 + 8.0 / 16.0,
        }
    }

    /// Unscaled hardware compute format for block-scaled storage formats (e.g. `Nvfp4` and
    /// `Mxfp4` execute on `Fp4` tensor cores when the device lists `fp4` rather than the
    /// scaled variant directly).
    #[must_use]
    pub fn unscaled(self) -> Self {
        match self {
            NumFormat::Nvfp4 | NumFormat::Mxfp4 => NumFormat::Fp4,
            NumFormat::Mxfp8 => NumFormat::Fp8,
            NumFormat::Mxint8 => NumFormat::Int8,
            NumFormat::Mxint4 => NumFormat::Int4,
            other => other,
        }
    }
}

/// A memory tier of one device.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Tier {
    /// Unique name.
    pub name: String,
    /// Memory technology.
    pub kind: TierKind,
    /// Access path id.
    pub path: String,
    /// Usable capacity per device.
    pub capacity_bytes: Bytes,
    /// Own read-bandwidth cap, if lower than the path's (e.g. NVMe behind PCIe).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_bytes_per_s: Option<BytesPerS>,
    /// Own write-bandwidth cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_bytes_per_s: Option<BytesPerS>,
    /// Allocation page size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_bytes: Option<Bytes>,
    /// Smallest efficient transfer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_move_bytes: Option<Bytes>,
    /// KV page size in tokens, if the tier pages KV.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_page_tokens: Option<u32>,
    /// KV formats this tier can store.
    #[serde(default)]
    pub kv_formats: Vec<NumFormat>,
    /// What the tier may hold; non-empty.
    pub uses: Vec<Use>,
    /// Source of these figures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
}

/// Per-kind efficiencies, fraction of peak in (0, 1]. Calibration overrides these defaults.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Efficiency {
    /// Decode GEMMs.
    pub decode: f64,
    /// Prefill GEMMs.
    pub prefill: f64,
    /// Attention.
    pub attention: f64,
}

/// Compute of one device.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Compute {
    /// Dense peak per number format (no structured sparsity).
    pub peak_flops_per_s: BTreeMap<NumFormat, FlopsPerS>,
    /// Default efficiencies.
    pub efficiency: Efficiency,
    /// Source of these figures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
}

/// One interconnect level.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TopologyLevel {
    /// Level name (e.g. `package`, `card`, `node`).
    pub level: String,
    /// Units of the level below grouped into one unit of this level.
    pub devices: u32,
    /// Bandwidth per device at this level, per direction.
    pub bytes_per_s: BytesPerS,
    /// Latency of one hop.
    pub hop_ns: Nanos,
    /// Whether the level's bandwidth is shared by all devices crossing it (e.g. one bridge).
    #[serde(default)]
    pub shared: bool,
    /// Point-to-point mesh (e.g. AMD Infinity Fabric): bandwidth of the direct link to each
    /// peer, per direction. A group spanning `k` units of this level gets
    /// `min(bytes_per_s, (k - 1) * link_bytes_per_s)`; absent = switched, every group gets
    /// `bytes_per_s`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_bytes_per_s: Option<BytesPerS>,
    /// Source of these figures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
}

/// A set of device indices.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum DeviceSet {
    /// All devices (written `all`).
    All(AllTag),
    /// Listed device indices.
    List(Vec<u32>),
}

/// The literal `all`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum AllTag {
    /// All devices.
    #[serde(rename = "all")]
    All,
}

/// A node that caps the combined traffic of the devices using it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedNode {
    /// Identifier referenced by paths' `via`.
    pub id: String,
    /// Total bandwidth.
    pub bytes_per_s: BytesPerS,
    /// Devices behind it.
    pub devices: DeviceSet,
    /// Source of these figures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
}

/// A remote KV store (e.g. a Mooncake or LMCache server).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedStore {
    /// Identifier.
    pub id: String,
    /// Capacity.
    pub capacity_bytes: Bytes,
    /// Read bandwidth per device.
    pub read_bytes_per_s: BytesPerS,
    /// Write bandwidth per device; defaults to the read bandwidth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_bytes_per_s: Option<BytesPerS>,
    /// Access latency.
    #[serde(default)]
    pub latency_ns: Nanos,
    /// Shared nodes on the way.
    #[serde(default)]
    pub via: Vec<String>,
    /// Source of these figures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
}

/// A compiled batch × sequence shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShapeBucket {
    /// Batch size.
    pub batch: u32,
    /// Sequence length.
    pub seq: u32,
}

/// Static move windows: moves start only at multiples of the period.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MoveWindows {
    /// Window period.
    pub period_ns: Nanos,
}

/// What the target can realise.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Capabilities {
    /// Highest HAL level implemented (0, 1 or 2).
    #[serde(default)]
    pub hal_level: u8,
    /// Whether decode can read weights or KV directly from host memory.
    #[serde(default)]
    pub decode_from_host: bool,
    /// Compiled shapes; states are padded up to these.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape_buckets: Option<Vec<ShapeBucket>>,
    /// Static move windows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub move_windows: Option<MoveWindows>,
}

/// A vendor's own placement or split rule (baseline B1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VendorRule {
    /// The rule in words, and in machine-readable form where the baseline needs it.
    pub rule: String,
    /// Where it comes from.
    pub source: String,
}
