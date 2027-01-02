//! Workload files (`workload-v1`, requirement P4): what the planner plans for.
//!
//! A workload gives the concurrency, prompt and output length distributions, routed-expert skew
//! and a TPOT target. The planner needs the **decode contexts of a batch in steady state**, which
//! are not the trace's lengths: a request occupies a batch slot for as long as it decodes, so the
//! requests in a batch are sampled in proportion to their output length (length-biased), each at
//! a uniformly random point of its decode. [`Workload::contexts`] computes that distribution
//! deterministically (equal-mass bins with exact conditional moments, no random sampling) and
//! returns `B` stratified quantiles; their mean is exact.
//!
//! Arrivals, sessions, priorities and route classes were runtime inputs and were dropped with the
//! runtime layer (decision 0009). Prefix reuse came back as a planning input
//! ([`PrefixCache`], decision 0019): the Python sizers read it, the planner here does not.

use std::fs;
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cost::{KvReserve, State};

/// Largest workload file accepted, bytes (trace samples can be long).
pub const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Equal-mass quantiles per length distribution.
pub const GRID: usize = 128;
/// Positions through each decode.
pub const POSITIONS: usize = 16;
/// Equal-mass quantiles of one request's context in a [`KvReserve`].
pub const RESERVE_GRID: usize = 256;
/// Standard normal 99th percentile.
const Z99: f64 = 2.326_347_874_040_841;

/// Errors loading or expanding a workload.
#[derive(Debug, thiserror::Error)]
pub enum WorkloadError {
    /// File could not be read.
    #[error("{path}: {source}")]
    Io {
        /// Path.
        path: String,
        /// Cause.
        source: std::io::Error,
    },
    /// Parse or schema error.
    #[error("{0}")]
    Parse(String),
    /// Values that parse but make no sense.
    #[error("invalid workload: {0}")]
    Invalid(String),
}

/// Schema tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum WorkloadSchema {
    /// Version 1.
    #[serde(rename = "workload-v1")]
    WorkloadV1,
}

/// A length distribution, tokens.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Lengths {
    /// Every request has this length.
    Fixed(u32),
    /// Lognormal with this median and 99th percentile.
    Lognormal {
        /// Median, tokens.
        median: f64,
        /// 99th percentile, tokens (>= median).
        p99: f64,
    },
    /// Observed lengths (e.g. from a trace); used through their quantiles.
    Samples(Vec<u32>),
}

/// A workload (`workload-v1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    /// Always `workload-v1`.
    pub schema: WorkloadSchema,
    /// What the workload is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Where the numbers come from (trace name and revision, or "assumed").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Requests decoding concurrently (the batch `B` to plan for).
    pub concurrency: u32,
    /// Prompt lengths (with `output_tokens`; independent of each other).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<Lengths>,
    /// Output lengths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<Lengths>,
    /// Observed `[prompt, output]` pairs, instead of the two distributions (keeps their
    /// correlation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests: Option<Vec<[u32; 2]>>,
    /// Routed-expert skew: Zipf exponent over experts (0 = uniform). Absent = uniform.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_skew: Option<f64>,
    /// TPOT target, milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tpot_target_ms: Option<f64>,
    /// Mean time-to-first-token target, milliseconds (prefill/decode pool sizing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_target_ms: Option<f64>,
    /// Mean images per request, for vision-language models: each is encoded once, with the
    /// request's first prefill chunk. Prompt lengths count the image tokens, as engines do.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images_per_request: Option<f64>,
    /// Prefix reuse: the share of each prompt an engine's prefix cache serves (decision 0019).
    /// Absent = no reuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_cache: Option<PrefixCache>,
}

/// Prefix reuse (decision 0019). Either a fixed `hit_rate`, or a curve measured on a trace: per
/// prompt-length bin, the share of its prompt tokens a block cache serves at each cache
/// size. Bins hold equal numbers of prompts in order of length (a prompt at quantile `u` of the
/// workload's lengths is in bin `floor(u · bins)`), so the curve follows a prompt's rank, not
/// its length, and survives a fitted length distribution. Sizes are in seconds of the trace's
/// prompt-token traffic (tokens held over tokens arriving per second), so a curve applies at
/// any planned rate, assuming more traffic comes from more sessions of the same kind.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrefixCache {
    /// Where the numbers come from (trace name and revision, or "assumed").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// A share of every prompt's tokens served from the cache, whatever its size (`[0, 1)`).
    /// Instead of the curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hit_rate: Option<f64>,
    /// The curve's cache block, tokens (512 in the Mooncake traces).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_tokens: Option<u32>,
    /// Cache sizes, seconds of the trace's prompt-token traffic (increasing, > 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_s: Option<Vec<f64>>,
    /// `hit[i][j]`: the share of bin `j`'s prompt tokens served at `cache_s[i]` (in `[0, 1)`,
    /// non-decreasing in `i`); every row has one entry per bin, shortest prompts first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hit: Option<Vec<Vec<f64>>>,
    /// The curve's eviction policy (decision 0024); absent = LRU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eviction: Option<Eviction>,
    /// The curve's batch eviction, as LMCache runs it; absent = evict only what exceeds the
    /// cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watermark: Option<Watermark>,
    /// The most any share was lowered to keep the curve non-decreasing (a policy other than
    /// LRU can hit less in a bigger cache); absent = none was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adjusted: Option<f64>,
    /// Measured on a trace with sessions, as an engine caches (#364): a request looks its
    /// prefix up when it starts and frees its blocks when it completes; absent = each request
    /// uses its blocks when it arrives.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sessions: Option<bool>,
    /// Extra waits, seconds (positive, increasing), at which `hit_delayed` is measured: every
    /// request waiting that much longer than in the trace, which also delays its session's
    /// later turns. Needs `sessions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delay_s: Option<Vec<f64>>,
    /// `hit_delayed[k]`: `hit` with every request waiting `delay_s[k]` longer; each no more than
    /// `hit` (or the previous delay's) and non-decreasing as the cache grows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hit_delayed: Option<Vec<Vec<Vec<f64>>>>,
}

/// A prefix cache's eviction policy (decision 0024).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Eviction {
    /// Least recently used (vLLM; SGLang's and LMCache's choice when set to it).
    Lru,
    /// Least frequently used, leaves only (SGLang `lfu`).
    Lfu,
    /// Segmented LRU, leaves only, protected from two uses (SGLang `slru`).
    Slru,
    /// Adaptive replacement (LMCache `ARC`).
    Arc,
}

/// Batch eviction: once more than `trigger` of the cache is held, `ratio` of what is held is
/// evicted at once (LMCache's defaults: 0.8 and 0.2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Watermark {
    /// Share of the cache held that triggers an eviction, in `(0, 1]`.
    pub trigger: f64,
    /// Share of the held blocks evicted then, in `(0, 1]`.
    pub ratio: f64,
}

impl PrefixCache {
    fn validate(&self) -> Result<(), WorkloadError> {
        let bad = |m: &str| Err(WorkloadError::Invalid(format!("prefix_cache: {m}")));
        let share = |x: f64| x.is_finite() && (0.0..1.0).contains(&x);
        match (self.hit_rate, &self.block_tokens, &self.cache_s, &self.hit) {
            (Some(h), None, None, None) => {
                if !share(h) {
                    return bad("hit_rate must be in [0, 1)");
                }
                if self.eviction.is_some()
                    || self.watermark.is_some()
                    || self.adjusted.is_some()
                    || self.sessions.is_some()
                    || self.delay_s.is_some()
                    || self.hit_delayed.is_some()
                {
                    return bad(
                        "eviction, watermark, adjusted, sessions and delays describe a measured curve",
                    );
                }
            }
            (None, Some(b), Some(sizes), Some(hit)) => {
                if *b == 0 {
                    return bad("block_tokens must be >= 1");
                }
                if sizes.is_empty()
                    || !sizes.iter().all(|s| s.is_finite() && *s > 0.0)
                    || !sizes.windows(2).all(|w| w[0] < w[1])
                {
                    return bad("cache_s must be positive and increasing");
                }
                let bins = hit.first().map_or(0, Vec::len);
                if hit.len() != sizes.len() || bins == 0 || hit.iter().any(|r| r.len() != bins) {
                    return bad("hit must have one row per cache_s, each with the same bins");
                }
                if !hit.iter().flatten().all(|&x| share(x)) {
                    return bad("hit entries must be in [0, 1)");
                }
                if !hit
                    .windows(2)
                    .all(|w| w[0].iter().zip(&w[1]).all(|(a, b)| a <= b))
                {
                    return bad("hit must not decrease as the cache grows");
                }
                let unit = |x: f64| x.is_finite() && x > 0.0 && x <= 1.0;
                if let Some(w) = &self.watermark
                    && (!unit(w.trigger) || !unit(w.ratio))
                {
                    return bad("watermark trigger and ratio must be in (0, 1]");
                }
                if let Some(a) = self.adjusted
                    && !(a.is_finite() && (0.0..1.0).contains(&a))
                {
                    return bad("adjusted must be in [0, 1)");
                }
                self.validate_delayed(hit)
                    .map_err(|m| WorkloadError::Invalid(format!("prefix_cache: {m}")))?;
            }
            _ => {
                return bad("give either hit_rate, or block_tokens, cache_s and hit");
            }
        }
        Ok(())
    }
}

impl PrefixCache {
    /// `delay_s` and `hit_delayed` against the curve `hit` (#364).
    fn validate_delayed(&self, hit: &[Vec<f64>]) -> Result<(), &'static str> {
        let (delays, grids) = match (&self.delay_s, &self.hit_delayed) {
            (None, None) => return Ok(()),
            (Some(d), Some(g)) => (d, g),
            _ => return Err("give delay_s and hit_delayed together"),
        };
        if self.sessions != Some(true) {
            return Err("delays need a curve measured with sessions");
        }
        if delays.is_empty()
            || !delays.iter().all(|d| d.is_finite() && *d > 0.0)
            || !delays.windows(2).all(|w| w[0] < w[1])
        {
            return Err("delay_s must be positive and increasing");
        }
        if grids.len() != delays.len()
            || grids
                .iter()
                .any(|g| g.len() != hit.len() || g.iter().zip(hit).any(|(r, h)| r.len() != h.len()))
        {
            return Err("hit_delayed must have one curve per delay, each shaped as hit");
        }
        let share = |x: f64| x.is_finite() && (0.0..1.0).contains(&x);
        let mut prev = hit;
        for g in grids {
            if !g.iter().flatten().all(|&x| share(x)) {
                return Err("hit_delayed entries must be in [0, 1)");
            }
            if !g
                .windows(2)
                .all(|w| w[0].iter().zip(&w[1]).all(|(a, b)| a <= b))
            {
                return Err("hit_delayed must not decrease as the cache grows");
            }
            if g.iter()
                .flatten()
                .zip(prev.iter().flatten())
                .any(|(a, b)| a > b)
            {
                return Err("hit_delayed must not rise as the wait grows");
            }
            prev = g;
        }
        Ok(())
    }
}

/// A loaded workload and the SHA-256 of its file.
#[derive(Clone, Debug)]
pub struct LoadedWorkload {
    /// The workload.
    pub workload: Workload,
    /// SHA-256 of the file bytes (provenance).
    pub sha256: String,
}

/// Inverse standard normal CDF by bisection on `erfc` (|error| < 1e-12 in `p`).
fn norm_ppf(p: f64) -> f64 {
    let (mut lo, mut hi) = (-40.0_f64, 40.0_f64);
    for _ in 0..200 {
        let mid = f64::midpoint(lo, hi);
        if 0.5 * libm::erfc(-mid / std::f64::consts::SQRT_2) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

impl Lengths {
    /// Probability bins `(mass, E[x | bin], E[x^2 | bin])`: `GRID` equal-mass bins, or one bin
    /// per sample when there are fewer samples. The exact conditional moments (closed form for
    /// the lognormal) keep the length-biased mean context exact, however heavy the tail.
    #[allow(clippy::cast_precision_loss)]
    fn bins(&self) -> Vec<(f64, f64, f64)> {
        let g = GRID as f64;
        match self {
            Self::Fixed(n) => {
                let x = f64::from(*n);
                vec![(1.0, x, x * x)]
            }
            Self::Lognormal { median, p99 } => {
                let sigma = (p99 / median).ln() / Z99;
                let cdf = |z: f64| 0.5 * libm::erfc(-z / std::f64::consts::SQRT_2);
                let edge = |k: usize| match k {
                    0 => f64::NEG_INFINITY,
                    k if k == GRID => f64::INFINITY,
                    k => norm_ppf(k as f64 / g),
                };
                // E[X^j; a < Z < b] = m^j exp(j^2 s^2 / 2) (Phi(b - j s) - Phi(a - j s)).
                let partial = |j: f64, a: f64, b: f64| {
                    median.powf(j)
                        * (0.5 * j * j * sigma * sigma).exp()
                        * (cdf(b - j * sigma) - cdf(a - j * sigma))
                };
                (0..GRID)
                    .map(|k| {
                        let (a, b) = (edge(k), edge(k + 1));
                        (1.0 / g, partial(1.0, a, b) * g, partial(2.0, a, b) * g)
                    })
                    .collect()
            }
            Self::Samples(v) => {
                let mut s: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
                s.sort_by(f64::total_cmp);
                let n = s.len();
                let bins = n.min(GRID);
                (0..bins)
                    .filter_map(|k| {
                        let (a, b) = (k * n / bins, (k + 1) * n / bins);
                        let c = &s[a..b];
                        (!c.is_empty()).then(|| {
                            let m = c.len() as f64;
                            (
                                m / n as f64,
                                c.iter().sum::<f64>() / m,
                                c.iter().map(|x| x * x).sum::<f64>() / m,
                            )
                        })
                    })
                    .collect()
            }
        }
    }

    /// `E[X^j]`: closed form for the lognormal (`median^j·exp(j²σ²/2)`), exact for samples.
    #[allow(clippy::cast_precision_loss)]
    fn moment(&self, j: u32) -> f64 {
        let j = f64::from(j);
        match self {
            Self::Fixed(n) => f64::from(*n).powf(j),
            Self::Lognormal { median, p99 } => {
                let sigma = (p99 / median).ln() / Z99;
                median.powf(j) * (0.5 * j * j * sigma * sigma).exp()
            }
            Self::Samples(v) => {
                v.iter().map(|&x| f64::from(x).powf(j)).sum::<f64>() / v.len().max(1) as f64
            }
        }
    }

    fn validate(&self, what: &str) -> Result<(), WorkloadError> {
        let bad = |m: String| Err(WorkloadError::Invalid(format!("{what}: {m}")));
        match self {
            Self::Lognormal { median, p99 } => {
                if !(median.is_finite() && *median > 0.0 && p99.is_finite() && p99 >= median) {
                    return bad(format!(
                        "lognormal needs 0 < median <= p99 (got {median}, {p99})"
                    ));
                }
                Ok(())
            }
            Self::Samples(v) if v.is_empty() => bad("samples is empty".into()),
            Self::Fixed(_) | Self::Samples(_) => Ok(()),
        }
    }
}

impl Workload {
    /// Parse and validate a workload from YAML (strict: unknown fields, tags and anchors are
    /// rejected).
    ///
    /// # Errors
    /// On a parse error or invalid values.
    pub fn from_yaml_str(text: &str) -> Result<Self, WorkloadError> {
        if text.len() as u64 > MAX_FILE_BYTES {
            return Err(WorkloadError::Parse(format!(
                "workload is larger than {MAX_FILE_BYTES} bytes"
            )));
        }
        let mut budget = serde_saphyr::Budget::default();
        budget.max_reader_input_bytes = usize::try_from(MAX_FILE_BYTES).ok();
        budget.max_depth = 8;
        budget.max_nodes = 4_000_000;
        budget.max_aliases = 0;
        budget.max_anchors = 0;
        budget.max_documents = 1;
        let mut options = serde_saphyr::Options::default();
        options.budget = Some(budget);
        options.reject_unsupported_tags = true;
        options.reject_tagged_field_names = true;
        options.non_finite_float_policy = serde_saphyr::options::NonFiniteFloatPolicy::Reject;
        let w: Self = serde_saphyr::from_str_with_options(text, options)
            .map_err(|e| WorkloadError::Parse(e.to_string()))?;
        w.validate()?;
        Ok(w)
    }

    /// Load a workload file.
    ///
    /// # Errors
    /// On I/O, parse or validation errors.
    pub fn load(path: impl AsRef<Path>) -> Result<LoadedWorkload, WorkloadError> {
        let path = path.as_ref();
        let shown = path.display().to_string();
        let io = |source| WorkloadError::Io {
            path: shown.clone(),
            source,
        };
        if fs::metadata(path).map_err(io)?.len() > MAX_FILE_BYTES {
            return Err(WorkloadError::Parse(format!(
                "{shown}: larger than {MAX_FILE_BYTES} bytes"
            )));
        }
        let bytes = fs::read(path).map_err(io)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| WorkloadError::Parse(format!("{shown}: not UTF-8: {e}")))?;
        let workload =
            Self::from_yaml_str(text).map_err(|e| WorkloadError::Parse(format!("{shown}: {e}")))?;
        Ok(LoadedWorkload {
            workload,
            sha256: hex::encode(Sha256::digest(&bytes)),
        })
    }

    fn validate(&self) -> Result<(), WorkloadError> {
        let bad = |m: &str| Err(WorkloadError::Invalid(m.to_owned()));
        if self.concurrency == 0 {
            return bad("concurrency must be >= 1");
        }
        match (&self.prompt_tokens, &self.output_tokens, &self.requests) {
            (Some(p), Some(o), None) => {
                p.validate("prompt_tokens")?;
                o.validate("output_tokens")?;
            }
            (None, None, Some(r)) => {
                if r.is_empty() {
                    return bad("requests is empty");
                }
            }
            _ => return bad("give either prompt_tokens and output_tokens, or requests"),
        }
        if let Some(s) = self.expert_skew
            && !(s.is_finite() && s >= 0.0)
        {
            return bad("expert_skew must be >= 0");
        }
        if let Some(t) = self.tpot_target_ms
            && !(t.is_finite() && t > 0.0)
        {
            return bad("tpot_target_ms must be > 0");
        }
        if let Some(t) = self.ttft_target_ms
            && !(t.is_finite() && t > 0.0)
        {
            return bad("ttft_target_ms must be > 0");
        }
        if let Some(i) = self.images_per_request
            && !(i.is_finite() && i >= 0.0)
        {
            return bad("images_per_request must be >= 0");
        }
        if let Some(p) = &self.prefix_cache {
            p.validate()?;
        }
        Ok(())
    }

    /// Request classes `(prompt, representative output, slot-time weight)`: requests occupy a
    /// batch slot in proportion to their output length.
    fn classes(&self) -> Vec<(f64, f64, f64)> {
        match (&self.prompt_tokens, &self.output_tokens, &self.requests) {
            (Some(p), Some(o), _) => {
                let (pb, ob) = (p.bins(), o.bins());
                let mut out = Vec::with_capacity(pb.len() * ob.len());
                for &(pm, p1, _) in &pb {
                    for &(om, o1, o2) in &ob {
                        if o1 > 0.0 {
                            out.push((p1, o2 / o1, pm * om * o1));
                        }
                    }
                }
                out
            }
            (_, _, Some(r)) => r
                .iter()
                .filter(|[_, o]| *o > 0)
                .map(|[p, o]| (f64::from(*p), f64::from(*o), f64::from(*o)))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// The `concurrency` decode contexts of a steady-state batch, sorted ascending: stratified
    /// quantiles of `prompt + u · output`, with requests weighted by output length and `u`
    /// uniform over the decode. Contexts are at least 1 token. O(n log n) in the grid size.
    ///
    /// # Errors
    /// If every output length is zero (nothing ever decodes).
    #[allow(clippy::cast_precision_loss)]
    pub fn contexts(&self) -> Result<Vec<f64>, WorkloadError> {
        self.quantiles(self.concurrency as usize)
    }

    /// One request's steady-state context distribution as [`RESERVE_GRID`] equal-mass
    /// quantiles, with the normal quantile of `probability`: sizes KV capacity so a batch's KV
    /// fits on a step with that probability (`cost::KvReserve`).
    ///
    /// # Errors
    /// If `probability` is not in (0.5, 1), or as [`Workload::contexts`].
    pub fn kv_reserve(&self, probability: f64) -> Result<KvReserve, WorkloadError> {
        if !(probability > 0.5 && probability < 1.0) {
            return Err(WorkloadError::Invalid(format!(
                "the KV probability must be in (0.5, 1), not {probability}"
            )));
        }
        Ok(KvReserve {
            contexts: self.quantiles(RESERVE_GRID)?,
            z: norm_ppf(probability),
            moments: Some(self.context_moments()?),
        })
    }

    /// Mean and central second, third and fourth moments of one request's steady-state context
    /// `C = P + U·O`: length-biased by the output `O` (a request holds a slot while it
    /// decodes), `U` uniform over the decode. Exact from the raw moments of the prompt and
    /// output lengths (closed form for the lognormal), with no binning, so a heavy tail keeps
    /// its variance: `E[C^k] = Σ_j C(k,j)·E[P^(k-j)]·E[O^(j+1)] / ((j+1)·E[O])`.
    fn context_moments(&self) -> Result<[f64; 4], WorkloadError> {
        // Σ_j C(k,j)·p^(k-j)·E[U^j]·o^(j+1), E[U^j] = 1/(j+1): one request's length-biased
        // weight times C^k, before dividing by E[O].
        let term = |k: u32, p: &dyn Fn(u32) -> f64, o: &dyn Fn(u32) -> f64| {
            (0..=k)
                .map(|j| binomial(k, j) * p(k - j) * o(j + 1) / f64::from(j + 1))
                .sum::<f64>()
        };
        let raw: Vec<f64> = match (&self.prompt_tokens, &self.output_tokens, &self.requests) {
            (Some(pl), Some(ol), _) => {
                let norm = ol.moment(1);
                (0..=4)
                    .map(|k| term(k, &|i| pl.moment(i), &|i| ol.moment(i)) / norm)
                    .collect()
            }
            (_, _, Some(r)) => {
                let norm: f64 = r.iter().map(|[_, o]| f64::from(*o)).sum();
                (0..=4)
                    .map(|k| {
                        r.iter()
                            .map(|[p, o]| {
                                let (p, o) = (f64::from(*p), f64::from(*o));
                                term(k, &|i| p.powf(f64::from(i)), &|i| o.powf(f64::from(i)))
                            })
                            .sum::<f64>()
                            / norm
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        if raw.len() < 5 || raw.iter().any(|x| !x.is_finite()) || raw[0] <= 0.0 {
            return Err(WorkloadError::Invalid(
                "the context moments are not finite (every output length zero, or a tail too \
                 heavy for a fourth moment)"
                    .to_owned(),
            ));
        }
        let m = raw[1];
        let c2 = raw[2] - m * m;
        let c3 = raw[3] - 3.0 * m * raw[2] + 2.0 * m.powi(3);
        let c4 = raw[4] - 4.0 * m * raw[3] + 6.0 * m * m * raw[2] - 3.0 * m.powi(4);
        Ok([m, c2.max(0.0), c3, c4.max(0.0)])
    }

    /// `b` stratified quantiles of the steady-state per-request context (see `contexts`).
    #[allow(clippy::cast_precision_loss)]
    fn quantiles(&self, b: usize) -> Result<Vec<f64>, WorkloadError> {
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for (p, o, weight) in self.classes() {
            for m in 0..POSITIONS {
                let u = (m as f64 + 0.5) / POSITIONS as f64;
                pts.push(((p + u * o).max(1.0), weight));
            }
        }
        if pts.is_empty() {
            return Err(WorkloadError::Invalid(
                "every output length is zero".to_owned(),
            ));
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = pts.iter().map(|x| x.1).sum();
        let mut out = Vec::with_capacity(b);
        let (mut acc, mut i) = (0.0, 0);
        for k in 0..b {
            let target = (k as f64 + 0.5) / b as f64 * total;
            while i + 1 < pts.len() && acc + pts[i].1 < target {
                acc += pts[i].1;
                i += 1;
            }
            out.push(pts[i].0);
        }
        Ok(out)
    }

    /// Per-expert selection probabilities for `experts` routed experts at `top_k` per token:
    /// Zipf weights `1 / rank^skew`, scaled to sum to `top_k` with no expert above 1 (water
    /// filling). `None` when no skew is given (the cost model's uniform default).
    #[must_use]
    pub fn expert_popularity(&self, experts: u32, top_k: u32) -> Option<Vec<f64>> {
        let skew = self.expert_skew?;
        let w: Vec<f64> = (1..=experts)
            .map(|r| 1.0 / f64::from(r).powf(skew))
            .collect();
        let k = f64::from(top_k.min(experts));
        let mut p = vec![0.0; w.len()];
        let mut capped = vec![false; w.len()];
        loop {
            let free_mass: f64 = (0..w.len()).filter(|&i| !capped[i]).map(|i| w[i]).sum();
            let fixed = capped.iter().filter(|&&c| c).count();
            #[allow(clippy::cast_precision_loss)]
            let scale = (k - fixed as f64) / free_mass;
            let mut changed = false;
            for i in 0..w.len() {
                if capped[i] {
                    p[i] = 1.0;
                } else {
                    p[i] = w[i] * scale;
                    if p[i] > 1.0 {
                        capped[i] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                return Some(p);
            }
        }
    }

    /// Mean prompt and output length of a request, tokens.
    #[allow(clippy::cast_precision_loss)]
    pub fn mean_lengths(&self) -> (f64, f64) {
        match (&self.prompt_tokens, &self.output_tokens, &self.requests) {
            (Some(p), Some(o), _) => (p.moment(1), o.moment(1)),
            (_, _, Some(r)) => {
                let n = r.len().max(1) as f64;
                let sum = |i: usize| r.iter().map(|x| f64::from(x[i])).sum::<f64>();
                (sum(0) / n, sum(1) / n)
            }
            _ => (0.0, 0.0),
        }
    }

    /// The planner state for a model whose first MoE layer has `moe = (experts, top_k)`.
    ///
    /// # Errors
    /// As [`Workload::contexts`].
    pub fn state(&self, moe: Option<(u32, u32)>) -> Result<State, WorkloadError> {
        Ok(State {
            contexts: self.contexts()?,
            expert_popularity: moe.and_then(|(e, k)| self.expert_popularity(e, k)),
            ..State::default()
        })
    }

    /// The JSON Schema of workload files.
    pub fn json_schema() -> serde_json::Value {
        let s = schemars::generate::SchemaSettings::draft2020_12()
            .into_generator()
            .into_root_schema_for::<Self>();
        serde_json::to_value(s).unwrap_or(serde_json::Value::Null)
    }
}

/// `n choose k`, as a float.
fn binomial(n: u32, k: u32) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * f64::from(n - i) / f64::from(i + 1))
}
