//! Where a number came from, and how much to trust it (`machine-file.md` §1).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// How much a figure can be trusted. Ordered from weakest to strongest, so `min()` over a set of
/// figures gives the weakest one that influenced a result.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// Assumed by us; a what-if.
    Assumed,
    /// A vendor marketing or press claim.
    VendorClaim,
    /// A peer-reviewed or arXiv paper (may itself be modelled, see the reference).
    Paper,
    /// Vendor documentation or conference slides.
    VendorDoc,
    /// Measured on the hardware (e.g. by `lamport describe --local` or the calibration kit).
    Measured,
}

/// The source of a figure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// Citation: document, page or URL, plus any caveat.
    #[serde(rename = "ref")]
    pub reference: String,
    /// Trust level.
    pub confidence: Confidence,
}
