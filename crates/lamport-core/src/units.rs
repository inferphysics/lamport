//! Physical quantities with exact unit rules (`machine-file.md` §1).
//!
//! A quantity is written either as a plain number in the base unit named by its key
//! (`_bytes`, `_bytes_per_s`, `_ns`, `_flops_per_s`), or as a string with an exact unit suffix.
//! Binary suffixes (`KiB`..`TiB`) are powers of two, decimal suffixes (`kB`..`TB`) are powers of
//! ten. Any other suffix is rejected, so nothing is guessed. Values must be finite and `>= 0`.
//!
//! All quantities are stored as `f64` in the base unit. Capacities up to 2^53 bytes (8 PiB) are
//! exact in `f64`, which covers every machine in scope.

use std::borrow::Cow;
use std::fmt;

use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::de::{self, Deserializer, Visitor};
use serde::{Deserialize, Serialize, Serializer};

/// Which base unit a quantity is measured in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    /// Bytes.
    Bytes,
    /// Bytes per second.
    BytesPerS,
    /// Nanoseconds.
    Nanos,
    /// Floating-point (or integer) operations per second.
    FlopsPerS,
}

impl Dim {
    /// Unit suffixes accepted in string form, with their multiplier to the base unit.
    fn suffixes(self) -> &'static [(&'static str, f64)] {
        const KI: f64 = 1024.0;
        match self {
            Dim::Bytes => &[
                ("B", 1.0),
                ("KiB", KI),
                ("MiB", KI * KI),
                ("GiB", KI * KI * KI),
                ("TiB", KI * KI * KI * KI),
                ("kB", 1e3),
                ("MB", 1e6),
                ("GB", 1e9),
                ("TB", 1e12),
            ],
            Dim::BytesPerS => &[
                ("B/s", 1.0),
                ("kB/s", 1e3),
                ("MB/s", 1e6),
                ("GB/s", 1e9),
                ("TB/s", 1e12),
                ("KiB/s", KI),
                ("MiB/s", KI * KI),
                ("GiB/s", KI * KI * KI),
            ],
            Dim::Nanos => &[("ns", 1.0), ("us", 1e3), ("ms", 1e6), ("s", 1e9)],
            Dim::FlopsPerS => &[],
        }
    }

    fn name(self) -> &'static str {
        match self {
            Dim::Bytes => "bytes",
            Dim::BytesPerS => "bytes/s",
            Dim::Nanos => "ns",
            Dim::FlopsPerS => "flops/s",
        }
    }

    /// Regex used by the JSON Schema for the string form.
    fn pattern(self) -> String {
        let alts: Vec<String> = self
            .suffixes()
            .iter()
            .map(|(s, _)| regex_escape(s))
            .collect();
        format!(
            r"^[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)? ?({})$",
            alts.join("|")
        )
    }
}

fn regex_escape(s: &str) -> String {
    s.replace('/', r"\/")
}

/// Why a quantity failed to parse.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum UnitError {
    /// The suffix is not one of the exact suffixes for this dimension.
    #[error("unknown unit suffix {suffix:?} for a {dim} value (allowed: {allowed})")]
    UnknownSuffix {
        /// The suffix as written.
        suffix: String,
        /// The dimension's name.
        dim: &'static str,
        /// Allowed suffixes, comma-separated.
        allowed: String,
    },
    /// The numeric part could not be read.
    #[error("cannot read a number from {0:?}")]
    BadNumber(String),
    /// Negative, NaN or infinite.
    #[error("value must be finite and >= 0, got {0}")]
    OutOfRange(f64),
}

/// Parse a quantity written as a string, e.g. `"18.75TB/s"`, `"4KiB"`, `"250MB"`.
///
/// Complexity: O(len(s)).
///
/// # Errors
/// Returns [`UnitError`] for an unknown suffix, an unreadable number, or a negative/non-finite value.
pub fn parse_str(dim: Dim, s: &str) -> Result<f64, UnitError> {
    let s = s.trim();
    // No accepted suffix starts with 'e'/'E', so those letters always belong to an exponent.
    let split = s
        .find(|c: char| c.is_ascii_alphabetic() && c != 'e' && c != 'E')
        .unwrap_or(s.len());
    let (num, suffix) = s.split_at(split);
    let (num, suffix) = (num.trim_end(), suffix.trim());
    let value: f64 = num
        .parse()
        .map_err(|_| UnitError::BadNumber(s.to_owned()))?;
    let mult = if suffix.is_empty() {
        1.0
    } else {
        dim.suffixes()
            .iter()
            .find(|(sfx, _)| *sfx == suffix)
            .map(|(_, m)| *m)
            .ok_or_else(|| UnitError::UnknownSuffix {
                suffix: suffix.to_owned(),
                dim: dim.name(),
                allowed: dim
                    .suffixes()
                    .iter()
                    .map(|(s, _)| *s)
                    .collect::<Vec<_>>()
                    .join(", "),
            })?
    };
    check_range(value * mult)
}

fn check_range(v: f64) -> Result<f64, UnitError> {
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(UnitError::OutOfRange(v))
    }
}

macro_rules! quantity {
    ($(#[$doc:meta])* $name:ident, $dim:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default)]
        pub struct $name(pub f64);

        impl $name {
            /// The dimension of this quantity.
            pub const DIM: Dim = $dim;

            /// Value in the base unit.
            #[inline]
            pub fn get(self) -> f64 {
                self.0
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_f64(self.0)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                d.deserialize_any(QuantityVisitor($dim)).map($name)
            }
        }

        impl JsonSchema for $name {
            fn schema_name() -> Cow<'static, str> {
                stringify!($name).into()
            }

            fn json_schema(_: &mut SchemaGenerator) -> Schema {
                let dim: Dim = $dim;
                if dim.suffixes().is_empty() {
                    json_schema!({
                        "description": format!("A quantity in {}. A plain number >= 0.", dim.name()),
                        "type": "number",
                        "minimum": 0
                    })
                } else {
                    json_schema!({
                        "description": format!(
                            "A quantity in {}: a number >= 0 in the base unit, or a string with an exact unit suffix.",
                            dim.name()
                        ),
                        "oneOf": [
                            {"type": "number", "minimum": 0},
                            {"type": "string", "pattern": dim.pattern()}
                        ]
                    })
                }
            }
        }
    };
}

quantity!(
    /// A size in bytes.
    Bytes,
    Dim::Bytes
);
quantity!(
    /// A bandwidth in bytes per second.
    BytesPerS,
    Dim::BytesPerS
);
quantity!(
    /// A duration in nanoseconds.
    Nanos,
    Dim::Nanos
);
quantity!(
    /// A compute rate in operations per second.
    FlopsPerS,
    Dim::FlopsPerS
);

struct QuantityVisitor(Dim);

impl Visitor<'_> for QuantityVisitor {
    type Value = f64;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "a number in {} or a string with an exact unit suffix",
            self.0.name()
        )
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<f64, E> {
        #[allow(clippy::cast_precision_loss)]
        check_range(v as f64).map_err(E::custom)
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<f64, E> {
        #[allow(clippy::cast_precision_loss)]
        check_range(v as f64).map_err(E::custom)
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<f64, E> {
        check_range(v).map_err(E::custom)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<f64, E> {
        parse_str(self.0, v).map_err(E::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_suffixes() {
        assert_eq!(parse_str(Dim::Bytes, "4KiB"), Ok(4096.0));
        assert_eq!(parse_str(Dim::Bytes, "250MB"), Ok(250e6));
        assert_eq!(parse_str(Dim::Bytes, "2 GB"), Ok(2e9));
        assert_eq!(parse_str(Dim::Bytes, "1.5TiB"), Ok(1.5 * 1024f64.powi(4)));
        assert_eq!(parse_str(Dim::BytesPerS, "18.75TB/s"), Ok(18.75e12));
        assert_eq!(parse_str(Dim::Bytes, "1e3"), Ok(1000.0));
        assert_eq!(parse_str(Dim::Bytes, "1.2e3kB"), Ok(1.2e6));
        assert_eq!(parse_str(Dim::Nanos, "650"), Ok(650.0));
    }

    #[test]
    fn rejects_guesses() {
        for bad in ["4K", "4kb", "4Gb", "2GBps", "4 GiB/s"] {
            assert!(
                parse_str(Dim::Bytes, bad).is_err(),
                "{bad} should be rejected"
            );
        }
        assert!(parse_str(Dim::BytesPerS, "50GB").is_err());
        assert!(parse_str(Dim::FlopsPerS, "3TFLOPS").is_err());
        assert!(matches!(
            parse_str(Dim::Bytes, "-1"),
            Err(UnitError::OutOfRange(_))
        ));
        assert!(parse_str(Dim::Bytes, "abc").is_err());
    }
}
