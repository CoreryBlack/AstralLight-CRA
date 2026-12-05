//! Unified error model for `cra-general`.
//!
//! Every fallible entry point in the crate returns [`Result`] with an
//! [`Error`]. The variants mirror the failure classes of the Python reference
//! implementation (`research/general-cra/cra_general/core.py`):
//!
//! * [`Error::Config`] — invalid configuration values (Python `ValueError`).
//! * [`Error::Shape`] — tensor/parameter shape or key-set mismatches.
//! * [`Error::Value`] — validation errors whose message is the exact Python
//!   message, so callers can compare against the reference contract.
//! * [`Error::NonFinite`] — a named forward value was not finite
//!   (`non-finite values in {name}`), matching `_check_finite`.
//! * [`Error::NonFiniteParam`] — a named parameter was not finite; the name is
//!   the *relative* parameter name without the `core.` prefix.
//! * [`Error::Index`] — an out-of-range index into a gather/scatter table.
//! * [`Error::Overflow`] — a shape product overflowed `usize`.
//!
//! `Error` implements [`PartialEq`]/[`Eq`] so tests can assert exact variants,
//! and [`std::error::Error`] so it composes with `Box<dyn Error>`.

use std::fmt;

/// Result alias used throughout the crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// All failure classes produced by the crate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Invalid configuration value. The message is self-contained.
    Config(String),
    /// Shape, key-set, or arity mismatch.
    Shape(String),
    /// Input/value validation failure. The message is the exact reference
    /// message (for example `valid tokens must contain only finite values`).
    Value(String),
    /// A named forward value contains `NaN` or `±Infinity`.
    /// Displays as `non-finite values in {message}`.
    NonFinite(String),
    /// A named parameter contains `NaN` or `±Infinity`. Displays as
    /// `non-finite values in parameter {name}` with the relative name.
    NonFiniteParam(String),
    /// An index passed to a gather/scatter operator is out of range.
    Index(String),
    /// An element count overflowed `usize`.
    Overflow(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(message)
            | Self::Shape(message)
            | Self::Value(message)
            | Self::Index(message)
            | Self::Overflow(message) => f.write_str(message),
            Self::NonFinite(message) => write!(f, "non-finite values in {message}"),
            Self::NonFiniteParam(name) => write!(f, "non-finite values in parameter {name}"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::Error;

    #[test]
    fn display_keeps_value_messages_verbatim() {
        let error = Error::Value("valid tokens must contain only finite values".to_owned());
        assert_eq!(
            error.to_string(),
            "valid tokens must contain only finite values"
        );
        assert_eq!(
            Error::Value(
                "token_ids batch and sequence must be nonempty and within max_tokens".into()
            )
            .to_string(),
            "token_ids batch and sequence must be nonempty and within max_tokens"
        );
    }

    #[test]
    fn display_formats_non_finite_names() {
        assert_eq!(
            Error::NonFinite("valid softmax shifts".to_owned()).to_string(),
            "non-finite values in valid softmax shifts"
        );
        assert_eq!(
            Error::NonFiniteParam("init_target.weight".to_owned()).to_string(),
            "non-finite values in parameter init_target.weight"
        );
        // Relative names never carry the LM prefix.
        assert!(
            !Error::NonFiniteParam("init_target.weight".to_owned())
                .to_string()
                .contains("core.")
        );
    }

    #[test]
    fn display_passes_through_config_shape_index_overflow() {
        assert_eq!(
            Error::Config("width must be a positive integer".into()).to_string(),
            "width must be a positive integer"
        );
        assert_eq!(Error::Shape("bad shape".into()).to_string(), "bad shape");
        assert_eq!(Error::Index("index 9".into()).to_string(), "index 9");
        assert_eq!(Error::Overflow("overflow".into()).to_string(), "overflow");
    }

    #[test]
    fn errors_are_comparable_and_std_errors() {
        assert_eq!(Error::NonFinite("x".into()), Error::NonFinite("x".into()));
        assert_ne!(Error::NonFinite("x".into()), Error::NonFinite("y".into()));
        let boxed: Box<dyn std::error::Error> = Box::new(Error::Value("v".into()));
        assert_eq!(boxed.to_string(), "v");
    }
}
