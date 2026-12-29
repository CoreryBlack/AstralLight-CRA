//! Validated model configurations.
//!
//! Fresh models use a dynamic layout with no slot or pair-grid extents.
//! In the fixed reference layout both extents are positive. Mixed layouts
//! are rejected. All other dimensions must be positive.
//!
//! The fields are public so fixtures and tests can read them directly. They
//! are validated by [`CoreConfig::new`]/[`LmConfig::new`]; consumers that accept
//! a caller-built configuration should also call [`CoreConfig::validate`] (or
//! [`LmConfig::validate`]) before allocating buffers.

use crate::error::{Error, Result};

/// Maximum number of shared-parameter state-refinement rounds in one core.
/// This also bounds work when loading an untrusted checkpoint.
pub const MAX_LM_ROUNDS: usize = 16;

/// Configuration for one `GeneralCra` core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CoreConfig {
    /// Width of each input token (`D`).
    pub input_width: usize,
    /// Internal address/content/slot width (`W`).
    pub width: usize,
    /// Fixed slots, zero together with pair_cap for the dynamic core.
    pub slots: usize,
    /// Maximum number of selected ordered pairs per target and slot (`K` cap).
    pub pair_cap: usize,
    /// Hard maximum sequence length.
    pub max_tokens: usize,
}

impl CoreConfig {
    /// A recurrent core with an evolving population. No fixed slots or pair grid.
    pub fn dynamic(input_width: usize, width: usize, max_tokens: usize) -> Result<Self> {
        Self::new(input_width, width, 0, 0, max_tokens)
    }

    /// Both fixed-grid extents are absent in this layout.
    pub fn is_dynamic(&self) -> bool {
        self.slots == 0 && self.pair_cap == 0
    }

    /// Build and validate a core configuration.
    pub fn new(
        input_width: usize,
        width: usize,
        slots: usize,
        pair_cap: usize,
        max_tokens: usize,
    ) -> Result<Self> {
        let config = Self {
            input_width,
            width,
            slots,
            pair_cap,
            max_tokens,
        };
        config.validate()?;
        Ok(config)
    }

    /// Re-validate a configuration that may have been built field-by-field.
    pub fn validate(&self) -> Result<()> {
        for (field, value) in [
            ("input_width", self.input_width),
            ("width", self.width),
            ("slots", self.slots),
            ("pair_cap", self.pair_cap),
            ("max_tokens", self.max_tokens),
        ] {
            if value == 0 && !(self.is_dynamic() && matches!(field, "slots" | "pair_cap")) {
                return Err(Error::Config(format!("{field} must be a positive integer")));
            }
        }
        validate_core_parameter_dimensions(self.input_width, self.width, self.slots)?;
        Ok(())
    }
}

/// Configuration for a `GeneralCraLm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LmConfig {
    /// Vocabulary size (`V`).
    pub vocab_size: usize,
    /// Core width and input width (`W`, with `D == W`).
    pub width: usize,
    /// Fixed slots, zero together with pair_cap for the dynamic core.
    pub slots: usize,
    /// Maximum number of selected ordered pairs per target and slot.
    pub pair_cap: usize,
    /// Hard maximum sequence length (also the position-embedding row count).
    pub max_tokens: usize,
}

impl LmConfig {
    /// A recurrent core with an evolving population. No fixed slots or pair grid.
    pub fn dynamic(vocab_size: usize, width: usize, max_tokens: usize) -> Result<Self> {
        Self::new(vocab_size, width, 0, 0, max_tokens)
    }

    /// Both fixed-grid extents are absent in this layout.
    pub fn is_dynamic(&self) -> bool {
        self.slots == 0 && self.pair_cap == 0
    }

    /// Build and validate an LM configuration.
    pub fn new(
        vocab_size: usize,
        width: usize,
        slots: usize,
        pair_cap: usize,
        max_tokens: usize,
    ) -> Result<Self> {
        let config = Self {
            vocab_size,
            width,
            slots,
            pair_cap,
            max_tokens,
        };
        config.validate()?;
        Ok(config)
    }

    /// Re-validate a configuration that may have been built field-by-field.
    pub fn validate(&self) -> Result<()> {
        for (field, value) in [
            ("vocab_size", self.vocab_size),
            ("width", self.width),
            ("slots", self.slots),
            ("pair_cap", self.pair_cap),
            ("max_tokens", self.max_tokens),
        ] {
            if value == 0 && !(self.is_dynamic() && matches!(field, "slots" | "pair_cap")) {
                return Err(Error::Config(format!("{field} must be a positive integer")));
            }
        }
        validate_core_parameter_dimensions(self.width, self.width, self.slots)?;
        self.vocab_size
            .checked_mul(self.width)
            .and_then(|_| self.max_tokens.checked_mul(self.width))
            .ok_or_else(|| {
                Error::Overflow("language-model parameter dimensions overflow".into())
            })?;
        Ok(())
    }

    /// Derive the embedded core configuration with `input_width == width`.
    ///
    /// This preserves the layout, including the slot-free dynamic configuration.
    pub fn core(&self) -> CoreConfig {
        CoreConfig {
            input_width: self.width,
            width: self.width,
            slots: self.slots,
            pair_cap: self.pair_cap,
            max_tokens: self.max_tokens,
        }
    }
}

/// Check every derived extent used by the core parameter shapes before those
/// shapes are built or used to allocate tensors.
fn validate_core_parameter_dimensions(
    input_width: usize,
    width: usize,
    slots: usize,
) -> Result<()> {
    let twice_width = width
        .checked_mul(2)
        .ok_or_else(|| Error::Overflow("core parameter dimensions overflow".into()))?;
    let read_gate_width = input_width
        .checked_add(width)
        .ok_or_else(|| Error::Overflow("core parameter dimensions overflow".into()))?;
    let write_gate_width = input_width
        .checked_add(twice_width)
        .ok_or_else(|| Error::Overflow("core parameter dimensions overflow".into()))?;
    width
        .checked_mul(input_width)
        .and_then(|_| slots.checked_mul(width))
        .and_then(|_| width.checked_mul(width))
        .and_then(|_| width.checked_mul(twice_width))
        .and_then(|_| width.checked_mul(read_gate_width))
        .and_then(|_| width.checked_mul(write_gate_width))
        .ok_or_else(|| Error::Overflow("core parameter tensor dimensions overflow".into()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CoreConfig, LmConfig};
    use crate::error::Error;

    #[test]
    fn core_config_rejects_each_zero_field() {
        for (field, config) in [
            ("input_width", CoreConfig::new(0, 2, 1, 1, 1).unwrap_err()),
            ("width", CoreConfig::new(2, 0, 1, 1, 1).unwrap_err()),
            ("slots", CoreConfig::new(2, 2, 0, 1, 1).unwrap_err()),
            ("pair_cap", CoreConfig::new(2, 2, 1, 0, 1).unwrap_err()),
            ("max_tokens", CoreConfig::new(2, 2, 1, 1, 0).unwrap_err()),
        ] {
            assert_eq!(
                config,
                Error::Config(format!("{field} must be a positive integer")),
                "field {field}"
            );
        }
    }

    #[test]
    fn lm_config_rejects_each_zero_field() {
        for (field, config) in [
            ("vocab_size", LmConfig::new(0, 2, 1, 1, 1).unwrap_err()),
            ("width", LmConfig::new(4, 0, 1, 1, 1).unwrap_err()),
            ("slots", LmConfig::new(4, 2, 0, 1, 1).unwrap_err()),
            ("pair_cap", LmConfig::new(4, 2, 1, 0, 1).unwrap_err()),
            ("max_tokens", LmConfig::new(4, 2, 1, 1, 0).unwrap_err()),
        ] {
            assert_eq!(
                config,
                Error::Config(format!("{field} must be a positive integer")),
                "field {field}"
            );
        }
    }

    #[test]
    fn lm_core_uses_width_as_input_width() {
        let config = LmConfig::new(7, 3, 2, 4, 5).unwrap();
        let core = config.core();
        assert_eq!(
            core,
            CoreConfig {
                input_width: 3,
                width: 3,
                slots: 2,
                pair_cap: 4,
                max_tokens: 5,
            }
        );
        assert_eq!(core.input_width, config.width);
    }

    #[test]
    fn direct_zero_fields_fail_validate() {
        let config = CoreConfig {
            input_width: 1,
            width: 0,
            slots: 1,
            pair_cap: 1,
            max_tokens: 1,
        };
        assert_eq!(
            config.validate(),
            Err(Error::Config("width must be a positive integer".into()))
        );
    }

    #[test]
    fn configs_reject_derived_shape_overflow() {
        assert!(matches!(
            CoreConfig::new(usize::MAX, 1, 1, 1, 1),
            Err(Error::Overflow(_))
        ));
        assert!(matches!(
            CoreConfig::new(1, usize::MAX, 1, 1, 1),
            Err(Error::Overflow(_))
        ));
        assert!(matches!(
            LmConfig::new(8, usize::MAX, 1, 1, 1),
            Err(Error::Overflow(_))
        ));
    }
}
