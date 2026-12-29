//! Optimizer state and update rules.
//!
//! The only optimizer in this wave is [`AdamW`], a `f64` CPU implementation
//! with global gradient clipping, decoupled weight decay, and an atomic
//! two-phase parameter update. The update lives in [`adamw`]; this module only
//! re-exports its public surface so callers reach it as
//! `cra_general::optim::{AdamW, AdamWConfig, Moments, Parameter, StepStats}`.

pub mod adamw;
pub mod layout;

pub use adamw::{AdamW, AdamWConfig, Moments, Parameter, StepStats};
pub use layout::{ParameterLayout, ParameterLayoutEntry, ParameterLayoutSpec};
