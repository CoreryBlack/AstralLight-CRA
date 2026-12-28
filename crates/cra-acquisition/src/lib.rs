#![forbid(unsafe_code)]
//! Finite mathematical worlds, experimental verified memory and Rust CRA backends.
pub mod baselines;
pub mod control;
pub mod discovery;
mod factored;
mod inquiry;
mod judge;
mod language;
mod memory;
mod transfer;
pub use transfer::transfer_fixture;
pub mod neural;
pub mod protocol;
pub use factored::{Executor, SNAPSHOT};
pub use inquiry::{Decision, Expansion, Journal, Probe, Status, Strategy};
pub use judge::World;
pub use language::{Level, Rule, SYMBOLS, Transform};
pub use memory::{Archive, Review};
mod exam;
mod laws;
pub use exam::{Change, Outcome, Report};
pub use laws::{Discovery, Equation, Verdict};
