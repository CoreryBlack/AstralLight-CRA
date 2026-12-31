//! Task-independent execution of acquired relations.
//!
//! The model can rank sources, consolidate verified transitions and recall
//! executable definitions and dependencies from its own weights. The environment implements
//! leaf reads, stream decoding, domain checks and a binary observation. Only
//! explicit feedback can turn a tentative computation into evidence.
mod agenda;
mod evidence;
mod graph;
mod machine;
pub use agenda::{Agenda, Execution, Link};
pub use evidence::{Evidence, Phase};
pub use graph::Graph;
pub use machine::{Body, Catalog, Effect, Fault, Host, Outcome, Term};

pub mod formation;
pub mod neural;
