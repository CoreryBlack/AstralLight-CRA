//! Task-independent execution of acquired relations.
//!
//! The frozen network supplies priorities over sources. The program owns the
//! edges, argument roles and branch dependencies. The environment implements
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
