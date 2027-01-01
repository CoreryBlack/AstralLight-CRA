//! Independent dense causal Transformer. Only the "shared" condition uses
//! CRA's *same* trainable graph, data, migration and decision interface.
//! "Direct" predicts a complete aligned sequence without output feedback.

// Compile the same kernels with each development-selected aspect ratio.
// The last comparison aligns the causal prior while keeping the standard arm.
pub mod shared {
    const D: usize = 12;
    const H: usize = 3;
    const T: usize = 3;
    const F: usize = 7;
    const SHIFT: bool = false;
    include!("transformer/cell.rs");
}
pub mod direct {
    const D: usize = 8;
    const H: usize = 4;
    const T: usize = 3;
    const F: usize = 35;
    const SHIFT: bool = false;
    include!("transformer/cell.rs");
}
pub mod prior {
    const D: usize = 12;
    const H: usize = 3;
    const T: usize = 3;
    const F: usize = 7;
    const SHIFT: bool = true;
    include!("transformer/cell.rs");
}
