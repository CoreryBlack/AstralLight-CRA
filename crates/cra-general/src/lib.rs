#![forbid(unsafe_code)]
//! `cra-general` — a Rust reference implementation of the single-round,
//! task-agnostic CRA core and its causal LM integration.
//!
//! # Scope
//!
//! * One `GeneralCra` round: target-local address/content reads, ordered-pair
//!   proposal scores, stable top-k selection, a selected-pair MLP, gated
//!   read/write, and a pooled residual update.
//! * A causal LM head trained with next-token cross-entropy, AdamW, and a
//!   deterministic small-batch trainer (later waves).
//! * `f64`, CPU, row-major layout only. There is no `f32`, GPU/CUDA, Python
//!   FFI, `build.rs`, or `extern "C"` surface. Python-only failures such as
//!   dtype/device mismatch or enabled autocast are not applicable here.
//! * One core round only: no multi-round slot iteration, no RoPE, no packed
//!   document boundary isolation, no incremental cache or generation, and no
//!   weight tying. `Trainer` provides self-contained binary checkpoint/resume.
//!
//! # Semantics
//!
//! A target token `t` may read strictly earlier valid sources in causal mode
//! (`s < t`) or any non-self valid source otherwise (`s != t`). Padding tokens
//! never participate in an edge. The pair grid is ordered: `(left, right)` and
//! `(right, left)` are distinct candidates, and the diagonal is excluded.
//!
//! Forward values, named intermediate nodes, input gradients, and parameter
//! gradients are exposed through a tensor-level reverse-mode tape. A single
//! forward implementation defines both directions; gradients accumulate
//! deterministically in reverse creation order.
//!
//! # Complexity
//!
//! The ordered pair grid has shape `[B, T, S, T, T]`, so storage is
//! `O(B * S * T^3)` and selection costs up to `O(B * S * T^3 * log(T^2))`
//! comparisons. Only selected pairs are evaluated by the pair MLP. `max_tokens`
//! is the only hard limit; there is deliberately no additional memory guard, so
//! large `T` can exhaust memory.
//!
//! # Check policy
//!
//! Every tape node is registered with a label. Core nodes use a full finite
//! check and report `non-finite values in {label}` exactly like the Python
//! `_check_finite` calls. Values validated separately (core parameter leaves
//! checked as `non-finite values in parameter {name}`, and the LM embedding /
//! head nodes whose padding-only values may legally be non-finite) use
//! `Check::None`. Backward propagation never inspects node values; it checks
//! only the final parameter and valid-input gradients.
//!
//! # Fixtures
//!
//! Test fixtures use the `f64-sentinel-v1` JSON encoding, where `NaN`,
//! `Infinity`, and `-Infinity` are strings because the fixtures are emitted with
//! `allow_nan=False`. That encoding exists only in the test support layer and
//! never appears in the runtime API.
//!
//! # Current state
//!
//! The crate exposes the foundation layer (configuration, errors, tensors,
//! deterministic initialization, masks, stable selection, math primitives, and
//! the complete tape operator surface) together with the single-round `core`,
//! the causal `lm` integration, the `optim` AdamW state, and the deterministic
//! `train` loop.
//!
//! # Example
//!
//! ```
//! use cra_general::{Mask, Tensor};
//!
//! let tensor = Tensor::zeros(vec![2, 3]).unwrap();
//! assert_eq!(tensor.numel(), 6);
//! assert_eq!(tensor.get(&[1, 2]), Some(0.0));
//!
//! let mask = Mask::new(vec![2, 3], vec![true, true, false, true, false, false]).unwrap();
//! assert_eq!(mask.count(), 3);
//! ```

pub mod config;
pub mod core;
pub mod error;
pub mod lm;
pub mod masks;
pub mod math;
pub mod optim;
pub mod rng;
pub mod select;
pub mod tape;
pub mod tensor;
pub mod train;
pub mod weights;

mod checkpoint;

pub use config::{CoreConfig, LmConfig};
pub use error::{Error, Result};
pub use masks::Masks;
pub use optim::Parameter;
pub use select::{Selection, select};
pub use tape::{NodeId, Tape};
pub use tensor::{Mask, Tensor};
pub use weights::{CORE_PARAM_ORDER, Weights, init_core, init_lm};
