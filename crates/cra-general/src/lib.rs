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
//! * The default model is `f64`, CPU and row-major. The optional `cuda`
//!   feature also provides a hybrid path: linear and batched matrix products
//!   and their VJPs run in FP32 on CUDA. Other ops and the model mirror remain
//!   host f64; an explicit optional FP32 CUDA AdamW keeps its moments on the
//!   device. The model transfers data per operation and is not fully device-resident.
//! * One core round only: no multi-round slot iteration, no RoPE, no packed
//!   document boundary isolation, no incremental cache, and no weight tying.
//!   Greedy generation recomputes the full prefix. `Trainer` provides
//!   self-contained binary checkpoint/resume.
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
//! The full diagnostic path materializes `[B, T, S, T, T]` pair scores. The
//! low-memory path avoids the cubic pair mask and score grid; CPU selection
//! merges ordered candidate streams and can still degrade for many tied
//! scores. Other tensors can grow quadratically with T;
//! `max_tokens` is not a memory budget, so large inputs can exhaust memory.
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

pub mod cognitive_probe;
pub mod cognitive_reward;
pub mod conditional_env;
pub mod config;
pub mod core;
pub mod data;
pub mod error;
#[cfg(all(feature = "cuda", unix))]
pub mod gpu;
pub mod inference_checkpoint;
pub mod lm;
pub mod masks;
pub mod math;
pub mod multimodal;
pub mod optim;
pub mod policy_gradient;
pub mod relation;
pub mod rng;
pub mod run_checkpoint;
pub mod select;
pub mod tape;
pub mod tensor;
pub mod train;
pub mod transformer;
pub mod weights;

mod checkpoint;

pub use config::{CoreConfig, LmConfig, MAX_LM_ROUNDS};
pub use data::{
    BYTE_VOCAB_SIZE, BatchConfig, BytePairTokenizer, ByteTokenizer, DataError, DocumentFormat,
    LmBatchCursor, LmBatchStream, TextTokenizer,
};
pub use error::{Error, Result};
pub use masks::Masks;
pub use optim::Parameter;
pub use select::{Selection, select};
pub use tape::{NodeId, Tape};
pub use tensor::{Mask, Tensor};
pub use weights::{CORE_PARAM_ORDER, Weights, init_core, init_lm, init_lm_with_layers};
