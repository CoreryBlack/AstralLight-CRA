//! Single-round CRA core facade.
//!
//! This module owns the public [`GeneralCra`] model wrapper, the [`Batch`]
//! input bundle, the [`Forward`] handle returned by a successful forward pass,
//! and the [`SelectionTrace`] of the discrete ordered-pair top-k selection.
//! The dense forward math lives in the crate-private `build` module and the
//! reverse pass lives in the crate-private `backward` module; this file only
//! validates inputs, creates the cleaned input leaf, invokes the builder, and
//! exposes the resulting tape.
//!
//! [`Gradients`] is defined by the backward module (it is the only constructor
//! of that type) and re-exported here, so callers reach it through the `core`
//! module or the crate-root re-export without knowing the internal split.
//!
//! # Validation order
//!
//! [`GeneralCra::forward`] reproduces the Python `_validate_inputs` order
//! (`research/general-cra/cra_general/core.py:273-319`) exactly:
//!
//! 1. `x` rank and shape: `[B, T, D]`, `B > 0`, `T > 0`, `D == input_width`,
//!    `T <= max_tokens`;
//! 2. every parameter in [`CORE_PARAM_ORDER`] is finite, reported as
//!    [`Error::NonFiniteParam`] with the Python-relative name (no `core.`
//!    prefix);
//! 3. the optional validity mask has shape `[B, T]`;
//! 4. every *valid* input token is finite ([`Error::Value`] with the Python
//!    message `valid tokens must contain only finite values`); padding values
//!    are never inspected and may be `NaN`/`±Infinity`;
//! 5. the cleaned input (padding replaced by exact zeros) becomes the tape
//!    input leaf under the Python label `cleaned input`.
//!
//! Python-only failures have no Rust counterpart: the crate is `f64`-only,
//! CPU-only, row-major, and has no autocast, so dtype/device/autocast errors are
//! not applicable. `causal` is a `bool` by construction.
//!
//! # Crate-internal interface
//!
//! `build::build` is called with
//! `(tape, weights, prefix, config, input, mask, causal)` and must return a
//! `Built` value whose fields are readable as:
//!
//! * `output: NodeId` — the final residual output node;
//! * `names: BTreeMap<String, NodeId>` — every registered forward node name
//!   (prefixed with `prefix` by the builder);
//! * `params: BTreeMap<String, NodeId>` — the 27 parameter leaves keyed by the
//!   Python-relative name (the builder creates them as `Check::None` leaves
//!   after this module has validated them);
//! * `selection` — the discrete selection of the ordered-pair grid, either a
//!   [`Selection`] or an already-built [`SelectionTrace`].
//!
//! `params` is what makes [`Gradients::params`] and the LM's 31-key gradient
//! map possible; it is the field required by the design review.
//!
//! `backward::finish` then receives `(tape, output, input, param_ids, names,
//! valid, cotangent)` and returns the dense [`Gradients`].

use std::collections::BTreeMap;

use crate::config::CoreConfig;
use crate::error::{Error, Result};
use crate::math;
use crate::select::Selection;
use crate::tape::{Check, NodeId, Tape};
use crate::tensor::{Mask, Tensor};
use crate::weights::{CORE_PARAM_ORDER, Weights};

pub(crate) mod backward;
pub(crate) mod build;
pub(crate) mod incremental;

pub use backward::Gradients;

/// Python's `_validate_inputs` message for a non-rank-3 `x`.
const X_SHAPE_MESSAGE: &str = "x must be a tensor with shape [B, T, D]";
/// Python's `_validate_inputs` message for an empty batch or sequence.
const POSITIVE_DIMENSIONS_MESSAGE: &str = "batch and token dimensions must be positive";
/// Python's `_validate_inputs` message for a mask whose shape is not `[B, T]`.
const MASK_SHAPE_MESSAGE: &str = "valid_mask must have shape [B, T]";
/// Python's `_validate_inputs` message for a non-finite valid token.
const VALID_VALUES_MESSAGE: &str = "valid tokens must contain only finite values";

/// A batch of token representations plus its optional validity mask.
///
/// `x` is `[B, T, D]` in row-major order. `valid` is `[B, T]`; when it is
/// `None` every token is treated as valid. Shapes are validated by
/// [`GeneralCra::forward`], not by [`Batch::new`], so callers can build the
/// bundle first and validate at the model boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    /// Token representations, shape `[B, T, D]`.
    pub x: Tensor,
    /// Optional `[B, T]` validity mask (`None` means all tokens are valid).
    pub valid: Option<Mask>,
}

impl Batch {
    /// Bundle a token tensor with its optional validity mask.
    pub fn new(x: Tensor, valid: Option<Mask>) -> Self {
        Self { x, valid }
    }
}

/// Discrete top-k selection over the ordered-pair score grid.
///
/// The selection is not differentiable by itself: `indices`/`valid`/`weights`
/// are discrete data, and gradients flow only through the gathered
/// `selected_scores` and the selected pair values (see the crate docs). The
/// trace is exposed for fixtures and diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectionTrace {
    /// Selection layout `[B, T, S, K]`.
    pub shape: Vec<usize>,
    /// Fixed slot count `K = min(pair_cap, T * T)`.
    pub k: usize,
    /// Selected flat pair indices (`left * T + right`), `B * T * S * K` long.
    pub indices: Vec<u32>,
    /// Whether each selected slot was valid, same length as `indices`.
    pub valid: Vec<bool>,
    /// Masked-softmax weight of each slot (exactly `0.0` when invalid).
    pub weights: Vec<f64>,
}

/// Internal conversion from the discrete selection produced by the builder.
///
/// The builder may hand back either [`Selection`] (the value type of
/// [`crate::select::select`]) or an already-shaped [`SelectionTrace`]. Both are
/// accepted so the public trace layout stays owned by this module without
/// forcing the builder to depend on it.
pub(crate) trait IntoSelectionTrace {
    fn into_trace(self, shape: Vec<usize>) -> SelectionTrace;
}

impl IntoSelectionTrace for Selection {
    fn into_trace(self, shape: Vec<usize>) -> SelectionTrace {
        SelectionTrace {
            shape,
            k: self.k,
            indices: self.indices,
            valid: self.valid,
            weights: self.weights,
        }
    }
}

impl IntoSelectionTrace for SelectionTrace {
    fn into_trace(self, shape: Vec<usize>) -> SelectionTrace {
        SelectionTrace { shape, ..self }
    }
}

/// A forward-pass handle: the tape plus everything the backward pass needs.
///
/// A `Forward` owns its [`Tape`], so node values are read through
/// [`Forward::value`]/[`Forward::node_value`] and the output through
/// [`Forward::output`]; there is deliberately no way to obtain a value without
/// the tape that produced it.
#[derive(Debug)]
pub struct Forward {
    tape: Tape,
    output: NodeId,
    input: NodeId,
    param_ids: BTreeMap<String, NodeId>,
    names: BTreeMap<String, NodeId>,
    valid: Mask,
    selection: SelectionTrace,
}

impl Forward {
    /// Final residual output `[B, T, D]` (padding rows are exact zeros).
    pub fn output(&self) -> &Tensor {
        self.tape
            .value(self.output)
            .expect("the output node belongs to this forward tape")
    }

    /// Identifier of the output node.
    pub fn output_node(&self) -> NodeId {
        self.output
    }

    /// Identifier of a registered named node.
    pub fn node(&self, name: &str) -> Option<NodeId> {
        self.names.get(name).copied()
    }

    /// Value of a node by identifier (`None` when the identifier is not on this
    /// tape).
    pub fn node_value(&self, id: NodeId) -> Option<&Tensor> {
        self.tape.value(id)
    }

    /// Value of a registered named node.
    pub fn value(&self, name: &str) -> Option<&Tensor> {
        self.tape.value(self.node(name)?)
    }

    /// Every registered forward node name.
    pub fn names(&self) -> &BTreeMap<String, NodeId> {
        &self.names
    }

    /// The discrete ordered-pair selection.
    pub fn selection(&self) -> &SelectionTrace {
        &self.selection
    }

    /// Run the reverse pass with `cotangent` at the output.
    ///
    /// The cotangent must match the output shape `[B, T, D]`; padding rows are
    /// dropped by selection, not by multiplication, so they may legally contain
    /// `NaN`/`±Infinity`. See [`Gradients`] for the result layout.
    pub fn backward(self, cotangent: &Tensor) -> Result<Gradients> {
        backward::finish(
            &self.tape,
            self.output,
            self.input,
            &self.param_ids,
            &self.names,
            &self.valid,
            cotangent,
        )
    }
}

/// One-round CRA core with validated configuration and parameters.
///
/// Construction checks the configuration and the exact 27-key core weight set
/// (names and shapes) but deliberately does not check parameter finiteness;
/// [`GeneralCra::forward`] reports non-finite parameters with the exact Python
/// message and the relative parameter name.
#[derive(Debug, Clone)]
pub struct GeneralCra {
    config: CoreConfig,
    weights: Weights,
}

impl GeneralCra {
    /// Build a core from a validated configuration and the 27 core tensors.
    ///
    /// Errors are [`Error::Config`] for invalid configuration fields and
    /// [`Error::Shape`] for a missing/extra/mis-shaped parameter.
    pub fn new(config: CoreConfig, weights: Weights) -> Result<Self> {
        config.validate()?;
        weights.validate_core(&config)?;
        Ok(Self { config, weights })
    }

    /// The configuration this core was built with.
    pub fn config(&self) -> &CoreConfig {
        &self.config
    }

    /// The parameters this core was built with.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Apply one target-local CRA round and return the tape-backed forward
    /// handle.
    ///
    /// See the module docs for the exact validation order and messages.
    pub fn forward(&self, batch: &Batch, causal: bool) -> Result<Forward> {
        self.forward_impl(batch, causal, false)
    }

    /// Apply the same core using a source-mask and selected-pair tape path.
    /// This omits the `[B,T,S,T,T]` pair-score node and its slot-expanded mask;
    /// `Forward::value("pair_scores")` is therefore unavailable in this mode.
    pub fn forward_low_memory(&self, batch: &Batch, causal: bool) -> Result<Forward> {
        self.forward_impl(batch, causal, true)
    }

    fn forward_impl(&self, batch: &Batch, causal: bool, low_memory_pairs: bool) -> Result<Forward> {
        let input_width = self.config.input_width;
        let shape = batch.x.shape();

        // 1. `x` shape. dtype/device/autocast checks are Python-only and not
        //    applicable to this f64/CPU implementation.
        if shape.len() != 3 {
            return Err(Error::Value(X_SHAPE_MESSAGE.to_owned()));
        }
        let (batch_size, tokens, width) = (shape[0], shape[1], shape[2]);
        if batch_size == 0 || tokens == 0 {
            return Err(Error::Value(POSITIVE_DIMENSIONS_MESSAGE.to_owned()));
        }
        if width != input_width {
            return Err(Error::Value(format!(
                "expected input width {input_width}, got {width}"
            )));
        }
        if tokens > self.config.max_tokens {
            return Err(Error::Value(format!(
                "sequence length {tokens} exceeds max_tokens={}",
                self.config.max_tokens
            )));
        }

        // 2. Parameters, in the Python registration order used by
        //    `named_parameters()`. Names stay relative (no `core.` prefix).
        for name in CORE_PARAM_ORDER {
            let parameter = self.weights.tensor(name).ok_or_else(|| {
                Error::Shape(format!(
                    "missing parameter {name}; call Weights::validate_core first"
                ))
            })?;
            if !parameter.is_finite() {
                return Err(Error::NonFiniteParam(name.to_owned()));
            }
        }

        // 3. Validity mask shape.
        let positions = batch_size.checked_mul(tokens).ok_or_else(|| {
            Error::Overflow(format!(
                "input [{batch_size}, {tokens}] token count overflows usize"
            ))
        })?;
        let valid = match &batch.valid {
            Some(mask) => {
                if mask.shape() != [batch_size, tokens].as_slice() {
                    return Err(Error::Value(MASK_SHAPE_MESSAGE.to_owned()));
                }
                mask.clone()
            }
            None => Mask::new(vec![batch_size, tokens], vec![true; positions])?,
        };

        // 4. Only valid tokens must be finite. Padding values are never read by
        //    any projection and are overwritten by exact zeros below.
        let data = batch.x.data();
        for (position, is_valid) in valid.data().iter().enumerate() {
            if *is_valid
                && !data[position * width..(position + 1) * width]
                    .iter()
                    .all(|value| value.is_finite())
            {
                return Err(Error::Value(VALID_VALUES_MESSAGE.to_owned()));
            }
        }

        // 5. Cleaned input leaf. Padding is replaced by literal zeros (never
        //    `mask * value`), so a padding NaN cannot contaminate an edge.
        let mut cleaned = vec![0.0f64; batch.x.numel()];
        for (position, is_valid) in valid.data().iter().enumerate() {
            if *is_valid {
                let start = position * width;
                cleaned[start..start + width].copy_from_slice(&data[start..start + width]);
            }
        }
        if !math::all_finite(&cleaned) {
            return Err(Error::NonFinite("cleaned input".to_owned()));
        }

        let mut tape = Tape::new();
        let input = tape.leaf(
            "cleaned input",
            &Check::Full,
            vec![batch_size, tokens, width],
            cleaned,
        )?;

        let built = build::build(
            &mut tape,
            &self.weights,
            "",
            &self.config,
            input,
            &valid,
            causal,
            low_memory_pairs,
        )?;

        // `Built.selection` is either the raw `Selection` or an already-shaped
        // `SelectionTrace`; both implement the internal conversion.
        let k = built.selection.k;
        let selection_shape = vec![batch_size, tokens, self.config.slots, k];
        let selection = built.selection.into_trace(selection_shape);

        Ok(Forward {
            tape,
            output: built.output,
            input,
            param_ids: built.params,
            names: built.names,
            valid,
            selection,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{Batch, GeneralCra, IntoSelectionTrace, SelectionTrace};
    use crate::config::CoreConfig;
    use crate::error::Error;
    use crate::select::Selection;
    use crate::tensor::{Mask, Tensor};
    use crate::weights::{CORE_PARAM_ORDER, Weights, init_core};

    fn test_config() -> CoreConfig {
        CoreConfig::new(2, 3, 1, 2, 4).unwrap()
    }

    fn test_model() -> GeneralCra {
        GeneralCra::new(test_config(), init_core(&test_config(), 7)).unwrap()
    }

    fn x_1x2x2() -> Tensor {
        Tensor::from_vec(vec![1, 2, 2], vec![0.1, 0.2, 0.3, 0.4]).unwrap()
    }

    #[test]
    fn batch_new_preserves_the_inputs() {
        let x = x_1x2x2();
        let mask = Mask::new(vec![1, 2], vec![true, false]).unwrap();
        let batch = Batch::new(x.clone(), Some(mask.clone()));
        assert_eq!(batch.x, x);
        assert_eq!(batch.valid, Some(mask));
        assert_eq!(Batch::new(x, None).valid, None);
    }

    #[test]
    fn new_rejects_invalid_configuration_before_weights() {
        let config = CoreConfig {
            input_width: 2,
            width: 0,
            slots: 1,
            pair_cap: 1,
            max_tokens: 1,
        };
        let error = GeneralCra::new(config, Weights::default()).unwrap_err();
        assert_eq!(
            error,
            Error::Config("width must be a positive integer".into())
        );
    }

    #[test]
    fn new_rejects_missing_extra_and_mis_shaped_parameters() {
        let config = test_config();
        let weights = init_core(&config, 7);
        let rebuild = |mutate: &dyn Fn(&mut BTreeMap<String, Tensor>)| {
            let mut tensors: BTreeMap<String, Tensor> = weights
                .iter()
                .map(|(name, tensor)| (name.clone(), tensor.clone()))
                .collect();
            mutate(&mut tensors);
            Weights::from_tensors(tensors)
        };

        let missing = rebuild(&|tensors| {
            tensors.remove("output.weight");
        });
        assert_eq!(
            GeneralCra::new(config, missing).unwrap_err(),
            Error::Shape("missing parameter output.weight".into())
        );

        let extra = rebuild(&|tensors| {
            tensors.insert("extra".into(), Tensor::zeros(vec![1]).unwrap());
        });
        assert_eq!(
            GeneralCra::new(config, extra).unwrap_err(),
            Error::Shape("unexpected parameter extra".into())
        );

        let mis_shaped = rebuild(&|tensors| {
            tensors.insert("slot_ids".into(), Tensor::zeros(vec![3, 3]).unwrap());
        });
        match GeneralCra::new(config, mis_shaped) {
            Err(Error::Shape(message)) => {
                assert!(
                    message.contains("parameter slot_ids has shape"),
                    "{message}"
                )
            }
            other => panic!("expected a shape error, got {other:?}"),
        }
    }

    #[test]
    fn validation_rejects_non_rank_three_input() {
        let model = test_model();
        let x = Tensor::from_vec(vec![2], vec![0.1, 0.2]).unwrap();
        assert_eq!(
            model.forward(&Batch::new(x, None), false).unwrap_err(),
            Error::Value("x must be a tensor with shape [B, T, D]".into())
        );
    }

    #[test]
    fn validation_rejects_empty_batch_or_sequence() {
        let model = test_model();
        let empty_batch = Tensor::zeros(vec![0, 2, 2]).unwrap();
        assert_eq!(
            model
                .forward(&Batch::new(empty_batch, None), false)
                .unwrap_err(),
            Error::Value("batch and token dimensions must be positive".into())
        );
        let empty_sequence = Tensor::zeros(vec![1, 0, 2]).unwrap();
        assert_eq!(
            model
                .forward(&Batch::new(empty_sequence, None), false)
                .unwrap_err(),
            Error::Value("batch and token dimensions must be positive".into())
        );
    }

    #[test]
    fn validation_rejects_input_width_mismatch() {
        let model = test_model();
        let x = Tensor::zeros(vec![1, 2, 3]).unwrap();
        assert_eq!(
            model.forward(&Batch::new(x, None), false).unwrap_err(),
            Error::Value("expected input width 2, got 3".into())
        );
    }

    #[test]
    fn validation_rejects_sequence_beyond_max_tokens() {
        let model = test_model();
        let x = Tensor::zeros(vec![1, 5, 2]).unwrap();
        assert_eq!(
            model.forward(&Batch::new(x, None), false).unwrap_err(),
            Error::Value("sequence length 5 exceeds max_tokens=4".into())
        );
    }

    #[test]
    fn validation_reports_non_finite_parameters_with_relative_names() {
        let config = test_config();
        let mut weights = init_core(&config, 7);
        weights.tensor_mut("slot_ids").unwrap().data_mut()[0] = f64::INFINITY;
        let model = GeneralCra::new(config, weights).unwrap();
        let error = model
            .forward(&Batch::new(x_1x2x2(), None), false)
            .unwrap_err();
        assert_eq!(error, Error::NonFiniteParam("slot_ids".into()));
        assert_eq!(error.to_string(), "non-finite values in parameter slot_ids");
        assert!(!error.to_string().contains("core."));
    }

    #[test]
    fn validation_checks_parameters_before_the_mask_shape() {
        let config = test_config();
        let mut weights = init_core(&config, 7);
        weights.tensor_mut("init_target.weight").unwrap().data_mut()[0] = f64::NAN;
        let model = GeneralCra::new(config, weights).unwrap();
        let bad_mask = Mask::new(vec![1, 3], vec![true; 3]).unwrap();
        let error = model
            .forward(&Batch::new(x_1x2x2(), Some(bad_mask)), false)
            .unwrap_err();
        assert_eq!(error, Error::NonFiniteParam("init_target.weight".into()));
    }

    #[test]
    fn validation_checks_x_shape_before_parameters() {
        let config = test_config();
        let mut weights = init_core(&config, 7);
        weights.tensor_mut("slot_ids").unwrap().data_mut()[0] = f64::NAN;
        let model = GeneralCra::new(config, weights).unwrap();
        let bad_x = Tensor::from_vec(vec![2], vec![1.0, 2.0]).unwrap();
        assert_eq!(
            model.forward(&Batch::new(bad_x, None), false).unwrap_err(),
            Error::Value("x must be a tensor with shape [B, T, D]".into())
        );
    }

    #[test]
    fn validation_requires_the_mask_to_match_the_input() {
        let model = test_model();
        let mask = Mask::new(vec![1, 3], vec![true; 3]).unwrap();
        assert_eq!(
            model
                .forward(&Batch::new(x_1x2x2(), Some(mask)), false)
                .unwrap_err(),
            Error::Value("valid_mask must have shape [B, T]".into())
        );
    }

    #[test]
    fn validation_rejects_non_finite_valid_tokens() {
        let model = test_model();
        let x = Tensor::from_vec(vec![1, 2, 2], vec![1.0, 2.0, f64::NAN, 4.0]).unwrap();
        let mask = Mask::new(vec![1, 2], vec![true, true]).unwrap();
        assert_eq!(
            model
                .forward(&Batch::new(x, Some(mask)), false)
                .unwrap_err(),
            Error::Value("valid tokens must contain only finite values".into())
        );
    }

    #[test]
    fn selection_trace_conversion_keeps_the_public_layout() {
        let selection = Selection {
            k: 2,
            n: 4,
            indices: vec![1, 2, 0, 3],
            valid: vec![true, true, false, false],
            scores: vec![0.5, 0.25, 0.0, 0.0],
            weights: vec![0.75, 0.25, 0.0, 0.0],
        };
        let trace = selection.into_trace(vec![1, 1, 1, 2]);
        assert_eq!(
            trace,
            SelectionTrace {
                shape: vec![1, 1, 1, 2],
                k: 2,
                indices: vec![1, 2, 0, 3],
                valid: vec![true, true, false, false],
                weights: vec![0.75, 0.25, 0.0, 0.0],
            }
        );

        let trace = SelectionTrace {
            shape: vec![9, 9, 9, 9],
            k: 1,
            indices: vec![3],
            valid: vec![true],
            weights: vec![1.0],
        };
        let trace = trace.into_trace(vec![1, 2, 1, 1]);
        assert_eq!(trace.shape, vec![1, 2, 1, 1]);
        assert_eq!(trace.k, 1);
        assert_eq!(trace.indices, vec![3]);
        assert_eq!(trace.weights, vec![1.0]);
    }

    #[test]
    fn parameter_order_is_the_reference_registration_order() {
        // Guards against a facade that checks parameters in a different order
        // than Python's `named_parameters()`.
        assert_eq!(CORE_PARAM_ORDER.len(), 27);
        assert_eq!(CORE_PARAM_ORDER[0], "init_target.weight");
        assert_eq!(CORE_PARAM_ORDER[26], "output.weight");
    }

    // ------------------------------------------------------------------
    // Acceptance flows that require the real `core::build`/`core::backward`
    // implementations (other wave-2 modules).
    // ------------------------------------------------------------------

    #[test]
    fn acceptance_single_causal_token_is_the_identity() {
        let config = CoreConfig::new(2, 3, 1, 1, 2).unwrap();
        let model = GeneralCra::new(config, init_core(&config, 3)).unwrap();
        let x = Tensor::from_vec(vec![1, 1, 2], vec![0.25, -0.75]).unwrap();
        let forward = model.forward(&Batch::new(x.clone(), None), true).unwrap();
        assert_eq!(forward.output(), &x);
        assert!(forward.node_value(forward.output_node()).is_some());
        assert_eq!(forward.node("not-registered"), None);
        assert_eq!(forward.value("not-registered"), None);
    }

    #[test]
    fn acceptance_all_padding_is_exact_zero() {
        let config = CoreConfig::new(1, 2, 1, 1, 3).unwrap();
        let model = GeneralCra::new(config, init_core(&config, 3)).unwrap();
        let x = Tensor::from_vec(vec![2, 2, 1], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let mask = Mask::new(vec![2, 2], vec![false; 4]).unwrap();
        let forward = model.forward(&Batch::new(x, Some(mask)), true).unwrap();
        assert_eq!(forward.output().data(), &[0.0; 4]);

        let cotangent = Tensor::from_vec(vec![2, 2, 1], vec![1.0; 4]).unwrap();
        let grads = forward.backward(&cotangent).unwrap();
        assert_eq!(grads.input(), &[0.0; 4][..]);
        for name in CORE_PARAM_ORDER {
            let gradient = grads.param(name).expect("all 27 parameter gradients exist");
            assert!(
                gradient.iter().all(|value| *value == 0.0),
                "parameter {name} gradient is not exact zero"
            );
        }
    }
}
