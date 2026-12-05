//! Causal language-model integration over the single-round CRA core.
//!
//! [`GeneralCraLm`] embeds token IDs, runs exactly one causal core round, and
//! projects only the valid rows through the language-model head:
//!
//! ```text
//! token_ids [B, T]
//!   -> token_embedding_rows  = gather(token_embedding, valid ids)
//!   -> position_embedding_rows = gather(position_embedding, valid positions)
//!   -> embedding_sum         (one row per valid token)
//!   -> clean_inputs [B, T, W]  (padding rows exactly zero)
//!   -> core round (causal)
//!   -> lm_head on the valid rows only
//!   -> logits [B, T, V]        (padding rows exactly zero)
//! ```
//!
//! Padding token IDs are never gathered, converted, or range-checked; they may
//! be arbitrary `i64` values. Position embeddings are indexed by the absolute
//! token position of each valid token. This matches the reference
//! `GeneralCRAReferenceLM`, whose `where(mask, x, 0)` cleaning step makes the
//! core observe exactly the same `clean_inputs` tensor this module builds.
//!
//! # Validation order
//!
//! [`GeneralCraLm::forward`] follows `GeneralCRAReferenceLM._mask` followed by
//! the shared core input checks:
//!
//! 1. `token_ids` must be rank-2 `[B, T]` with a matching value count.
//! 2. `B > 0`, `T > 0`, and `T <= max_tokens`
//!    (`token_ids batch and sequence must be nonempty and within max_tokens`).
//! 3. `valid_mask` must be bool and match `token_ids`
//!    (`valid_mask must be bool, colocated, and match token_ids`).
//! 4. every *valid* token ID must lie in `[0, vocab_size)`
//!    (`valid token IDs must be within the vocabulary`).
//! 5. all 27 core parameters must be finite
//!    ([`Error::NonFiniteParam`](crate::error::Error::NonFiniteParam), using the
//!    relative name without the `core.` prefix).
//! 6. the gathered valid embeddings must be finite
//!    (`valid tokens must contain only finite values`, an [`Error::Value`]).
//! 7. the valid language-model logits must be finite
//!    (`non-finite valid language-model logits`, an
//!    [`Error::NonFinite`](crate::error::Error::NonFinite)).
//!
//! Step 5 mirrors the core's own parameter check, which is otherwise reached
//! through the shared build function; keeping it here guarantees the LM reports
//! the relative parameter name even though the LM head runs after the core.
//!
//! # Check policy
//!
//! The embedding leaves, their gather/add nodes, the clean-input scatter, the
//! head input, the head itself, and the logits scatter are registered with
//! `Check::None`: padding-only embedding and head values may legally be
//! non-finite, and the two explicit checks above cover every value that can
//! reach a valid position. Everything else inside the core round uses the
//! core's own full checks. Backward propagation never inspects node values; it
//! checks only the final 31 parameter gradients.
//!
//! # Gradients
//!
//! The full-shape `token_embedding.weight` `[V, W]` and
//! `position_embedding.weight` `[max_tokens, W]` are tape leaves. The
//! `GatherRows` adjoint accumulates repeated IDs and leaves every unused row
//! at exact zero, so the returned `token_embedding.weight` and
//! `position_embedding.weight` gradients are already full-shape. The 27 core
//! gradients come from the shared core build and are keyed with the `core.`
//! prefix, giving exactly the 31 `state_dict` keys.
//!
//! # Fixture note
//!
//! The reference exporter records the *raw* pre-mask head output under its
//! `logits` node, while this module's `logits` node is the masked
//! `[B, T, V]` output with exact-zero padding rows (the same tensor returned by
//! `forward`). Values therefore agree on valid rows and the adjoint agrees
//! everywhere (the exported cotangent is already zero at padding), but the
//! padding *values* of that node differ; fixture tests must compare the valid
//! rows (or compare the `output` tensor) rather than all padding entries.

use std::collections::BTreeMap;

use crate::config::{CoreConfig, LmConfig};
use crate::core::Gradients;
use crate::core::build::{Built, build as build_core};
use crate::error::{Error, Result};
use crate::tape::ops_elementwise::broadcast_add;
use crate::tape::ops_index::{gather_rows, reshape, scatter_add_rows};
use crate::tape::ops_linear::linear;
use crate::tape::{Check, NodeId, Tape};
use crate::tensor::{Mask, Tensor, numel};
use crate::weights::{CORE_PARAM_ORDER, Weights};

pub mod loss;

/// A token-ID batch plus its validity mask, both shaped `[B, T]`.
///
/// The constructor checks the declared shape against both the flat ID count and
/// the mask shape; it stores the original `i64` IDs without range validation.
/// [`GeneralCraLm::forward`] re-checks the stored shape/mask agreement so a
/// hand-built value cannot smuggle `[B, T]` token IDs under a different
/// `[B', T']` mask. Vocabulary bounds are enforced for **valid** tokens only,
/// so padding IDs may be arbitrary values (including negative ones).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBatch {
    /// Declared token-ID shape `[B, T]`.
    pub shape: Vec<usize>,
    /// Flat row-major token IDs, `B * T` entries.
    pub ids: Vec<i64>,
    /// `[B, T]` validity mask. `false` marks a padding position.
    pub valid: Mask,
}

impl TokenBatch {
    /// Build a batch from an explicit shape, flat row-major IDs, and an optional
    /// `[B, T]` mask.
    ///
    /// `None` means every token is valid. This validates rank, the ID count,
    /// and the mask shape only; it deliberately does not reject empty batches or
    /// out-of-vocabulary IDs (those errors belong to the model forward, which
    /// knows the configuration).
    pub fn from_i64(shape: Vec<usize>, ids: Vec<i64>, valid: Option<Mask>) -> Result<Self> {
        if shape.len() != 2 {
            return Err(Error::Value("token_ids must have shape [B, T]".to_owned()));
        }
        let count = numel(&shape)?;
        if ids.len() != count {
            return Err(Error::Shape(format!(
                "token_ids has {} values for shape {shape:?} (expected {count})",
                ids.len()
            )));
        }
        let valid = match valid {
            Some(mask) => {
                if mask.shape() != shape.as_slice() {
                    return Err(mismatched_mask());
                }
                mask
            }
            None => Mask::new(shape.clone(), vec![true; count])?,
        };
        Ok(Self { shape, ids, valid })
    }

    /// Batch shape `[B, T]`.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of sequences (`B`).
    pub fn batch_size(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    /// Sequence length (`T`).
    pub fn token_count(&self) -> usize {
        self.shape.get(1).copied().unwrap_or(0)
    }
}

fn mismatched_mask() -> Error {
    // Exact reference message (Python `lm.py` `_mask`).
    Error::Value("valid_mask must be bool, colocated, and match token_ids".to_owned())
}

/// A causal LM over one [`GeneralCra`](crate::core::GeneralCra) core round.
#[derive(Debug, Clone)]
pub struct GeneralCraLm {
    config: LmConfig,
    weights: Weights,
}

impl GeneralCraLm {
    /// Validate the configuration and the 31-tensor key set.
    ///
    /// Weight validation checks keys and shapes only; finiteness is reported per
    /// parameter at forward time, exactly like the reference implementation.
    pub fn new(config: LmConfig, weights: Weights) -> Result<Self> {
        config.validate()?;
        weights.validate_lm(&config)?;
        Ok(Self { config, weights })
    }

    /// The validated LM configuration.
    pub fn config(&self) -> &LmConfig {
        &self.config
    }

    /// The 31 parameter tensors (`core.*` plus the embedding/head weights).
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Mutable access used by the trainer to write updated parameters back.
    pub fn weights_mut(&mut self) -> &mut Weights {
        &mut self.weights
    }

    /// Run the embedding, the single causal core round, and the valid-row head.
    pub fn forward(&self, batch: &TokenBatch) -> Result<LmForward> {
        let shape = batch.shape.as_slice();
        if shape.len() != 2 {
            return Err(Error::Value("token_ids must have shape [B, T]".to_owned()));
        }
        if batch.valid.shape() != shape {
            return Err(mismatched_mask());
        }
        let (rows, tokens) = (shape[0], shape[1]);
        let count = numel(shape)?;
        if batch.ids.len() != count {
            return Err(Error::Shape(format!(
                "token_ids has {} values for shape {shape:?} (expected {count})",
                batch.ids.len()
            )));
        }
        if rows == 0 || tokens == 0 || tokens > self.config.max_tokens {
            return Err(Error::Value(
                "token_ids batch and sequence must be nonempty and within max_tokens".to_owned(),
            ));
        }

        let vocab = self.config.vocab_size;
        let width = self.config.width;
        let valid_data = batch.valid.data();

        // Collect the valid rows once, in row-major (batch, token) order.
        let mut valid_rows: Vec<u32> = Vec::new();
        let mut valid_ids: Vec<u32> = Vec::new();
        let mut valid_positions: Vec<u32> = Vec::new();
        for (flat, (&id, &is_valid)) in batch.ids.iter().zip(valid_data).enumerate() {
            if !is_valid {
                continue;
            }
            if id < 0 || id as u64 >= vocab as u64 {
                return Err(Error::Value(
                    "valid token IDs must be within the vocabulary".to_owned(),
                ));
            }
            valid_rows.push(to_u32(flat, "valid token row")?);
            valid_ids.push(to_u32(id as usize, "token id")?);
            valid_positions.push(to_u32(flat % tokens, "token position")?);
        }
        let valid_count = valid_rows.len();

        // The core checks its 27 parameters as relative names. Do the same here
        // so an LM never reports a prefixed name from a nested tape node.
        for name in CORE_PARAM_ORDER {
            let tensor = self
                .weights
                .tensor(&format!("core.{name}"))
                .ok_or_else(|| Error::Shape(format!("missing parameter core.{name}")))?;
            if !tensor.is_finite() {
                return Err(Error::NonFiniteParam(name.to_owned()));
            }
        }

        let mut tape = Tape::new();
        let token_weight = self.expect_tensor("token_embedding.weight")?;
        let position_weight = self.expect_tensor("position_embedding.weight")?;
        let head_weight = self.expect_tensor("lm_head.weight")?;
        let head_bias = self.expect_tensor("lm_head.bias")?;

        let token_leaf = embedding_leaf(&mut tape, "token_embedding.weight", token_weight)?;
        let position_leaf =
            embedding_leaf(&mut tape, "position_embedding.weight", position_weight)?;
        let head_weight_leaf = embedding_leaf(&mut tape, "lm_head.weight", head_weight)?;
        let head_bias_leaf = embedding_leaf(&mut tape, "lm_head.bias", head_bias)?;

        let (token_rows, position_rows, embedding_sum) = gather_embeddings(
            &mut tape,
            token_leaf,
            position_leaf,
            &valid_ids,
            &valid_positions,
        )?;
        tape.register_name("token_embedding_rows", token_rows)?;
        tape.register_name("position_embedding_rows", position_rows)?;
        tape.register_name("embedding_sum", embedding_sum)?;

        let clean_inputs =
            scatter_clean_inputs(&mut tape, embedding_sum, &valid_rows, rows, tokens, width)?;
        if !tape
            .value(clean_inputs)
            .expect("clean-input node exists")
            .is_finite()
        {
            return Err(Error::Value(
                "valid tokens must contain only finite values".to_owned(),
            ));
        }
        tape.register_name("clean_inputs", clean_inputs)?;

        // One causal core round. The build owns the 27 core parameter leaves
        // (prefixed with `core.`) and registers the `core.*` node names.
        let core_config: CoreConfig = self.config.core();
        let built = build_core(
            &mut tape,
            &self.weights,
            "core.",
            &core_config,
            clean_inputs,
            &batch.valid,
            true,
        )?;

        let logits_shape = vec![rows, tokens, vocab];
        let logits = if valid_count == 0 {
            // No valid token can reach the head. Skip it entirely and emit a
            // zero tensor, matching the reference all-padding behaviour even
            // when the embedding/head tensors are non-finite.
            let zeros = vec![0.0f64; numel(&logits_shape)?];
            tape.constant(logits_shape.clone(), zeros)?
        } else {
            // GatherRows indexes the first dimension only, so flatten the
            // `[B, T, W]` core output to `[B * T, W]` before selecting rows.
            let hidden_flat = reshape(
                &mut tape,
                "core_output_rows",
                &Check::None,
                built.output,
                vec![rows * tokens, width],
            )?;
            let hidden_rows = gather_rows(
                &mut tape,
                "core_output_rows",
                &Check::None,
                hidden_flat,
                &valid_rows,
            )?;
            let head_rows = linear(
                &mut tape,
                "language model head",
                &Check::None,
                hidden_rows,
                head_weight_leaf,
                Some(head_bias_leaf),
            )?;
            if !tape.value(head_rows).expect("head node exists").is_finite() {
                return Err(Error::NonFinite(
                    "non-finite valid language-model logits".to_owned(),
                ));
            }
            let scattered = scatter_add_rows(
                &mut tape,
                "logits",
                &Check::None,
                head_rows,
                &valid_rows,
                rows * tokens,
            )?;
            reshape(
                &mut tape,
                "logits",
                &Check::None,
                scattered,
                logits_shape.clone(),
            )?
        };
        tape.register_name("logits", logits)?;

        // Assemble the 31 parameter identifiers: the 27 prefixed core leaves
        // exposed by the shared build plus the four LM tensors.
        let mut params: BTreeMap<String, NodeId> = BTreeMap::new();
        for name in CORE_PARAM_ORDER {
            let id = core_param_id(&built, name)?;
            params.insert(format!("core.{name}"), id);
        }
        params.insert("token_embedding.weight".to_owned(), token_leaf);
        params.insert("position_embedding.weight".to_owned(), position_leaf);
        params.insert("lm_head.weight".to_owned(), head_weight_leaf);
        params.insert("lm_head.bias".to_owned(), head_bias_leaf);

        let names = tape.names().clone();
        Ok(LmForward {
            tape,
            output: logits,
            logits_shape,
            params,
            names,
            batch: batch.clone(),
        })
    }

    /// Average next-token cross-entropy for adjacent valid positions.
    ///
    /// Returns `(mean, supervised_pairs)`. This re-runs the forward so the loss
    /// and the logits always belong to the same batch.
    pub fn next_token_loss(&self, batch: &TokenBatch) -> Result<(f64, usize)> {
        let forward = self.forward(batch)?;
        let loss = forward.next_token_loss()?;
        Ok((loss.mean, loss.supervised))
    }

    fn expect_tensor(&self, name: &str) -> Result<&Tensor> {
        self.weights
            .tensor(name)
            .ok_or_else(|| Error::Shape(format!("missing parameter {name}")))
    }
}

/// Next-token loss and the matching logits cotangent.
#[derive(Debug, Clone, PartialEq)]
pub struct LmLoss {
    /// Mean negative log-likelihood over adjacent valid pairs.
    pub mean: f64,
    /// Number of adjacent valid pairs that were supervised.
    pub supervised: usize,
    /// Gradient of `mean` with respect to the `[B, T, V]` logits. It is zero at
    /// padding positions and at positions without a supervised successor.
    pub cotangent: Tensor,
}

/// A completed LM forward pass that owns its tape.
///
/// The batch snapshot taken at forward time is used by [`Self::next_token_loss`],
/// so a caller cannot pair the logits with a different batch.
#[derive(Debug)]
pub struct LmForward {
    tape: Tape,
    output: NodeId,
    logits_shape: Vec<usize>,
    params: BTreeMap<String, NodeId>,
    names: BTreeMap<String, NodeId>,
    batch: TokenBatch,
}

impl LmForward {
    /// The `[B, T, V]` logits, with padding rows exactly zero.
    pub fn logits(&self) -> &Tensor {
        self.tape
            .value(self.output)
            .expect("the forward output node is recorded")
    }

    /// Identifier of the logits node inside this forward's tape.
    pub fn logits_node(&self) -> NodeId {
        self.output
    }

    /// Read a named intermediate value (`core.*` or an LM node).
    pub fn value(&self, name: &str) -> Option<&Tensor> {
        self.names.get(name).and_then(|id| self.tape.value(*id))
    }

    /// Average next-token cross-entropy for the batch snapshot.
    pub fn next_token_loss(&self) -> Result<LmLoss> {
        loss::loss_and_cotangent(self.logits(), &self.batch)
    }

    /// Differentiate this forward pass against an explicit logits cotangent.
    ///
    /// The cotangent is copied only at valid positions; padding entries (which
    /// may be non-finite) never enter the tape. No node value is inspected.
    /// The returned gradient map contains exactly the 31 parameter keys and one
    /// dense (zero-materialized) entry per registered node name; the input
    /// gradient is empty because token IDs are discrete.
    pub fn backward(self, cotangent: &Tensor) -> Result<Gradients> {
        if cotangent.shape() != self.logits_shape.as_slice() {
            return Err(Error::Shape(format!(
                "cotangent has shape {:?}, expected {:?}",
                cotangent.shape(),
                self.logits_shape
            )));
        }
        let vocab = self.logits_shape[2];
        let valid = self.batch.valid.data();
        let mut seed = vec![0.0f64; cotangent.numel()];
        for (flat, slot) in seed.iter_mut().enumerate() {
            if valid[flat / vocab] {
                *slot = cotangent.data()[flat];
            }
        }
        let grads = self.tape.backward(&[(self.output, seed)])?;
        let params = materialize_params(&self.tape, &self.params, &grads)?;
        let nodes = materialize_nodes(&self.tape, &self.names, &grads);
        // Cross-module contract: `core::Gradients` exposes `input`, `params`,
        // and `nodes` at least at `pub(crate)` scope (the module API lists the
        // three fields). The LM has no floating-point input, so `input` is
        // empty; the 31 parameter entries live in `params`.
        Ok(Gradients {
            input: Vec::new(),
            params,
            nodes,
        })
    }

    /// Compute the next-token loss and immediately differentiate it.
    pub fn loss_and_backward(self) -> Result<(LmLoss, Gradients)> {
        let loss = self.next_token_loss()?;
        let gradients = self.backward(&loss.cotangent)?;
        Ok((loss, gradients))
    }
}

fn to_u32(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| Error::Overflow(format!("{what} {value} exceeds the tape index range")))
}

fn embedding_leaf(tape: &mut Tape, name: &str, tensor: &Tensor) -> Result<NodeId> {
    tape.leaf(
        name,
        &Check::None,
        tensor.shape().to_vec(),
        tensor.data().to_vec(),
    )
}

fn gather_embeddings(
    tape: &mut Tape,
    token_embedding: NodeId,
    position_embedding: NodeId,
    ids: &[u32],
    positions: &[u32],
) -> Result<(NodeId, NodeId, NodeId)> {
    let token_rows = gather_rows(
        tape,
        "token_embedding_rows",
        &Check::None,
        token_embedding,
        ids,
    )?;
    let position_rows = gather_rows(
        tape,
        "position_embedding_rows",
        &Check::None,
        position_embedding,
        positions,
    )?;
    let embedding_sum = broadcast_add(
        tape,
        "embedding_sum",
        &Check::None,
        token_rows,
        position_rows,
    )?;
    Ok((token_rows, position_rows, embedding_sum))
}

fn scatter_clean_inputs(
    tape: &mut Tape,
    embeddings: NodeId,
    rows: &[u32],
    batch: usize,
    tokens: usize,
    width: usize,
) -> Result<NodeId> {
    let token_rows = batch.checked_mul(tokens).ok_or_else(|| {
        Error::Overflow(format!(
            "batch {batch} and token count {tokens} overflow the tape index range"
        ))
    })?;
    let flat = scatter_add_rows(
        tape,
        "clean_inputs",
        &Check::None,
        embeddings,
        rows,
        token_rows,
    )?;
    reshape(
        tape,
        "clean_inputs",
        &Check::None,
        flat,
        vec![batch, tokens, width],
    )
}

/// Resolve one core parameter leaf from the shared build.
///
/// Cross-module contract (design review item 1): `Built` must expose the 27
/// parameter leaf identifiers. Both the relative key (`init_target.weight`)
/// and the prefixed key (`core.init_target.weight`) are accepted so the LM
/// works whether the build stores relative or prefixed names.
fn core_param_id(built: &Built, relative: &str) -> Result<NodeId> {
    built
        .params
        .get(relative)
        .copied()
        .or_else(|| built.params.get(&format!("core.{relative}")).copied())
        .ok_or_else(|| {
            Error::Shape(format!(
                "core build did not expose parameter {relative} (expected a relative or \
                 core.-prefixed key)"
            ))
        })
}

fn dense_adjoint(tape: &Tape, id: NodeId, grads: &[Option<Vec<f64>>]) -> Vec<f64> {
    let len = tape.value(id).map(Tensor::numel).unwrap_or(0);
    grads
        .get(id.index())
        .and_then(|values| values.clone())
        .unwrap_or_else(|| vec![0.0f64; len])
}

fn materialize_params(
    tape: &Tape,
    params: &BTreeMap<String, NodeId>,
    grads: &[Option<Vec<f64>>],
) -> Result<BTreeMap<String, Vec<f64>>> {
    let mut output = BTreeMap::new();
    for (name, id) in params {
        let values = dense_adjoint(tape, *id, grads);
        if !values.iter().all(|value| value.is_finite()) {
            let relative = name.strip_prefix("core.").unwrap_or(name);
            return Err(Error::NonFiniteParam(relative.to_owned()));
        }
        output.insert(name.clone(), values);
    }
    Ok(output)
}

fn materialize_nodes(
    tape: &Tape,
    names: &BTreeMap<String, NodeId>,
    grads: &[Option<Vec<f64>>],
) -> BTreeMap<String, Vec<f64>> {
    names
        .iter()
        .map(|(name, id)| (name.clone(), dense_adjoint(tape, *id, grads)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{
        GeneralCraLm, LmConfig, Mask, Tensor, TokenBatch, gather_embeddings, loss,
        scatter_clean_inputs,
    };
    use crate::error::Error;
    use crate::tape::{Check, Tape};
    use crate::weights::init_lm;

    const MASK_MESSAGE: &str = "valid_mask must be bool, colocated, and match token_ids";
    const EMPTY_MESSAGE: &str =
        "token_ids batch and sequence must be nonempty and within max_tokens";
    const VOCAB_MESSAGE: &str = "valid token IDs must be within the vocabulary";
    const PAIR_MESSAGE: &str = "next-token loss requires at least one adjacent valid pair";

    fn batch(shape: Vec<usize>, ids: Vec<i64>, valid: Vec<bool>) -> TokenBatch {
        let mask = Mask::new(shape.clone(), valid).unwrap();
        TokenBatch::from_i64(shape, ids, Some(mask)).unwrap()
    }

    fn make_model(
        vocab: usize,
        width: usize,
        slots: usize,
        cap: usize,
        max_tokens: usize,
    ) -> GeneralCraLm {
        let config = LmConfig::new(vocab, width, slots, cap, max_tokens).unwrap();
        let weights = init_lm(&config, 7);
        GeneralCraLm::new(config, weights).unwrap()
    }

    #[test]
    fn token_batch_checks_shape_count_and_mask() {
        let default = TokenBatch::from_i64(vec![2, 3], vec![0; 6], None).unwrap();
        assert_eq!(default.shape(), &[2, 3]);
        assert_eq!(default.valid.count(), 6);
        assert_eq!(default.batch_size(), 2);
        assert_eq!(default.token_count(), 3);

        let mask = Mask::new(vec![2, 3], vec![true, false, true, false, true, false]).unwrap();
        let explicit = TokenBatch::from_i64(vec![2, 3], vec![4; 6], Some(mask.clone())).unwrap();
        assert_eq!(explicit.valid, mask);
        assert_eq!(explicit.ids, vec![4; 6]);

        assert_eq!(
            TokenBatch::from_i64(vec![6], vec![0; 6], None).unwrap_err(),
            Error::Value("token_ids must have shape [B, T]".to_owned())
        );
        assert!(matches!(
            TokenBatch::from_i64(vec![2, 3], vec![0; 5], None),
            Err(Error::Shape(_))
        ));
        let wrong = Mask::new(vec![3, 2], vec![true; 6]).unwrap();
        assert_eq!(
            TokenBatch::from_i64(vec![2, 3], vec![0; 6], Some(wrong)).unwrap_err(),
            Error::Value(MASK_MESSAGE.to_owned())
        );
        // Empty batches are a forward-time error, not a construction error.
        let empty_mask = Mask::new(vec![0, 2], Vec::new()).unwrap();
        let empty = TokenBatch::from_i64(vec![0, 2], Vec::new(), Some(empty_mask)).unwrap();
        assert_eq!(empty.batch_size(), 0);
    }

    #[test]
    fn forward_rejects_a_hand_built_token_batch_with_mismatched_mask_shape() {
        let model = make_model(5, 2, 1, 1, 4);
        // `ids` has 4 entries and the mask has 4 entries, but the declared
        // token shape `[1, 4]` disagrees with the mask shape `[2, 2]`; the
        // public fields allow this construction, so `forward` must reject it.
        let mask = Mask::new(vec![2, 2], vec![true; 4]).unwrap();
        let mismatched = TokenBatch {
            shape: vec![1, 4],
            ids: vec![0; 4],
            valid: mask,
        };
        assert_eq!(
            model.forward(&mismatched).unwrap_err(),
            Error::Value(MASK_MESSAGE.to_owned())
        );
    }

    #[test]
    fn forward_rejects_empty_and_overlong_batches() {
        let model = make_model(5, 3, 1, 1, 4);
        let empty_batch = TokenBatch::from_i64(
            vec![0, 2],
            Vec::new(),
            Some(Mask::new(vec![0, 2], Vec::new()).unwrap()),
        )
        .unwrap();
        assert_eq!(
            model.forward(&empty_batch).unwrap_err(),
            Error::Value(EMPTY_MESSAGE.to_owned())
        );

        let empty_sequence = TokenBatch::from_i64(
            vec![2, 0],
            Vec::new(),
            Some(Mask::new(vec![2, 0], Vec::new()).unwrap()),
        )
        .unwrap();
        assert_eq!(
            model.forward(&empty_sequence).unwrap_err(),
            Error::Value(EMPTY_MESSAGE.to_owned())
        );

        let overlong = batch(vec![1, 5], vec![0, 1, 2, 3, 4], vec![true; 5]);
        assert_eq!(
            model.forward(&overlong).unwrap_err(),
            Error::Value(EMPTY_MESSAGE.to_owned())
        );
    }

    #[test]
    fn valid_ids_are_range_checked_but_padding_ids_are_not() {
        let model = make_model(5, 3, 1, 1, 4);
        let invalid = batch(vec![1, 2], vec![1, 5], vec![true, true]);
        assert_eq!(
            model.forward(&invalid).unwrap_err(),
            Error::Value(VOCAB_MESSAGE.to_owned())
        );
        let negative = batch(vec![1, 2], vec![-1, 0], vec![true, true]);
        assert_eq!(
            model.forward(&negative).unwrap_err(),
            Error::Value(VOCAB_MESSAGE.to_owned())
        );

        // Arbitrary padding IDs, including out-of-vocabulary and negative ones,
        // are accepted and their logits are exactly zero.
        let padded = batch(vec![1, 2], vec![1, 12345], vec![true, false]);
        let forward = model.forward(&padded).unwrap();
        assert_eq!(forward.logits().shape(), &[1, 2, 5]);
        for vocab in 0..5 {
            assert_eq!(forward.logits().get(&[0, 1, vocab]), Some(0.0));
        }

        let negative_padding = batch(vec![1, 2], vec![1, -7], vec![true, false]);
        model.forward(&negative_padding).unwrap();
    }

    #[test]
    fn all_padding_with_non_finite_embeddings_and_head_is_zero() {
        let config = LmConfig::new(5, 2, 1, 2, 4).unwrap();
        let mut weights = init_lm(&config, 3);
        for value in weights
            .tensor_mut("token_embedding.weight")
            .unwrap()
            .data_mut()
        {
            *value = f64::INFINITY;
        }
        for value in weights.tensor_mut("lm_head.weight").unwrap().data_mut() {
            *value = f64::INFINITY;
        }
        let model = GeneralCraLm::new(config, weights).unwrap();
        let padded = batch(vec![1, 3], vec![0, 1, 2], vec![false, false, false]);
        let forward = model.forward(&padded).unwrap();
        assert!(
            forward.logits().data().iter().all(|value| *value == 0.0),
            "all-padding logits must be exactly zero"
        );
        assert_eq!(
            forward.next_token_loss().unwrap_err(),
            Error::Value(PAIR_MESSAGE.to_owned())
        );
        assert_eq!(
            model.next_token_loss(&padded).unwrap_err(),
            Error::Value(PAIR_MESSAGE.to_owned())
        );
    }

    #[test]
    fn non_finite_valid_embeddings_report_the_value_error() {
        let config = LmConfig::new(5, 2, 1, 1, 4).unwrap();
        let mut weights = init_lm(&config, 3);
        weights
            .tensor_mut("token_embedding.weight")
            .unwrap()
            .data_mut()[0] = f64::INFINITY;
        let model = GeneralCraLm::new(config, weights).unwrap();
        let data = batch(vec![1, 2], vec![0, 1], vec![true, true]);
        assert_eq!(
            model.forward(&data).unwrap_err(),
            Error::Value("valid tokens must contain only finite values".to_owned())
        );
    }

    #[test]
    fn non_finite_core_parameter_uses_the_relative_name() {
        let config = LmConfig::new(5, 2, 1, 1, 4).unwrap();
        let mut weights = init_lm(&config, 3);
        weights
            .tensor_mut("core.init_target.weight")
            .unwrap()
            .data_mut()[0] = f64::INFINITY;
        let model = GeneralCraLm::new(config, weights).unwrap();
        let padded = batch(vec![1, 2], vec![0, 1], vec![false, false]);
        assert_eq!(
            model.forward(&padded).unwrap_err(),
            Error::NonFiniteParam("init_target.weight".to_owned())
        );
    }

    #[test]
    fn non_finite_valid_logits_are_reported_by_the_explicit_check() {
        let config = LmConfig::new(5, 2, 1, 1, 4).unwrap();
        let mut weights = init_lm(&config, 3);
        for value in weights.tensor_mut("lm_head.weight").unwrap().data_mut() {
            *value = f64::INFINITY;
        }
        let model = GeneralCraLm::new(config, weights).unwrap();
        let data = batch(vec![1, 2], vec![0, 1], vec![true, true]);
        assert_eq!(
            model.forward(&data).unwrap_err(),
            Error::NonFinite("non-finite valid language-model logits".to_owned())
        );
    }

    #[test]
    fn backward_returns_the_31_parameters_and_dense_nodes() {
        let model = make_model(4, 2, 1, 1, 3);
        let data = batch(vec![1, 2], vec![1, 1], vec![true, true]);
        let forward = model.forward(&data).unwrap();
        let cotangent = Tensor::from_vec(
            vec![1, 2, 4],
            vec![0.5, -1.0, 2.0, 0.25, 1.5, 0.0, -0.5, 0.75],
        )
        .unwrap();
        let gradients = forward.backward(&cotangent).unwrap();

        assert!(gradients.input().is_empty());
        assert_eq!(gradients.params().len(), 31);
        let mut expected: Vec<String> = crate::weights::CORE_PARAM_ORDER
            .iter()
            .map(|name| format!("core.{name}"))
            .collect();
        expected.extend(
            [
                "token_embedding.weight",
                "position_embedding.weight",
                "lm_head.weight",
                "lm_head.bias",
            ]
            .iter()
            .map(|name| (*name).to_owned()),
        );
        for name in &expected {
            assert!(
                gradients.param(name).is_some(),
                "missing gradient for {name}"
            );
        }
        assert!(gradients.param("missing").is_none());

        for name in [
            "logits",
            "token_embedding_rows",
            "position_embedding_rows",
            "embedding_sum",
            "clean_inputs",
        ] {
            assert!(
                gradients.node(name).is_some(),
                "missing node gradient {name}"
            );
        }
        assert!(gradients.node("missing").is_none());
        assert_eq!(
            gradients.node("logits").unwrap(),
            cotangent.data(),
            "the logits adjoint is the supplied cotangent"
        );

        // Only the used vocabulary row may receive an embedding gradient.
        let embedding = gradients.param("token_embedding.weight").unwrap();
        for row in [0usize, 2, 3] {
            assert!(
                embedding[row * 2..row * 2 + 2]
                    .iter()
                    .all(|value| *value == 0.0),
                "unused token-embedding row {row} must be exactly zero"
            );
        }
    }

    #[test]
    fn padding_cotangent_is_masked_and_cotangent_shape_is_checked() {
        let model = make_model(4, 2, 1, 1, 3);
        let data = batch(vec![1, 3], vec![1, 12345, -7], vec![true, false, false]);
        let forward = model.forward(&data).unwrap();
        assert_eq!(forward.logits().get(&[0, 1, 0]), Some(0.0));
        assert_eq!(forward.logits().get(&[0, 2, 3]), Some(0.0));

        let mut cotangent = Tensor::zeros(vec![1, 3, 4]).unwrap();
        cotangent.data_mut()[..4].copy_from_slice(&[1.0, -1.0, 2.0, 0.5]);
        for value in &mut cotangent.data_mut()[4..] {
            *value = f64::NAN;
        }
        let gradients = forward.backward(&cotangent).unwrap();
        for (name, values) in gradients.params() {
            assert!(
                values.iter().all(|value| value.is_finite()),
                "padding NaN cotangent leaked into {name}"
            );
        }

        let model = make_model(4, 2, 1, 1, 3);
        let data = batch(vec![1, 2], vec![0, 1], vec![true, true]);
        let forward = model.forward(&data).unwrap();
        let wrong = Tensor::zeros(vec![1, 2, 3]).unwrap();
        assert!(matches!(forward.backward(&wrong), Err(Error::Shape(_))));
        let wrong_rank = Tensor::zeros(vec![2, 4]).unwrap();
        let forward = model.forward(&data).unwrap();
        assert!(matches!(
            forward.backward(&wrong_rank),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn repeated_embedding_ids_accumulate_and_unused_rows_stay_zero() {
        let mut tape = Tape::new();
        let tokens = tape
            .leaf(
                "tokens",
                &Check::None,
                vec![3, 2],
                vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0],
            )
            .unwrap();
        let positions = tape
            .leaf(
                "positions",
                &Check::None,
                vec![4, 2],
                (0..8).map(f64::from).collect(),
            )
            .unwrap();
        let (token_rows, position_rows, sum) =
            gather_embeddings(&mut tape, tokens, positions, &[1, 1, 2], &[0, 1, 2]).unwrap();
        assert_eq!(tape.shape(token_rows), Some(&[3, 2][..]));
        assert_eq!(tape.shape(position_rows), Some(&[3, 2][..]));
        let grads = tape.backward(&[(sum, vec![1.0; 6])]).unwrap();
        assert_eq!(
            grads[tokens.index()].as_deref(),
            Some(&[0.0, 0.0, 2.0, 2.0, 1.0, 1.0][..]),
            "repeated id 1 must accumulate twice; unused rows must stay zero"
        );
        assert_eq!(
            grads[positions.index()].as_deref(),
            Some(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0][..])
        );
    }

    #[test]
    fn clean_inputs_zero_padding_and_route_gradients_to_valid_rows() {
        let mut tape = Tape::new();
        let rows = tape
            .leaf("rows", &Check::None, vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .unwrap();
        let clean = scatter_clean_inputs(&mut tape, rows, &[0, 3], 2, 2, 2).unwrap();
        assert_eq!(tape.shape(clean), Some(&[2, 2, 2][..]));
        assert_eq!(
            tape.value(clean).unwrap().data(),
            &[
                1.0, 2.0, 0.0, 0.0, //
                0.0, 0.0, 3.0, 4.0,
            ]
        );
        let grads = tape.backward(&[(clean, vec![1.0; 8])]).unwrap();
        assert_eq!(
            grads[rows.index()].as_deref(),
            Some(&[1.0, 1.0, 1.0, 1.0][..]),
            "each source row receives the full adjoint of its destination row"
        );
    }

    #[test]
    fn loss_matches_manual_cross_entropy_and_has_zero_sum_cotangent() {
        let logits =
            Tensor::from_vec(vec![1, 2, 3], vec![1.0, 2.0, 3.0, 0.25, -0.5, 0.75]).unwrap();
        let ids = [0i64, 1];
        let valid = Mask::new(vec![1, 2], vec![true, true]).unwrap();
        let batch = TokenBatch::from_i64(vec![1, 2], ids.to_vec(), Some(valid)).unwrap();
        let loss = loss::loss_and_cotangent(&logits, &batch).unwrap();
        assert_eq!(loss.supervised, 1);
        let max = 3.0f64;
        let denominator = (1.0f64 - max).exp() + (2.0f64 - max).exp() + 1.0;
        let expected = max + denominator.ln() - 2.0;
        assert!((loss.mean - expected).abs() < 1e-15);
        let probability_0 = (1.0f64 - max).exp() / denominator;
        let probability_1 = (2.0f64 - max).exp() / denominator;
        let probability_2 = 1.0f64 / denominator;
        assert!((loss.cotangent.data()[1] - (probability_1 - 1.0)).abs() < 1e-15);
        assert!((loss.cotangent.data()[0] - probability_0).abs() < 1e-15);
        assert!((loss.cotangent.data()[2] - probability_2).abs() < 1e-15);
        assert!(
            loss.cotangent.data()[3..].iter().all(|value| *value == 0.0),
            "the unsupervised second row must stay exactly zero"
        );
        let sum: f64 = loss.cotangent.data()[..3].iter().sum();
        assert!(sum.abs() < 1e-15, "per-row cotangent must sum to zero");
    }

    #[test]
    fn loss_only_supervises_adjacent_valid_pairs() {
        let logits = Tensor::from_vec(
            vec![1, 4, 3],
            vec![
                0.1, 0.2, 0.3, //
                0.4, 0.5, 0.6, //
                0.7, 0.8, 0.9, //
                1.0, 1.1, 1.2,
            ],
        )
        .unwrap();
        let valid = Mask::new(vec![1, 4], vec![true, false, true, true]).unwrap();
        let batch = TokenBatch::from_i64(vec![1, 4], vec![0, 0, 0, 2], Some(valid)).unwrap();
        let loss = loss::loss_and_cotangent(&logits, &batch).unwrap();
        assert_eq!(
            loss.supervised, 1,
            "only (t=2, t=3) is a valid adjacent pair"
        );
        assert!(
            loss.cotangent.data()[..6].iter().all(|value| *value == 0.0),
            "positions without a supervised successor must be zero"
        );
        assert!(
            loss.cotangent.data()[6..9]
                .iter()
                .any(|value| *value != 0.0),
            "the source row of the only supervised pair must carry the cotangent"
        );
        assert!(
            loss.cotangent.data()[9..].iter().all(|value| *value == 0.0),
            "the final position is never a prediction source"
        );

        let no_pairs = Mask::new(vec![1, 4], vec![true, false, true, false]).unwrap();
        let no_pairs = TokenBatch::from_i64(vec![1, 4], vec![0, 0, 0, 0], Some(no_pairs)).unwrap();
        assert_eq!(
            loss::loss_and_cotangent(&logits, &no_pairs).unwrap_err(),
            Error::Value(PAIR_MESSAGE.to_owned())
        );
    }

    #[test]
    fn forward_loss_uses_the_saved_batch_snapshot() {
        let model = make_model(5, 2, 1, 1, 4);
        let data = batch(vec![1, 3], vec![1, 2, 3], vec![true, true, false]);
        let forward = model.forward(&data).unwrap();
        let from_forward = forward.next_token_loss().unwrap();
        let from_logits = loss::loss_and_cotangent(forward.logits(), &data).unwrap();
        assert_eq!(from_forward.mean.to_bits(), from_logits.mean.to_bits());
        assert_eq!(from_forward.supervised, 1);
        assert_eq!(from_forward.cotangent, from_logits.cotangent);

        let (mean, supervised) = model.next_token_loss(&data).unwrap();
        assert_eq!(mean.to_bits(), from_forward.mean.to_bits());
        assert_eq!(supervised, 1);
    }
}
