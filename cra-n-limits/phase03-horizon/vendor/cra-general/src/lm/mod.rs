//! Causal language-model integration over one or more untied CRA cores.
//!
//! [`GeneralCraLm`] embeds token IDs, runs its causal core layers, and
//! projects only the valid rows through the language-model head:
//!
//! ```text
//! token_ids [B, T]
//!   -> token_embedding_rows  = gather(token_embedding, valid ids)
//!   -> position_embedding_rows = gather(position_embedding, valid positions)
//!   -> embedding_sum         (one row per valid token)
//!   -> clean_inputs [B, T, W]  (padding rows exactly zero)
//!   -> causal CRA core layers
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
//! 5. every core-layer parameter must be finite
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
//! reach a valid position. Everything else inside each core layer uses the
//! core's own full checks. Backward propagation never inspects node values; it
//! checks only the final parameter gradients.
//!
//! # Gradients
//!
//! The full-shape `token_embedding.weight` `[V, W]` and
//! `position_embedding.weight` `[max_tokens, W]` are tape leaves. The
//! `GatherRows` adjoint accumulates repeated IDs and leaves every unused row
//! at exact zero, so the returned `token_embedding.weight` and
//! `position_embedding.weight` gradients are already full-shape. Each layer's
//! gradients come from the shared core build and retain that layer's prefix.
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
use std::sync::Arc;

use crate::config::{CoreConfig, LmConfig, MAX_LM_ROUNDS};
use crate::core::Gradients;
use crate::core::build::{self, Built};
use crate::error::{Error, Result};
use crate::tape::ops_elementwise::broadcast_add;
use crate::tape::ops_index::{gather_rows, permute, reshape, scatter_add_rows};
use crate::tape::ops_linear::linear;
use crate::tape::{
    Check, NodeId, Tape, cpu_linear_worker_count, for_each_linear_output_chunk,
    for_each_linear_row_chunk,
};
use crate::tensor::{Mask, Tensor, numel};
use crate::weights::Weights;
use candidate_memory::{add_candidate_scores_to_logits, apply_candidate_memory};

pub mod candidate_memory;
pub use candidate_memory::{CandidateMemoryEvent, CandidateMemoryPlan};

// Target cap for each vocabulary-sized host buffer in the training head.
const LM_HEAD_CHUNK_BYTES: usize = 8 << 20;

use crate::core::evolution::{self, Evolution, ReadMode};
pub mod cache_generation;
pub mod experience;
pub mod generation;
pub mod loss;
pub mod attention;
pub mod working;

#[derive(Default)]
struct ForwardInput<'a, 'r> {
    mode: ReadMode,
    feedback_seen: Option<&'a Mask>,
    candidate_memory: Option<(&'a [CandidateMemoryPlan], Option<&'a Tensor>)>,
    continuous_features: Option<&'a Tensor>,
    recording: Option<&'r mut experience::Recording<'a>>,
}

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

fn validate_feedback_seen_mask(feedback_seen: &Mask, valid: &Mask) -> Result<()> {
    if feedback_seen.shape() != valid.shape() {
        return Err(Error::Shape(format!(
            "feedback_seen must match valid mask shape {:?}, got {:?}",
            valid.shape(),
            feedback_seen.shape()
        )));
    }
    let tokens = valid.shape()[1];
    for row in 0..valid.shape()[0] {
        let mut seen = false;
        for token in 0..tokens {
            let flat = row * tokens + token;
            if !valid.data()[flat] {
                if feedback_seen.data()[flat] {
                    return Err(Error::Value(
                        "feedback_seen cannot mark padding tokens".to_owned(),
                    ));
                }
                continue;
            }
            if feedback_seen.data()[flat] {
                seen = true;
            } else if seen {
                return Err(Error::Value(
                    "feedback_seen must remain true after a visible receipt".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

/// A causal LM over one or more untied [`GeneralCra`](crate::core::GeneralCra)
/// core layers.
#[derive(Debug, Clone)]
pub struct GeneralCraLm {
    event_default: working::WorkingMode,
    evolution: Evolution,
    config: LmConfig,
    layer_count: usize,
    round_count: usize,
    weights: Weights,
}

impl GeneralCraLm {
    /// A fresh causal model. Its working state and persistent units share one
    /// recurrent core and require no slot identities, checkpoint or session.
    pub fn fresh(vocab_size: usize, width: usize, max_tokens: usize, seed: u64) -> Result<Self> {
        let c = LmConfig::dynamic(vocab_size, width, max_tokens)?;
        Self::new(c, crate::init_lm(&c, seed))
    }

    /// Validate the configuration and the one-layer key set for this layout.
    ///
    /// Weight validation checks keys and shapes only; finiteness is reported per
    /// parameter at forward time, exactly like the reference implementation.
    pub fn new(config: LmConfig, weights: Weights) -> Result<Self> {
        Self::new_with_layers(config, weights, 1)
    }

    /// Validate a causal LM with `layer_count` untied CRA cores.
    ///
    /// One layer preserves the original parameter names and model behavior.
    /// Multi-layer parameter names use `core.layers.{i}.` prefixes.
    pub fn new_with_layers(config: LmConfig, weights: Weights, layer_count: usize) -> Result<Self> {
        Self::new_with_layers_and_rounds(config, weights, layer_count, 1)
    }

    /// Validate a model with one shared-parameter core and `rounds` recurrent
    /// activity refinement passes. These rounds refine hidden state using
    /// the core's learned read/write operations; they do not consume external
    /// verifier feedback or implement evidence-gated persistent writeback.
    pub fn new_with_rounds(config: LmConfig, weights: Weights, rounds: usize) -> Result<Self> {
        Self::new_with_layers_and_rounds(config, weights, 1, rounds)
    }

    /// Validate `layer_count` untied core layers, each using the same
    /// parameters for `round_count` recurrent state-refinement rounds.
    ///
    /// The round count is architectural metadata: rounds share parameters and
    /// do not add tensors to the model. Each round currently rebuilds source
    /// projections and its full diagnostic/output graph, so compute and tape
    /// memory grow roughly linearly with the round count.
    pub fn new_with_layers_and_rounds(
        config: LmConfig,
        weights: Weights,
        layer_count: usize,
        round_count: usize,
    ) -> Result<Self> {
        config.validate()?;
        if round_count == 0 || round_count > MAX_LM_ROUNDS {
            return Err(Error::Config(format!(
                "rounds must be between 1 and {MAX_LM_ROUNDS}"
            )));
        }
        weights.validate_lm_with_layers(&config, layer_count)?;
        Ok(Self {
            event_default: working::WorkingMode::Learned,
            evolution: Evolution::default(),
            config,
            layer_count,
            round_count,
            weights,
        })
    }

    pub fn evolution(&self) -> &Evolution {
        &self.evolution
    }

    /// Choose the acquisition control before the first real observation.
    pub fn set_discovery(&mut self, policy: evolution::Discovery) -> Result<()> {
        self.evolution.discovery_policy(policy)
    }

    fn identity(&self) -> [u8; 32] {
        let c = self.config;
        evolution::identity(
            &self.weights,
            b"cra-general/slot-activity/v1",
            &[
                c.vocab_size,
                c.width,
                c.slots,
                c.pair_cap,
                c.max_tokens,
                self.layer_count,
                self.round_count,
            ],
        )
    }

    /// Bounded activations and contacts, bound to the exact frozen parameters.
    pub fn snapshot(&self) -> Result<Vec<u8>> {
        self.evolution.encode(self.identity())
    }

    pub fn restore(&mut self, bytes: &[u8]) -> Result<()> {
        self.evolution = Evolution::decode(self.identity(), &self.config.core(), bytes)?;
        Ok(())
    }

    /// Record an independently observed token, never a predicted logit.
    /// Uses the last 32 valid inputs, with at least two required. Intervened
    /// forwards and calls using external memory cannot authorize a receipt.
    /// Its sensory code is the frozen input embedding. Its residual-space
    /// direction is the transpose of the existing vocabulary projection.
    pub fn observe(&mut self, mut forward: LmForward, observed: i64) -> Result<evolution::Report> {
        if forward.batch.shape[0] != 1 {
            return Err(Error::Shape("one history per feedback event".into()));
        }
        if observed < 0 || observed as usize >= self.config.vocab_size {
            return Err(Error::Index("observed token outside vocabulary".into()));
        }
        let d = self.config.width;
        let row = observed as usize * d..(observed as usize + 1) * d;
        let sensory = self.expect_shared_tensor("token_embedding.weight")?;
        let motor = self.expect_shared_tensor("lm_head.weight")?;
        let prefix = core_parameter_prefix(self.layer_count, self.layer_count - 1);
        let projection = evolution::Projection::new(&forward.params, &prefix)?;
        let inputs = forward
            .value("token_embedding_rows")
            .ok_or_else(|| Error::Value("missing sensory activity".into()))?
            .data()
            .to_vec();
        self.evolution.observe(
            &forward.history,
            &inputs,
            projection,
            &sensory.data()[row.clone()],
            &motor.data()[row],
            &mut forward.tape,
        )
    }

    /// Revisit unresolved order changes or construct a new challenge from
    /// a rejected order. Return the tokens and a single-use receipt.
    pub fn challenge(
        &self,
        materials: &[TokenBatch],
        budget: usize,
    ) -> Result<Option<evolution::Challenge<TokenBatch>>> {
        self.evolution.challenge(
            materials,
            budget,
            |b, order| {
                if b.shape != [1, b.ids.len()] || b.valid.shape() != b.shape {
                    return Err(Error::Shape(
                        "expected one row of challenge material".into(),
                    ));
                }
                let values = b
                    .ids
                    .iter()
                    .zip(b.valid.data())
                    .filter_map(|(&v, &keep)| keep.then_some(v))
                    .collect::<Vec<_>>();
                if values.len() != order.len() {
                    return Ok(None);
                }
                let ids = order.iter().map(|&i| values[i]).collect();
                TokenBatch::from_i64(vec![1, order.len()], ids, None).map(Some)
            },
            |q| {
                let f = self.forward_low_memory(q)?;
                if !f.history.has_transfer() {
                    return Ok(None);
                }
                self.defer(f).map(Some)
            },
        )
    }

    /// Detach competing paths without retaining a token batch or a tape.
    pub fn defer(&self, forward: LmForward) -> Result<evolution::Pending> {
        self.evolution.defer(&forward.history, &forward.tape)
    }

    /// Use the same vocabulary direction as observe for delayed contact credit.
    pub fn settle(
        &mut self,
        pending: evolution::Pending,
        observed: i64,
    ) -> Result<evolution::DelayedReport> {
        if observed < 0 || observed as usize >= self.config.vocab_size {
            return Err(Error::Index("observed token outside vocabulary".into()));
        }
        let d = self.config.width;
        let start = observed as usize * d;
        let motor = self.expect_shared_tensor("lm_head.weight")?;
        self.evolution
            .settle(pending, &motor.data()[start..start + d], d)
    }

    /// Compare the same weights and evidence under a read-only intervention.
    pub fn forward_controlled(&self, batch: &TokenBatch, mode: ReadMode) -> Result<LmForward> {
        self.forward_on_tape_with_input(
            batch,
            Tape::new(),
            true,
            false,
            ForwardInput {
                mode,
                ..Default::default()
            },
        )
    }

    /// The validated LM configuration.
    pub fn config(&self) -> &LmConfig {
        &self.config
    }

    /// Number of untied causal core layers.
    pub fn layer_count(&self) -> usize {
        self.layer_count
    }

    /// Number of shared-parameter state-refinement rounds per core layer.
    pub fn round_count(&self) -> usize {
        self.round_count
    }

    /// The core-layer parameters plus the shared embeddings and LM head.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Mutable access starts a new history. Prior coordinates, including
    /// pending predictions, cannot be reused across parameter mutations.
    /// Save a snapshot first if the original parameters will be restored.
    pub fn weights_mut(&mut self) -> &mut Weights {
        self.evolution = Evolution::default();
        &mut self.weights
    }

    /// Run the embedding, the single causal core round, and the valid-row head.
    pub fn forward(&self, batch: &TokenBatch) -> Result<LmForward> {
        self.forward_on_tape(batch, Tape::new(), false, false)
    }

    /// Run the model without constructing the cubic pair-score grid.
    /// The `core.pair_scores` diagnostic node is omitted on this path.
    pub fn forward_low_memory(&self, batch: &TokenBatch) -> Result<LmForward> {
        self.forward_on_tape(batch, Tape::new(), true, false)
    }

    /// Run the existing causal LM from continuous vocabulary-space inputs.
    ///
    /// `features` has shape `[B, T, V]` and is projected through the existing
    /// `token_embedding.weight` `[V, W]`, then combined with the same position
    /// embeddings and passed through the unchanged CRA core and LM head.
    /// `batch.ids` still supplies the target-token context and the validity
    /// mask; its valid IDs are checked with the same vocabulary rules as the
    /// discrete path. Padding feature rows are ignored and may contain any
    /// values, including NaN and infinity. Every value at a valid position
    /// must be finite. This path does not use candidate memory or feedback
    /// masks and it adds no model parameters.
    pub fn forward_continuous_low_memory(
        &self,
        batch: &TokenBatch,
        features: &Tensor,
    ) -> Result<LmForward> {
        self.forward_on_tape_with_input(
            batch,
            Tape::new(),
            true,
            false,
            ForwardInput {
                continuous_features: Some(features),
                ..Default::default()
            },
        )
    }

    /// Run the model with an explicit receipt visibility mask. `feedback_seen`
    /// is a causal `[B,T]` mask: a true token position must occur only after
    /// one complete verifier receipt has entered the visible transcript and
    /// remains true for later valid tokens. Each recurrent slot update is
    /// multiplied by this global per-token write permission. It does not bind
    /// a receipt to a candidate or judge its value. The ordinary write-gate
    /// and slot-delta paths remain differentiable. Slots are recomputed from
    /// the full causal prefix on each call; this is not a cached cross-call
    /// memory API.
    pub fn forward_low_memory_with_feedback_mask(
        &self,
        batch: &TokenBatch,
        feedback_seen: &Mask,
    ) -> Result<LmForward> {
        self.forward_on_tape_with_input(
            batch,
            Tape::new(),
            true,
            false,
            ForwardInput {
                feedback_seen: Some(feedback_seen),
                ..Default::default()
            },
        )
    }

    /// Recompute a causal prefix while carrying candidate-keyed slot memory.
    /// The plans bind to exact token IDs. `processed_prefix_len` prevents old
    /// receipt events from being written twice when the caller extends a
    /// transcript and supplies the previous `candidate_memory.final` value.
    /// Candidate-ID token logits receive lane-specific scores; memory reads
    /// use only explicitly named lanes. Event writes happen after their token
    /// logits, so a receipt cannot affect its own acceptance decision.
    ///
    /// Incremental plans and `initial_banks` are trusted inputs: this API
    /// cannot establish that a bank came from the stated prefix or verify the
    /// earlier lane lifecycle. Callers must retain the bank, prefix boundary,
    /// and public-event ledger together. Full training replay starts from an
    /// empty bank and validates the complete plan against its transcript.
    pub fn forward_low_memory_with_candidate_memory(
        &self,
        batch: &TokenBatch,
        plans: &[CandidateMemoryPlan],
        initial_banks: Option<&Tensor>,
    ) -> Result<LmForward> {
        self.forward_on_tape_with_input(
            batch,
            Tape::new(),
            true,
            false,
            ForwardInput {
                candidate_memory: Some((plans, initial_banks)),
                ..Default::default()
            },
        )
    }

    /// Build a training tape without materializing `[B, T, V]` logits. The
    /// output head is evaluated and differentiated in bounded token chunks by
    /// `LmForward::training_loss_and_backward`.
    pub(crate) fn training_forward(
        &self,
        batch: &TokenBatch,
        low_memory_pairs: bool,
    ) -> Result<LmForward> {
        self.forward_on_tape(batch, Tape::new(), low_memory_pairs, true)
    }

    /// Execute linear projections on CUDA in FP32. Other operations and model
    /// state remain on the CPU in f64; no implicit CPU fallback is performed.
    #[cfg(all(feature = "cuda", unix))]
    pub fn forward_cuda(
        &self,
        batch: &TokenBatch,
        cuda: &crate::gpu::CudaBackend,
    ) -> Result<LmForward> {
        self.forward_on_tape(batch, Tape::with_cuda(cuda.clone()), false, false)
    }

    /// Run CUDA linear projections with the low-memory pair-selection path.
    #[cfg(all(feature = "cuda", unix))]
    pub fn forward_cuda_low_memory(
        &self,
        batch: &TokenBatch,
        cuda: &crate::gpu::CudaBackend,
    ) -> Result<LmForward> {
        self.forward_on_tape(batch, Tape::with_cuda(cuda.clone()), true, false)
    }

    /// CUDA training forward that keeps the vocabulary projection chunked.
    ///
    /// Each host-side logits and cotangent buffer targets at most 8 MiB. A
    /// single vocabulary row may exceed that target. The FP32 CUDA GEMM/VJP
    /// runs per chunk, so its reduction order can differ slightly from one
    /// dense projection; compare CUDA gradients with a floating tolerance,
    /// not bitwise equality. The model, parameter gradients, and optimizer
    /// state remain parameter-sized.
    #[cfg(all(feature = "cuda", unix))]
    pub(crate) fn training_forward_cuda(
        &self,
        batch: &TokenBatch,
        cuda: &crate::gpu::CudaBackend,
        low_memory_pairs: bool,
    ) -> Result<LmForward> {
        self.forward_on_tape(batch, Tape::with_cuda(cuda.clone()), low_memory_pairs, true)
    }

    fn forward_on_tape(
        &self,
        batch: &TokenBatch,
        tape: Tape,
        low_memory_pairs: bool,
        training_head: bool,
    ) -> Result<LmForward> {
        self.forward_on_tape_with_input(
            batch,
            tape,
            low_memory_pairs,
            training_head,
            ForwardInput::default(),
        )
    }

    fn forward_on_tape_with_input(
        &self,
        batch: &TokenBatch,
        mut tape: Tape,
        low_memory_pairs: bool,
        training_head: bool,
        input: ForwardInput<'_, '_>,
    ) -> Result<LmForward> {
        let ForwardInput {
            mode,
            feedback_seen,
            candidate_memory,
            continuous_features,
            mut recording,
        } = input;
        if self.config.is_dynamic()
            && (feedback_seen.is_some() || candidate_memory.is_some() || recording.is_some())
        {
            return Err(Error::Config(
                "slot-free models use native observe, not external slot memory or feedback masks"
                    .into(),
            ));
        }
        let commit = mode == ReadMode::Full
            && !training_head
            && recording.is_none()
            && candidate_memory.is_none()
            && feedback_seen.is_none();
        let shape = batch.shape.as_slice();
        if shape.len() != 2 {
            return Err(Error::Value("token_ids must have shape [B, T]".to_owned()));
        }
        if batch.valid.shape() != shape {
            return Err(mismatched_mask());
        }
        if let Some(feedback_seen) = feedback_seen {
            validate_feedback_seen_mask(feedback_seen, &batch.valid)?;
        }
        if candidate_memory.is_some() && training_head {
            return Err(Error::Value(
                "candidate memory policy forward requires dense logits".into(),
            ));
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
        if let Some(features) = continuous_features {
            let expected = [rows, tokens, vocab];
            if features.shape() != expected {
                return Err(Error::Shape(format!(
                    "continuous features have shape {:?}, expected {expected:?}",
                    features.shape()
                )));
            }
        }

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
        let mut candidate_memory_ids = Vec::new();
        if let Some((plans, _)) = candidate_memory {
            if plans.len() != rows {
                return Err(Error::Shape(format!(
                    "candidate memory plans have {} rows for batch size {rows}",
                    plans.len()
                )));
            }
            for row in 0..rows {
                let mut ids = Vec::new();
                let mut saw_padding = false;
                for position in 0..tokens {
                    let flat = row * tokens + position;
                    if valid_data[flat] {
                        if saw_padding {
                            return Err(Error::Value(
                                "candidate memory expects right-padded rows".into(),
                            ));
                        }
                        ids.push(batch.ids[flat]);
                    } else {
                        saw_padding = true;
                    }
                }
                plans[row].validate_transcript(&ids)?;
                if plans[row]
                    .candidate_token_ids()
                    .iter()
                    .any(|token| *token < 0 || *token as usize >= self.config.vocab_size)
                {
                    return Err(Error::Value(
                        "candidate token ID is outside the vocabulary".into(),
                    ));
                }
                candidate_memory_ids.push(ids);
            }
        }
        let valid_count = valid_rows.len();

        if let Some(features) = continuous_features {
            for &flat in &valid_rows {
                let start = flat as usize * vocab;
                if features.data()[start..start + vocab]
                    .iter()
                    .any(|value| !value.is_finite())
                {
                    return Err(Error::Value(
                        "valid continuous features must contain only finite values".to_owned(),
                    ));
                }
            }
        }

        // Validate all layers before embedding and tape construction so the
        // historical finite-check ordering remains stable for one layer.
        for layer in 0..self.layer_count {
            let prefix = core_parameter_prefix(self.layer_count, layer);
            for &name in self.config.core().parameter_names() {
                let tensor = self
                    .weights
                    .tensor(&format!("{prefix}{name}"))
                    .ok_or_else(|| Error::Shape(format!("missing parameter {prefix}{name}")))?;
                if !tensor.is_finite() {
                    let relative = if self.layer_count == 1 {
                        name.to_owned()
                    } else {
                        format!("layers.{layer}.{name}")
                    };
                    return Err(Error::NonFiniteParam(relative));
                }
            }
        }

        let token_weight = self.expect_shared_tensor("token_embedding.weight")?;
        let position_weight = self.expect_shared_tensor("position_embedding.weight")?;
        let head_weight = self.expect_shared_tensor("lm_head.weight")?;
        let head_bias = self.expect_shared_tensor("lm_head.bias")?;

        // A dense projection can touch every vocabulary row. Unlike discrete
        // lookup, it cannot safely ignore a non-finite value in an otherwise
        // unused row because IEEE `0 * NaN` is still NaN.
        if continuous_features.is_some() && !token_weight.is_finite() {
            return Err(Error::NonFiniteParam("token_embedding.weight".to_owned()));
        }

        let token_leaf = embedding_leaf(&mut tape, "token_embedding.weight", token_weight)?;
        let position_leaf =
            embedding_leaf(&mut tape, "position_embedding.weight", position_weight)?;
        let head_weight_leaf = embedding_leaf(&mut tape, "lm_head.weight", head_weight)?;
        let head_bias_leaf = embedding_leaf(&mut tape, "lm_head.bias", head_bias)?;

        let input = if let Some(features) = continuous_features {
            Some(tape.leaf(
                "continuous_features",
                &Check::None,
                features.shape().to_vec(),
                features.data().to_vec(),
            )?)
        } else {
            None
        };
        let (token_rows, position_rows, embedding_sum) = if let Some(input) = input {
            let flat_features = reshape(
                &mut tape,
                "continuous_features_flat",
                &Check::None,
                input,
                vec![rows * tokens, vocab],
            )?;
            let valid_features = gather_rows(
                &mut tape,
                "continuous_feature_rows",
                &Check::None,
                flat_features,
                &valid_rows,
            )?;
            // The stored embedding matrix is [V, W]; `linear` uses the
            // standard [out, in] convention, so transpose it without copying.
            let projection_weight = permute(
                &mut tape,
                "continuous_embedding_projection_weight",
                &Check::None,
                token_leaf,
                vec![1, 0],
            )?;
            let token_rows = linear(
                &mut tape,
                "token_embedding_rows",
                &Check::None,
                valid_features,
                projection_weight,
                None,
            )?;
            let position_rows = gather_rows(
                &mut tape,
                "position_embedding_rows",
                &Check::None,
                position_leaf,
                &valid_positions,
            )?;
            let embedding_sum = broadcast_add(
                &mut tape,
                "embedding_sum",
                &Check::None,
                token_rows,
                position_rows,
            )?;
            (token_rows, position_rows, embedding_sum)
        } else {
            gather_embeddings(
                &mut tape,
                token_leaf,
                position_leaf,
                &valid_ids,
                &valid_positions,
            )?
        };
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

        // Each causal layer consumes the previous layer's [B, T, W] output.
        // The same validity mask and causal policy are applied at every depth.
        let core_config: CoreConfig = self.config.core();
        // Internal low-memory LM paths do not expose the position-score
        // diagnostics. CUDA uses bounded target chunks for its position GEMMs.
        let compact_position = training_head && low_memory_pairs;
        // CPU streams compact single-round reads. CUDA also streams when
        // recurrent state or a feedback mask requires the shared round path.
        let stream_endpoint_selection = compact_position
            && (tape.uses_cuda_linear() || (self.round_count == 1 && feedback_seen.is_none()));
        let mut core_output = clean_inputs;
        let mut pulses = None;
        let mut final_candidate_state = None;
        let mut core_params = BTreeMap::<String, NodeId>::new();
        for layer in 0..self.layer_count {
            let prefix = core_parameter_prefix(self.layer_count, layer);
            let last_layer = layer + 1 == self.layer_count;
            let slot_message = recording
                .as_ref()
                .filter(|_| last_layer)
                .and_then(|r| r.message);
            let built = build::build(
                &mut tape,
                &self.weights,
                &core_config,
                core_output,
                &batch.valid,
                self.round_count,
                build::Options {
                    prefix: &prefix,
                    causal: true,
                    low_memory_pairs,
                    compact_position_attention: compact_position,
                    stream_endpoint_selection,
                    feedback_seen,
                    slot_message,
                    evolution: if last_layer {
                        self.evolution.context(mode, Some(token_rows))
                    } else {
                        None
                    },
                },
            )?;
            if last_layer {
                pulses = built.pulses.clone();
            }
            core_output = built.output;
            final_candidate_state = built.candidate_state;
            for &name in self.config.core().parameter_names() {
                core_params.insert(format!("{prefix}{name}"), core_param_id(&built, name)?);
            }
            if let Some(r) = recording.as_mut().filter(|_| last_layer) {
                r.selection = Some(built.selection);
            }
        }

        let mut candidate_score_rows = None;
        if let Some((plans, initial_banks)) = candidate_memory {
            let candidate_state = final_candidate_state.ok_or_else(|| {
                Error::Value("candidate memory requires at least one CRA core layer".into())
            })?;
            let last_prefix = core_parameter_prefix(self.layer_count, self.layer_count - 1);
            let lookup = |name: &str| -> Result<NodeId> {
                core_params
                    .get(&format!("{last_prefix}{name}"))
                    .copied()
                    .ok_or_else(|| {
                        Error::Shape(format!(
                            "missing candidate memory parameter {last_prefix}{name}"
                        ))
                    })
            };
            let (conditioned, bank, scores) = apply_candidate_memory(
                &mut tape,
                core_output,
                candidate_state,
                &batch.valid,
                plans,
                &candidate_memory_ids,
                initial_banks,
                lookup("output.weight")?,
                lookup("write_gate.weight")?,
                lookup("write_gate.bias")?,
                lookup("write_delta.weight")?,
            )?;
            // Keep the exact shared query used by candidate scoring available
            // to offline diagnostics. This adds observability only; it does
            // not modify the candidate memory or logits.
            tape.register_name("candidate_memory.conditioned_hidden", conditioned)?;
            tape.register_name("candidate_memory.final", bank)?;
            tape.register_name("candidate_memory.candidate_scores", scores)?;
            core_output = reshape(
                &mut tape,
                "candidate memory conditioned hidden",
                &Check::None,
                conditioned,
                vec![rows, tokens, width],
            )?;
            candidate_score_rows = Some(scores);
        }

        let logits_shape = vec![rows, tokens, vocab];
        let training = if training_head {
            Some(TrainingForward {
                core_output,
                valid_rows: valid_rows.clone(),
                max_logits_bytes: LM_HEAD_CHUNK_BYTES,
            })
        } else {
            None
        };
        let (mut output, output_shape) = if let Some(_) = training {
            (core_output, vec![rows, tokens, width])
        } else if valid_count == 0 {
            // No valid token can reach the head. Skip it entirely and emit a
            // zero tensor, matching the reference all-padding behaviour even
            // when the embedding/head tensors are non-finite.
            let zeros = vec![0.0f64; numel(&logits_shape)?];
            (
                tape.constant(logits_shape.clone(), zeros)?,
                logits_shape.clone(),
            )
        } else {
            // GatherRows indexes the first dimension only, so flatten the
            // `[B, T, W]` core output to `[B * T, W]` before selecting rows.
            let hidden_flat = reshape(
                &mut tape,
                "core_output_rows",
                &Check::None,
                core_output,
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
            let logits = reshape(
                &mut tape,
                "logits",
                &Check::None,
                scattered,
                logits_shape.clone(),
            )?;
            (logits, logits_shape.clone())
        };
        if let (Some((plans, _)), Some(score_rows)) = (candidate_memory, candidate_score_rows) {
            output = add_candidate_scores_to_logits(
                &mut tape, output, score_rows, plans, rows, tokens, vocab,
            )?;
        }
        if training.is_none() {
            tape.register_name("logits", output)?;
        }

        // Core leaves are layer-prefixed; embeddings and head are shared.
        let mut params = core_params;
        params.insert("token_embedding.weight".to_owned(), token_leaf);
        params.insert("position_embedding.weight".to_owned(), position_leaf);
        params.insert("lm_head.weight".to_owned(), head_weight_leaf);
        params.insert("lm_head.bias".to_owned(), head_bias_leaf);

        let names = tape.names().clone();
        Ok(LmForward {
            history: self.evolution.history(pulses, commit),
            tape,
            output,
            logits_shape: output_shape,
            params,
            names,
            batch: batch.clone(),
            training,
            input,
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

    /// Evaluate next-token negative log-likelihood with a chunked vocabulary
    /// head. This avoids materializing `[B, T, V]` logits and a logits
    /// cotangent, while preserving valid-row finite checks and adjacent-token
    /// masking. `low_memory_pairs` selects the core's low-memory pair path.
    pub fn next_token_loss_chunked(
        &self,
        batch: &TokenBatch,
        low_memory_pairs: bool,
    ) -> Result<(f64, usize)> {
        self.forward_on_tape(batch, Tape::new(), low_memory_pairs, true)?
            .chunked_next_token_loss()
    }

    /// CUDA linear projections with chunked next-token loss evaluation.
    /// Other model operations remain on the CPU, as in the mixed CUDA path.
    #[cfg(all(feature = "cuda", unix))]
    pub fn next_token_loss_cuda_chunked(
        &self,
        batch: &TokenBatch,
        cuda: &crate::gpu::CudaBackend,
        low_memory_pairs: bool,
    ) -> Result<(f64, usize)> {
        self.forward_on_tape(batch, Tape::with_cuda(cuda.clone()), low_memory_pairs, true)?
            .chunked_next_token_loss()
    }

    fn expect_shared_tensor(&self, name: &str) -> Result<Arc<Tensor>> {
        self.weights
            .shared_tensor(name)
            .ok_or_else(|| Error::Shape(format!("missing parameter {name}")))
    }
}

/// Next-token loss and the matching logits cotangent.
#[derive(Debug, Clone, PartialEq)]
pub struct LmLoss {
    /// Mean negative log-likelihood over supervised predictions.
    pub mean: f64,
    /// Number of supervised predictions.
    pub supervised: usize,
    /// Gradient of `mean` with respect to the `[B, T, V]` logits, zero at
    /// padding positions and positions without an assigned target.
    pub cotangent: Tensor,
}

/// A completed LM forward pass that owns its tape.
///
/// The batch snapshot taken at forward time is used by [`Self::next_token_loss`],
/// so a caller cannot pair the logits with a different batch.
#[derive(Debug)]
pub struct LmForward {
    history: evolution::History,
    tape: Tape,
    output: NodeId,
    input: Option<NodeId>,
    logits_shape: Vec<usize>,
    params: BTreeMap<String, NodeId>,
    names: BTreeMap<String, NodeId>,
    batch: TokenBatch,
    training: Option<TrainingForward>,
}

#[derive(Debug)]
struct TrainingForward {
    core_output: NodeId,
    valid_rows: Vec<u32>,
    max_logits_bytes: usize,
}

impl LmForward {
    /// The actual firing graph for the requested batch row and target.
    pub fn circuit(&self, row: usize, token: usize) -> Option<&evolution::Circuit> {
        self.history.circuit(row, token)
    }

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

    fn chunked_next_token_loss(&self) -> Result<(f64, usize)> {
        let training = self
            .training
            .as_ref()
            .ok_or_else(|| Error::Value("chunked loss requires a chunked LM forward".to_owned()))?;
        let head_weight = self
            .tape
            .value(self.params["lm_head.weight"])
            .expect("head weight leaf exists");
        let head_bias = self
            .tape
            .value(self.params["lm_head.bias"])
            .expect("head bias leaf exists");
        chunked_next_token_nll(
            &self.tape,
            &self.batch,
            training.core_output,
            &training.valid_rows,
            training.max_logits_bytes,
            head_weight,
            head_bias,
        )
    }

    /// Project all valid rows in bounded chunks, retain only the final valid
    /// row, and validate every produced logit. Generation uses this training
    /// tape shape without constructing `[B, T, V]` logits or a loss cotangent.
    pub(crate) fn last_valid_logits(&self) -> Result<Vec<f64>> {
        let training = self.training.as_ref().ok_or_else(|| {
            Error::Value("last-valid logits require a chunked LM forward".to_owned())
        })?;
        let flat = *training
            .valid_rows
            .last()
            .ok_or_else(|| Error::Value("language-model batch has no valid token rows".into()))?;
        let head_weight = self
            .tape
            .value(self.params["lm_head.weight"])
            .expect("head weight leaf exists");
        let head_bias = self
            .tape
            .value(self.params["lm_head.bias"])
            .expect("head bias leaf exists");
        project_valid_rows_chunked(
            &self.tape,
            &self.batch,
            training.core_output,
            &training.valid_rows,
            training.max_logits_bytes,
            flat as usize,
            head_weight,
            head_bias,
        )
    }

    /// Differentiate this forward pass against an explicit logits cotangent.
    ///
    /// The cotangent is copied only at valid positions; padding entries (which
    /// may be non-finite) never enter the tape. No node value is inspected.
    /// The returned gradient map contains exactly the model's parameter keys
    /// and one dense (zero-materialized) entry per registered node name.
    /// Discrete token forwards have an empty input gradient; continuous-input
    /// forwards return a dense gradient in `[B,T,V]` row-major order, with
    /// padding entries set to zero.
    pub fn backward(self, cotangent: &Tensor) -> Result<Gradients> {
        self.backward_with_named_cotangents(cotangent, &[])
    }

    /// Differentiate the logits output and additional named intermediate
    /// values in one reverse sweep. Auxiliary seeds are added to the output
    /// seed, so they contribute gradients to the same model parameters.
    ///
    /// This is intended for training objectives that supervise an existing
    /// internal readout (for example candidate-memory lane scores) alongside
    /// the ordinary token logits. It creates no parameter or inference path.
    pub fn backward_with_named_cotangents(
        self,
        cotangent: &Tensor,
        auxiliary: &[(&str, &Tensor)],
    ) -> Result<Gradients> {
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
        let mut seeds = vec![(self.output, seed)];
        for (name, auxiliary_cotangent) in auxiliary {
            let node = *self.names.get(*name).ok_or_else(|| {
                Error::Value(format!("forward omitted named auxiliary node {name}"))
            })?;
            let value = self
                .tape
                .value(node)
                .expect("registered intermediate node is recorded");
            if auxiliary_cotangent.shape() != value.shape() {
                return Err(Error::Shape(format!(
                    "auxiliary cotangent for {name} has shape {:?}, expected {:?}",
                    auxiliary_cotangent.shape(),
                    value.shape()
                )));
            }
            if auxiliary_cotangent
                .data()
                .iter()
                .any(|value| !value.is_finite())
            {
                return Err(Error::NonFinite(format!("auxiliary cotangent for {name}")));
            }
            seeds.push((node, auxiliary_cotangent.data().to_vec()));
        }
        let grads = self.tape.backward(&seeds)?;
        let input_gradient = self
            .input
            .and_then(|id| grads.get(id.index()).and_then(Clone::clone))
            .unwrap_or_default();
        let params = materialize_params(&self.tape, &self.params, &grads)?;
        let nodes = materialize_nodes(&self.tape, &self.names, &grads);
        Ok(Gradients {
            input: input_gradient,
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

    /// Training-only backward pass that does not materialize diagnostic node
    /// gradients. Loss construction already makes all unsupervised and padding
    /// cotangent entries exact zero, so its buffer can be moved into the tape
    /// as the seed without constructing a second masked copy.
    pub(crate) fn training_loss_and_backward(
        self,
    ) -> Result<(f64, usize, BTreeMap<String, Vec<f64>>)> {
        if let Some(training) = self.training {
            let head_weight_id = self.params["lm_head.weight"];
            let head_bias_id = self.params["lm_head.bias"];
            let head_weight = self
                .tape
                .value(head_weight_id)
                .expect("head weight leaf exists");
            let head_bias = self
                .tape
                .value(head_bias_id)
                .expect("head bias leaf exists");
            let result = training_head_loss_and_gradients(
                &self.tape,
                &self.batch,
                training.core_output,
                &training.valid_rows,
                training.max_logits_bytes,
                head_weight,
                head_bias,
            )?;

            let core_params: BTreeMap<String, NodeId> = self
                .params
                .iter()
                .filter(|(name, _)| !name.starts_with("lm_head."))
                .map(|(name, id)| (name.clone(), *id))
                .collect();
            let gradients = self.tape.backward_retaining(
                training.core_output,
                result.hidden,
                core_params.values().copied(),
            )?;
            let mut params = materialize_params_owned(&self.tape, &core_params, gradients)?;
            if !result.head_weight.iter().all(|value| value.is_finite()) {
                return Err(Error::NonFiniteParam("lm_head.weight".to_owned()));
            }
            if !result.head_bias.iter().all(|value| value.is_finite()) {
                return Err(Error::NonFiniteParam("lm_head.bias".to_owned()));
            }
            params.insert("lm_head.weight".to_owned(), result.head_weight);
            params.insert("lm_head.bias".to_owned(), result.head_bias);
            return Ok((result.mean, result.supervised, params));
        }

        let loss = self.next_token_loss()?;
        let mean = loss.mean;
        let supervised = loss.supervised;
        let gradients = self.tape.backward_retaining(
            self.output,
            loss.cotangent.into_data(),
            self.params.values().copied(),
        )?;
        let params = materialize_params_owned(&self.tape, &self.params, gradients)?;
        Ok((mean, supervised, params))
    }
}

#[derive(Debug)]
struct TrainingHeadGradients {
    mean: f64,
    supervised: usize,
    hidden: Vec<f64>,
    head_weight: Vec<f64>,
    head_bias: Vec<f64>,
}

fn training_head_chunk_rows(valid_rows: usize, vocab: usize, width: usize, bytes: usize) -> usize {
    let max_elements = bytes / std::mem::size_of::<f64>();
    (max_elements / vocab.max(width).max(1))
        .max(1)
        .min(valid_rows.max(1))
}

/// Accumulate the CPU language-model head VJP for a large chunk.
///
/// Output rows own their weight and bias gradients, so workers never reduce
/// partial gradients together. Every individual parameter keeps the original
/// ascending supervised-row accumulation order. Input gradients are partitioned
/// by row and retain the original ascending vocabulary reduction order.
fn accumulate_cpu_training_head_gradients(
    input: &[f64],
    weight: &[f64],
    delta: &[f64],
    supervised_rows: &[usize],
    chunk_valid_rows: &[u32],
    width: usize,
    vocab: usize,
    workers: usize,
    hidden_gradient: &mut [f64],
    weight_gradient: &mut [f64],
    bias_gradient: &mut [f64],
) {
    debug_assert_eq!(input.len(), chunk_valid_rows.len() * width);
    debug_assert_eq!(delta.len(), chunk_valid_rows.len() * vocab);
    debug_assert_eq!(weight.len(), vocab * width);
    debug_assert_eq!(weight_gradient.len(), vocab * width);
    debug_assert_eq!(bias_gradient.len(), vocab);
    debug_assert!(supervised_rows.windows(2).all(|pair| pair[0] < pair[1]));

    let workers = workers.max(1);
    if workers == 1 {
        for &row in supervised_rows {
            let row_delta = &delta[row * vocab..(row + 1) * vocab];
            let row_input = &input[row * width..(row + 1) * width];
            let flat = chunk_valid_rows[row] as usize;
            let row_hidden_gradient = &mut hidden_gradient[flat * width..(flat + 1) * width];
            for out in 0..vocab {
                let gradient = row_delta[out];
                bias_gradient[out] += gradient;
                let weight_offset = out * width;
                for inner in 0..width {
                    weight_gradient[weight_offset + inner] += gradient * row_input[inner];
                    row_hidden_gradient[inner] += gradient * weight[weight_offset + inner];
                }
            }
        }
        return;
    }

    // Keep each hidden row's vocabulary sum in exactly the same order as the
    // scalar path. This compact scratch only covers supervised rows and is
    // bounded by the current input chunk size.
    let mut active_hidden_gradient = vec![0.0f64; supervised_rows.len() * width];
    for_each_linear_row_chunk(
        &mut active_hidden_gradient,
        width,
        workers.min(supervised_rows.len().max(1)),
        |start_row, values| {
            for (local_active, row_hidden_gradient) in values.chunks_mut(width).enumerate() {
                let row = supervised_rows[start_row + local_active];
                let row_delta = &delta[row * vocab..(row + 1) * vocab];
                for out in 0..vocab {
                    let gradient = row_delta[out];
                    let weight_offset = out * width;
                    for (inner, value) in row_hidden_gradient.iter_mut().enumerate() {
                        *value += gradient * weight[weight_offset + inner];
                    }
                }
            }
        },
    );
    for (&row, row_hidden_gradient) in supervised_rows
        .iter()
        .zip(active_hidden_gradient.chunks_exact(width))
    {
        let flat = chunk_valid_rows[row] as usize;
        hidden_gradient[flat * width..(flat + 1) * width].copy_from_slice(row_hidden_gradient);
    }

    // Split dW by complete vocabulary rows. Each parameter still sees rows in
    // ascending order, including across successive chunks.
    for_each_linear_row_chunk(
        weight_gradient,
        width,
        workers.min(vocab),
        |start_out, values| {
            for (local_out, row_gradient) in values.chunks_mut(width).enumerate() {
                let out = start_out + local_out;
                for &row in supervised_rows {
                    let gradient = delta[row * vocab + out];
                    let row_input = &input[row * width..(row + 1) * width];
                    for inner in 0..width {
                        row_gradient[inner] += gradient * row_input[inner];
                    }
                }
            }
        },
    );

    for_each_linear_output_chunk(bias_gradient, workers.min(vocab), |start_out, values| {
        for (offset, value) in values.iter_mut().enumerate() {
            let out = start_out + offset;
            for &row in supervised_rows {
                *value += delta[row * vocab + out];
            }
        }
    });
}

/// Run the LM head on every valid hidden row in bounded chunks, retaining only
/// one requested row. Keeping the finite check over the complete output of
/// each chunk preserves `forward`'s validation of unsupervised valid positions
/// while avoiding a full `[B, T, V]` logits allocation during generation.
fn project_valid_rows_chunked(
    tape: &Tape,
    batch: &TokenBatch,
    core_output: NodeId,
    valid_rows: &[u32],
    max_logits_bytes: usize,
    capture_flat: usize,
    head_weight: &Tensor,
    head_bias: &Tensor,
) -> Result<Vec<f64>> {
    let shape = batch.shape.as_slice();
    let (rows, tokens) = (shape[0], shape[1]);
    let logits_shape = head_weight.shape();
    if logits_shape.len() != 2 || head_bias.shape() != [logits_shape[0]] {
        return Err(Error::Shape(
            "language-model head has invalid parameter shapes".to_owned(),
        ));
    }
    let (vocab, width) = (logits_shape[0], logits_shape[1]);
    let hidden = tape
        .value(core_output)
        .expect("core output node is recorded");
    if hidden.shape() != [rows, tokens, width] {
        return Err(Error::Shape(format!(
            "core output has shape {:?}, expected [{rows}, {tokens}, {width}]",
            hidden.shape()
        )));
    }
    if !valid_rows.iter().any(|&flat| flat as usize == capture_flat) {
        return Err(Error::Index(format!(
            "requested language-model head row {capture_flat} is not valid"
        )));
    }

    let rows_per_chunk = training_head_chunk_rows(valid_rows.len(), vocab, width, max_logits_bytes);
    #[cfg(all(feature = "cuda", unix))]
    let cuda = tape.uses_cuda_linear();
    #[cfg(all(feature = "cuda", unix))]
    let mut cuda_head_session = None;
    let mut captured = None;
    for start in (0..valid_rows.len()).step_by(rows_per_chunk) {
        let end = (start + rows_per_chunk).min(valid_rows.len());
        let chunk_rows = end - start;
        let mut input_chunk = Vec::with_capacity(chunk_rows * width);
        for &flat in &valid_rows[start..end] {
            let offset = flat as usize * width;
            input_chunk.extend_from_slice(&hidden.data()[offset..offset + width]);
        }
        #[cfg(all(feature = "cuda", unix))]
        let logits = if cuda {
            tape.linear_head_forward_values(
                &input_chunk,
                head_weight.data(),
                head_bias.data(),
                chunk_rows,
                rows_per_chunk,
                width,
                vocab,
                (valid_rows.len() > rows_per_chunk)
                    .then_some(crate::gpu::CudaLinearHeadSessionCapability::ForwardOnly),
                &mut cuda_head_session,
            )?
        } else {
            tape.linear_forward_values(
                &input_chunk,
                head_weight.data(),
                head_bias.data(),
                chunk_rows,
                width,
                vocab,
            )?
        };
        #[cfg(not(all(feature = "cuda", unix)))]
        let logits = tape.linear_forward_values(
            &input_chunk,
            head_weight.data(),
            head_bias.data(),
            chunk_rows,
            width,
            vocab,
        )?;
        if !logits.iter().all(|value| value.is_finite()) {
            return Err(Error::NonFinite(
                "non-finite valid language-model logits".to_owned(),
            ));
        }
        for (local_row, &flat) in valid_rows[start..end].iter().enumerate() {
            if flat as usize == capture_flat {
                let offset = local_row * vocab;
                captured = Some(logits[offset..offset + vocab].to_vec());
            }
        }
    }
    captured.ok_or_else(|| {
        Error::Index(format!(
            "requested language-model head row {capture_flat} was not projected"
        ))
    })
}

/// Compute the summed next-token NLL from chunked logits without retaining a
/// full output tensor or gradient. Every valid row is still checked before
/// returning label or empty-target errors, matching the ordinary forward and
/// loss validation order.
fn chunked_next_token_nll(
    tape: &Tape,
    batch: &TokenBatch,
    core_output: NodeId,
    valid_rows: &[u32],
    max_logits_bytes: usize,
    head_weight: &Tensor,
    head_bias: &Tensor,
) -> Result<(f64, usize)> {
    let shape = batch.shape.as_slice();
    let (rows, tokens) = (shape[0], shape[1]);
    let logits_shape = head_weight.shape();
    if logits_shape.len() != 2 || head_bias.shape() != [logits_shape[0]] {
        return Err(Error::Shape(
            "language-model head has invalid parameter shapes".to_owned(),
        ));
    }
    let (vocab, width) = (logits_shape[0], logits_shape[1]);
    let hidden = tape
        .value(core_output)
        .expect("core output node is recorded");
    if hidden.shape() != [rows, tokens, width] {
        return Err(Error::Shape(format!(
            "core output has shape {:?}, expected [{rows}, {tokens}, {width}]",
            hidden.shape()
        )));
    }

    let valid = batch.valid.data();
    let rows_per_chunk = training_head_chunk_rows(valid_rows.len(), vocab, width, max_logits_bytes);
    #[cfg(all(feature = "cuda", unix))]
    let cuda = tape.uses_cuda_linear();
    #[cfg(all(feature = "cuda", unix))]
    let mut cuda_head_session = None;
    let mut supervised = 0usize;
    let mut first_bad_label = None;
    let mut nll_sum = 0.0f64;

    for start in (0..valid_rows.len()).step_by(rows_per_chunk) {
        let end = (start + rows_per_chunk).min(valid_rows.len());
        let chunk_rows = end - start;
        let mut input_chunk = Vec::with_capacity(chunk_rows * width);
        for &flat in &valid_rows[start..end] {
            let offset = flat as usize * width;
            input_chunk.extend_from_slice(&hidden.data()[offset..offset + width]);
        }
        #[cfg(all(feature = "cuda", unix))]
        let logits = if cuda {
            tape.linear_head_forward_values(
                &input_chunk,
                head_weight.data(),
                head_bias.data(),
                chunk_rows,
                rows_per_chunk,
                width,
                vocab,
                (valid_rows.len() > rows_per_chunk)
                    .then_some(crate::gpu::CudaLinearHeadSessionCapability::ForwardOnly),
                &mut cuda_head_session,
            )?
        } else {
            tape.linear_forward_values(
                &input_chunk,
                head_weight.data(),
                head_bias.data(),
                chunk_rows,
                width,
                vocab,
            )?
        };
        #[cfg(not(all(feature = "cuda", unix)))]
        let logits = tape.linear_forward_values(
            &input_chunk,
            head_weight.data(),
            head_bias.data(),
            chunk_rows,
            width,
            vocab,
        )?;
        if !logits.iter().all(|value| value.is_finite()) {
            return Err(Error::NonFinite(
                "non-finite valid language-model logits".to_owned(),
            ));
        }

        for (local_row, &flat) in valid_rows[start..end].iter().enumerate() {
            let flat = flat as usize;
            let position = flat % tokens;
            if position + 1 >= tokens || !valid[flat + 1] {
                continue;
            }
            supervised = supervised.checked_add(1).ok_or_else(|| {
                Error::Overflow("supervised token count overflows usize".to_owned())
            })?;
            let label = batch.ids[flat + 1];
            if label < 0 || label as u64 >= vocab as u64 {
                if first_bad_label.is_none() {
                    first_bad_label = Some((flat / tokens, position + 1, label));
                }
                continue;
            }

            let offset = local_row * vocab;
            let row_logits = &logits[offset..offset + vocab];
            let label_score = row_logits[label as usize];
            let max = row_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut partition = 0.0f64;
            for &score in row_logits {
                partition += (score - max).exp();
            }
            nll_sum += partition.ln() + (max - label_score);
        }
    }

    if let Some((b, position, label)) = first_bad_label {
        return Err(Error::Index(format!(
            "next-token label {label} at batch {b} position {position} is outside vocabulary \
             size {vocab}"
        )));
    }
    if supervised == 0 {
        return Err(Error::Value(
            "next-token loss requires at least one adjacent valid pair".to_owned(),
        ));
    }
    let mean = nll_sum / supervised as f64;
    if !mean.is_finite() {
        return Err(Error::NonFinite("non-finite next-token loss".to_owned()));
    }
    Ok((mean, supervised))
}

/// Fused chunked vocabulary projection, next-token loss, and output-head VJP.
/// The largest logits/cotangent workspace is bounded by a fixed row chunk;
/// each buffer targets 8 MiB (one row is the lower bound). CUDA also needs a
/// parameter-sized FP32 partial weight gradient for each VJP chunk. The core
/// receives only a `[B, T, W]` seed.
fn training_head_loss_and_gradients(
    tape: &Tape,
    batch: &TokenBatch,
    core_output: NodeId,
    valid_rows: &[u32],
    max_logits_bytes: usize,
    head_weight: &Tensor,
    head_bias: &Tensor,
) -> Result<TrainingHeadGradients> {
    let shape = batch.shape.as_slice();
    let (rows, tokens) = (shape[0], shape[1]);
    let valid = batch.valid.data();
    let logits_shape = head_weight.shape();
    if logits_shape.len() != 2 || head_bias.shape() != [logits_shape[0]] {
        return Err(Error::Shape(
            "language-model head has invalid parameter shapes".to_owned(),
        ));
    }
    let (vocab, width) = (logits_shape[0], logits_shape[1]);
    let hidden = tape
        .value(core_output)
        .expect("core output node is recorded");
    if hidden.shape() != [rows, tokens, width] {
        return Err(Error::Shape(format!(
            "core output has shape {:?}, expected [{rows}, {tokens}, {width}]",
            hidden.shape()
        )));
    }

    // Count pairs and remember the first bad label without returning yet.
    // The dense path validates every valid output-head row before loss labels,
    // including the last valid position that has no next-token target.
    let mut supervised = 0usize;
    let mut first_bad_label = None;
    for b in 0..rows {
        for t in 0..tokens.saturating_sub(1) {
            let flat = b * tokens + t;
            if valid[flat] && valid[flat + 1] {
                supervised = supervised.checked_add(1).ok_or_else(|| {
                    Error::Overflow("supervised token count overflows usize".to_owned())
                })?;
                let label = batch.ids[flat + 1];
                if first_bad_label.is_none() && (label < 0 || label as u64 >= vocab as u64) {
                    first_bad_label = Some((b, t + 1, label));
                }
            }
        }
    }

    let compute_gradients = supervised > 0 && first_bad_label.is_none();
    let mut hidden_gradient = if compute_gradients {
        vec![0.0f64; hidden.numel()]
    } else {
        Vec::new()
    };
    let mut head_weight_gradient = if compute_gradients {
        vec![0.0f64; head_weight.numel()]
    } else {
        Vec::new()
    };
    let mut head_bias_gradient = if compute_gradients {
        vec![0.0f64; vocab]
    } else {
        Vec::new()
    };
    let mut softmax_weights = if compute_gradients {
        vec![0.0f64; vocab]
    } else {
        Vec::new()
    };
    let mut nll_sum = 0.0f64;
    let gradient_scale = if compute_gradients {
        1.0 / supervised as f64
    } else {
        0.0
    };
    // Bound both the `[chunk, vocab]` logits and the copied `[chunk, width]`
    // input; either may dominate for unusual models.
    let rows_per_chunk = training_head_chunk_rows(valid_rows.len(), vocab, width, max_logits_bytes);
    let cuda = tape.uses_cuda_linear();
    #[cfg(all(feature = "cuda", unix))]
    let mut cuda_head_session = None;

    for start in (0..valid_rows.len()).step_by(rows_per_chunk) {
        let end = (start + rows_per_chunk).min(valid_rows.len());
        let chunk_rows = end - start;
        let cpu_supervised_rows = if compute_gradients && !cuda {
            valid_rows[start..end]
                .iter()
                .filter(|&&flat| {
                    let flat = flat as usize;
                    flat % tokens + 1 < tokens && valid[flat + 1]
                })
                .count()
        } else {
            0
        };
        let cpu_workers = if cpu_supervised_rows > 0 {
            cpu_linear_worker_count(cpu_supervised_rows, width, vocab)
        } else {
            1
        };
        let parallel_cpu = !cuda && cpu_workers > 1;
        let supervised_rows: Vec<usize> = if parallel_cpu {
            (0..chunk_rows)
                .filter(|&local_row| {
                    let flat = valid_rows[start + local_row] as usize;
                    flat % tokens + 1 < tokens && valid[flat + 1]
                })
                .collect()
        } else {
            Vec::new()
        };
        if parallel_cpu {
            debug_assert_eq!(cpu_supervised_rows, supervised_rows.len());
        }
        let mut input_chunk = Vec::with_capacity(chunk_rows * width);
        for &flat in &valid_rows[start..end] {
            let offset = flat as usize * width;
            input_chunk.extend_from_slice(&hidden.data()[offset..offset + width]);
        }
        #[cfg(all(feature = "cuda", unix))]
        let mut logits = if cuda {
            tape.linear_head_forward_values(
                &input_chunk,
                head_weight.data(),
                head_bias.data(),
                chunk_rows,
                rows_per_chunk,
                width,
                vocab,
                (valid_rows.len() > rows_per_chunk).then(|| {
                    if compute_gradients {
                        crate::gpu::CudaLinearHeadSessionCapability::ForwardAndVjp
                    } else {
                        crate::gpu::CudaLinearHeadSessionCapability::ForwardOnly
                    }
                }),
                &mut cuda_head_session,
            )?
        } else {
            tape.linear_forward_values(
                &input_chunk,
                head_weight.data(),
                head_bias.data(),
                chunk_rows,
                width,
                vocab,
            )?
        };
        #[cfg(not(all(feature = "cuda", unix)))]
        let mut logits = tape.linear_forward_values(
            &input_chunk,
            head_weight.data(),
            head_bias.data(),
            chunk_rows,
            width,
            vocab,
        )?;
        if !logits.iter().all(|value| value.is_finite()) {
            return Err(Error::NonFinite(
                "non-finite valid language-model logits".to_owned(),
            ));
        }

        let mut chunk_supervised = 0usize;
        for local_row in 0..chunk_rows {
            let flat = valid_rows[start + local_row] as usize;
            let position = flat % tokens;
            if position + 1 >= tokens || !valid[flat + 1] {
                if compute_gradients && (cuda || parallel_cpu) {
                    let offset = local_row * vocab;
                    logits[offset..offset + vocab].fill(0.0);
                }
                continue;
            }
            if first_bad_label.is_some() {
                continue;
            }
            let label = batch.ids[flat + 1];
            // Invalid labels are reported after checking every valid head row.
            if label < 0 || label as u64 >= vocab as u64 {
                continue;
            }
            let label = label as usize;
            let logits_offset = local_row * vocab;
            let row_logits = &logits[logits_offset..logits_offset + vocab];
            let label_score = row_logits[label];
            let max = row_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut partition = 0.0f64;
            let mut tail = 0.0f64;
            for (index, &score) in row_logits.iter().enumerate() {
                let weight = (score - max).exp();
                softmax_weights[index] = weight;
                partition += weight;
                if index != label {
                    tail += weight;
                }
            }
            nll_sum += partition.ln() + (max - label_score);
            chunk_supervised += 1;

            if compute_gradients {
                let row_input = &input_chunk[local_row * width..(local_row + 1) * width];
                for out in 0..vocab {
                    let gradient = if out == label {
                        (-tail / partition) * gradient_scale
                    } else {
                        (softmax_weights[out] / partition) * gradient_scale
                    };
                    if cuda || parallel_cpu {
                        // The VJP consumes the same chunk-sized buffer as the
                        // forward logits. Once this row's loss and softmax are
                        // complete, reuse its storage for dL/dlogits instead
                        // of retaining a second `[chunk, vocab]` allocation.
                        logits[logits_offset + out] = gradient;
                    } else {
                        head_bias_gradient[out] += gradient;
                        let weight_offset = out * width;
                        for inner in 0..width {
                            head_weight_gradient[weight_offset + inner] +=
                                gradient * row_input[inner];
                            hidden_gradient[flat * width + inner] +=
                                gradient * head_weight.data()[weight_offset + inner];
                        }
                    }
                }
            }
        }

        if compute_gradients && cuda && chunk_supervised > 0 {
            #[cfg(all(feature = "cuda", unix))]
            let chunk_hidden = tape.linear_vjp_accumulate(
                &input_chunk,
                head_weight.data(),
                &logits,
                chunk_rows,
                width,
                vocab,
                &mut head_weight_gradient,
                &mut head_bias_gradient,
                cuda_head_session.as_ref(),
            )?;
            #[cfg(not(all(feature = "cuda", unix)))]
            let chunk_hidden = tape.linear_vjp_accumulate(
                &input_chunk,
                head_weight.data(),
                &logits,
                chunk_rows,
                width,
                vocab,
                &mut head_weight_gradient,
                &mut head_bias_gradient,
            )?;
            for (local_row, &flat) in valid_rows[start..end].iter().enumerate() {
                let src = local_row * width;
                let dst = flat as usize * width;
                hidden_gradient[dst..dst + width].copy_from_slice(&chunk_hidden[src..src + width]);
            }
        } else if compute_gradients && parallel_cpu && chunk_supervised > 0 {
            debug_assert_eq!(chunk_supervised, supervised_rows.len());
            accumulate_cpu_training_head_gradients(
                &input_chunk,
                head_weight.data(),
                &logits,
                &supervised_rows,
                &valid_rows[start..end],
                width,
                vocab,
                cpu_workers,
                &mut hidden_gradient,
                &mut head_weight_gradient,
                &mut head_bias_gradient,
            );
        }
    }

    if let Some((b, position, label)) = first_bad_label {
        return Err(Error::Index(format!(
            "next-token label {label} at batch {b} position {position} is outside vocabulary \
             size {vocab}"
        )));
    }
    if supervised == 0 {
        return Err(Error::Value(
            "next-token loss requires at least one adjacent valid pair".to_owned(),
        ));
    }
    let mean = nll_sum / supervised as f64;
    if !mean.is_finite() {
        return Err(Error::NonFinite("non-finite next-token loss".to_owned()));
    }

    #[cfg(all(feature = "cuda", unix))]
    if compute_gradients && cuda {
        if let Some(session) = cuda_head_session.as_ref() {
            let accumulated = session
                .finish_weight_gradient()
                .map_err(|error| Error::Value(format!("CUDA linear backward: {error}")))?;
            for (gradient, value) in head_weight_gradient.iter_mut().zip(accumulated) {
                *gradient += f64::from(value);
            }
        }
    }

    Ok(TrainingHeadGradients {
        mean,
        supervised,
        hidden: hidden_gradient,
        head_weight: head_weight_gradient,
        head_bias: head_bias_gradient,
    })
}

fn to_u32(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| Error::Overflow(format!("{what} {value} exceeds the tape index range")))
}

fn embedding_leaf(tape: &mut Tape, name: &str, tensor: Arc<Tensor>) -> Result<NodeId> {
    tape.leaf_shared(name, &Check::None, tensor)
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

fn core_parameter_prefix(layer_count: usize, layer: usize) -> String {
    if layer_count == 1 {
        "core.".to_owned()
    } else {
        format!("core.layers.{layer}.")
    }
}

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

/// Move retained adjoints into the training result. If two parameter names
/// happen to reference one node, clone for all but the last occurrence so the
/// same gradients are still returned under both names.
fn materialize_params_owned(
    tape: &Tape,
    params: &BTreeMap<String, NodeId>,
    mut grads: Vec<Option<Vec<f64>>>,
) -> Result<BTreeMap<String, Vec<f64>>> {
    let mut remaining = BTreeMap::<usize, usize>::new();
    for id in params.values() {
        *remaining.entry(id.index()).or_default() += 1;
    }
    let mut output = BTreeMap::new();
    for (name, id) in params {
        let uses = remaining
            .get_mut(&id.index())
            .expect("parameter was counted");
        *uses -= 1;
        let values = if *uses == 0 {
            grads.get_mut(id.index()).and_then(Option::take)
        } else {
            grads.get(id.index()).and_then(|value| value.clone())
        }
        .unwrap_or_else(|| vec![0.0; tape.value(*id).map(Tensor::numel).unwrap_or(0)]);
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
    use crate::lm::{CandidateMemoryEvent, CandidateMemoryPlan};
    use crate::policy_gradient::{
        PolicyEpisode, PolicyGradientConfig, SampledToken, masked_log_probability,
        policy_fingerprint,
    };
    use crate::tape::{Check, Tape};
    use crate::train::{TrainConfig, Trainer};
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

    fn make_round_model(rounds: usize) -> GeneralCraLm {
        let config = LmConfig::new(8, 4, 2, 2, 4).unwrap();
        let weights = init_lm(&config, 107);
        GeneralCraLm::new_with_rounds(config, weights, rounds).unwrap()
    }

    fn memory_plan(
        transcript: Vec<i64>,
        processed: usize,
        probe_lane: Option<usize>,
        score_at: Option<usize>,
        read_at: Option<(usize, usize)>,
    ) -> CandidateMemoryPlan {
        let len = transcript.len();
        let mut reads = vec![Vec::new(); len];
        let mut scores = vec![false; len];
        let mut events = vec![None; len];
        if processed == 0 && len >= 5 {
            events[2] = Some(CandidateMemoryEvent::Proposed {
                candidate_id: 0,
                parent_ids: vec![],
            });
            events[3] = Some(CandidateMemoryEvent::Proposed {
                candidate_id: 1,
                parent_ids: vec![],
            });
            if let Some(candidate_id) = probe_lane {
                events[4] = Some(CandidateMemoryEvent::ProbeObserved { candidate_id });
            }
        }
        if let Some(position) = score_at {
            scores[position] = true;
        }
        if let Some((position, lane)) = read_at {
            reads[position] = vec![lane];
        }
        CandidateMemoryPlan::new(transcript, vec![50, 51], processed, reads, scores, events)
            .unwrap()
    }

    fn explicit_memory_plan(
        transcript: Vec<i64>,
        candidate_token_ids: Vec<i64>,
        events: &[(usize, CandidateMemoryEvent)],
        score_at: &[usize],
    ) -> CandidateMemoryPlan {
        let len = transcript.len();
        let reads = vec![Vec::new(); len];
        let mut scores = vec![false; len];
        let mut planned_events = vec![None; len];
        for (position, event) in events {
            planned_events[*position] = Some(event.clone());
        }
        for &position in score_at {
            scores[position] = true;
        }
        CandidateMemoryPlan::new(
            transcript,
            candidate_token_ids,
            0,
            reads,
            scores,
            planned_events,
        )
        .unwrap()
    }

    fn candidate_memory_model() -> GeneralCraLm {
        let config = LmConfig::new(128, 4, 2, 2, 16).unwrap();
        GeneralCraLm::new_with_rounds(config, init_lm(&config, 781), 2).unwrap()
    }

    #[test]
    fn candidate_feedback_scores_only_its_own_id_and_backpropagates() {
        let model = candidate_memory_model();
        let transcript = vec![1, 4, 16, 28, 6, 7];
        let batch = batch(
            vec![1, transcript.len()],
            transcript.clone(),
            vec![true; transcript.len()],
        );
        let candidate_zero = memory_plan(transcript.clone(), 0, Some(0), Some(5), None);
        let candidate_one = memory_plan(transcript.clone(), 0, Some(1), Some(5), None);
        let first = model
            .forward_low_memory_with_candidate_memory(&batch, &[candidate_zero], None)
            .unwrap();
        let second = model
            .forward_low_memory_with_candidate_memory(&batch, &[candidate_one], None)
            .unwrap();
        let c0 = first.logits().data()[5 * 128 + 50] - second.logits().data()[5 * 128 + 50];
        let c1 = first.logits().data()[5 * 128 + 51] - second.logits().data()[5 * 128 + 51];
        assert!(c0.abs() > 0.0);
        assert!(
            (c0 + c1).abs() < 1e-12,
            "moving the same receipt lane must move its ID-specific score"
        );
        for token in 0..128 {
            if token != 50 && token != 51 {
                assert_eq!(
                    first.logits().data()[5 * 128 + token],
                    second.logits().data()[5 * 128 + token]
                );
            }
        }
        let mut cotangent = vec![0.0; first.logits().numel()];
        cotangent[5 * 128 + 50] = 1.0;
        let gradients = first
            .backward(&Tensor::from_vec(vec![1, 6, 128], cotangent).unwrap())
            .unwrap();
        assert!(
            gradients
                .param("core.write_gate.weight")
                .unwrap()
                .iter()
                .any(|value| *value != 0.0)
        );
        assert!(
            gradients
                .param("core.write_delta.weight")
                .unwrap()
                .iter()
                .any(|value| *value != 0.0)
        );
    }

    #[test]
    fn probe_measurement_changes_only_its_candidate_lane_and_score() {
        let model = candidate_memory_model();
        let events = [
            (
                2,
                CandidateMemoryEvent::Proposed {
                    candidate_id: 0,
                    parent_ids: vec![],
                },
            ),
            (
                3,
                CandidateMemoryEvent::Proposed {
                    candidate_id: 1,
                    parent_ids: vec![],
                },
            ),
            (6, CandidateMemoryEvent::ProbeObserved { candidate_id: 0 }),
        ];
        let low_measurement = vec![1, 4, 16, 28, 6, 7, 8, 9];
        let high_measurement = vec![1, 4, 16, 28, 6, 11, 8, 9];
        let low_batch = batch(
            vec![1, low_measurement.len()],
            low_measurement.clone(),
            vec![true; low_measurement.len()],
        );
        let high_batch = batch(
            vec![1, high_measurement.len()],
            high_measurement.clone(),
            vec![true; high_measurement.len()],
        );
        let low = model
            .forward_low_memory_with_candidate_memory(
                &low_batch,
                &[explicit_memory_plan(
                    low_measurement,
                    vec![50, 51],
                    &events,
                    &[7],
                )],
                None,
            )
            .unwrap();
        let high = model
            .forward_low_memory_with_candidate_memory(
                &high_batch,
                &[explicit_memory_plan(
                    high_measurement,
                    vec![50, 51],
                    &events,
                    &[7],
                )],
                None,
            )
            .unwrap();

        let low_bank = low.value("candidate_memory.final").unwrap().data();
        let high_bank = high.value("candidate_memory.final").unwrap().data();
        let lane_size = 2 * 4;
        assert_ne!(&low_bank[..lane_size], &high_bank[..lane_size]);
        assert_eq!(&low_bank[lane_size..], &high_bank[lane_size..]);

        let low_candidate_scores = low.value("candidate_memory.candidate_scores").unwrap();
        let high_candidate_scores = high.value("candidate_memory.candidate_scores").unwrap();
        assert_ne!(
            low_candidate_scores.data()[7 * 2],
            high_candidate_scores.data()[7 * 2]
        );
    }

    #[test]
    fn proposed_lane_composes_verified_parent_and_keeps_empty_proposals_zero() {
        let model = candidate_memory_model();
        let transcript = vec![1, 4, 16, 28, 6, 7, 8];
        let batch = batch(
            vec![1, transcript.len()],
            transcript.clone(),
            vec![true; transcript.len()],
        );
        let plan = explicit_memory_plan(
            transcript.clone(),
            vec![50, 51, 52],
            &[
                (
                    1,
                    CandidateMemoryEvent::Proposed {
                        candidate_id: 0,
                        parent_ids: vec![],
                    },
                ),
                (2, CandidateMemoryEvent::ProbeObserved { candidate_id: 0 }),
                (
                    3,
                    CandidateMemoryEvent::Proposed {
                        candidate_id: 1,
                        parent_ids: vec![0],
                    },
                ),
                (
                    4,
                    CandidateMemoryEvent::Proposed {
                        candidate_id: 2,
                        parent_ids: vec![],
                    },
                ),
            ],
            &[],
        );
        let forward = model
            .forward_low_memory_with_candidate_memory(&batch, &[plan], None)
            .unwrap();
        let bank = forward.value("candidate_memory.final").unwrap().data();

        let lane_size = 2 * 4;
        assert!(bank[..lane_size].iter().any(|value| *value != 0.0));
        assert!(
            bank[lane_size..2 * lane_size]
                .iter()
                .any(|value| *value != 0.0)
        );
        assert!(
            bank[2 * lane_size..3 * lane_size]
                .iter()
                .all(|value| *value == 0.0)
        );
    }

    #[test]
    fn later_action_loss_backpropagates_across_receipt_to_write_gate() {
        let model = candidate_memory_model();
        let transcript = vec![1, 4, 16, 28, 6, 7];
        let batch = batch(
            vec![1, transcript.len()],
            transcript.clone(),
            vec![true; transcript.len()],
        );
        let plan = explicit_memory_plan(
            transcript.clone(),
            vec![50],
            &[
                (
                    2,
                    CandidateMemoryEvent::Proposed {
                        candidate_id: 0,
                        parent_ids: vec![],
                    },
                ),
                (4, CandidateMemoryEvent::ProbeObserved { candidate_id: 0 }),
            ],
            &[5],
        );
        let forward = model
            .forward_low_memory_with_candidate_memory(&batch, &[plan], None)
            .unwrap();
        let mut cotangent = vec![0.0; forward.logits().numel()];
        cotangent[5 * 128 + 50] = 1.0;
        let gradients = forward
            .backward(&Tensor::from_vec(vec![1, 6, 128], cotangent).unwrap())
            .unwrap();

        // Isolate the persistent-memory contribution from the ordinary CRA
        // core, which shares the write parameters. The same transcript and
        // loss without a probe event has identical base-core computation.
        let without_receipt = explicit_memory_plan(
            transcript,
            vec![50],
            &[(
                2,
                CandidateMemoryEvent::Proposed {
                    candidate_id: 0,
                    parent_ids: vec![],
                },
            )],
            &[5],
        );
        let baseline = model
            .forward_low_memory_with_candidate_memory(&batch, &[without_receipt], None)
            .unwrap();
        let mut baseline_cotangent = vec![0.0; baseline.logits().numel()];
        baseline_cotangent[5 * 128 + 50] = 1.0;
        let baseline_grads = baseline
            .backward(&Tensor::from_vec(vec![1, 6, 128], baseline_cotangent).unwrap())
            .unwrap();
        let actual_gate = gradients.param("core.write_gate.weight").unwrap();
        let base_gate = baseline_grads.param("core.write_gate.weight").unwrap();
        assert!(
            actual_gate
                .iter()
                .zip(base_gate)
                .any(|(actual, base)| (actual - base).abs() > 1e-15),
            "the subsequent action loss must reach the candidate-memory write gate"
        );

        assert!(
            gradients
                .param("core.write_gate.weight")
                .unwrap()
                .iter()
                .any(|value| *value != 0.0)
        );
        assert!(
            gradients
                .param("core.write_gate.bias")
                .unwrap()
                .iter()
                .any(|value| *value != 0.0)
        );
        assert!(
            gradients
                .param("core.write_delta.weight")
                .unwrap()
                .iter()
                .any(|value| *value != 0.0)
        );
    }

    #[test]
    fn candidate_memory_incremental_suffix_matches_full_bptt_replay() {
        let model = candidate_memory_model();
        let prefix = vec![1, 4, 16, 28, 6];
        let prefix_batch = batch(vec![1, 5], prefix.clone(), vec![true; 5]);
        let prefix_plan = memory_plan(prefix.clone(), 0, Some(0), None, None);
        let prefix_forward = model
            .forward_low_memory_with_candidate_memory(&prefix_batch, &[prefix_plan], None)
            .unwrap();
        let initial = prefix_forward
            .value("candidate_memory.final")
            .unwrap()
            .clone();

        let transcript = vec![1, 4, 16, 28, 6, 7, 50];
        let full_batch = batch(vec![1, 7], transcript.clone(), vec![true; 7]);
        let full_plan = memory_plan(transcript.clone(), 0, Some(0), Some(5), Some((5, 0)));
        let full = model
            .forward_low_memory_with_candidate_memory(&full_batch, &[full_plan], None)
            .unwrap();
        let suffix_plan = memory_plan(transcript.clone(), 5, None, Some(5), Some((5, 0)));
        let incremental = model
            .forward_low_memory_with_candidate_memory(&full_batch, &[suffix_plan], Some(&initial))
            .unwrap();
        assert_eq!(
            full.logits().data()[5 * 128..],
            incremental.logits().data()[5 * 128..]
        );
        assert_eq!(
            full.value("candidate_memory.final").unwrap().data(),
            incremental.value("candidate_memory.final").unwrap().data()
        );
    }

    #[test]
    fn candidate_memory_batch_padding_and_lane_swaps_are_isolated() {
        let model = candidate_memory_model();
        let row0 = vec![1, 4, 16, 28, 6, 7, 50];
        let row1 = vec![1, 4, 16, 28, 6];
        let mut ids = row0.clone();
        ids.extend(row1.iter().copied());
        ids.extend(vec![0; 2]);
        let mut valid = vec![true; 7];
        valid.extend(vec![true; 5]);
        valid.extend(vec![false; 2]);
        let batched = batch(vec![2, 7], ids, valid);
        let p0 = memory_plan(row0.clone(), 0, Some(0), Some(5), Some((5, 0)));
        let p1 = memory_plan(row1.clone(), 0, Some(1), None, None);
        let out = model
            .forward_low_memory_with_candidate_memory(&batched, &[p0, p1], None)
            .unwrap();
        let single_batch = batch(vec![1, 5], row1.clone(), vec![true; 5]);
        let single = model
            .forward_low_memory_with_candidate_memory(
                &single_batch,
                &[memory_plan(row1, 0, Some(1), None, None)],
                None,
            )
            .unwrap();
        assert_eq!(
            &out.logits().data()[7 * 128..12 * 128],
            single.logits().data()
        );
        let batched_memory = out.value("candidate_memory.final").unwrap();
        let single_memory = single.value("candidate_memory.final").unwrap();
        assert_eq!(&batched_memory.data()[2 * 2 * 4..], single_memory.data());
    }

    #[test]
    fn one_round_constructor_preserves_logits_and_gradients_bitwise() {
        let config = LmConfig::new(8, 4, 2, 2, 4).unwrap();
        let weights = init_lm(&config, 103);
        let old = GeneralCraLm::new(config, weights.clone()).unwrap();
        let explicit_one = GeneralCraLm::new_with_rounds(config, weights, 1).unwrap();
        let batch = batch(vec![1, 3], vec![0, 1, 2], vec![true; 3]);
        let old_forward = old.forward(&batch).unwrap();
        let new_forward = explicit_one.forward(&batch).unwrap();
        assert_eq!(old_forward.logits().data(), new_forward.logits().data());
        assert_eq!(
            old_forward.value("core.output").unwrap().data(),
            new_forward.value("core.output").unwrap().data()
        );

        let cotangent = Tensor::from_vec(
            old_forward.logits().shape().to_vec(),
            (0..old_forward.logits().numel())
                .map(|index| (index as f64 - 4.0) / 11.0)
                .collect(),
        )
        .unwrap();
        let old_gradients = old_forward.backward(&cotangent).unwrap();
        let new_gradients = new_forward.backward(&cotangent).unwrap();
        assert_eq!(old_gradients.params(), new_gradients.params());
    }

    #[test]
    fn recurrent_round_count_is_bounded_and_must_be_positive() {
        let config = LmConfig::new(8, 4, 2, 2, 4).unwrap();
        let weights = init_lm(&config, 109);
        for rounds in [0, crate::config::MAX_LM_ROUNDS + 1] {
            assert!(matches!(
                GeneralCraLm::new_with_rounds(config, weights.clone(), rounds),
                Err(Error::Config(_))
            ));
        }
    }

    #[test]
    fn feedback_gate_is_causal_batch_aligned_and_differentiable() {
        let model = make_round_model(2);
        let batch = batch(
            vec![2, 4],
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![true, true, true, true, true, true, true, false],
        );
        let with_receipt = Mask::new(
            vec![2, 4],
            vec![false, false, true, true, false, true, true, false],
        )
        .unwrap();
        let without_first_receipt = Mask::new(
            vec![2, 4],
            vec![false, false, false, false, false, true, true, false],
        )
        .unwrap();
        let forward = model
            .forward_low_memory_with_feedback_mask(&batch, &with_receipt)
            .unwrap();
        let gates = forward
            .value("core.rounds.0.feedback_writeback_gate")
            .unwrap();
        assert_eq!(gates.shape(), [5, 1, 1]);
        assert_eq!(gates.data(), &[0.0, 1.0, 1.0, 1.0, 1.0]);
        assert!(
            forward
                .value("core.rounds.1.feedback_writeback_gate")
                .is_some()
        );

        let all_visible = Mask::new(
            vec![2, 4],
            vec![true, true, true, true, true, true, true, false],
        )
        .unwrap();
        let all_visible_forward = model
            .forward_low_memory_with_feedback_mask(&batch, &all_visible)
            .unwrap();
        let legacy_forward = model.forward_low_memory(&batch).unwrap();
        assert_eq!(
            all_visible_forward.logits().data(),
            legacy_forward.logits().data()
        );

        let other = model
            .forward_low_memory_with_feedback_mask(&batch, &without_first_receipt)
            .unwrap();
        // A receipt marker at positions 2 and 3 cannot alter logits at 0 or 1.
        assert_eq!(
            &forward.logits().data()[..2 * model.config().vocab_size],
            &other.logits().data()[..2 * model.config().vocab_size]
        );

        let receipt_cotangent = Tensor::from_vec(
            forward.logits().shape().to_vec(),
            (0..forward.logits().numel())
                .map(|index| (index % 7) as f64 - 2.0)
                .collect(),
        )
        .unwrap();
        let receipt_gradients = forward.backward(&receipt_cotangent).unwrap();
        assert!(
            receipt_gradients.params()["core.write_gate.weight"]
                .iter()
                .any(|value| *value != 0.0)
        );

        let zero_receipt = Mask::new(vec![2, 4], vec![false; 8]).unwrap();
        let zero = model
            .forward_low_memory_with_feedback_mask(&batch, &zero_receipt)
            .unwrap();
        assert!(
            zero.value("core.rounds.0.feedback_writeback_gate")
                .unwrap()
                .data()
                .iter()
                .all(|value| *value == 0.0)
        );
        let cotangent = Tensor::from_vec(
            zero.logits().shape().to_vec(),
            vec![1.0; zero.logits().numel()],
        )
        .unwrap();
        let gradients = zero.backward(&cotangent).unwrap();
        assert!(
            gradients.params()["core.write_gate.weight"]
                .iter()
                .all(|value| *value == 0.0)
        );
    }

    #[test]
    fn receipt_mask_policy_replay_uses_the_same_writeback_path() {
        let model = make_round_model(2);
        let batch = batch(vec![1, 3], vec![0, 1, 2], vec![true; 3]);
        let evidence = Mask::new(vec![1, 3], vec![false, true, true]).unwrap();
        let forward = model
            .forward_low_memory_with_feedback_mask(&batch, &evidence)
            .unwrap();
        let allowed = vec![1, 2];
        let behavior_log_probability = masked_log_probability(
            &forward.logits().data()[model.config().vocab_size..2 * model.config().vocab_size],
            &allowed,
            2,
            1.0,
        )
        .unwrap();
        let episode = PolicyEpisode {
            token_ids: vec![0, 1, 2],
            sampled_tokens: vec![SampledToken {
                token_position: 2,
                allowed_token_ids: allowed,
                chosen_token_id: 2,
                temperature: 1.0,
                behavior_log_probability: Some(behavior_log_probability),
            }],
            advantage: 1.0,
            behavior_policy_fingerprint: policy_fingerprint(&model),
        };
        let mut trainer = Trainer::new(
            model,
            TrainConfig {
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
            },
        )
        .unwrap();
        let report = trainer
            .train_policy_gradient_batch_with_feedback_masks(
                &[episode.clone()],
                &[vec![false, true, true]],
                1e-3,
                PolicyGradientConfig::default(),
            )
            .unwrap();
        assert!(report.grad_norm > 0.0 && report.grad_norm.is_finite());
        assert_eq!(report.step, 1);

        let invalid = trainer.train_policy_gradient_batch_with_feedback_masks(
            &[episode],
            &[vec![false, true, false]],
            1e-3,
            PolicyGradientConfig::default(),
        );
        assert!(matches!(invalid, Err(Error::Value(_))));
        assert_eq!(trainer.step_count(), 1);
    }

    #[test]
    fn recurrent_rounds_preserve_causal_prefix_and_zero_padding() {
        let model = make_round_model(2);
        assert_eq!(model.round_count(), 2);
        let padded_a = batch(
            vec![1, 4],
            vec![0, 1, 2, i64::MAX],
            vec![true, true, true, false],
        );
        let padded_b = batch(
            vec![1, 4],
            vec![0, 1, 2, i64::MIN],
            vec![true, true, true, false],
        );
        let forward_a = model.forward_low_memory(&padded_a).unwrap();
        let forward_b = model.forward_low_memory(&padded_b).unwrap();
        assert_eq!(forward_a.logits().data(), forward_b.logits().data());
        assert!(
            forward_a.logits().data()[3 * model.config().vocab_size..]
                .iter()
                .all(|value| *value == 0.0)
        );
        for name in ["core.rounds.0.slot_state", "core.rounds.1.slot_state"] {
            let state = forward_a.value(name).unwrap();
            assert!(
                state.data()[3 * model.config().slots * model.config().width..]
                    .iter()
                    .all(|value| *value == 0.0)
            );
        }

        let prefix_a = batch(vec![1, 4], vec![0, 1, 2, 3], vec![true; 4]);
        let prefix_b = batch(vec![1, 4], vec![0, 1, 2, 6], vec![true; 4]);
        let logits_a = model.forward(&prefix_a).unwrap();
        let logits_b = model.forward(&prefix_b).unwrap();
        let vocab = model.config().vocab_size;
        assert_eq!(
            &logits_a.logits().data()[..3 * vocab],
            &logits_b.logits().data()[..3 * vocab]
        );
    }

    #[test]
    fn recurrent_low_memory_forward_and_cotangent_match_full_prefix() {
        let model = make_round_model(2);
        let batch = batch(vec![1, 3], vec![0, 1, 2], vec![true; 3]);
        let full = model.forward(&batch).unwrap();
        let low_memory = model.forward_low_memory(&batch).unwrap();
        assert_eq!(full.logits().data(), low_memory.logits().data());
        assert!(full.value("core.rounds.0.write_gate").is_some());
        assert!(full.value("core.rounds.1.write_gate").is_some());
        let cotangent = Tensor::from_vec(
            full.logits().shape().to_vec(),
            (0..full.logits().numel())
                .map(|index| (index as f64 - 3.0) / 13.0)
                .collect(),
        )
        .unwrap();
        let full_gradients = full.backward(&cotangent).unwrap();
        let low_memory_gradients = low_memory.backward(&cotangent).unwrap();
        assert!(
            full_gradients
                .node("core.rounds.0.write_gate")
                .is_some_and(|values| values.iter().any(|value| *value != 0.0))
        );
        assert!(
            full_gradients
                .param("core.write_gate.weight")
                .is_some_and(|values| values.iter().any(|value| *value != 0.0))
        );
        assert_eq!(full_gradients.params(), low_memory_gradients.params());
    }

    #[test]
    fn recurrent_rounds_train_through_the_low_memory_path() {
        let model = make_round_model(2);
        let before = model
            .weights()
            .tensor("core.write_delta.weight")
            .unwrap()
            .data()
            .to_vec();
        let mut trainer = Trainer::new(
            model,
            TrainConfig {
                lr: 0.001,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.01,
                max_grad_norm: 1.0,
            },
        )
        .unwrap();
        let batch = batch(vec![1, 3], vec![0, 1, 2], vec![true; 3]);
        let report = trainer.train_step_low_memory(&batch, 0.001).unwrap();
        assert_eq!(report.step, 1);
        assert_eq!(trainer.model().round_count(), 2);
        assert_ne!(
            before,
            trainer
                .model()
                .weights()
                .tensor("core.write_delta.weight")
                .unwrap()
                .data()
        );
    }

    #[test]
    fn public_policy_receipt_loss_updates_the_shared_write_gate() {
        let model = make_round_model(2);
        let before = model
            .weights()
            .tensor("core.write_gate.weight")
            .unwrap()
            .data()
            .to_vec();
        let prefix = TokenBatch::from_i64(vec![1, 2], vec![0, 1], None).unwrap();
        let forward = model.forward_low_memory(&prefix).unwrap();
        let logits = &forward.logits().data()[8..16];
        let behavior_log_probability = masked_log_probability(logits, &[2, 3], 2, 1.0).unwrap();
        drop(forward);
        let fingerprint = policy_fingerprint(&model);
        let mut trainer = Trainer::new(
            model,
            TrainConfig {
                lr: 0.001,
                beta1: 0.0,
                beta2: 0.0,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 10.0,
            },
        )
        .unwrap();
        let episode = PolicyEpisode {
            token_ids: vec![0, 1, 2],
            sampled_tokens: vec![SampledToken {
                token_position: 2,
                allowed_token_ids: vec![2, 3],
                chosen_token_id: 2,
                temperature: 1.0,
                behavior_log_probability: Some(behavior_log_probability),
            }],
            advantage: 1.0,
            behavior_policy_fingerprint: fingerprint,
        };
        let report = trainer
            .train_policy_gradient_batch(&[episode], 0.001, PolicyGradientConfig::default())
            .unwrap();
        assert!(report.grad_norm > 0.0);
        assert_eq!(trainer.model().round_count(), 2);
        assert_ne!(
            before,
            trainer
                .model()
                .weights()
                .tensor("core.write_gate.weight")
                .unwrap()
                .data()
        );
    }

    fn assert_parameter_leaves_share_model_storage(
        model: &GeneralCraLm,
        forward: &super::LmForward,
    ) {
        for (name, id) in &forward.params {
            let tape_value = forward.tape.value(*id).expect("parameter leaf exists");
            let model_value = model
                .weights()
                .tensor(name)
                .expect("model parameter exists");
            assert!(
                std::ptr::eq(tape_value, model_value),
                "forward copied parameter {name}"
            );
        }
    }

    #[test]
    fn forward_parameter_nodes_share_storage_and_preserve_clone_cow() {
        let mut model = make_model(5, 3, 1, 1, 4);
        let mut model_clone = model.clone();
        let input = batch(vec![1, 2], vec![1, 2], vec![true, true]);
        let forward = model.forward(&input).unwrap();
        let low_memory_forward = model.forward_low_memory(&input).unwrap();
        let training_forward = model.training_forward(&input, true).unwrap();

        for pass in [&forward, &low_memory_forward, &training_forward] {
            assert_parameter_leaves_share_model_storage(&model, pass);
            for (name, id) in &pass.params {
                let tape_value = pass.tape.value(*id).expect("parameter leaf exists");
                assert!(
                    std::ptr::eq(
                        tape_value,
                        model_clone
                            .weights()
                            .tensor(name)
                            .expect("cloned model parameter exists")
                    ),
                    "model clone did not preserve shared parameter {name}"
                );
            }
        }

        let name = "core.init_target.bias";
        let parameter_id = forward.params[name];
        let tape_value = forward.tape.value(parameter_id).unwrap();
        let initial = tape_value.data()[0];

        model.weights_mut().tensor_mut(name).unwrap().data_mut()[0] = initial + 0.25;
        assert!(std::ptr::eq(
            tape_value,
            model_clone.weights().tensor(name).unwrap()
        ));
        assert!(!std::ptr::eq(
            tape_value,
            model.weights().tensor(name).unwrap()
        ));
        assert_eq!(tape_value.data()[0].to_bits(), initial.to_bits());

        model_clone
            .weights_mut()
            .tensor_mut(name)
            .unwrap()
            .data_mut()[0] = initial + 0.5;
        assert!(!std::ptr::eq(
            tape_value,
            model_clone.weights().tensor(name).unwrap()
        ));
        assert_eq!(tape_value.data()[0].to_bits(), initial.to_bits());
    }

    #[test]
    fn backward_uses_forward_parameter_snapshot_after_model_mutation() {
        let mut model = make_model(5, 3, 1, 1, 4);
        let reference = model.clone();
        let input = batch(vec![1, 3], vec![1, 2, 3], vec![true, true, true]);
        let saved_forward = model.training_forward(&input, true).unwrap();
        let (_, _, expected) = reference
            .training_forward(&input, true)
            .unwrap()
            .training_loss_and_backward()
            .unwrap();
        model
            .weights_mut()
            .tensor_mut("core.init_target.bias")
            .unwrap()
            .data_mut()[0] += 0.5;
        model
            .weights_mut()
            .tensor_mut("lm_head.weight")
            .unwrap()
            .data_mut()[0] += 0.5;
        let (_, _, actual) = saved_forward.training_loss_and_backward().unwrap();
        assert_eq!(
            actual.keys().collect::<Vec<_>>(),
            expected.keys().collect::<Vec<_>>()
        );
        for (name, values) in actual {
            let expected_bits: Vec<_> = expected[&name].iter().map(|v| v.to_bits()).collect();
            let actual_bits: Vec<_> = values.iter().map(|v| v.to_bits()).collect();
            assert_eq!(actual_bits, expected_bits, "gradient changed for {name}");
        }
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
    fn continuous_one_hot_matches_discrete_logits_and_parameter_gradients() {
        let model = make_model(5, 3, 1, 2, 4);
        let tokens = batch(
            vec![2, 3],
            vec![1, 2, -91, 3, 4, -92],
            vec![true, true, false, true, true, false],
        );
        let mut one_hot = vec![0.0; 2 * 3 * 5];
        for flat in 0..tokens.ids.len() {
            if tokens.valid.data()[flat] {
                one_hot[flat * 5 + tokens.ids[flat] as usize] = 1.0;
            }
        }
        let features = Tensor::from_vec(vec![2, 3, 5], one_hot).unwrap();
        let discrete = model.forward_low_memory(&tokens).unwrap();
        let continuous = model
            .forward_continuous_low_memory(&tokens, &features)
            .unwrap();
        assert_eq!(continuous.logits(), discrete.logits());

        let cotangent = Tensor::from_vec(
            vec![2, 3, 5],
            (0..30).map(|index| index as f64 * 0.013 - 0.1).collect(),
        )
        .unwrap();
        let discrete_gradients = discrete.backward(&cotangent).unwrap();
        let continuous_gradients = continuous.backward(&cotangent).unwrap();
        assert!(discrete_gradients.input().is_empty());
        assert_eq!(continuous_gradients.input().len(), 2 * 3 * 5);
        for flat in [2, 5] {
            assert!(
                continuous_gradients.input()[flat * 5..(flat + 1) * 5]
                    .iter()
                    .all(|gradient| *gradient == 0.0)
            );
        }
        assert_eq!(
            continuous_gradients.params().keys().collect::<Vec<_>>(),
            discrete_gradients.params().keys().collect::<Vec<_>>()
        );
        for (name, expected) in discrete_gradients.params() {
            let actual = continuous_gradients.param(name).unwrap();
            assert_eq!(actual.len(), expected.len(), "parameter {name}");
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() <= 1e-12,
                    "parameter {name} gradient differs: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn continuous_target_position_is_causally_isolated_from_prefix_logits() {
        let model = make_model(5, 3, 1, 1, 4);
        // Each row ends with a target token. Row zero is shorter and is padded
        // after its target; row one's target is at the final full-sequence slot.
        let complete = batch(
            vec![2, 4],
            vec![0, 1, 2, -91, 3, 0, 1, 4],
            vec![true, true, true, false, true, true, true, true],
        );
        let mut values: Vec<f64> = (0..2 * 4 * 5)
            .map(|index| index as f64 * 0.017 - 0.2)
            .collect();
        // Use label-coded target rows to make any unintended future leakage
        // visible, and non-finite padding to verify the mask excludes it.
        values[2 * 5..3 * 5].fill(0.0);
        values[2 * 5 + 2] = 1.0;
        values[3 * 5..4 * 5].fill(f64::NAN);
        values[7 * 5..8 * 5].fill(0.0);
        values[7 * 5 + 4] = 1.0;
        let complete_features = Tensor::from_vec(vec![2, 4, 5], values.clone()).unwrap();
        let complete_forward = model
            .forward_continuous_low_memory(&complete, &complete_features)
            .unwrap();

        // Changing only the feature vectors at target positions must not
        // change the preceding decision rows (p - 1).
        values[2 * 5..3 * 5].copy_from_slice(&[0.3, -0.8, 1.7, 0.2, -0.4]);
        values[7 * 5..8 * 5].copy_from_slice(&[-1.1, 0.6, 0.9, -0.2, 1.4]);
        let changed_target_features = Tensor::from_vec(vec![2, 4, 5], values).unwrap();
        let changed_forward = model
            .forward_continuous_low_memory(&complete, &changed_target_features)
            .unwrap();

        // Inference contains only the feature prefix before each target. The
        // shorter batch has row-zero padding at the removed target position.
        let prefix = batch(
            vec![2, 3],
            vec![0, 1, -91, 3, 0, 1],
            vec![true, true, false, true, true, true],
        );
        let mut prefix_values = vec![0.0; 2 * 3 * 5];
        prefix_values[..2 * 5].copy_from_slice(&complete_features.data()[..2 * 5]);
        prefix_values[3 * 5..6 * 5].copy_from_slice(&complete_features.data()[4 * 5..7 * 5]);
        prefix_values[2 * 5..3 * 5].fill(f64::NAN);
        let prefix_features = Tensor::from_vec(vec![2, 3, 5], prefix_values).unwrap();
        let prefix_forward = model
            .forward_continuous_low_memory(&prefix, &prefix_features)
            .unwrap();

        for (row, decision_position) in [(0, 1), (1, 2)] {
            let offset = (row * 4 + decision_position) * 5;
            let prefix_offset = (row * 3 + decision_position) * 5;
            for class_id in 0..5 {
                let expected = complete_forward.logits().data()[offset + class_id];
                assert!(
                    (expected - changed_forward.logits().data()[offset + class_id]).abs() < 1e-12,
                    "target feature changed row {row}, decision position {decision_position}, class {class_id}"
                );
                assert!(
                    (expected - prefix_forward.logits().data()[prefix_offset + class_id]).abs()
                        < 1e-12,
                    "complete transcript differs from inference prefix at row {row}, decision position {decision_position}, class {class_id}"
                );
            }
        }
        assert!(
            complete_forward.logits().data()[3 * 5..4 * 5]
                .iter()
                .all(|value| *value == 0.0)
        );
        assert!(
            prefix_forward.logits().data()[2 * 5..3 * 5]
                .iter()
                .all(|value| *value == 0.0)
        );
    }

    #[test]
    fn continuous_inputs_ignore_non_finite_padding_and_reject_non_finite_valid_rows() {
        let model = make_model(5, 3, 1, 1, 4);
        let tokens = batch(vec![1, 3], vec![1, 2, -999], vec![true, true, false]);
        let mut data: Vec<f64> = (0..15).map(|index| index as f64 * 0.03 - 0.1).collect();
        data[10] = f64::NAN;
        data[11] = f64::INFINITY;
        data[12] = f64::NEG_INFINITY;
        data[13] = f64::NAN;
        data[14] = f64::INFINITY;
        let features = Tensor::from_vec(vec![1, 3, 5], data.clone()).unwrap();
        let forward = model
            .forward_continuous_low_memory(&tokens, &features)
            .unwrap();
        assert!(
            forward.logits().data()[10..15]
                .iter()
                .all(|logit| *logit == 0.0)
        );
        let mut cotangent = vec![0.2; 15];
        cotangent[10..15].fill(f64::NAN);
        let gradients = forward
            .backward(&Tensor::from_vec(vec![1, 3, 5], cotangent).unwrap())
            .unwrap();
        assert!(
            gradients.input()[10..15]
                .iter()
                .all(|gradient| *gradient == 0.0)
        );

        data[0] = f64::NAN;
        let invalid = Tensor::from_vec(vec![1, 3, 5], data).unwrap();
        assert_eq!(
            model
                .forward_continuous_low_memory(&tokens, &invalid)
                .unwrap_err(),
            Error::Value("valid continuous features must contain only finite values".to_owned())
        );
    }

    #[test]
    fn continuous_input_gradient_matches_finite_difference() {
        let model = make_model(5, 3, 1, 2, 4);
        let tokens = batch(vec![1, 2], vec![1, 2], vec![true, true]);
        let mut data: Vec<f64> = (0..10).map(|index| index as f64 * 0.07 - 0.2).collect();
        let cotangent = Tensor::from_vec(
            vec![1, 2, 5],
            (0..10).map(|index| index as f64 * 0.03 - 0.12).collect(),
        )
        .unwrap();
        let analytic = model
            .forward_continuous_low_memory(
                &tokens,
                &Tensor::from_vec(vec![1, 2, 5], data.clone()).unwrap(),
            )
            .unwrap()
            .backward(&cotangent)
            .unwrap()
            .input()[0];

        let objective = |values: &[f64]| {
            let logits = model
                .forward_continuous_low_memory(
                    &tokens,
                    &Tensor::from_vec(vec![1, 2, 5], values.to_vec()).unwrap(),
                )
                .unwrap();
            logits
                .logits()
                .data()
                .iter()
                .zip(cotangent.data())
                .map(|(logit, cotangent)| logit * cotangent)
                .sum::<f64>()
        };
        let epsilon = 1e-6;
        data[0] += epsilon;
        let plus = objective(&data);
        data[0] -= 2.0 * epsilon;
        let minus = objective(&data);
        let numeric = (plus - minus) / (2.0 * epsilon);
        assert!(
            (analytic - numeric).abs() < 2e-6,
            "continuous input gradient differs: analytic={analytic}, numeric={numeric}"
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
        assert_eq!(
            model.training_forward(&invalid, false).unwrap_err(),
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
    fn chunked_training_checks_unscored_valid_logits_and_skips_padding() {
        let mut tape = Tape::new();
        let hidden = tape
            .leaf("hidden", &Check::None, vec![1, 2, 1], vec![1.0, f64::MAX])
            .unwrap();
        let weight = Tensor::from_vec(vec![1, 1], vec![2.0]).unwrap();
        let bias = Tensor::from_vec(vec![1], vec![0.0]).unwrap();
        let supervised = batch(vec![1, 2], vec![0, 0], vec![true, true]);
        assert_eq!(
            super::training_head_loss_and_gradients(
                &tape,
                &supervised,
                hidden,
                &[0, 1],
                8,
                &weight,
                &bias,
            )
            .unwrap_err(),
            Error::NonFinite("non-finite valid language-model logits".to_owned()),
            "the final valid row has no target but its logits still need checking"
        );

        let mut tape = Tape::new();
        let hidden = tape
            .leaf("hidden", &Check::None, vec![1, 2, 1], vec![1.0, f64::NAN])
            .unwrap();
        let padded = batch(vec![1, 2], vec![0, -7], vec![true, false]);
        assert_eq!(
            super::training_head_loss_and_gradients(
                &tape,
                &padded,
                hidden,
                &[0],
                8,
                &weight,
                &bias,
            )
            .unwrap_err(),
            Error::Value(PAIR_MESSAGE.to_owned()),
            "padding hidden values and token IDs must not enter the output head"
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

    #[test]
    fn training_backward_matches_diagnostic_gradients_without_retaining_nodes() {
        let model = make_model(9, 4, 2, 2, 5);
        let batches = [
            batch(vec![1, 5], vec![1, 2, 3, 4, 5], vec![true; 5]),
            batch(
                vec![2, 5],
                vec![1, 2, -1, 3, 4, 8, 7, 6, 5, 4],
                vec![true, true, false, true, true, true, true, true, true, true],
            ),
        ];
        for batch in &batches {
            for low_memory in [false, true] {
                let forward = || {
                    if low_memory {
                        model.forward_low_memory(batch)
                    } else {
                        model.forward(batch)
                    }
                };
                let (expected_loss, expected) = forward().unwrap().loss_and_backward().unwrap();
                let (dense_mean, dense_supervised, dense_params) =
                    forward().unwrap().training_loss_and_backward().unwrap();
                assert_eq!(dense_mean.to_bits(), expected_loss.mean.to_bits());
                assert_eq!(dense_supervised, expected_loss.supervised);
                for (name, values) in &dense_params {
                    assert_eq!(
                        values
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .param(name)
                            .unwrap()
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        "dense training path {name}"
                    );
                }

                let mut compact = model.training_forward(batch, low_memory).unwrap();
                compact.training.as_mut().unwrap().max_logits_bytes =
                    model.config().vocab_size * std::mem::size_of::<f64>() * 2;
                let (mean, supervised, params) = compact.training_loss_and_backward().unwrap();
                forward().unwrap().training_loss_and_backward().unwrap();
                assert_eq!(mean.to_bits(), expected_loss.mean.to_bits());
                assert_eq!(supervised, expected_loss.supervised);
                assert_eq!(params.len(), expected.params().len());
                for (name, values) in &params {
                    let original = expected.param(name).unwrap();
                    assert_eq!(values.len(), original.len(), "{name}");
                    for (&actual, &reference) in values.iter().zip(original) {
                        assert_eq!(actual.to_bits(), reference.to_bits(), "{name}");
                    }
                }
            }
        }
    }

    #[test]
    fn head_chunk_rows_bounds_both_input_and_vocab_widths() {
        let bytes = 8 * 10;
        assert_eq!(super::training_head_chunk_rows(100, 2, 5, bytes), 2);
        assert_eq!(super::training_head_chunk_rows(100, 5, 2, bytes), 2);
        assert_eq!(super::training_head_chunk_rows(1, 5, 2, bytes), 1);
        assert_eq!(super::training_head_chunk_rows(0, 5, 2, bytes), 1);
        assert_eq!(super::training_head_chunk_rows(100, 100, 2, bytes), 1);
    }

    #[test]
    fn parallel_training_head_vjp_preserves_scalar_order_across_chunks() {
        let (width, vocab) = (3, 5);
        let input = vec![
            -0.0, 0.5, -1.25, 2.0, -0.0, 0.75, -0.5, 1.5, 0.0, 0.25, -2.0, 3.0,
        ];
        let weight = vec![
            0.5, -0.0, 1.0, -1.5, 0.25, 2.0, 0.0, -0.75, 1.25, 0.5, -2.0, 1.0, 0.25, -0.5, 1.75,
        ];
        let delta = vec![
            0.125,
            -0.25,
            -0.0,
            0.5,
            0.75,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            -0.5,
            0.25,
            0.125,
            -0.0,
            0.75,
            0.25,
            -0.75,
            0.5,
            -0.125,
            1.0,
        ];
        // Local row 1 is a masked/unsupervised row; row 3 represents a valid
        // sequence-ending row with no next-token target in its own sequence.
        let supervised_rows = [0, 2];
        let chunk_valid_rows = [1, 3, 5, 7];
        let initial_hidden = vec![0.0; 9 * width];
        let initial_weight: Vec<f64> = (0..vocab * width)
            .map(|index| 0.375 + index as f64 * 0.03125)
            .collect();
        let initial_bias: Vec<f64> = (0..vocab)
            .map(|index| -0.625 + index as f64 * 0.125)
            .collect();

        // This is the original scalar accumulation order: valid rows first,
        // then vocabulary outputs, then input dimensions.
        let mut expected_hidden = initial_hidden.clone();
        let mut expected_weight = initial_weight.clone();
        let mut expected_bias = initial_bias.clone();
        for &row in &supervised_rows {
            let row_input = &input[row * width..(row + 1) * width];
            let flat = chunk_valid_rows[row] as usize;
            for out in 0..vocab {
                let gradient = delta[row * vocab + out];
                expected_bias[out] += gradient;
                for inner in 0..width {
                    expected_weight[out * width + inner] += gradient * row_input[inner];
                    expected_hidden[flat * width + inner] += gradient * weight[out * width + inner];
                }
            }
        }

        for workers in [1, 4] {
            let (mut actual_hidden, mut actual_weight, mut actual_bias) = (
                initial_hidden.clone(),
                initial_weight.clone(),
                initial_bias.clone(),
            );
            super::accumulate_cpu_training_head_gradients(
                &input,
                &weight,
                &delta,
                &supervised_rows,
                &chunk_valid_rows,
                width,
                vocab,
                workers,
                &mut actual_hidden,
                &mut actual_weight,
                &mut actual_bias,
            );
            assert_eq!(
                actual_hidden
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected_hidden
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "hidden gradients with {workers} workers"
            );
            assert_eq!(
                actual_weight
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected_weight
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "weight gradients with {workers} workers"
            );
            assert_eq!(
                actual_bias
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected_bias
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "bias gradients with {workers} workers"
            );
        }

        // Two successive row chunks must continue from the existing f64
        // parameter gradients without changing their per-parameter sum order.
        let (mut chunk_hidden, mut chunk_weight, mut chunk_bias) =
            (initial_hidden, initial_weight, initial_bias);
        super::accumulate_cpu_training_head_gradients(
            &input[..2 * width],
            &weight,
            &delta[..2 * vocab],
            &[0],
            &chunk_valid_rows[..2],
            width,
            vocab,
            4,
            &mut chunk_hidden,
            &mut chunk_weight,
            &mut chunk_bias,
        );
        super::accumulate_cpu_training_head_gradients(
            &input[2 * width..],
            &weight,
            &delta[2 * vocab..],
            &[0],
            &chunk_valid_rows[2..],
            width,
            vocab,
            4,
            &mut chunk_hidden,
            &mut chunk_weight,
            &mut chunk_bias,
        );
        assert_eq!(
            chunk_hidden
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected_hidden
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            chunk_weight
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected_weight
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            chunk_bias
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected_bias
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn generated_last_valid_logits_match_dense_head_across_chunks_and_padding() {
        let model = make_model(7, 3, 2, 2, 5);
        let data = batch(
            vec![1, 5],
            vec![1, 2, -9, 3, 4],
            vec![true, true, false, true, true],
        );
        let dense = model.forward(&data).unwrap();
        let expected = &dense.logits().data()[4 * 7..5 * 7];
        let mut compact = model.training_forward(&data, true).unwrap();
        // Force two valid rows per chunk so this checks the boundary between
        // rows 1 and 3 while ignoring the padded row 2.
        compact.training.as_mut().unwrap().max_logits_bytes =
            2 * model.config().vocab_size * std::mem::size_of::<f64>();
        let actual = compact.last_valid_logits().unwrap();
        assert_eq!(actual.len(), model.config().vocab_size);
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn chunked_next_token_loss_matches_dense_across_chunks_and_padding_gaps() {
        let model = make_model(7, 3, 2, 2, 5);
        let data = batch(
            vec![2, 5],
            vec![1, 2, 9, 3, 4, 6, 5, 4, 3, 2],
            vec![
                true, true, false, true, true, true, true, true, false, false,
            ],
        );
        let dense_loss = model.forward(&data).unwrap().next_token_loss().unwrap();

        let mut compact = model.training_forward(&data, true).unwrap();
        compact.training.as_mut().unwrap().max_logits_bytes = 7 * std::mem::size_of::<f64>();
        let (chunked_mean, chunked_supervised) = compact.chunked_next_token_loss().unwrap();
        assert_eq!(chunked_supervised, dense_loss.supervised);
        assert_eq!(chunked_mean.to_bits(), dense_loss.mean.to_bits());
    }

    #[test]
    fn chunked_loss_rejects_non_finite_valid_logits_even_on_unsupervised_last_row() {
        let mut tape = Tape::new();
        let hidden = tape
            .leaf(
                "hidden",
                &Check::None,
                vec![1, 3, 1],
                vec![0.0, 1.0, f64::MAX],
            )
            .unwrap();
        let data = batch(vec![1, 3], vec![0, 1, 0], vec![true, true, true]);
        let head_weight = Tensor::from_vec(vec![2, 1], vec![2.0, 2.0]).unwrap();
        let head_bias = Tensor::from_vec(vec![2], vec![0.0, 0.0]).unwrap();
        let result = super::chunked_next_token_nll(
            &tape,
            &data,
            hidden,
            &[0, 1, 2],
            std::mem::size_of::<f64>(),
            &head_weight,
            &head_bias,
        );
        assert_eq!(
            result.unwrap_err(),
            Error::NonFinite("non-finite valid language-model logits".to_owned())
        );
    }

    #[test]
    fn chunked_loss_preserves_empty_adjacent_target_error() {
        let mut tape = Tape::new();
        let hidden = tape
            .leaf("hidden", &Check::None, vec![1, 3, 1], vec![0.0; 3])
            .unwrap();
        let data = batch(vec![1, 3], vec![0, 1, 2], vec![true, false, true]);
        let head_weight = Tensor::from_vec(vec![3, 1], vec![0.1, 0.2, 0.3]).unwrap();
        let head_bias = Tensor::from_vec(vec![3], vec![0.0; 3]).unwrap();
        let result = super::chunked_next_token_nll(
            &tape,
            &data,
            hidden,
            &[0, 2],
            std::mem::size_of::<f64>(),
            &head_weight,
            &head_bias,
        );
        assert_eq!(result.unwrap_err(), Error::Value(PAIR_MESSAGE.to_owned()));
    }

    #[test]
    fn generated_last_logits_still_reject_non_finite_earlier_valid_rows() {
        let mut tape = Tape::new();
        let hidden = tape
            .leaf(
                "hidden",
                &Check::None,
                vec![1, 3, 1],
                vec![f64::MAX, 0.0, 1.0],
            )
            .unwrap();
        let data = batch(vec![1, 3], vec![0, 0, 0], vec![true; 3]);
        let weight = Tensor::from_vec(vec![1, 1], vec![2.0]).unwrap();
        let bias = Tensor::from_vec(vec![1], vec![0.0]).unwrap();
        // The requested final row would be finite, but all valid positions
        // retain the same finite-logit validation as the dense forward path.
        assert_eq!(
            super::project_valid_rows_chunked(
                &tape,
                &data,
                hidden,
                &[0, 1, 2],
                8,
                2,
                &weight,
                &bias,
            )
            .unwrap_err(),
            Error::NonFinite("non-finite valid language-model logits".to_owned())
        );
    }

    #[test]
    fn owned_parameter_materialization_preserves_aliased_names() {
        let mut tape = Tape::new();
        let id = tape
            .leaf("shared", &Check::Full, vec![2], vec![1.0, 2.0])
            .unwrap();
        let names = [("a".to_owned(), id), ("b".to_owned(), id)]
            .into_iter()
            .collect();
        let result =
            super::materialize_params_owned(&tape, &names, vec![Some(vec![3.0, 4.0])]).unwrap();
        assert_eq!(result["a"], vec![3.0, 4.0]);
        assert_eq!(result["b"], vec![3.0, 4.0]);
        assert!(
            super::materialize_params_owned(&tape, &names, vec![Some(vec![f64::NAN, 0.0])])
                .is_err()
        );
    }

    #[test]
    fn training_backward_keeps_zero_seed_semantics() {
        let model = make_model(1, 2, 1, 1, 3);
        let data = batch(vec![1, 3], vec![0, 0, 0], vec![true; 3]);
        let (loss, expected) = model.forward(&data).unwrap().loss_and_backward().unwrap();
        let (mean, count, actual) = model
            .training_forward(&data, false)
            .unwrap()
            .training_loss_and_backward()
            .unwrap();
        assert_eq!(mean.to_bits(), loss.mean.to_bits());
        assert_eq!(count, loss.supervised);
        for (name, values) in &actual {
            let expected = expected.param(name).unwrap();
            assert_eq!(
                values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{name}"
            );
        }
    }

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    #[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
    fn cuda_chunked_training_head_session_matches_dense_cuda_gradients_with_fp32_tolerance() {
        let cuda = crate::gpu::CudaBackend::open_with_cache_config(
            0,
            512 << 20,
            crate::gpu::CudaWeightCacheConfig {
                max_device_bytes: 0,
                max_host_bytes: 0,
            },
        )
        .unwrap();
        let model = make_model(12, 4, 1, 2, 5);
        let data = batch(
            vec![2, 5],
            vec![1, 2, 3, 4, 5, 3, 4, 5, 0, 0],
            vec![true, true, true, true, true, true, true, true, false, false],
        );
        let (expected_loss, expected) = model
            .forward_cuda(&data, &cuda)
            .unwrap()
            .loss_and_backward()
            .unwrap();
        let mut compact = model.training_forward_cuda(&data, &cuda, false).unwrap();
        compact.training.as_mut().unwrap().max_logits_bytes =
            model.config().vocab_size * std::mem::size_of::<f64>() * 2;
        // A zero head-cache limit forces the large multi-chunk head session;
        // its dW reduction stays in FP32 across chunks, so compare with a
        // floating tolerance instead of expecting host-f64 chunk summation.
        let (actual_loss, supervised, actual) = compact.training_loss_and_backward().unwrap();
        assert_eq!(supervised, expected_loss.supervised);
        assert!(
            (actual_loss - expected_loss.mean).abs() <= 2e-4 * (1.0 + expected_loss.mean.abs())
        );
        for (name, values) in &actual {
            let reference = expected.param(name).unwrap();
            assert_eq!(values.len(), reference.len(), "{name}");
            for (index, (&value, &expected)) in values.iter().zip(reference).enumerate() {
                assert!(
                    (value - expected).abs() <= 2e-4 * (1.0 + expected.abs()),
                    "{name}[{index}]: {value} vs {expected}"
                );
            }
        }
    }

    #[cfg(all(feature = "cuda", unix))]
    #[test]
    #[ignore = "requires CUDA-capable 64-bit Linux with libcuda and cuBLAS"]
    fn cuda_generated_last_logits_match_dense_cuda_with_fp32_tolerance() {
        let cuda = crate::gpu::CudaBackend::open(0, 512 << 20).unwrap();
        let model = make_model(12, 4, 1, 2, 5);
        let data = batch(
            vec![2, 5],
            vec![1, 2, 3, 4, 5, 3, 4, 5, 0, 0],
            vec![true, true, true, true, true, true, true, true, false, false],
        );
        let dense = model.forward_cuda(&data, &cuda).unwrap();
        let final_flat = 7;
        let expected = &dense.logits().data()
            [final_flat * model.config().vocab_size..(final_flat + 1) * model.config().vocab_size];
        let mut compact = model.training_forward_cuda(&data, &cuda, true).unwrap();
        compact.training.as_mut().unwrap().max_logits_bytes =
            2 * model.config().vocab_size * std::mem::size_of::<f64>();
        let actual = compact.last_valid_logits().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (index, (&value, &reference)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (value - reference).abs() <= 2e-4 * (1.0 + reference.abs()),
                "last logits[{index}]: {value} vs {reference}"
            );
        }
        let best = |scores: &[f64]| {
            let mut best = 0;
            for index in 1..scores.len() {
                if scores[index] > scores[best] {
                    best = index;
                }
            }
            best
        };
        assert_eq!(best(&actual), best(expected));
    }
}

pub mod relation;

pub mod port_cell;
#[cfg(feature="anchor")]
pub mod reference_projection;
