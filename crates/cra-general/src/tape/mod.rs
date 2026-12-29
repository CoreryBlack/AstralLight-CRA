//! Tensor-level reverse-mode tape.
//!
//! A [`Tape`] records every forward node in creation order. Each node stores a
//! label, a dense [`Tensor`] value, and an internal [`Vjp`] describing how to
//! map the node's adjoint to its parents. [`Tape::backward`] walks nodes in
//! reverse creation order and accumulates adjoints into parent slots; it never
//! re-runs the forward pass, so a single forward implementation defines both
//! directions.
//!
//! # Check policy
//!
//! [`Tape::push`] takes a [`Check`]:
//!
//! * [`Check::Full`] rejects a non-finite value with
//!   [`Error::NonFinite(label)`](crate::error::Error::NonFinite), matching the
//!   reference `_check_finite` calls.
//! * [`Check::None`] skips the check. It is reserved for values that are
//!   validated separately: core parameter leaves (checked as
//!   `NonFiniteParam` before the tape is built) and the LM embedding/head
//!   nodes, whose padding-only values may legally be non-finite.
//!
//! Backward propagation does **not** inspect node values. It prunes zero
//! adjoints, allocates a parent adjoint lazily on its first non-zero
//! contribution, and returns one `Option<Vec<f64>>` per node so callers can
//! materialize dense zeros for untouched nodes.
//!
//! # Scope
//!
//! The full operator surface is implemented ahead of its `core`/`lm`
//! consumers, so the internal graph API is allowed to be currently unused.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::OnceLock;

use crate::error::{Error, Result};
use crate::tensor::Tensor;

pub(crate) mod ops_elementwise;
pub(crate) mod ops_endpoint;
pub(crate) mod ops_index;
pub(crate) mod ops_layernorm;
pub(crate) mod ops_linear;
pub(crate) mod ops_pair;
pub(crate) mod ops_position_cuda;
pub(crate) mod ops_selected_endpoint;

/// Opaque identifier of a node inside one [`Tape`].
///
/// Node identifiers are dense indices in creation order. Parents always have
/// a smaller identifier than their children, which is what makes the reverse
/// sweep a valid topological order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(usize);

impl NodeId {
    /// Dense node index, suitable for indexing the result of
    /// [`Tape::backward`].
    pub fn index(self) -> usize {
        self.0
    }
}

/// Forward-value check performed by [`Tape::push`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    /// Reject non-finite values with `NonFinite(label)`.
    Full,
    /// Skip the check; the caller validates this value separately.
    None,
}

/// One reverse-mode rule.
///
/// Variants hold only data that cannot be recovered from the parent node
/// shapes and values already stored on the tape.
#[derive(Debug)]
pub(crate) enum Vjp {
    /// Graph input; no parents.
    Leaf,
    /// Constant; no parents.
    Const,
    Add {
        a: NodeId,
        b: NodeId,
    },
    Scale {
        x: NodeId,
        k: f64,
    },
    Affine {
        x: NodeId,
        k: f64,
        b: f64,
    },
    Mul {
        a: NodeId,
        b: NodeId,
    },
    BroadcastAdd {
        a: NodeId,
        b: NodeId,
    },
    BroadcastMul {
        a: NodeId,
        b: NodeId,
    },
    BroadcastTo {
        x: NodeId,
    },
    Tanh {
        x: NodeId,
    },
    Sigmoid {
        x: NodeId,
    },
    Gelu {
        x: NodeId,
    },
    Pointwise {
        x: NodeId,
        derivative: Vec<f64>,
    },
    LayerNorm {
        input: NodeId,
        scale: NodeId,
        bias: NodeId,
        normalized: Vec<f64>,
        inverse_std: Vec<f64>,
        width: usize,
    },
    ConcatLast {
        a: NodeId,
        b: NodeId,
    },
    Softmax {
        x: NodeId,
    },
    MaskedSoftmax {
        x: NodeId,
        mask: Vec<bool>,
        cols: usize,
    },
    Reshape {
        x: NodeId,
        in_shape: Vec<usize>,
    },
    Permute {
        x: NodeId,
        perm: Vec<usize>,
    },
    GatherRows {
        x: NodeId,
        idx: Vec<u32>,
    },
    ScatterAddRows {
        x: NodeId,
        idx: Vec<u32>,
        num_rows: usize,
    },
    GatherLast {
        x: NodeId,
        idx: Vec<u32>,
        n: usize,
        k: usize,
    },
    SumAxis {
        x: NodeId,
        axis: usize,
    },
    MatMul {
        a: NodeId,
        b: NodeId,
    },
    OuterAddMasked {
        left: NodeId,
        right: NodeId,
        mask: Vec<bool>,
    },
    /// Gather valid additive pair scores directly from endpoint vectors.
    SelectedPairSums {
        left: NodeId,
        right: NodeId,
        indices: Vec<u32>,
        valid: Vec<bool>,
        side: usize,
    },
    Mix(crate::multimodal::mix::Saved),
    PatchPool(crate::multimodal::patch::Saved),
    Workspace(crate::multimodal::workspace::Saved),
    /// Causal masked softmax over position scores followed by a weighted
    /// content read, evaluated one query row at a time.
    PositionAttention {
        query: NodeId,
        address: NodeId,
        content: NodeId,
        valid: Vec<bool>,
        causal: bool,
    },
    /// Chunked CUDA FP32 position read with host-side f64 score/softmax.
    #[cfg(all(feature = "cuda", unix))]
    PositionAttentionCudaChunked {
        query: NodeId,
        address: NodeId,
        content: NodeId,
        valid: Vec<bool>,
        causal: bool,
        target_chunk_rows: usize,
    },
    /// Fused edge-only endpoint score grid for ordered pair proposals.
    EndpointScores {
        query: NodeId,
        address: NodeId,
        valid: Vec<bool>,
        causal: bool,
    },
    /// Recompute only selected ordered-pair sums from query and role addresses.
    SelectedEndpointPairSums {
        query: NodeId,
        left_address: NodeId,
        right_address: NodeId,
        valid: Vec<bool>,
        causal: bool,
        indices: Vec<u32>,
        selected_valid: Vec<bool>,
        side: usize,
    },
    Linear {
        input: NodeId,
        weight: NodeId,
        bias: Option<NodeId>,
    },
}

impl Vjp {
    fn backward(
        &self,
        tape: &Tape,
        node_shape: &[usize],
        delta: &[f64],
        grads: &mut [Option<Vec<f64>>],
    ) -> Result<()> {
        match self {
            Self::Leaf | Self::Const => Ok(()),
            Self::Mix(saved) => saved.backward(tape, delta, grads),
            Self::PatchPool(saved) => saved.backward(tape, delta, grads),
            Self::Workspace(saved) => saved.backward(tape, delta, grads),
            Self::Add { a, b } => ops_elementwise::vjp_add(tape, delta, *a, *b, grads),
            Self::Scale { x, k } => ops_elementwise::vjp_scale(tape, delta, *x, *k, grads),
            Self::Affine { x, k, .. } => ops_elementwise::vjp_scale(tape, delta, *x, *k, grads),
            Self::Mul { a, b } => ops_elementwise::vjp_mul(tape, delta, *a, *b, grads),
            Self::BroadcastAdd { a, b } => {
                ops_elementwise::vjp_broadcast_add(tape, node_shape, delta, *a, *b, grads)
            }
            Self::BroadcastMul { a, b } => {
                ops_elementwise::vjp_broadcast_mul(tape, node_shape, delta, *a, *b, grads)
            }
            Self::BroadcastTo { x } => {
                ops_elementwise::vjp_broadcast_to(tape, node_shape, delta, *x, grads)
            }
            Self::Tanh { x } => ops_elementwise::vjp_tanh(tape, delta, *x, grads),
            Self::Sigmoid { x } => ops_elementwise::vjp_sigmoid(tape, delta, *x, grads),
            Self::Gelu { x } => ops_elementwise::vjp_gelu(tape, delta, *x, grads),
            Self::Pointwise { x, derivative } => {
                let dx = delta
                    .iter()
                    .zip(derivative)
                    .map(|(g, d)| g * d)
                    .collect::<Vec<_>>();
                accumulate(grads, *x, &dx);
                Ok(())
            }
            Self::LayerNorm {
                input,
                scale,
                bias,
                normalized,
                inverse_std,
                width,
            } => ops_layernorm::vjp_layer_norm(
                tape,
                delta,
                *input,
                *scale,
                *bias,
                normalized,
                inverse_std,
                *width,
                grads,
            ),
            Self::ConcatLast { a, b } => {
                ops_elementwise::vjp_concat_last(tape, delta, *a, *b, grads)
            }
            Self::Softmax { x } => ops_elementwise::vjp_softmax(tape, delta, *x, grads),
            Self::MaskedSoftmax { x, mask, cols } => {
                ops_elementwise::vjp_masked_softmax(tape, delta, *x, mask, *cols, grads)
            }
            Self::Reshape { x, in_shape } => {
                ops_index::vjp_reshape(tape, delta, *x, in_shape, grads)
            }
            Self::Permute { x, perm } => ops_index::vjp_permute(tape, delta, *x, perm, grads),
            Self::GatherRows { x, idx } => ops_index::vjp_gather_rows(tape, delta, *x, idx, grads),
            Self::ScatterAddRows { x, idx, num_rows } => {
                ops_index::vjp_scatter_add_rows(tape, delta, *x, idx, *num_rows, grads)
            }
            Self::GatherLast { x, idx, n, k } => {
                ops_index::vjp_gather_last(tape, delta, *x, idx, *n, *k, grads)
            }
            Self::SumAxis { x, axis } => ops_index::vjp_sum_axis(tape, delta, *x, *axis, grads),
            Self::MatMul { a, b } => ops_pair::vjp_matmul(tape, delta, *a, *b, grads),
            Self::OuterAddMasked { left, right, mask } => {
                ops_pair::vjp_outer_add_masked(tape, delta, *left, *right, mask, grads)
            }
            Self::SelectedPairSums {
                left,
                right,
                indices,
                valid,
                side,
            } => ops_pair::vjp_selected_pair_sums(
                tape, delta, *left, *right, indices, valid, *side, grads,
            ),
            Self::PositionAttention {
                query,
                address,
                content,
                valid,
                causal,
            } => ops_pair::vjp_position_attention(
                tape, delta, *query, *address, *content, valid, *causal, grads,
            ),
            #[cfg(all(feature = "cuda", unix))]
            Self::PositionAttentionCudaChunked {
                query,
                address,
                content,
                valid,
                causal,
                target_chunk_rows,
            } => ops_position_cuda::vjp_position_attention_cuda_chunked(
                tape,
                delta,
                *query,
                *address,
                *content,
                valid,
                *causal,
                *target_chunk_rows,
                grads,
            ),
            Self::EndpointScores {
                query,
                address,
                valid,
                causal,
            } => ops_endpoint::vjp_endpoint_scores(
                tape, delta, *query, *address, valid, *causal, grads,
            ),
            Self::SelectedEndpointPairSums {
                query,
                left_address,
                right_address,
                valid,
                causal,
                indices,
                selected_valid,
                side,
            } => ops_selected_endpoint::vjp_selected_endpoint_pair_sums(
                tape,
                delta,
                *query,
                *left_address,
                *right_address,
                valid,
                *causal,
                indices,
                selected_valid,
                *side,
                grads,
            ),
            Self::Linear {
                input,
                weight,
                bias,
            } => ops_linear::vjp_linear(tape, delta, *input, *weight, *bias, grads),
        }
    }
}

/// One recorded forward node.
#[derive(Debug)]
struct Node {
    label: String,
    value: NodeValue,
    vjp: Vjp,
}

/// Tensor values may be owned by this graph or shared read-only with a
/// persistent model parameter store.
#[derive(Debug)]
enum NodeValue {
    Owned(Tensor),
    Shared(Arc<Tensor>),
}

impl NodeValue {
    fn tensor(&self) -> &Tensor {
        match self {
            Self::Owned(value) => value,
            Self::Shared(value) => value,
        }
    }
}

/// Reverse-mode tape of dense row-major tensors.
#[derive(Debug, Default)]
pub struct Tape {
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    pub(crate) accelerate: bool,
    nodes: Vec<Node>,
    names: BTreeMap<String, NodeId>,
    #[cfg(all(feature = "cuda", unix))]
    pub(crate) cuda: Option<crate::gpu::CudaBackend>,
}

impl Tape {
    /// Create an empty tape.
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(all(feature = "cuda", unix))]
    pub(crate) fn with_cuda(cuda: crate::gpu::CudaBackend) -> Self {
        Self {
            cuda: Some(cuda),
            ..Self::default()
        }
    }

    /// Number of recorded nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the tape has no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Record a node and return its identifier.
    ///
    /// This is the only graph-construction entry point; every operator routes
    /// through it. The value length must match `shape`, and [`Check::Full`]
    /// rejects non-finite values.
    pub(crate) fn push(
        &mut self,
        label: &str,
        check: &Check,
        shape: Vec<usize>,
        value: Vec<f64>,
        vjp: Vjp,
    ) -> Result<NodeId> {
        let tensor = Tensor::from_vec(shape, value)?;
        self.push_tensor(label, check, tensor, vjp)
    }

    /// Record a tensor value that already owns a valid shape and storage.
    fn push_tensor(
        &mut self,
        label: &str,
        check: &Check,
        tensor: Tensor,
        vjp: Vjp,
    ) -> Result<NodeId> {
        if matches!(check, Check::Full) && !tensor.is_finite() {
            return Err(Error::NonFinite(label.to_owned()));
        }
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            label: label.to_owned(),
            value: NodeValue::Owned(tensor),
            vjp,
        });
        Ok(id)
    }

    /// Record a contiguous reshape alias of an owned node without copying its
    /// values. Immutable model-parameter leaves use an isolated reshape copy so
    /// tape construction never mutates persistent weights.
    pub(crate) fn push_reshape_view(
        &mut self,
        label: &str,
        check: &Check,
        x: NodeId,
        shape: Vec<usize>,
        vjp: Vjp,
    ) -> Result<NodeId> {
        let tensor = match &mut self.nodes[x.0].value {
            NodeValue::Owned(value) => value.reshape_view(shape)?,
            // Model parameters are immutable Arc<Tensor> leaves and must not
            // be promoted by mutating the persistent weights. Reshaping one
            // is rare in the LM graph; preserve safety with an isolated copy.
            NodeValue::Shared(value) => value.reshape_from_shared_parent(shape)?,
        };
        self.push_tensor(label, check, tensor, vjp)
    }

    /// Record a graph input.
    pub(crate) fn leaf(
        &mut self,
        label: &str,
        check: &Check,
        shape: Vec<usize>,
        value: Vec<f64>,
    ) -> Result<NodeId> {
        self.push(label, check, shape, value, Vjp::Leaf)
    }

    /// Record an immutable parameter tensor while sharing its backing storage.
    pub(crate) fn leaf_shared(
        &mut self,
        label: &str,
        check: &Check,
        value: Arc<Tensor>,
    ) -> Result<NodeId> {
        if matches!(check, Check::Full) && !value.is_finite() {
            return Err(Error::NonFinite(label.to_owned()));
        }
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            label: label.to_owned(),
            value: NodeValue::Shared(value),
            vjp: Vjp::Leaf,
        });
        Ok(id)
    }

    /// Record a constant tensor. Constants are always checked for finiteness.
    pub(crate) fn constant(&mut self, shape: Vec<usize>, value: Vec<f64>) -> Result<NodeId> {
        self.push("constant", &Check::Full, shape, value, Vjp::Const)
    }

    /// Value of a node.
    pub fn value(&self, id: NodeId) -> Option<&Tensor> {
        self.nodes.get(id.0).map(|node| node.value.tensor())
    }

    /// Shape of a node.
    pub fn shape(&self, id: NodeId) -> Option<&[usize]> {
        self.nodes.get(id.0).map(|node| node.value.tensor().shape())
    }

    /// Label of a node.
    pub fn label(&self, id: NodeId) -> Option<&str> {
        self.nodes.get(id.0).map(|node| node.label.as_str())
    }

    /// Register a stable name for a node so callers can read it later.
    ///
    /// Names are unique per tape; registering the same name twice is an error.
    pub fn register_name(&mut self, name: &str, id: NodeId) -> Result<()> {
        if id.0 >= self.nodes.len() {
            return Err(Error::Shape(format!(
                "cannot name node {}: tape has {} nodes",
                id.0,
                self.nodes.len()
            )));
        }
        if self.names.contains_key(name) {
            return Err(Error::Value(format!("duplicate tape node name {name}")));
        }
        self.names.insert(name.to_owned(), id);
        Ok(())
    }

    /// Look up a registered node name.
    pub fn node_id(&self, name: &str) -> Option<NodeId> {
        self.names.get(name).copied()
    }

    /// All registered names.
    pub fn names(&self) -> &BTreeMap<String, NodeId> {
        &self.names
    }

    /// Run reverse-mode differentiation.
    ///
    /// `seeds` supplies one or more `(node, cotangent)` pairs; multiple seeds
    /// for the same node accumulate. The returned vector is indexed by
    /// [`NodeId::index`] and contains `None` for nodes that never received a
    /// non-zero adjoint (callers materialize dense zeros as needed).
    pub fn backward(&self, seeds: &[(NodeId, Vec<f64>)]) -> Result<Vec<Option<Vec<f64>>>> {
        let mut grads: Vec<Option<Vec<f64>>> = vec![None; self.nodes.len()];
        for (id, seed) in seeds {
            let node = self.nodes.get(id.0).ok_or_else(|| {
                Error::Shape(format!(
                    "seed references node {} but the tape has {} nodes",
                    id.0,
                    self.nodes.len()
                ))
            })?;
            let expected = node.value.tensor().numel();
            if seed.len() != expected {
                return Err(Error::Shape(format!(
                    "seed for node {} has {} values, expected {expected}",
                    id.0,
                    seed.len()
                )));
            }
            accumulate(&mut grads, *id, seed);
        }

        for index in (0..self.nodes.len()).rev() {
            let Some(delta) = grads[index].take() else {
                continue;
            };
            // Zero pruning: a node whose full adjoint is zero cannot change a
            // parent's adjoint, and the node itself keeps its zero vector.
            if delta.iter().all(|value| *value == 0.0) {
                grads[index] = Some(delta);
                continue;
            }
            let node = &self.nodes[index];
            node.vjp
                .backward(self, node.value.tensor().shape(), &delta, &mut grads)?;
            grads[index] = Some(delta);
        }
        Ok(grads)
    }

    /// Backpropagate one owned seed while retaining only requested adjoints.
    ///
    /// Training only needs parameter gradients. Releasing every other
    /// adjoint immediately after its VJP avoids retaining the full set of
    /// intermediate gradients until the end of the reverse sweep. The public
    /// diagnostic `backward` path remains unchanged.
    pub(crate) fn backward_retaining(
        &self,
        seed_id: NodeId,
        seed: Vec<f64>,
        retained: impl IntoIterator<Item = NodeId>,
    ) -> Result<Vec<Option<Vec<f64>>>> {
        let seed_node = self.nodes.get(seed_id.0).ok_or_else(|| {
            Error::Shape(format!(
                "seed references node {} but the tape has {} nodes",
                seed_id.0,
                self.nodes.len()
            ))
        })?;
        let expected = seed_node.value.tensor().numel();
        if seed.len() != expected {
            return Err(Error::Shape(format!(
                "seed for node {} has {} values, expected {expected}",
                seed_id.0,
                seed.len()
            )));
        }
        let mut keep = vec![false; self.nodes.len()];
        for id in retained {
            let flag = keep.get_mut(id.0).ok_or_else(|| {
                Error::Shape(format!("retained node {} is not on the tape", id.0))
            })?;
            *flag = true;
        }
        let mut grads = vec![None; self.nodes.len()];
        if !seed.iter().all(|value| *value == 0.0) {
            grads[seed_id.0] = Some(seed);
        }
        for index in (0..self.nodes.len()).rev() {
            let Some(delta) = grads[index].take() else {
                continue;
            };
            if !delta.iter().all(|value| *value == 0.0) {
                let node = &self.nodes[index];
                node.vjp
                    .backward(self, node.value.tensor().shape(), &delta, &mut grads)?;
            }
            if keep[index] {
                grads[index] = Some(delta);
            }
        }
        Ok(grads)
    }

    /// Apply the language-model output projection without recording its large
    /// `[rows, vocab]` result on the tape. Training uses bounded row chunks;
    /// this keeps CUDA on the same strict FP32 backend as regular linear ops.
    pub(crate) fn linear_forward_values(
        &self,
        input: &[f64],
        weight: &[f64],
        bias: &[f64],
        rows: usize,
        input_width: usize,
        output_width: usize,
    ) -> Result<Vec<f64>> {
        let input_len = rows.checked_mul(input_width).ok_or_else(|| {
            Error::Overflow("language-model head input size overflows usize".to_owned())
        })?;
        let weight_len = output_width.checked_mul(input_width).ok_or_else(|| {
            Error::Overflow("language-model head weight size overflows usize".to_owned())
        })?;
        let _output_len = rows.checked_mul(output_width).ok_or_else(|| {
            Error::Overflow("language-model head output size overflows usize".to_owned())
        })?;
        if input.len() != input_len || weight.len() != weight_len || bias.len() != output_width {
            return Err(Error::Shape(
                "language-model head operands have inconsistent extents".to_owned(),
            ));
        }

        #[cfg(all(feature = "cuda", unix))]
        if let Some(cuda) = self
            .cuda
            .as_ref()
            .filter(|_| rows > 0 && input_width > 0 && output_width > 0)
        {
            return cuda
                .linear(input, weight, Some(bias), rows, input_width, output_width)
                .map_err(|error| Error::Value(format!("CUDA language model head: {error}")));
        }

        let workers = cpu_linear_worker_count(rows, input_width, output_width);
        Ok(cpu_linear_forward_with_workers(
            input,
            weight,
            Some(bias),
            rows,
            input_width,
            output_width,
            workers,
        ))
    }

    /// CUDA-only LM-head entry point. It pins a cache-oversized head weight
    /// for the duration of chunked output processing when the full operation
    /// fits the configured device budget.
    #[cfg(all(feature = "cuda", unix))]
    pub(crate) fn linear_head_forward_values(
        &self,
        input: &[f64],
        weight: &[f64],
        bias: &[f64],
        rows: usize,
        max_rows: usize,
        input_width: usize,
        output_width: usize,
        session_capability: Option<crate::gpu::CudaLinearHeadSessionCapability>,
        session: &mut Option<crate::gpu::CudaLinearHeadSession>,
    ) -> Result<Vec<f64>> {
        if let Some(session) = session.as_ref() {
            session
                .validate_capability(session_capability)
                .map_err(|error| Error::Value(format!("CUDA language model head: {error}")))?;
            return session
                .linear_forward(input, rows)
                .map_err(|error| Error::Value(format!("CUDA language model head: {error}")));
        }
        if let Some(cuda) = self
            .cuda
            .as_ref()
            .filter(|_| rows > 0 && input_width > 0 && output_width > 0)
        {
            let (output, candidate) = cuda
                .linear_head_forward(
                    input,
                    weight,
                    bias,
                    rows,
                    max_rows,
                    input_width,
                    output_width,
                    session_capability,
                )
                .map_err(|error| Error::Value(format!("CUDA language model head: {error}")))?;
            *session = candidate;
            return Ok(output);
        }
        self.linear_forward_values(input, weight, bias, rows, input_width, output_width)
    }

    /// VJP for a chunked language-model output projection. The ordinary path
    /// accumulates parameter gradients into the caller's full-size f64 buffers.
    /// An oversized CUDA head session retains dW on-device across chunks and
    /// returns only chunk-local dX/db here.
    pub(crate) fn linear_vjp_accumulate(
        &self,
        input: &[f64],
        weight: &[f64],
        grad_output: &[f64],
        rows: usize,
        input_width: usize,
        output_width: usize,
        grad_weight: &mut [f64],
        grad_bias: &mut [f64],
        #[cfg(all(feature = "cuda", unix))] head_session: Option<
            &crate::gpu::CudaLinearHeadSession,
        >,
    ) -> Result<Vec<f64>> {
        let input_len = rows.checked_mul(input_width).ok_or_else(|| {
            Error::Overflow("language-model head input size overflows usize".to_owned())
        })?;
        let weight_len = output_width.checked_mul(input_width).ok_or_else(|| {
            Error::Overflow("language-model head weight size overflows usize".to_owned())
        })?;
        let output_len = rows.checked_mul(output_width).ok_or_else(|| {
            Error::Overflow("language-model head output size overflows usize".to_owned())
        })?;
        if input.len() != input_len
            || weight.len() != weight_len
            || grad_output.len() != output_len
            || grad_weight.len() != weight_len
            || grad_bias.len() != output_width
        {
            return Err(Error::Shape(
                "language-model head VJP operands have inconsistent extents".to_owned(),
            ));
        }

        #[cfg(all(feature = "cuda", unix))]
        if let Some(cuda) = self
            .cuda
            .as_ref()
            .filter(|_| rows > 0 && input_width > 0 && output_width > 0)
        {
            if let Some(session) = head_session {
                let result = session
                    .linear_vjp_accumulate_weight(input, grad_output, rows, true)
                    .map_err(|error| Error::Value(format!("CUDA linear backward: {error}")))?;
                if let Some(values) = result.bias {
                    for (dst, value) in grad_bias.iter_mut().zip(values) {
                        *dst += f64::from(value);
                    }
                }
                return Ok(result.input.into_iter().map(f64::from).collect());
            }

            let result = cuda
                .linear_vjp(
                    input,
                    weight,
                    grad_output,
                    rows,
                    input_width,
                    output_width,
                    true,
                )
                .map_err(|error| Error::Value(format!("CUDA linear backward: {error}")))?;
            for (dst, value) in grad_weight.iter_mut().zip(result.weight) {
                *dst += f64::from(value);
            }
            if let Some(values) = result.bias {
                for (dst, value) in grad_bias.iter_mut().zip(values) {
                    *dst += f64::from(value);
                }
            }
            return Ok(result.input.into_iter().map(f64::from).collect());
        }

        let mut grad_input = vec![0.0f64; input_len];
        for row in 0..rows {
            for out in 0..output_width {
                let gradient = grad_output[row * output_width + out];
                for inner in 0..input_width {
                    grad_input[row * input_width + inner] +=
                        gradient * weight[out * input_width + inner];
                }
            }
        }

        for row in 0..rows {
            for out in 0..output_width {
                let gradient = grad_output[row * output_width + out];
                grad_bias[out] += gradient;
                for inner in 0..input_width {
                    grad_weight[out * input_width + inner] +=
                        gradient * input[row * input_width + inner];
                }
            }
        }
        Ok(grad_input)
    }

    pub(crate) fn uses_cuda_linear(&self) -> bool {
        #[cfg(all(feature = "cuda", unix))]
        {
            self.cuda.is_some()
        }
        #[cfg(not(all(feature = "cuda", unix)))]
        {
            false
        }
    }

    /// Internal unchecked node value; operators only pass identifiers produced
    /// by this tape.
    pub(crate) fn node_value(&self, id: NodeId) -> &Tensor {
        self.nodes[id.0].value.tensor()
    }

    /// Internal unchecked node shape.
    pub(crate) fn node_shape(&self, id: NodeId) -> &[usize] {
        self.nodes[id.0].value.tensor().shape()
    }
}

const CPU_LINEAR_PARALLEL_MIN_OPS: usize = 8_000_000;
const CPU_LINEAR_DEFAULT_MAX_THREADS: usize = 8;

/// Resolve the CPU linear worker limit once so hot training loops do not
/// repeatedly query process settings. Set `CRA_GENERAL_CPU_LINEAR_THREADS=1`
/// to force the deterministic scalar path; larger values are capped by the
/// process CPU quota.
fn cpu_linear_thread_limit() -> usize {
    static THREAD_LIMIT: OnceLock<usize> = OnceLock::new();
    *THREAD_LIMIT.get_or_init(|| {
        let available = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            .max(1);
        let default = available.min(CPU_LINEAR_DEFAULT_MAX_THREADS);
        std::env::var("CRA_GENERAL_CPU_LINEAR_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value > 0)
            .map_or(default, |requested| requested.min(available))
    })
}

/// Pick the worker count only for large operations with enough independent
/// output values to amortize creating a scoped worker group.
pub(crate) fn cpu_linear_worker_count(
    rows: usize,
    input_width: usize,
    output_width: usize,
) -> usize {
    let operation_count = rows
        .saturating_mul(input_width)
        .saturating_mul(output_width);
    if operation_count < CPU_LINEAR_PARALLEL_MIN_OPS {
        return 1;
    }
    cpu_linear_thread_limit().min(rows.saturating_mul(output_width).max(1))
}

/// Run deterministic, independent output work over disjoint contiguous
/// chunks. Each output keeps its caller-defined reduction order.
pub(crate) fn for_each_linear_output_chunk(
    output: &mut [f64],
    workers: usize,
    compute: impl Fn(usize, &mut [f64]) + Sync,
) {
    if output.is_empty() {
        return;
    }
    let workers = workers.max(1).min(output.len());
    if workers == 1 {
        compute(0, output);
        return;
    }
    let chunk_len = output.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let mut remaining = output;
        let mut start = 0;
        while remaining.len() > chunk_len {
            let (chunk, tail) = remaining.split_at_mut(chunk_len);
            let chunk_start = start;
            let compute = &compute;
            scope.spawn(move || compute(chunk_start, chunk));
            start += chunk_len;
            remaining = tail;
        }
        compute(start, remaining);
    });
}

/// Partition a row-major output by whole rows so kernels with contiguous inner
/// dimensions preserve their cache-friendly access pattern when parallelized.
pub(crate) fn for_each_linear_row_chunk(
    output: &mut [f64],
    row_width: usize,
    workers: usize,
    compute: impl Fn(usize, &mut [f64]) + Sync,
) {
    if row_width == 0 || output.is_empty() {
        return;
    }
    debug_assert_eq!(output.len() % row_width, 0);
    let rows = output.len() / row_width;
    let workers = workers.max(1).min(rows);
    if workers == 1 {
        compute(0, output);
        return;
    }
    let rows_per_chunk = rows.div_ceil(workers);
    let chunk_len = rows_per_chunk * row_width;
    std::thread::scope(|scope| {
        let mut remaining = output;
        let mut start_row = 0;
        while remaining.len() > chunk_len {
            let (chunk, tail) = remaining.split_at_mut(chunk_len);
            let chunk_start = start_row;
            let compute = &compute;
            scope.spawn(move || compute(chunk_start, chunk));
            start_row += rows_per_chunk;
            remaining = tail;
        }
        compute(start_row, remaining);
    });
}

/// CPU implementation shared by the taped linear op and chunked LM head.
/// Parallelism only partitions output values; the inner product still adds
/// dimensions in ascending order exactly as the scalar implementation does.
pub(crate) fn cpu_linear_forward_with_workers(
    input: &[f64],
    weight: &[f64],
    bias: Option<&[f64]>,
    rows: usize,
    input_width: usize,
    output_width: usize,
    workers: usize,
) -> Vec<f64> {
    let mut output = vec![0.0; rows * output_width];
    for_each_linear_output_chunk(&mut output, workers, |start, values| {
        for (offset, value) in values.iter_mut().enumerate() {
            let flat = start + offset;
            let row = flat / output_width;
            let out = flat % output_width;
            let mut sum = bias.map_or(0.0, |bias| bias[out]);
            for inner in 0..input_width {
                sum += input[row * input_width + inner] * weight[out * input_width + inner];
            }
            *value = sum;
        }
    });
    output
}

/// Accumulate one contribution into a node's adjoint.
///
/// A parent adjoint is allocated only when the contribution is not exactly
/// zero, matching the "lazy allocation, zero pruning" policy.
pub(crate) fn accumulate(grads: &mut [Option<Vec<f64>>], id: NodeId, contribution: &[f64]) {
    if contribution.iter().all(|value| *value == 0.0) {
        return;
    }
    match &mut grads[id.0] {
        Some(existing) => {
            debug_assert_eq!(existing.len(), contribution.len());
            for (slot, value) in existing.iter_mut().zip(contribution) {
                *slot += value;
            }
        }
        slot => *slot = Some(contribution.to_vec()),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{
        Check, NodeId, Tape, cpu_linear_forward_with_workers, cpu_linear_worker_count,
        ops_elementwise,
    };
    use crate::error::Error;
    use crate::tensor::Tensor;

    #[test]
    fn shared_leaf_reuses_parameter_buffer() {
        let value = Arc::new(Tensor::from_vec(vec![2], vec![1.25, -2.5]).unwrap());
        let handle = Arc::clone(&value);
        let mut tape = Tape::new();
        let leaf = tape
            .leaf_shared("parameter", &Check::None, Arc::clone(&value))
            .unwrap();

        assert_eq!(Arc::strong_count(&value), 3);
        assert_eq!(tape.value(leaf).unwrap().data(), &[1.25, -2.5]);
        assert!(Arc::ptr_eq(&value, &handle));
    }

    #[test]
    fn parallel_cpu_lm_head_matches_scalar_bits() {
        let (rows, width, vocab) = (7, 11, 19);
        let input: Vec<f64> = (0..rows * width)
            .map(|i| ((i % 13) as f64 - 6.0) * 0.03125)
            .collect();
        let weight: Vec<f64> = (0..vocab * width)
            .map(|i| ((i % 17) as f64 - 8.0) * 0.015625)
            .collect();
        let bias: Vec<f64> = (0..vocab).map(|i| (i as f64 - 9.0) * 0.125).collect();
        let scalar =
            cpu_linear_forward_with_workers(&input, &weight, Some(&bias), rows, width, vocab, 1);
        let parallel =
            cpu_linear_forward_with_workers(&input, &weight, Some(&bias), rows, width, vocab, 4);
        assert_eq!(
            scalar
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            parallel
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn small_cpu_linear_work_stays_sequential() {
        assert_eq!(cpu_linear_worker_count(1, 8, 8), 1);
        assert_eq!(cpu_linear_worker_count(8, 8, 8), 1);
    }

    #[test]
    fn chain_rule_matches_closed_form() {
        // y = ((x * 2) + 1)^2, dy/dx = 4 * (2x + 1).
        let mut tape = Tape::new();
        let x = tape
            .leaf("x", &Check::Full, vec![3], vec![0.5, -1.5, 2.0])
            .unwrap();
        let scaled = ops_elementwise::scale(&mut tape, "scale", &Check::Full, x, 2.0).unwrap();
        let one = tape.constant(vec![], vec![1.0]).unwrap();
        let shifted =
            ops_elementwise::broadcast_add(&mut tape, "add one", &Check::Full, scaled, one)
                .unwrap();
        let squared =
            ops_elementwise::mul(&mut tape, "square", &Check::Full, shifted, shifted).unwrap();
        let grads = tape.backward(&[(squared, vec![1.0, 1.0, 1.0])]).unwrap();
        let gradient = grads[x.index()].as_ref().unwrap();
        assert_eq!(
            gradient,
            &vec![
                4.0 * (2.0 * 0.5 + 1.0),
                4.0 * (-3.0 + 1.0),
                4.0 * (4.0 + 1.0)
            ]
        );
        assert_eq!(tape.label(squared), Some("square"));
        assert_eq!(tape.shape(squared), Some(&[3][..]));
    }

    #[test]
    fn retaining_backward_preserves_requested_adjoint_and_discards_intermediates() {
        let mut tape = Tape::new();
        let x = tape
            .leaf("x", &Check::Full, vec![2], vec![1.0, -2.0])
            .unwrap();
        let y = ops_elementwise::scale(&mut tape, "y", &Check::Full, x, 3.0).unwrap();
        let z = ops_elementwise::mul(&mut tape, "z", &Check::Full, y, y).unwrap();
        let expected = tape.backward(&[(z, vec![1.0, 1.0])]).unwrap();
        let retained = tape.backward_retaining(z, vec![1.0, 1.0], [x]).unwrap();
        assert_eq!(retained[x.index()], expected[x.index()]);
        assert!(retained[y.index()].is_none());
        assert!(retained[z.index()].is_none());
        assert!(tape.backward_retaining(z, vec![1.0], [x]).is_err());
        let zeros = tape.backward_retaining(z, vec![-0.0, 0.0], [z, x]).unwrap();
        assert!(zeros[z.index()].is_none());
        assert!(zeros[x.index()].is_none());
    }

    #[test]
    fn untouched_nodes_stay_none() {
        let mut tape = Tape::new();
        let x = tape.leaf("x", &Check::Full, vec![1], vec![1.0]).unwrap();
        let _unused = tape
            .leaf("unused", &Check::Full, vec![1], vec![2.0])
            .unwrap();
        let y = ops_elementwise::scale(&mut tape, "y", &Check::Full, x, 3.0).unwrap();
        let grads = tape.backward(&[(y, vec![1.0])]).unwrap();
        assert_eq!(grads[x.index()].as_deref(), Some(&[3.0][..]));
        assert!(grads[1].is_none());
    }

    #[test]
    fn full_check_rejects_non_finite_and_none_accepts_it() {
        let mut tape = Tape::new();
        let x = tape.leaf("x", &Check::Full, vec![1], vec![1.0]).unwrap();
        let error =
            ops_elementwise::scale(&mut tape, "bad", &Check::Full, x, f64::INFINITY).unwrap_err();
        assert_eq!(error, Error::NonFinite("bad".to_owned()));
        assert_eq!(error.to_string(), "non-finite values in bad");
        let unchecked =
            ops_elementwise::scale(&mut tape, "unchecked", &Check::None, x, f64::INFINITY).unwrap();
        assert_eq!(tape.value(unchecked).unwrap().data(), &[f64::INFINITY]);
    }

    #[test]
    fn full_check_rejects_nan_with_label() {
        let mut tape = Tape::new();
        let x = tape.leaf("x", &Check::Full, vec![1], vec![1.0]).unwrap();
        let error =
            ops_elementwise::scale(&mut tape, "nan scale", &Check::Full, x, f64::NAN).unwrap_err();
        assert_eq!(error, Error::NonFinite("nan scale".to_owned()));
        assert_eq!(error.to_string(), "non-finite values in nan scale");
    }

    #[test]
    fn names_are_registered_once() {
        let mut tape = Tape::new();
        let x = tape.leaf("x", &Check::Full, vec![1], vec![1.0]).unwrap();
        tape.register_name("output", x).unwrap();
        assert_eq!(tape.node_id("output"), Some(x));
        assert!(matches!(
            tape.register_name("output", x),
            Err(Error::Value(_))
        ));
        assert!(matches!(
            tape.register_name("bad", NodeId(9)),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn seed_length_is_validated() {
        let mut tape = Tape::new();
        let x = tape
            .leaf("x", &Check::Full, vec![2], vec![1.0, 2.0])
            .unwrap();
        let error = tape.backward(&[(x, vec![1.0])]).unwrap_err();
        assert!(matches!(error, Error::Shape(_)));
        let error = tape.backward(&[(NodeId(7), vec![1.0])]).unwrap_err();
        assert!(matches!(error, Error::Shape(_)));
    }

    #[test]
    fn zero_seed_prunes_parents() {
        let mut tape = Tape::new();
        let x = tape.leaf("x", &Check::Full, vec![1], vec![1.0]).unwrap();
        let y = ops_elementwise::scale(&mut tape, "y", &Check::Full, x, 2.0).unwrap();
        let grads = tape.backward(&[(y, vec![0.0])]).unwrap();
        // Zero contributions are pruned instead of allocating adjoints; callers
        // materialize dense zeros for `None`.
        assert!(grads[y.index()].is_none());
        assert!(grads[x.index()].is_none());
    }

    #[test]
    fn value_length_must_match_shape() {
        let mut tape = Tape::new();
        assert!(matches!(
            tape.leaf("bad", &Check::Full, vec![2], vec![1.0]),
            Err(Error::Shape(_))
        ));
    }
}

/// Shared gradient-checking helper for the operator unit tests.
#[cfg(test)]
pub(crate) mod test_util {
    use super::{Check, NodeId, Tape};

    fn build_inputs(inputs: &[(Vec<usize>, Vec<f64>)]) -> (Tape, Vec<NodeId>) {
        let mut tape = Tape::new();
        let ids = inputs
            .iter()
            .map(|(shape, values)| {
                tape.leaf("input", &Check::Full, shape.clone(), values.clone())
                    .expect("test inputs are valid")
            })
            .collect();
        (tape, ids)
    }

    fn forward_sum(tape: &Tape, out: NodeId) -> f64 {
        tape.value(out).expect("output exists").data().iter().sum()
    }

    /// Compare analytic VJPs against central differences of `sum(output)`.
    ///
    /// Every input is perturbed by `h = 1e-6`; the returned value is the
    /// maximum absolute error over all inputs and elements.
    pub(crate) fn check_grad(
        inputs: &[(Vec<usize>, Vec<f64>)],
        build: impl Fn(&mut Tape, &[NodeId]) -> NodeId,
    ) -> f64 {
        let (mut tape, ids) = build_inputs(inputs);
        let out = build(&mut tape, &ids);
        let out_len = tape.value(out).expect("output exists").numel();
        let grads = tape
            .backward(&[(out, vec![1.0; out_len])])
            .expect("backward succeeds");
        let analytic: Vec<Vec<f64>> = ids
            .iter()
            .map(|id| {
                grads[id.index()]
                    .clone()
                    .unwrap_or_else(|| vec![0.0; tape.value(*id).expect("input exists").numel()])
            })
            .collect();

        let h = 1e-6;
        let mut max_error: f64 = 0.0;
        for (input_index, _input) in inputs.iter().enumerate() {
            for (element, analytic_value) in analytic[input_index].iter().enumerate() {
                let mut plus = inputs.to_vec();
                plus[input_index].1[element] += h;
                let (mut plus_tape, plus_ids) = build_inputs(&plus);
                let plus_out = build(&mut plus_tape, &plus_ids);

                let mut minus = inputs.to_vec();
                minus[input_index].1[element] -= h;
                let (mut minus_tape, minus_ids) = build_inputs(&minus);
                let minus_out = build(&mut minus_tape, &minus_ids);

                let numeric = (forward_sum(&plus_tape, plus_out)
                    - forward_sum(&minus_tape, minus_out))
                    / (2.0 * h);
                let error = (numeric - analytic_value).abs();
                max_error = max_error.max(error);
            }
        }
        max_error
    }
}
