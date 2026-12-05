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

use crate::error::{Error, Result};
use crate::tensor::Tensor;

pub(crate) mod ops_elementwise;
pub(crate) mod ops_index;
pub(crate) mod ops_linear;
pub(crate) mod ops_pair;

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
    value: Tensor,
    vjp: Vjp,
}

/// Reverse-mode tape of dense row-major tensors.
#[derive(Debug, Default)]
pub struct Tape {
    nodes: Vec<Node>,
    names: BTreeMap<String, NodeId>,
}

impl Tape {
    /// Create an empty tape.
    pub fn new() -> Self {
        Self::default()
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
        if matches!(check, Check::Full) && !tensor.is_finite() {
            return Err(Error::NonFinite(label.to_owned()));
        }
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            label: label.to_owned(),
            value: tensor,
            vjp,
        });
        Ok(id)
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

    /// Record a constant tensor. Constants are always checked for finiteness.
    pub(crate) fn constant(&mut self, shape: Vec<usize>, value: Vec<f64>) -> Result<NodeId> {
        self.push("constant", &Check::Full, shape, value, Vjp::Const)
    }

    /// Value of a node.
    pub fn value(&self, id: NodeId) -> Option<&Tensor> {
        self.nodes.get(id.0).map(|node| &node.value)
    }

    /// Shape of a node.
    pub fn shape(&self, id: NodeId) -> Option<&[usize]> {
        self.nodes.get(id.0).map(|node| node.value.shape())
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
            let expected = node.value.numel();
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
                .backward(self, node.value.shape(), &delta, &mut grads)?;
            grads[index] = Some(delta);
        }
        Ok(grads)
    }

    /// Internal unchecked node value; operators only pass identifiers produced
    /// by this tape.
    pub(crate) fn node_value(&self, id: NodeId) -> &Tensor {
        &self.nodes[id.0].value
    }

    /// Internal unchecked node shape.
    pub(crate) fn node_shape(&self, id: NodeId) -> &[usize] {
        self.nodes[id.0].value.shape()
    }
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
    use super::{Check, NodeId, Tape, ops_elementwise};
    use crate::error::Error;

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
