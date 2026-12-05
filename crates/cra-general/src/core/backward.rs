//! Backward-pass facade for the core (and causal-LM) forward graphs.
//!
//! [`finish`] is the single entry point that turns a forward tape plus a
//! user-supplied output cotangent into a [`Gradients`] bundle:
//!
//! 1. the cotangent shape must equal the output node shape;
//! 2. the `[B, T]` validity mask must match the leading dimensions of the
//!    cotangent, and padding positions are replaced with an exact `0.0`
//!    **without any arithmetic** (copying, never `0 * value`, so a `NaN` or
//!    `1e308` padding cotangent can never contaminate a valid adjoint);
//! 3. [`Tape::backward`](crate::tape::Tape::backward) propagates the seed in
//!    reverse creation order. It prunes zero adjoints and never inspects node
//!    values; every gradient in this module comes from the tape's analytic
//!    VJPs, never from finite differences;
//! 4. parameter gradients are materialized densely and checked for finiteness
//!    (`NonFiniteParam` with the Python-relative name, i.e. without a `core.`
//!    prefix), then the input gradient is checked only on valid rows
//!    (`NonFinite("valid input gradients")`), and finally every registered node
//!    name is materialized densely (untouched nodes become exact zeros).
//!
//! # Ownership of [`Gradients`]
//!
//! `finish` is the only constructor of `Gradients`, and this module's declared
//! dependencies are the tape and the error model only. `Gradients` therefore
//! lives here and `core/mod.rs` re-exports it (`pub use backward::Gradients;`)
//! instead of declaring a second copy.
//!
//! # Check policy
//!
//! Forward values are checked where they are produced (see the crate-level
//! documentation); this module deliberately does **not** re-check node values.
//! Only the two published outputs of a backward pass are validated: parameter
//! gradients and valid-row input gradients. Node gradients such as
//! `pair_scores` are reported as-is, including exact zeros at unselected pair
//! positions produced by the gather/scatter VJPs.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::tape::{NodeId, Tape};
use crate::tensor::{Mask, Tensor, numel};

/// Gradients produced by one backward pass.
///
/// * `input` — dense gradient of the batch input in forward layout
///   (`[B, T, D]` for the core; the causal-LM facade clears it because the LM
///   contract exposes no token embedding input gradient).
/// * `params` — dense gradient per requested parameter name, in the same
///   namespace that was passed to `finish` (relative names for the core,
///   `torch` `state_dict` keys for the LM).
/// * `nodes` — dense gradient per registered node name. Names that never
///   received a non-zero adjoint are materialized as exact zeros; unknown names
///   are reported as `None` by [`Gradients::node`].
#[derive(Debug, Clone, PartialEq)]
pub struct Gradients {
    pub(crate) input: Vec<f64>,
    pub(crate) params: BTreeMap<String, Vec<f64>>,
    pub(crate) nodes: BTreeMap<String, Vec<f64>>,
}

impl Gradients {
    /// Dense input gradient, row-major in the forward input layout.
    pub fn input(&self) -> &[f64] {
        &self.input
    }

    /// Dense gradient of one parameter, or `None` for an unknown name.
    pub fn param(&self, name: &str) -> Option<&[f64]> {
        self.params.get(name).map(Vec::as_slice)
    }

    /// All parameter gradients, keyed by the requested names.
    pub fn params(&self) -> &BTreeMap<String, Vec<f64>> {
        &self.params
    }

    /// Dense gradient of one registered forward node.
    ///
    /// Returns `None` only when `name` was never registered on the tape; every
    /// registered name is present and dense, even when its gradient is zero.
    pub fn node(&self, name: &str) -> Option<&[f64]> {
        self.nodes.get(name).map(Vec::as_slice)
    }
}

/// Run the backward pass for `output` and assemble a [`Gradients`] bundle.
///
/// `valid` is the `[B, T]` token-validity mask (padding positions are excluded
/// from the seed), `cotangent` has exactly the output shape, `param_ids` maps
/// parameter names to their leaf nodes, and `names` maps registered forward
/// node names to their nodes. The result contains one dense vector per entry of
/// `param_ids` and `names`; nodes that received no non-zero adjoint are exact
/// zeros.
///
/// Errors:
///
/// * [`Error::Shape`] if the cotangent shape differs from the output shape, the
///   validity mask does not match the cotangent's leading dimensions, or a
///   referenced node is not on `tape`;
/// * [`Error::NonFiniteParam`] if a parameter gradient contains `NaN` or
///   `±Infinity` (variant name carries the relative name, without `core.`);
/// * [`Error::NonFinite`] with `valid input gradients` if a non-padding input
///   gradient element is not finite.
pub(crate) fn finish(
    tape: &Tape,
    output: NodeId,
    input: NodeId,
    param_ids: &BTreeMap<String, NodeId>,
    names: &BTreeMap<String, NodeId>,
    valid: &Mask,
    cotangent: &Tensor,
) -> Result<Gradients> {
    let output_shape = node_shape(tape, output, "output")?;
    if cotangent.shape() != output_shape {
        return Err(Error::Shape(format!(
            "cotangent shape {:?} must match output shape {:?}",
            cotangent.shape(),
            output_shape
        )));
    }

    let seed = seed_cotangent(cotangent, valid)?;
    let adjoints = tape.backward(&[(output, seed)])?;

    // Parameter gradients first: their finiteness is the most valuable signal
    // (a bad parameter gradient invalidates training regardless of the input).
    let mut params = BTreeMap::new();
    for (name, id) in param_ids {
        let gradient = dense_adjoint(tape, &adjoints, *id, "parameter")?;
        if !gradient.iter().all(|value| value.is_finite()) {
            return Err(Error::NonFiniteParam(relative_param_name(name).to_owned()));
        }
        params.insert(name.clone(), gradient);
    }

    let input_gradient = dense_adjoint(tape, &adjoints, input, "input")?;
    check_input_gradient(tape, input, &input_gradient, valid)?;

    let mut nodes = BTreeMap::new();
    for (name, id) in names {
        nodes.insert(
            name.clone(),
            dense_adjoint(tape, &adjoints, *id, "named node")?,
        );
    }

    Ok(Gradients {
        input: input_gradient,
        params,
        nodes,
    })
}

/// Shape of a node that must belong to `tape`.
fn node_shape<'a>(tape: &'a Tape, id: NodeId, role: &str) -> Result<&'a [usize]> {
    tape.shape(id).ok_or_else(|| {
        Error::Shape(format!(
            "{role} node {} is not on the tape ({} nodes)",
            id.index(),
            tape.len()
        ))
    })
}

/// Copy the cotangent into a seed, zeroing padding positions by selection.
///
/// Padding entries are replaced with a literal `0.0`; they are never
/// multiplied by the mask, so `0.0 * NaN` and `0.0 * Infinity` artifacts cannot
/// leak into valid adjoints.
fn seed_cotangent(cotangent: &Tensor, valid: &Mask) -> Result<Vec<f64>> {
    let shape = cotangent.shape();
    let mask_rank = valid.shape().len();
    if mask_rank > shape.len() {
        return Err(Error::Shape(format!(
            "valid mask shape {:?} must not exceed the cotangent rank {:?}",
            valid.shape(),
            shape
        )));
    }
    if &shape[..mask_rank] != valid.shape() {
        return Err(Error::Shape(format!(
            "valid mask shape {:?} must match the leading dimensions of the cotangent shape {:?}",
            valid.shape(),
            shape
        )));
    }
    let inner = numel(&shape[mask_rank..])?;
    if inner == 0 {
        return Ok(Vec::new());
    }
    let mut seed = Vec::with_capacity(cotangent.numel());
    for (flat, value) in cotangent.data().iter().enumerate() {
        // `prefix * inner == numel`, so `flat / inner` is always a mask index.
        if valid.data()[flat / inner] {
            seed.push(*value);
        } else {
            seed.push(0.0);
        }
    }
    Ok(seed)
}

/// Materialize one node's adjoint as a dense vector.
///
/// The tape prunes zero adjoints, so an absent adjoint means an exact zero
/// gradient of the node's full shape.
fn dense_adjoint(
    tape: &Tape,
    adjoints: &[Option<Vec<f64>>],
    id: NodeId,
    role: &str,
) -> Result<Vec<f64>> {
    let count = numel(node_shape(tape, id, role)?)?;
    match adjoints.get(id.index()) {
        Some(Some(values)) => {
            if values.len() != count {
                return Err(Error::Shape(format!(
                    "{role} node {} has a {}-value adjoint for shape {:?}",
                    id.index(),
                    values.len(),
                    tape.shape(id).unwrap_or(&[])
                )));
            }
            Ok(values.clone())
        }
        Some(None) => Ok(vec![0.0; count]),
        None => Err(Error::Shape(format!(
            "{role} node {} is missing from the tape adjoints",
            id.index()
        ))),
    }
}

/// Validate the input gradient on valid rows only.
///
/// When the input layout starts with the `[B, T]` mask (the core case
/// `[B, T, D]`), each valid position owns one contiguous block of
/// `prod(input_shape[mask_rank..])` elements and only those blocks are checked.
/// A compact input (for example the LM's gathered `clean_inputs`, which only
/// contains valid rows by construction) is checked in full. Padding rows of a
/// batch-layout input may therefore hold `NaN`/`Infinity` without failing the
/// backward pass, matching the "padding cotangent never affects valid
/// gradients" contract.
fn check_input_gradient(tape: &Tape, input: NodeId, gradient: &[f64], valid: &Mask) -> Result<()> {
    let shape = node_shape(tape, input, "input")?;
    let mask_rank = valid.shape().len();
    let batch_layout = shape.len() >= mask_rank && &shape[..mask_rank] == valid.shape();
    let clean = if batch_layout {
        let inner = numel(&shape[mask_rank..])?;
        let mut clean = true;
        if inner > 0 {
            for (position, is_valid) in valid.data().iter().enumerate() {
                if !*is_valid {
                    continue;
                }
                let start = position * inner;
                if !gradient[start..start + inner]
                    .iter()
                    .all(|value| value.is_finite())
                {
                    clean = false;
                    break;
                }
            }
        }
        clean
    } else {
        gradient.iter().all(|value| value.is_finite())
    };
    if clean {
        Ok(())
    } else {
        Err(Error::NonFinite("valid input gradients".to_owned()))
    }
}

/// Parameter name as reported by the Python reference: no `core.` prefix.
fn relative_param_name(name: &str) -> &str {
    name.strip_prefix("core.").unwrap_or(name)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{Gradients, finish};
    use crate::error::Error;
    use crate::tape::{Check, NodeId, Tape, ops_elementwise, ops_index};
    use crate::tensor::{Mask, Tensor};

    fn id_map(entries: &[(&str, NodeId)]) -> BTreeMap<String, NodeId> {
        entries
            .iter()
            .map(|(name, id)| ((*name).to_owned(), *id))
            .collect()
    }

    #[test]
    fn gradients_are_dense_and_every_registered_name_is_present() {
        let mut tape = Tape::new();
        let x = tape
            .leaf("input", &Check::Full, vec![1, 2], vec![1.0, 2.0])
            .unwrap();
        let weight = tape
            .leaf(
                "init_target.weight",
                &Check::Full,
                vec![1, 2],
                vec![3.0, 4.0],
            )
            .unwrap();
        let mixed = ops_elementwise::mul(&mut tape, "mixed read", &Check::Full, x, weight).unwrap();
        tape.register_name("mixed read", mixed).unwrap();
        let output = ops_elementwise::scale(&mut tape, "output", &Check::Full, mixed, 2.0).unwrap();
        tape.register_name("output", output).unwrap();
        let unused = tape
            .leaf("unused", &Check::Full, vec![1], vec![9.0])
            .unwrap();
        tape.register_name("unused", unused).unwrap();

        let params = id_map(&[("init_target.weight", weight)]);
        let names = id_map(&[
            ("mixed read", mixed),
            ("output", output),
            ("unused", unused),
        ]);
        let valid = Mask::new(vec![1, 2], vec![true, true]).unwrap();
        let cotangent = Tensor::from_vec(vec![1, 2], vec![1.0, 1.0]).unwrap();

        let grads = finish(&tape, output, x, &params, &names, &valid, &cotangent).unwrap();
        // d/dx 2 * (x * w) = 2w; d/dw = 2x.
        assert_eq!(grads.input(), &[6.0, 8.0]);
        assert_eq!(grads.param("init_target.weight"), Some(&[2.0, 4.0][..]));
        assert_eq!(grads.params().len(), 1);
        assert_eq!(grads.node("mixed read"), Some(&[2.0, 2.0][..]));
        assert_eq!(grads.node("output"), Some(&[1.0, 1.0][..]));
        assert_eq!(
            grads.node("unused"),
            Some(&[0.0][..]),
            "untouched named nodes are materialized as exact zeros"
        );
        assert_eq!(grads.node("missing"), None);
        assert_eq!(grads.param("missing"), None);
    }

    #[test]
    fn padding_cotangent_is_dropped_without_arithmetic() {
        let mut tape = Tape::new();
        let x = tape
            .leaf("input", &Check::Full, vec![1, 2], vec![1.0, 2.0])
            .unwrap();
        let output = ops_elementwise::scale(&mut tape, "output", &Check::Full, x, 3.0).unwrap();
        let valid = Mask::new(vec![1, 2], vec![true, false]).unwrap();
        let cotangent = Tensor::from_vec(vec![1, 2], vec![1.0, f64::NAN]).unwrap();
        let grads = finish(
            &tape,
            output,
            x,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &valid,
            &cotangent,
        )
        .unwrap();
        // 0.0 (not NaN) proves the padding entry was selected away, not
        // multiplied by zero.
        assert_eq!(grads.input(), &[3.0, 0.0]);
        assert_eq!(grads.input()[1].to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn all_padding_has_exact_zero_input_gradient() {
        let mut tape = Tape::new();
        let x = tape
            .leaf("input", &Check::Full, vec![1, 2], vec![1.0, 2.0])
            .unwrap();
        let output = ops_elementwise::scale(&mut tape, "output", &Check::Full, x, 2.0).unwrap();
        let valid = Mask::new(vec![1, 2], vec![false, false]).unwrap();
        // Even an infinite padding cotangent must not leak.
        let cotangent =
            Tensor::from_vec(vec![1, 2], vec![f64::INFINITY, f64::NEG_INFINITY]).unwrap();
        let grads = finish(
            &tape,
            output,
            x,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &valid,
            &cotangent,
        )
        .unwrap();
        assert_eq!(grads.input(), &[0.0, 0.0]);
    }

    #[test]
    fn non_finite_parameter_gradient_reports_the_relative_name() {
        let mut tape = Tape::new();
        let weight = tape
            .leaf("init_target.weight", &Check::Full, vec![1], vec![1.0])
            .unwrap();
        let infinite = tape
            .leaf("infinite", &Check::None, vec![1], vec![f64::INFINITY])
            .unwrap();
        let output =
            ops_elementwise::mul(&mut tape, "mixed read", &Check::None, weight, infinite).unwrap();
        let valid = Mask::new(vec![1], vec![true]).unwrap();
        let cotangent = Tensor::from_vec(vec![1], vec![1.0]).unwrap();
        // The LM namespaces its core parameters with `core.`; the message keeps
        // the Python-relative name.
        let params = id_map(&[("core.init_target.weight", weight)]);
        let error = finish(
            &tape,
            output,
            infinite,
            &params,
            &BTreeMap::new(),
            &valid,
            &cotangent,
        )
        .unwrap_err();
        assert_eq!(
            error,
            Error::NonFiniteParam("init_target.weight".to_owned())
        );
        assert_eq!(
            error.to_string(),
            "non-finite values in parameter init_target.weight"
        );
    }

    #[test]
    fn input_gradient_is_checked_on_valid_rows_only() {
        let mut tape = Tape::new();
        let x = tape
            .leaf("input", &Check::Full, vec![2, 1], vec![1.0, 1.0])
            .unwrap();
        let gate = tape
            .leaf("gate", &Check::None, vec![2, 1], vec![1.0, f64::INFINITY])
            .unwrap();
        let output = ops_elementwise::mul(&mut tape, "mixed read", &Check::None, x, gate).unwrap();
        let cotangent = Tensor::from_vec(vec![2, 1], vec![1.0, 1.0]).unwrap();

        // Row 1 is padding: its gradient is not part of the check. The tape's
        // Mul VJP still forms `0 * inf` for that row, which is exactly why the
        // padding row may hold NaN and why only valid rows are validated.
        let valid = Mask::new(vec![2], vec![true, false]).unwrap();
        let grads = finish(
            &tape,
            output,
            x,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &valid,
            &cotangent,
        )
        .unwrap();
        assert_eq!(grads.input()[0], 1.0);
        assert!(
            grads.input()[1].is_nan(),
            "padding gradient is not validated, got {}",
            grads.input()[1]
        );

        // Row 1 valid: the same gradient is a contract violation.
        let valid = Mask::new(vec![2], vec![true, true]).unwrap();
        let error = finish(
            &tape,
            output,
            x,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &valid,
            &cotangent,
        )
        .unwrap_err();
        assert_eq!(error, Error::NonFinite("valid input gradients".to_owned()));
    }

    #[test]
    fn cotangent_must_match_the_output_shape() {
        let mut tape = Tape::new();
        let x = tape
            .leaf("input", &Check::Full, vec![2], vec![1.0, 2.0])
            .unwrap();
        let output = ops_elementwise::scale(&mut tape, "output", &Check::Full, x, 2.0).unwrap();
        let valid = Mask::new(vec![1, 2], vec![true, true]).unwrap();
        let cotangent = Tensor::from_vec(vec![2, 1], vec![1.0, 1.0]).unwrap();
        let error = finish(
            &tape,
            output,
            x,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &valid,
            &cotangent,
        )
        .unwrap_err();
        assert!(matches!(error, Error::Shape(_)), "got {error:?}");
    }

    #[test]
    fn valid_mask_must_match_leading_cotangent_dimensions() {
        let mut tape = Tape::new();
        let x = tape
            .leaf("input", &Check::Full, vec![2, 1], vec![1.0, 2.0])
            .unwrap();
        let output = ops_elementwise::scale(&mut tape, "output", &Check::Full, x, 2.0).unwrap();
        let cotangent = Tensor::from_vec(vec![2, 1], vec![1.0, 1.0]).unwrap();

        for valid in [
            Mask::new(vec![3], vec![true, true, true]).unwrap(),
            Mask::new(vec![2, 2], vec![true; 4]).unwrap(),
            Mask::new(vec![1], vec![true]).unwrap(),
        ] {
            let error = finish(
                &tape,
                output,
                x,
                &BTreeMap::new(),
                &BTreeMap::new(),
                &valid,
                &cotangent,
            )
            .unwrap_err();
            assert!(matches!(error, Error::Shape(_)), "got {error:?}");
        }
    }

    #[test]
    fn unselected_gather_positions_are_exact_zeros() {
        let mut tape = Tape::new();
        let scores = tape
            .leaf(
                "pair_scores",
                &Check::Full,
                vec![1, 4],
                vec![0.1, 0.2, 0.3, 0.4],
            )
            .unwrap();
        let selected = ops_index::gather_last(
            &mut tape,
            "selected_scores",
            &Check::Full,
            scores,
            &[1, 2],
            2,
        )
        .unwrap();
        let names = id_map(&[("pair_scores", scores)]);
        let valid = Mask::new(vec![1, 2], vec![true, true]).unwrap();
        let cotangent = Tensor::from_vec(vec![1, 2], vec![1.0, 1.0]).unwrap();
        let grads = finish(
            &tape,
            selected,
            scores,
            &BTreeMap::new(),
            &names,
            &valid,
            &cotangent,
        )
        .unwrap();
        assert_eq!(
            grads.node("pair_scores"),
            Some(&[0.0, 1.0, 1.0, 0.0][..]),
            "gather scatters into selected positions only"
        );
        assert_eq!(
            grads.node("pair_scores").unwrap()[0].to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(
            grads.node("pair_scores").unwrap()[3].to_bits(),
            0.0f64.to_bits()
        );
    }

    #[test]
    fn empty_parameter_sets_and_zero_size_outputs_are_supported() {
        let mut tape = Tape::new();
        let x = tape
            .leaf("input", &Check::Full, vec![0, 2], Vec::new())
            .unwrap();
        let valid = Mask::new(vec![0, 2], Vec::new()).unwrap();
        let cotangent = Tensor::zeros(vec![0, 2]).unwrap();
        let grads = finish(
            &tape,
            x,
            x,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &valid,
            &cotangent,
        )
        .unwrap();
        assert!(grads.input().is_empty());
        assert!(grads.params().is_empty());
        let empty: &Gradients = &grads;
        assert_eq!(empty.node("anything"), None);
    }
}
