//! Matrix multiplication and the masked ordered-pair outer sum.

use super::{Check, NodeId, Tape, Vjp, accumulate};
use crate::error::{Error, Result};
use crate::tensor;

/// Batched matrix multiplication with exactly equal batch dimensions.
///
/// `a` is `[..., M, K]`, `b` is `[..., K, N]`, output is `[..., M, N]`.
/// Batch dimensions are never broadcast.
pub(crate) fn matmul(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    a: NodeId,
    b: NodeId,
) -> Result<NodeId> {
    let a_shape = tape.node_shape(a).to_vec();
    let b_shape = tape.node_shape(b).to_vec();
    if a_shape.len() < 2 || b_shape.len() < 2 {
        return Err(Error::Shape(format!(
            "{label} matmul expects rank >= 2 operands, got {a_shape:?} and {b_shape:?}"
        )));
    }
    if a_shape.len() != b_shape.len() {
        return Err(Error::Shape(format!(
            "{label} matmul batch ranks must match exactly, got {a_shape:?} and {b_shape:?}"
        )));
    }
    let rank = a_shape.len();
    let (m, k) = (a_shape[rank - 2], a_shape[rank - 1]);
    let (k_right, n) = (b_shape[rank - 2], b_shape[rank - 1]);
    if k != k_right {
        return Err(Error::Shape(format!(
            "{label} matmul inner dimensions differ: {k} vs {k_right}"
        )));
    }
    if a_shape[..rank - 2] != b_shape[..rank - 2] {
        return Err(Error::Shape(format!(
            "{label} matmul batch dimensions must be identical, got {a_shape:?} and {b_shape:?}"
        )));
    }
    let batch: usize = a_shape[..rank - 2].iter().product();
    let mut out_shape = a_shape.clone();
    out_shape[rank - 1] = n;

    let value = {
        let a_data = tape.node_value(a).data();
        let b_data = tape.node_value(b).data();
        let mut value = vec![0.0f64; batch * m * n];
        for item in 0..batch {
            let a_base = item * m * k;
            let b_base = item * k * n;
            let out_base = item * m * n;
            for row in 0..m {
                for column in 0..n {
                    let mut sum = 0.0f64;
                    for inner in 0..k {
                        sum +=
                            a_data[a_base + row * k + inner] * b_data[b_base + inner * n + column];
                    }
                    value[out_base + row * n + column] = sum;
                }
            }
        }
        value
    };

    tape.push(label, check, out_shape, value, Vjp::MatMul { a, b })
}

/// Masked ordered-pair sum.
///
/// `left`/`right` are `[B, T, S, T]` and `mask` is `[B, T, S, T, T]`.
/// `out[b, t, s, l, r] = mask ? left[b, t, s, l] + right[b, t, s, r] : 0`.
///
/// Only legal `(l, r)` combinations are added. Because illegal combinations are
/// never evaluated, a finite grid cannot hide an overflow in an illegal pair:
/// the first non-finite legal sum is reported as
/// `non-finite values in ordered pair edge scores` before the full grid is
/// checked under the caller's `pair scores` label.
pub(crate) fn outer_add_masked(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    left: NodeId,
    right: NodeId,
    mask: &[bool],
) -> Result<NodeId> {
    let left_shape = tape.node_shape(left).to_vec();
    let right_shape = tape.node_shape(right).to_vec();
    if left_shape.len() != 4 || right_shape.len() != 4 {
        return Err(Error::Shape(format!(
            "{label} expects rank-4 [B, T, S, T] operands, got {left_shape:?} and {right_shape:?}"
        )));
    }
    if left_shape != right_shape {
        return Err(Error::Shape(format!(
            "{label} left and right shapes differ: {left_shape:?} and {right_shape:?}"
        )));
    }
    let (batch, targets, slots, sources) =
        (left_shape[0], left_shape[1], left_shape[2], left_shape[3]);
    let expected_mask = batch * targets * slots * sources * sources;
    if mask.len() != expected_mask {
        return Err(Error::Shape(format!(
            "{label} mask has {} values, expected {expected_mask} for pair grid \
             [{batch}, {targets}, {slots}, {sources}, {sources}]",
            mask.len()
        )));
    }
    let rows = batch * targets * slots;
    let out_shape = vec![batch, targets, slots, sources, sources];

    let check_full = matches!(check, Check::Full);
    let value = {
        let left_data = tape.node_value(left).data();
        let right_data = tape.node_value(right).data();
        let mut value = vec![0.0f64; rows * sources * sources];
        for row in 0..rows {
            for left_index in 0..sources {
                for right_index in 0..sources {
                    let flat = (row * sources + left_index) * sources + right_index;
                    if !mask[flat] {
                        continue;
                    }
                    let sum = left_data[row * sources + left_index]
                        + right_data[row * sources + right_index];
                    if check_full && !sum.is_finite() {
                        return Err(Error::NonFinite("ordered pair edge scores".to_owned()));
                    }
                    value[flat] = sum;
                }
            }
        }
        value
    };

    tape.push(
        label,
        check,
        out_shape,
        value,
        Vjp::OuterAddMasked {
            left,
            right,
            mask: mask.to_vec(),
        },
    )
}

pub(crate) fn vjp_matmul(
    tape: &Tape,
    delta: &[f64],
    a: NodeId,
    b: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let a_shape = tape.node_shape(a).to_vec();
    let b_shape = tape.node_shape(b).to_vec();
    let rank = a_shape.len();
    let (m, k) = (a_shape[rank - 2], a_shape[rank - 1]);
    let n = b_shape[rank - 1];
    let batch: usize = a_shape[..rank - 2].iter().product();
    let a_data = tape.node_value(a).data();
    let b_data = tape.node_value(b).data();

    let mut da = vec![0.0f64; batch * m * k];
    let mut db = vec![0.0f64; batch * k * n];
    for item in 0..batch {
        let a_base = item * m * k;
        let b_base = item * k * n;
        let d_base = item * m * n;
        for row in 0..m {
            for column in 0..n {
                let gradient = delta[d_base + row * n + column];
                for inner in 0..k {
                    da[a_base + row * k + inner] += gradient * b_data[b_base + inner * n + column];
                    db[b_base + inner * n + column] += a_data[a_base + row * k + inner] * gradient;
                }
            }
        }
    }
    accumulate(grads, a, &da);
    accumulate(grads, b, &db);
    Ok(())
}

pub(crate) fn vjp_outer_add_masked(
    tape: &Tape,
    delta: &[f64],
    left: NodeId,
    right: NodeId,
    mask: &[bool],
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let left_shape = tape.node_shape(left);
    let rows = left_shape[0] * left_shape[1] * left_shape[2];
    let sources = left_shape[3];
    let mut dleft = vec![0.0f64; tensor::numel(left_shape)?];
    let mut dright = vec![0.0f64; tensor::numel(left_shape)?];
    for row in 0..rows {
        for left_index in 0..sources {
            for right_index in 0..sources {
                let flat = (row * sources + left_index) * sources + right_index;
                if mask[flat] {
                    let gradient = delta[flat];
                    dleft[row * sources + left_index] += gradient;
                    dright[row * sources + right_index] += gradient;
                }
            }
        }
    }
    accumulate(grads, left, &dleft);
    accumulate(grads, right, &dright);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{matmul, outer_add_masked};
    use crate::error::Error;
    use crate::tape::test_util::check_grad;
    use crate::tape::{Check, Tape};

    #[test]
    fn matmul_matches_naive_loop() {
        let mut tape = Tape::new();
        let a = tape
            .leaf("a", &Check::Full, vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .unwrap();
        let b = tape
            .leaf("b", &Check::Full, vec![2, 2], vec![5.0, 6.0, 7.0, 8.0])
            .unwrap();
        let out = matmul(&mut tape, "matmul", &Check::Full, a, b).unwrap();
        assert_eq!(tape.value(out).unwrap().data(), &[19.0, 22.0, 43.0, 50.0]);
        assert!(matmul(&mut tape, "bad", &Check::Full, a, a).is_ok());
        let mismatched = tape
            .leaf("mismatched", &Check::Full, vec![2, 3, 2], vec![0.0; 12])
            .unwrap();
        assert!(matches!(
            matmul(&mut tape, "bad", &Check::Full, a, mismatched),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn batched_matmul_matches_per_batch_products() {
        let mut tape = Tape::new();
        let a = tape
            .leaf(
                "a",
                &Check::Full,
                vec![2, 2, 2],
                vec![1.0, 2.0, 3.0, 4.0, 0.5, -0.5, 1.5, 0.0],
            )
            .unwrap();
        let b = tape
            .leaf(
                "b",
                &Check::Full,
                vec![2, 2, 2],
                vec![1.0, 0.0, 0.0, 1.0, 2.0, 1.0, -1.0, 3.0],
            )
            .unwrap();
        let out = matmul(&mut tape, "matmul", &Check::Full, a, b).unwrap();
        assert_eq!(tape.shape(out), Some(&[2, 2, 2][..]));
        assert_eq!(
            tape.value(out).unwrap().data(),
            &[1.0, 2.0, 3.0, 4.0, 1.5, -1.0, 3.0, 1.5]
        );
    }

    #[test]
    fn matmul_gradient_matches_finite_differences() {
        let error = check_grad(
            &[
                (
                    vec![2, 2, 3],
                    vec![
                        0.3, -0.7, 1.1, 0.2, -1.3, 0.9, 0.5, -0.4, 0.8, -1.2, 0.6, -0.9,
                    ],
                ),
                (
                    vec![2, 3, 2],
                    vec![
                        0.2, -0.5, 0.7, 0.1, -0.3, 0.4, 0.6, -0.2, 0.9, -0.8, 0.3, -0.1,
                    ],
                ),
            ],
            |tape, ids| matmul(tape, "matmul", &Check::Full, ids[0], ids[1]).unwrap(),
        );
        assert!(error <= 1e-9, "matmul gradient error {error}");
    }

    #[test]
    fn outer_add_masked_masks_illegal_pairs_and_keeps_legal_sums() {
        let mut tape = Tape::new();
        // rows = 1, sources = 2
        let left = tape
            .leaf("left", &Check::Full, vec![1, 1, 1, 2], vec![1.0, 2.0])
            .unwrap();
        let right = tape
            .leaf("right", &Check::Full, vec![1, 1, 1, 2], vec![10.0, 20.0])
            .unwrap();
        let mask = [false, true, true, false];
        let out =
            outer_add_masked(&mut tape, "pair scores", &Check::Full, left, right, &mask).unwrap();
        assert_eq!(tape.value(out).unwrap().data(), &[0.0, 21.0, 12.0, 0.0]);
    }

    #[test]
    fn illegal_overflow_is_never_added() {
        let mut tape = Tape::new();
        let left = tape
            .leaf("left", &Check::Full, vec![1, 1, 1, 2], vec![1e308, -1e308])
            .unwrap();
        let right = tape
            .leaf("right", &Check::Full, vec![1, 1, 1, 2], vec![1e308, -1e308])
            .unwrap();
        // Legal cross terms are exactly 0; diagonal terms would be ±inf.
        let mask = [false, true, true, false];
        let out =
            outer_add_masked(&mut tape, "pair scores", &Check::Full, left, right, &mask).unwrap();
        assert_eq!(tape.value(out).unwrap().data(), &[0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn legal_overflow_reports_the_edge_label() {
        let mut tape = Tape::new();
        let left = tape
            .leaf("left", &Check::Full, vec![1, 1, 1, 2], vec![1e308, 0.0])
            .unwrap();
        let right = tape
            .leaf("right", &Check::Full, vec![1, 1, 1, 2], vec![1e308, 0.0])
            .unwrap();
        let mask = [true, false, false, false];
        let error = outer_add_masked(&mut tape, "pair scores", &Check::Full, left, right, &mask)
            .unwrap_err();
        assert_eq!(
            error,
            Error::NonFinite("ordered pair edge scores".to_owned())
        );
    }

    #[test]
    fn outer_add_masked_gradient_matches_finite_differences() {
        let left_shape = vec![1, 1, 2, 2];
        let right_shape = vec![1, 1, 2, 2];
        let mask = vec![false, true, true, false, true, false, false, true];
        let error = check_grad(
            &[
                (left_shape, vec![0.3, -0.7, 1.1, 0.2]),
                (right_shape, vec![-0.4, 0.9, 0.5, -1.3]),
            ],
            |tape, ids| {
                outer_add_masked(tape, "pair scores", &Check::Full, ids[0], ids[1], &mask).unwrap()
            },
        );
        assert!(error <= 1e-9, "outer_add_masked gradient error {error}");
    }
}
