//! Elementwise, broadcast, activation, concat, and softmax operators.

use super::{Check, NodeId, Tape, Vjp, accumulate};
use crate::error::{Error, Result};
use crate::math;
use crate::tensor;

/// NumPy-style broadcast shape of two operands.
pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0usize; rank];
    for position in 0..rank {
        let a_dim = if position < rank - a.len() {
            1
        } else {
            a[position - (rank - a.len())]
        };
        let b_dim = if position < rank - b.len() {
            1
        } else {
            b[position - (rank - b.len())]
        };
        out[position] = if a_dim == b_dim {
            a_dim
        } else if a_dim == 1 {
            b_dim
        } else if b_dim == 1 {
            a_dim
        } else {
            return Err(Error::Shape(format!(
                "shapes {a:?} and {b:?} are not broadcast-compatible"
            )));
        };
    }
    Ok(out)
}

/// Flat offset into `target` for one flat index of `out_shape`, applying
/// right-aligned singleton broadcasting.
fn broadcast_offset(flat: usize, out_shape: &[usize], target: &[usize]) -> usize {
    // No heap allocations per scalar. The common [rows, 1] gate is
    // shared over the last axis and has a contiguous row index.
    if out_shape == target {
        return flat;
    }
    if let ([m, n], [r, 1]) = (out_shape, target) {
        if m == r && *n != 0 {
            return flat / n;
        }
    }
    let mut remainder = flat;
    let mut offset = 0;
    let mut stride = 1;
    for (&src, &dst) in out_shape.iter().rev().zip(target.iter().rev()) {
        if src != 0 {
            if dst != 1 {
                offset += (remainder % src) * stride;
            }
            remainder /= src;
        }
        stride *= dst;
    }
    offset
}

/// Sum `delta` (shaped `out_shape`) back down to `target`, summing over every
/// axis that broadcasting expanded.
fn sum_to_shape(delta: &[f64], out_shape: &[usize], target: &[usize]) -> Vec<f64> {
    let mut summed = vec![0.0f64; target.iter().product()];
    for (flat, value) in delta.iter().enumerate() {
        summed[broadcast_offset(flat, out_shape, target)] += value;
    }
    summed
}

fn equal_shapes(tape: &Tape, label: &str, a: NodeId, b: NodeId) -> Result<Vec<usize>> {
    let a_shape = tape.node_shape(a);
    let b_shape = tape.node_shape(b);
    if a_shape != b_shape {
        return Err(Error::Shape(format!(
            "{label} operands must have identical shapes, got {a_shape:?} and {b_shape:?}"
        )));
    }
    Ok(a_shape.to_vec())
}

/// Elementwise `a + b`.
pub(crate) fn add(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    a: NodeId,
    b: NodeId,
) -> Result<NodeId> {
    let shape = equal_shapes(tape, label, a, b)?;
    let value: Vec<f64> = tape
        .node_value(a)
        .data()
        .iter()
        .zip(tape.node_value(b).data())
        .map(|(left, right)| left + right)
        .collect();
    tape.push(label, check, shape, value, Vjp::Add { a, b })
}

/// Elementwise `x * k` for a scalar `k`.
pub(crate) fn scale(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    k: f64,
) -> Result<NodeId> {
    let shape = tape.node_shape(x).to_vec();
    let value: Vec<f64> = tape
        .node_value(x)
        .data()
        .iter()
        .map(|value| value * k)
        .collect();
    tape.push(label, check, shape, value, Vjp::Scale { x, k })
}

/// Elementwise `x * k + b`.
pub(crate) fn affine(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    k: f64,
    b: f64,
) -> Result<NodeId> {
    let shape = tape.node_shape(x).to_vec();
    let value: Vec<f64> = tape
        .node_value(x)
        .data()
        .iter()
        .map(|value| value * k + b)
        .collect();
    tape.push(label, check, shape, value, Vjp::Affine { x, k, b })
}

/// Elementwise `a * b`.
pub(crate) fn mul(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    a: NodeId,
    b: NodeId,
) -> Result<NodeId> {
    let shape = equal_shapes(tape, label, a, b)?;
    let value: Vec<f64> = tape
        .node_value(a)
        .data()
        .iter()
        .zip(tape.node_value(b).data())
        .map(|(left, right)| left * right)
        .collect();
    tape.push(label, check, shape, value, Vjp::Mul { a, b })
}

/// Broadcasting `a + b`.
pub(crate) fn broadcast_add(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    a: NodeId,
    b: NodeId,
) -> Result<NodeId> {
    let a_shape = tape.node_shape(a).to_vec();
    let b_shape = tape.node_shape(b).to_vec();
    let shape = broadcast_shape(&a_shape, &b_shape)?;
    let count = tensor::numel(&shape)?;
    let value: Vec<f64> = {
        let a_data = tape.node_value(a).data();
        let b_data = tape.node_value(b).data();
        (0..count)
            .map(|flat| {
                a_data[broadcast_offset(flat, &shape, &a_shape)]
                    + b_data[broadcast_offset(flat, &shape, &b_shape)]
            })
            .collect()
    };
    tape.push(label, check, shape, value, Vjp::BroadcastAdd { a, b })
}

/// Broadcasting `a * b`.
pub(crate) fn broadcast_mul(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    a: NodeId,
    b: NodeId,
) -> Result<NodeId> {
    let a_shape = tape.node_shape(a).to_vec();
    let b_shape = tape.node_shape(b).to_vec();
    let shape = broadcast_shape(&a_shape, &b_shape)?;
    let count = tensor::numel(&shape)?;
    let value: Vec<f64> = {
        let a_data = tape.node_value(a).data();
        let b_data = tape.node_value(b).data();
        (0..count)
            .map(|flat| {
                a_data[broadcast_offset(flat, &shape, &a_shape)]
                    * b_data[broadcast_offset(flat, &shape, &b_shape)]
            })
            .collect()
    };
    tape.push(label, check, shape, value, Vjp::BroadcastMul { a, b })
}

/// Broadcast `x` to an explicit target shape.
pub(crate) fn broadcast_to(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    target: Vec<usize>,
) -> Result<NodeId> {
    let shape = tape.node_shape(x).to_vec();
    let combined = broadcast_shape(&shape, &target)?;
    if combined != target {
        return Err(Error::Shape(format!(
            "cannot broadcast {shape:?} to {target:?}; broadcast result would be {combined:?}"
        )));
    }
    let count = tensor::numel(&target)?;
    let value: Vec<f64> = {
        let data = tape.node_value(x).data();
        (0..count)
            .map(|flat| data[broadcast_offset(flat, &target, &shape)])
            .collect()
    };
    tape.push(label, check, target, value, Vjp::BroadcastTo { x })
}

/// Elementwise `tanh(x)`.
pub(crate) fn tanh(tape: &mut Tape, label: &str, check: &Check, x: NodeId) -> Result<NodeId> {
    let shape = tape.node_shape(x).to_vec();
    let value: Vec<f64> = tape
        .node_value(x)
        .data()
        .iter()
        .map(|value| value.tanh())
        .collect();
    tape.push(label, check, shape, value, Vjp::Tanh { x })
}

/// Elementwise sigmoid.
pub(crate) fn sigmoid(tape: &mut Tape, label: &str, check: &Check, x: NodeId) -> Result<NodeId> {
    let shape = tape.node_shape(x).to_vec();
    let value: Vec<f64> = tape
        .node_value(x)
        .data()
        .iter()
        .map(|value| math::sigmoid(*value))
        .collect();
    tape.push(label, check, shape, value, Vjp::Sigmoid { x })
}

/// Single-pass elementwise function and its local derivative.
pub(crate) fn pointwise(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    f: impl Fn(f64) -> (f64, f64),
) -> Result<NodeId> {
    let shape = tape.node_shape(x).to_vec();
    let (value, derivative) = tape.node_value(x).data().iter().copied().map(f).unzip();
    tape.push(label, check, shape, value, Vjp::Pointwise { x, derivative })
}

/// Elementwise exact GELU.
pub(crate) fn gelu(tape: &mut Tape, label: &str, check: &Check, x: NodeId) -> Result<NodeId> {
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    if tape.accelerate {
        return pointwise(tape, label, check, x, math::erf::gelu_pair);
    }
    let shape = tape.node_shape(x).to_vec();
    let value: Vec<f64> = tape
        .node_value(x)
        .data()
        .iter()
        .map(|value| math::erf::gelu(*value))
        .collect();
    tape.push(label, check, shape, value, Vjp::Gelu { x })
}

/// Concatenate two tensors along the last axis.
pub(crate) fn concat_last(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    a: NodeId,
    b: NodeId,
) -> Result<NodeId> {
    let a_shape = tape.node_shape(a).to_vec();
    let b_shape = tape.node_shape(b).to_vec();
    if a_shape.is_empty() || b_shape.is_empty() || a_shape.len() != b_shape.len() {
        return Err(Error::Shape(format!(
            "{label} operands must have the same non-zero rank, got {a_shape:?} and {b_shape:?}"
        )));
    }
    let rank = a_shape.len();
    if a_shape[..rank - 1] != b_shape[..rank - 1] {
        return Err(Error::Shape(format!(
            "{label} operands must share leading dimensions, got {a_shape:?} and {b_shape:?}"
        )));
    }
    let a_last = a_shape[rank - 1];
    let b_last = b_shape[rank - 1];
    let mut out_shape = a_shape.clone();
    out_shape[rank - 1] = a_last + b_last;
    let row_width = a_last + b_last;
    let rows = out_shape[..rank - 1].iter().product::<usize>();
    let mut value = Vec::with_capacity(rows * row_width);
    {
        let a_data = tape.node_value(a).data();
        let b_data = tape.node_value(b).data();
        for row in 0..rows {
            value.extend_from_slice(&a_data[row * a_last..(row + 1) * a_last]);
            value.extend_from_slice(&b_data[row * b_last..(row + 1) * b_last]);
        }
    }
    tape.push(label, check, out_shape, value, Vjp::ConcatLast { a, b })
}

/// Row-wise softmax over the last axis of a rank-2 tensor.
pub(crate) fn softmax(tape: &mut Tape, label: &str, check: &Check, x: NodeId) -> Result<NodeId> {
    let shape = tape.node_shape(x).to_vec();
    if shape.len() != 2 {
        return Err(Error::Shape(format!(
            "{label} expects a rank-2 [rows, cols] input, got {shape:?}"
        )));
    }
    let (rows, cols) = (shape[0], shape[1]);
    let mut value = Vec::with_capacity(rows * cols);
    {
        let data = tape.node_value(x).data();
        for row in 0..rows {
            let row_values = math::softmax_forward(&data[row * cols..(row + 1) * cols])?;
            value.extend_from_slice(&row_values);
        }
    }
    tape.push(label, check, shape, value, Vjp::Softmax { x })
}

/// Masked softmax over the last axis.
///
/// `mask` has the same flat length as `x`; rows are contiguous groups of
/// `shape.last()` entries, and fully masked rows are exact zeros.
pub(crate) fn masked_softmax(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    mask: &[bool],
) -> Result<NodeId> {
    let shape = tape.node_shape(x).to_vec();
    if shape.is_empty() {
        return Err(Error::Shape(format!(
            "{label} expects a tensor with at least one dimension"
        )));
    }
    let cols = *shape.last().expect("shape is non-empty");
    let count = tensor::numel(&shape)?;
    let rows = count.checked_div(cols).unwrap_or(0);
    let value = math::masked_softmax_forward(tape.node_value(x).data(), mask, rows, cols)?;
    tape.push(
        label,
        check,
        shape,
        value,
        Vjp::MaskedSoftmax {
            x,
            mask: mask.to_vec(),
            cols,
        },
    )
}

// ---------------------------------------------------------------------------
// VJP rules
// ---------------------------------------------------------------------------

pub(crate) fn vjp_add(
    _tape: &Tape,
    delta: &[f64],
    a: NodeId,
    b: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    accumulate(grads, a, delta);
    accumulate(grads, b, delta);
    Ok(())
}

pub(crate) fn vjp_scale(
    _tape: &Tape,
    delta: &[f64],
    x: NodeId,
    k: f64,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let contribution: Vec<f64> = delta.iter().map(|value| value * k).collect();
    accumulate(grads, x, &contribution);
    Ok(())
}

pub(crate) fn vjp_mul(
    tape: &Tape,
    delta: &[f64],
    a: NodeId,
    b: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let a_data = tape.node_value(a).data();
    let b_data = tape.node_value(b).data();
    let da: Vec<f64> = delta.iter().zip(b_data).map(|(g, v)| g * v).collect();
    let db: Vec<f64> = delta.iter().zip(a_data).map(|(g, v)| g * v).collect();
    accumulate(grads, a, &da);
    accumulate(grads, b, &db);
    Ok(())
}

pub(crate) fn vjp_broadcast_add(
    tape: &Tape,
    node_shape: &[usize],
    delta: &[f64],
    a: NodeId,
    b: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let a_shape = tape.node_shape(a);
    let da = sum_to_shape(delta, node_shape, a_shape);
    accumulate(grads, a, &da);
    let b_shape = tape.node_shape(b);
    let db = sum_to_shape(delta, node_shape, b_shape);
    accumulate(grads, b, &db);
    Ok(())
}

pub(crate) fn vjp_broadcast_mul(
    tape: &Tape,
    node_shape: &[usize],
    delta: &[f64],
    a: NodeId,
    b: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let a_shape = tape.node_shape(a).to_vec();
    let b_shape = tape.node_shape(b).to_vec();
    {
        let b_data = tape.node_value(b).data();
        let product: Vec<f64> = delta
            .iter()
            .enumerate()
            .map(|(flat, g)| g * b_data[broadcast_offset(flat, node_shape, &b_shape)])
            .collect();
        let da = sum_to_shape(&product, node_shape, &a_shape);
        accumulate(grads, a, &da);
    }
    {
        let a_data = tape.node_value(a).data();
        let product: Vec<f64> = delta
            .iter()
            .enumerate()
            .map(|(flat, g)| g * a_data[broadcast_offset(flat, node_shape, &a_shape)])
            .collect();
        let db = sum_to_shape(&product, node_shape, &b_shape);
        accumulate(grads, b, &db);
    }
    Ok(())
}

pub(crate) fn vjp_broadcast_to(
    tape: &Tape,
    node_shape: &[usize],
    delta: &[f64],
    x: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let from_shape = tape.node_shape(x);
    let dx = sum_to_shape(delta, node_shape, from_shape);
    accumulate(grads, x, &dx);
    Ok(())
}

pub(crate) fn vjp_tanh(
    tape: &Tape,
    delta: &[f64],
    x: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    // Recompute y = tanh(x) from the input; the VJP stores only the input id.
    let dx: Vec<f64> = delta
        .iter()
        .zip(tape.node_value(x).data())
        .map(|(g, input)| {
            let y = input.tanh();
            g * (1.0 - y * y)
        })
        .collect();
    accumulate(grads, x, &dx);
    Ok(())
}

pub(crate) fn vjp_sigmoid(
    tape: &Tape,
    delta: &[f64],
    x: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    // Recompute y = sigmoid(x) from the input; the VJP stores only the input id.
    let dx: Vec<f64> = delta
        .iter()
        .zip(tape.node_value(x).data())
        .map(|(g, input)| {
            let y = math::sigmoid(*input);
            g * y * (1.0 - y)
        })
        .collect();
    accumulate(grads, x, &dx);
    Ok(())
}

pub(crate) fn vjp_gelu(
    tape: &Tape,
    delta: &[f64],
    x: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let x_data = tape.node_value(x).data();
    let dx: Vec<f64> = delta
        .iter()
        .zip(x_data)
        .map(|(g, value)| g * math::erf::gelu_deriv(*value))
        .collect();
    accumulate(grads, x, &dx);
    Ok(())
}

pub(crate) fn vjp_concat_last(
    tape: &Tape,
    delta: &[f64],
    a: NodeId,
    b: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let a_shape = tape.node_shape(a);
    let b_shape = tape.node_shape(b);
    let a_last = a_shape[a_shape.len() - 1];
    let b_last = b_shape[b_shape.len() - 1];
    let row_width = a_last + b_last;
    let rows = delta.len().checked_div(row_width).unwrap_or(0);
    let mut da = Vec::with_capacity(rows * a_last);
    let mut db = Vec::with_capacity(rows * b_last);
    for row in 0..rows {
        let start = row * row_width;
        da.extend_from_slice(&delta[start..start + a_last]);
        db.extend_from_slice(&delta[start + a_last..start + row_width]);
    }
    accumulate(grads, a, &da);
    accumulate(grads, b, &db);
    Ok(())
}

pub(crate) fn vjp_softmax(
    tape: &Tape,
    delta: &[f64],
    x: NodeId,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    // Recompute y = softmax(x) from the input; the VJP stores only the input id.
    let shape = tape.node_shape(x);
    let (rows, cols) = (shape[0], shape[1]);
    let x_data = tape.node_value(x).data();
    let mut dx = vec![0.0f64; delta.len()];
    for row in 0..rows {
        let start = row * cols;
        let y = math::softmax_forward(&x_data[start..start + cols])?;
        let mut dot = 0.0f64;
        for column in 0..cols {
            dot += delta[start + column] * y[column];
        }
        for column in 0..cols {
            dx[start + column] = y[column] * (delta[start + column] - dot);
        }
    }
    accumulate(grads, x, &dx);
    Ok(())
}

pub(crate) fn vjp_masked_softmax(
    tape: &Tape,
    delta: &[f64],
    x: NodeId,
    mask: &[bool],
    cols: usize,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    // Recompute y = masked_softmax(x) from the input; the VJP stores only the
    // input id and the mask.
    let x_data = tape.node_value(x).data();
    let mut dx = vec![0.0f64; delta.len()];
    if let Some(rows) = delta.len().checked_div(cols) {
        for row in 0..rows {
            let start = row * cols;
            let y = math::masked_softmax_forward(
                &x_data[start..start + cols],
                &mask[start..start + cols],
                1,
                cols,
            )?;
            let mut dot = 0.0f64;
            for column in 0..cols {
                if mask[start + column] {
                    dot += delta[start + column] * y[column];
                }
            }
            for column in 0..cols {
                if mask[start + column] {
                    dx[start + column] = y[column] * (delta[start + column] - dot);
                }
            }
        }
    }
    accumulate(grads, x, &dx);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        add, affine, broadcast_add, broadcast_mul, broadcast_to, concat_last, gelu, masked_softmax,
        mul, scale, sigmoid, softmax, tanh,
    };
    use crate::error::Error;
    use crate::tape::test_util::check_grad;
    use crate::tape::{Check, Tape};

    const TOLERANCE: f64 = 1e-9;

    #[test]
    fn flat_broadcast_offsets_and_reduction() {
        for i in 0..24 {
            assert_eq!(
                super::broadcast_offset(i, &[2, 3, 4], &[1, 3, 1]),
                i / 4 % 3
            );
            assert_eq!(super::broadcast_offset(i, &[2, 3, 4], &[3, 4]), i % 12);
            assert_eq!(
                super::broadcast_offset(i, &[2, 3, 4], &[2, 1, 4]),
                i / 12 * 4 + i % 4
            );
            assert_eq!(super::broadcast_offset(i, &[6, 4], &[6, 1]), i / 4);
            assert_eq!(super::broadcast_offset(i, &[6, 4], &[]), 0);
        }
        assert_eq!(
            super::sum_to_shape(&[1.; 24], &[6, 4], &[6, 1]),
            vec![4.; 6]
        );
        assert_eq!(super::sum_to_shape(&[], &[0, 4], &[1, 4]), vec![0.; 4]);
    }

    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    #[test]
    fn gelu_cache_preserves_outputs_and_gradients() {
        let run = |fast| {
            let mut tape = Tape::default();
            tape.accelerate = fast;
            let mut data = (-512..=512).map(|i| i as f64 / 32.).collect::<Vec<_>>();
            data.extend([f64::MIN_POSITIVE, -0., f64::from_bits(1)]);
            let n = data.len();
            let x = tape.constant(vec![n], data).unwrap();
            let y = gelu(&mut tape, "gelu", &Check::Full, x).unwrap();
            let g = tape
                .backward(&[(y, (0..n).map(|i| (i as f64).cos()).collect())])
                .unwrap();
            (
                tape.node_value(y).data().to_vec(),
                g[x.index()].clone().unwrap(),
            )
        };
        assert_eq!(run(false), run(true));
    }

    #[test]
    fn add_scale_affine_mul_gradients() {
        let error = check_grad(
            &[
                (vec![2, 2], vec![0.3, -0.7, 1.1, 0.2]),
                (vec![2, 2], vec![-0.4, 0.9, 0.5, -1.3]),
            ],
            |tape, ids| add(tape, "add", &Check::Full, ids[0], ids[1]).unwrap(),
        );
        assert!(error <= TOLERANCE, "add gradient error {error}");

        let error = check_grad(&[(vec![3], vec![0.3, -0.7, 1.1])], |tape, ids| {
            scale(tape, "scale", &Check::Full, ids[0], 1.7).unwrap()
        });
        assert!(error <= TOLERANCE, "scale gradient error {error}");

        let error = check_grad(&[(vec![3], vec![0.3, -0.7, 1.1])], |tape, ids| {
            affine(tape, "affine", &Check::Full, ids[0], -0.8, 0.4).unwrap()
        });
        assert!(error <= TOLERANCE, "affine gradient error {error}");

        let error = check_grad(
            &[
                (vec![2, 2], vec![0.3, -0.7, 1.1, 0.2]),
                (vec![2, 2], vec![-0.4, 0.9, 0.5, -1.3]),
            ],
            |tape, ids| mul(tape, "mul", &Check::Full, ids[0], ids[1]).unwrap(),
        );
        assert!(error <= TOLERANCE, "mul gradient error {error}");
    }

    #[test]
    fn broadcast_add_mul_and_to_gradients() {
        let left = vec![0.3, -0.7];
        let right = vec![0.5, -0.2, 1.1];
        let error = check_grad(
            &[(vec![2, 1], left.clone()), (vec![1, 3], right.clone())],
            |tape, ids| broadcast_add(tape, "badd", &Check::Full, ids[0], ids[1]).unwrap(),
        );
        assert!(error <= TOLERANCE, "broadcast_add gradient error {error}");

        let error = check_grad(&[(vec![2, 1], left), (vec![1, 3], right)], |tape, ids| {
            broadcast_mul(tape, "bmul", &Check::Full, ids[0], ids[1]).unwrap()
        });
        assert!(error <= TOLERANCE, "broadcast_mul gradient error {error}");

        let error = check_grad(&[(vec![2, 1], vec![0.3, -0.7])], |tape, ids| {
            broadcast_to(tape, "bto", &Check::Full, ids[0], vec![2, 3]).unwrap()
        });
        assert!(error <= TOLERANCE, "broadcast_to gradient error {error}");

        let mut tape = Tape::new();
        let x = tape
            .leaf("x", &Check::Full, vec![2, 1], vec![0.3, -0.7])
            .unwrap();
        let expanded = broadcast_to(&mut tape, "bto", &Check::Full, x, vec![2, 3]).unwrap();
        assert_eq!(
            tape.value(expanded).unwrap().data(),
            &[0.3, 0.3, 0.3, -0.7, -0.7, -0.7]
        );
        assert!(broadcast_to(&mut tape, "bad", &Check::Full, x, vec![3, 3]).is_err());
    }

    #[test]
    fn activation_gradients() {
        let values = vec![-1.5, -0.3, 0.4, 1.2];
        let error = check_grad(&[(vec![4], values.clone())], |tape, ids| {
            tanh(tape, "tanh", &Check::Full, ids[0]).unwrap()
        });
        assert!(error <= TOLERANCE, "tanh gradient error {error}");

        let error = check_grad(&[(vec![4], values.clone())], |tape, ids| {
            sigmoid(tape, "sigmoid", &Check::Full, ids[0]).unwrap()
        });
        assert!(error <= TOLERANCE, "sigmoid gradient error {error}");

        let error = check_grad(&[(vec![4], values)], |tape, ids| {
            gelu(tape, "gelu", &Check::Full, ids[0]).unwrap()
        });
        assert!(error <= TOLERANCE, "gelu gradient error {error}");
    }

    #[test]
    fn concat_last_slices_both_operands() {
        let mut tape = Tape::new();
        let a = tape
            .leaf("a", &Check::Full, vec![1, 2], vec![1.0, 2.0])
            .unwrap();
        let b = tape
            .leaf("b", &Check::Full, vec![1, 2], vec![3.0, 4.0])
            .unwrap();
        let out = concat_last(&mut tape, "concat", &Check::Full, a, b).unwrap();
        assert_eq!(tape.shape(out), Some(&[1, 4][..]));
        assert_eq!(tape.value(out).unwrap().data(), &[1.0, 2.0, 3.0, 4.0]);
        let grads = tape
            .backward(&[(out, vec![10.0, 20.0, 30.0, 40.0])])
            .unwrap();
        assert_eq!(grads[a.index()].as_deref(), Some(&[10.0, 20.0][..]));
        assert_eq!(grads[b.index()].as_deref(), Some(&[30.0, 40.0][..]));

        let error = check_grad(
            &[
                (vec![2, 2], vec![0.3, -0.7, 1.1, 0.2]),
                (vec![2, 3], vec![-0.4, 0.9, 0.5, -1.3, 0.6, -0.2]),
            ],
            |tape, ids| concat_last(tape, "concat", &Check::Full, ids[0], ids[1]).unwrap(),
        );
        assert!(error <= TOLERANCE, "concat_last gradient error {error}");

        let mismatched = tape
            .leaf("mismatched", &Check::Full, vec![2, 2], vec![0.0; 4])
            .unwrap();
        assert!(matches!(
            concat_last(&mut tape, "bad", &Check::Full, a, mismatched),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn softmax_and_masked_softmax_gradients() {
        let error = check_grad(
            &[(vec![2, 3], vec![0.3, -0.7, 1.1, 0.2, -1.3, 0.9])],
            |tape, ids| softmax(tape, "softmax", &Check::Full, ids[0]).unwrap(),
        );
        assert!(error <= TOLERANCE, "softmax gradient error {error}");

        let mask = [true, false, true, false, true, false];
        let error = check_grad(
            &[(vec![2, 3], vec![0.3, -0.7, 1.1, 0.2, -1.3, 0.9])],
            |tape, ids| masked_softmax(tape, "masked", &Check::Full, ids[0], &mask).unwrap(),
        );
        assert!(error <= TOLERANCE, "masked softmax gradient error {error}");
    }

    #[test]
    fn masked_softmax_ignores_masked_nan_and_reports_valid_nan() {
        let mut tape = Tape::new();
        let scores = tape
            .leaf("scores", &Check::None, vec![3], vec![f64::NAN, 0.5, 0.7])
            .unwrap();
        let weights = masked_softmax(
            &mut tape,
            "masked",
            &Check::Full,
            scores,
            &[false, true, true],
        )
        .unwrap();
        assert_eq!(tape.value(weights).unwrap().data()[0], 0.0);
        let total: f64 = tape.value(weights).unwrap().data().iter().sum();
        assert!((total - 1.0).abs() < 1e-15);

        let invalid = tape
            .leaf("invalid", &Check::None, vec![3], vec![f64::NAN, 0.5, 0.7])
            .unwrap();
        let error = masked_softmax(
            &mut tape,
            "masked",
            &Check::Full,
            invalid,
            &[true, true, false],
        )
        .unwrap_err();
        assert_eq!(error, Error::NonFinite("valid softmax scores".to_owned()));
    }

    #[test]
    fn fully_masked_softmax_is_exact_zero() {
        let mut tape = Tape::new();
        let scores = tape
            .leaf("scores", &Check::Full, vec![3], vec![1.0, 2.0, 3.0])
            .unwrap();
        let weights = masked_softmax(
            &mut tape,
            "masked",
            &Check::Full,
            scores,
            &[false, false, false],
        )
        .unwrap();
        assert_eq!(tape.value(weights).unwrap().data(), &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn shape_errors_are_reported() {
        let mut tape = Tape::new();
        let a = tape
            .leaf("a", &Check::Full, vec![2], vec![1.0, 2.0])
            .unwrap();
        let b = tape
            .leaf("b", &Check::Full, vec![3], vec![1.0, 2.0, 3.0])
            .unwrap();
        assert!(matches!(
            add(&mut tape, "bad", &Check::Full, a, b),
            Err(Error::Shape(_))
        ));
        let cube = tape
            .leaf("cube", &Check::Full, vec![1, 2, 3], vec![0.0; 6])
            .unwrap();
        assert!(matches!(
            softmax(&mut tape, "bad", &Check::Full, cube),
            Err(Error::Shape(_))
        ));
    }
}
