//! Shape, permutation, gather/scatter, and reduction operators.

use super::{Check, NodeId, Tape, Vjp, accumulate};
use crate::error::{Error, Result};
use crate::tensor;

/// View `x` with a new row-major shape of the same element count.
pub(crate) fn reshape(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    new_shape: Vec<usize>,
) -> Result<NodeId> {
    let in_shape = tape.node_shape(x).to_vec();
    let in_count = tensor::numel(&in_shape)?;
    let out_count = tensor::numel(&new_shape)?;
    if in_count != out_count {
        return Err(Error::Shape(format!(
            "{label} reshape from {in_shape:?} ({in_count} elements) to {new_shape:?} \
             ({out_count} elements) changes the element count"
        )));
    }
    tape.push_reshape_view(label, check, x, new_shape, Vjp::Reshape { x, in_shape })
}

/// Exact copy for the two common cases [batch, a, b, ...] to
/// [batch, b, a, ...]. Forward and pullback use the same involution.
fn swap_middle(src: &[f64], dest: &mut [f64], shape: &[usize], perm: &[usize]) -> bool {
    if perm != [0, 2, 1] && perm != [0, 2, 1, 3] {
        return false;
    }
    if src.is_empty() {
        return true;
    }
    let (a, b, w) = (shape[1], shape[2], shape.get(3).copied().unwrap_or(1));
    let block = a * b * w;
    for (from, to) in src.chunks_exact(block).zip(dest.chunks_exact_mut(block)) {
        if w == 1 {
            for (i, row) in from.chunks_exact(b).enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    to[j * a + i] = v;
                }
            }
        } else {
            for (i, row) in from.chunks_exact(b * w).enumerate() {
                for (j, v) in row.chunks_exact(w).enumerate() {
                    to[(j * a + i) * w..][..w].copy_from_slice(v);
                }
            }
        }
    }
    true
}

/// Permute axes. `perm[i]` is the input axis placed at output axis `i`.
pub(crate) fn permute(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    perm: Vec<usize>,
) -> Result<NodeId> {
    let in_shape = tape.node_shape(x).to_vec();
    let rank = in_shape.len();
    if perm.len() != rank {
        return Err(Error::Shape(format!(
            "{label} permutation {perm:?} must have rank {rank} for shape {in_shape:?}"
        )));
    }
    let mut sorted = perm.clone();
    sorted.sort_unstable();
    if sorted != (0..rank).collect::<Vec<usize>>() {
        return Err(Error::Shape(format!(
            "{label} permutation {perm:?} is not a permutation of 0..{rank}"
        )));
    }
    let out_shape: Vec<usize> = perm.iter().map(|&axis| in_shape[axis]).collect();
    let in_strides = tensor::strides(&in_shape);
    let out_strides = tensor::strides(&out_shape);
    let count = tensor::numel(&out_shape)?;
    let mut value = vec![0.0f64; count];
    let data = tape.node_value(x).data();
    if !swap_middle(data, &mut value, &in_shape, &perm) {
        for (flat, slot) in value.iter_mut().enumerate() {
            let mut remainder = flat;
            let mut in_flat = 0usize;
            for axis in 0..rank {
                let coordinate = remainder / out_strides[axis];
                remainder %= out_strides[axis];
                in_flat += coordinate * in_strides[perm[axis]];
            }
            *slot = data[in_flat];
        }
    }
    tape.push(label, check, out_shape, value, Vjp::Permute { x, perm })
}

/// Gather whole rows: input `[N, d...]` plus `idx[M]` yields `[M, d...]`.
///
/// Rank-1 inputs (`[N]`) are supported. Indices may repeat; the reverse pass
/// scatters and accumulates.
pub(crate) fn gather_rows(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    idx: &[u32],
) -> Result<NodeId> {
    let x_shape = tape.node_shape(x).to_vec();
    if x_shape.is_empty() {
        return Err(Error::Shape(format!(
            "{label} gather expects a tensor with at least one dimension"
        )));
    }
    let rows = x_shape[0];
    let row_len: usize = x_shape[1..].iter().product();
    for &index in idx {
        if index as usize >= rows {
            return Err(Error::Index(format!(
                "{label} gather index {index} is outside [0, {rows})"
            )));
        }
    }
    let mut out_shape = x_shape.clone();
    out_shape[0] = idx.len();
    let mut value = Vec::with_capacity(idx.len() * row_len);
    {
        let data = tape.node_value(x).data();
        for &index in idx {
            let start = index as usize * row_len;
            value.extend_from_slice(&data[start..start + row_len]);
        }
    }
    tape.push(
        label,
        check,
        out_shape,
        value,
        Vjp::GatherRows {
            x,
            idx: idx.to_vec(),
        },
    )
}

/// Scatter-add whole rows: input `[M, d...]` plus `idx[M]` accumulates into
/// `[num_rows, d...]`.
pub(crate) fn scatter_add_rows(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    idx: &[u32],
    num_rows: usize,
) -> Result<NodeId> {
    let x_shape = tape.node_shape(x).to_vec();
    if x_shape.is_empty() {
        return Err(Error::Shape(format!(
            "{label} scatter expects a tensor with at least one dimension"
        )));
    }
    let rows = x_shape[0];
    if idx.len() != rows {
        return Err(Error::Shape(format!(
            "{label} needs one index per input row: {} indices for {rows} rows",
            idx.len()
        )));
    }
    let row_len: usize = x_shape[1..].iter().product();
    let mut out_shape = x_shape.clone();
    out_shape[0] = num_rows;
    let mut value = vec![0.0f64; num_rows * row_len];
    {
        let data = tape.node_value(x).data();
        for (row, &index) in idx.iter().enumerate() {
            let destination = index as usize;
            if destination >= num_rows {
                return Err(Error::Index(format!(
                    "{label} scatter index {destination} is outside [0, {num_rows})"
                )));
            }
            for element in 0..row_len {
                value[destination * row_len + element] += data[row * row_len + element];
            }
        }
    }
    tape.push(
        label,
        check,
        out_shape,
        value,
        Vjp::ScatterAddRows {
            x,
            idx: idx.to_vec(),
            num_rows,
        },
    )
}

/// Gather one entry per row: input `[R, N]` plus row-major `idx[R * K]` and
/// `K` yields `[R, K]`.
pub(crate) fn gather_last(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    idx: &[u32],
    k: usize,
) -> Result<NodeId> {
    let x_shape = tape.node_shape(x).to_vec();
    if x_shape.len() != 2 {
        return Err(Error::Shape(format!(
            "{label} gather_last expects a rank-2 [rows, n] input, got {x_shape:?}"
        )));
    }
    let rows = x_shape[0];
    let n = x_shape[1];
    if idx.len() != rows * k {
        return Err(Error::Shape(format!(
            "{label} needs rows*k = {} indices, got {}",
            rows * k,
            idx.len()
        )));
    }
    for &index in idx {
        if index as usize >= n {
            return Err(Error::Index(format!(
                "{label} gather_last index {index} is outside [0, {n})"
            )));
        }
    }
    let mut value = Vec::with_capacity(rows * k);
    {
        let data = tape.node_value(x).data();
        for row in 0..rows {
            for column in 0..k {
                value.push(data[row * n + idx[row * k + column] as usize]);
            }
        }
    }
    tape.push(
        label,
        check,
        vec![rows, k],
        value,
        Vjp::GatherLast {
            x,
            idx: idx.to_vec(),
            n,
            k,
        },
    )
}

/// Sum along one axis (negative axes are allowed), removing that axis.
pub(crate) fn sum_axis(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    x: NodeId,
    axis: isize,
) -> Result<NodeId> {
    let shape = tape.node_shape(x).to_vec();
    let rank = shape.len();
    if rank == 0 {
        return Err(Error::Shape(format!(
            "{label} cannot reduce a scalar (rank 0)"
        )));
    }
    let resolved = if axis < 0 {
        axis.checked_add(rank as isize)
            .filter(|value| *value >= 0)
            .ok_or_else(|| Error::Index(format!("{label} axis {axis} is outside [0, {rank})")))?
            as usize
    } else {
        axis as usize
    };
    if resolved >= rank {
        return Err(Error::Index(format!(
            "{label} axis {resolved} is outside [0, {rank})"
        )));
    }
    let (outer, axis_len, inner) = split_axis(&shape, resolved);
    let mut out_shape = shape.clone();
    out_shape.remove(resolved);
    let mut value = vec![0.0f64; outer * inner];
    {
        let data = tape.node_value(x).data();
        for outer_index in 0..outer {
            for axis_index in 0..axis_len {
                for inner_index in 0..inner {
                    value[outer_index * inner + inner_index] +=
                        data[(outer_index * axis_len + axis_index) * inner + inner_index];
                }
            }
        }
    }
    tape.push(
        label,
        check,
        out_shape,
        value,
        Vjp::SumAxis { x, axis: resolved },
    )
}

fn split_axis(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    let outer: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    (outer, axis_len, inner)
}

// ---------------------------------------------------------------------------
// VJP rules
// ---------------------------------------------------------------------------

pub(crate) fn vjp_reshape(
    _tape: &Tape,
    delta: &[f64],
    x: NodeId,
    in_shape: &[usize],
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let expected = tensor::numel(in_shape)?;
    if delta.len() != expected {
        return Err(Error::Shape(format!(
            "reshape adjoint has {} values, expected {expected} for {in_shape:?}",
            delta.len()
        )));
    }
    accumulate(grads, x, delta);
    Ok(())
}

pub(crate) fn vjp_permute(
    tape: &Tape,
    delta: &[f64],
    x: NodeId,
    perm: &[usize],
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let in_shape = tape.node_shape(x).to_vec();
    let rank = in_shape.len();
    let out_shape: Vec<usize> = perm.iter().map(|&axis| in_shape[axis]).collect();
    let in_strides = tensor::strides(&in_shape);
    let out_strides = tensor::strides(&out_shape);
    let count = tensor::numel(&in_shape)?;
    let mut dx = vec![0.0f64; count];
    if swap_middle(delta, &mut dx, &out_shape, perm) {
        accumulate(grads, x, &dx);
        return Ok(());
    }
    for (flat, gradient) in delta.iter().enumerate() {
        let mut remainder = flat;
        let mut in_flat = 0usize;
        for axis in 0..rank {
            let coordinate = remainder / out_strides[axis];
            remainder %= out_strides[axis];
            in_flat += coordinate * in_strides[perm[axis]];
        }
        dx[in_flat] += gradient;
    }
    accumulate(grads, x, &dx);
    Ok(())
}

pub(crate) fn vjp_gather_rows(
    tape: &Tape,
    delta: &[f64],
    x: NodeId,
    idx: &[u32],
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let x_shape = tape.node_shape(x);
    let row_len: usize = x_shape[1..].iter().product();
    let mut dx = vec![0.0f64; tensor::numel(x_shape)?];
    for (row, &index) in idx.iter().enumerate() {
        let destination = index as usize * row_len;
        for element in 0..row_len {
            dx[destination + element] += delta[row * row_len + element];
        }
    }
    accumulate(grads, x, &dx);
    Ok(())
}

pub(crate) fn vjp_scatter_add_rows(
    tape: &Tape,
    delta: &[f64],
    x: NodeId,
    idx: &[u32],
    _num_rows: usize,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let x_shape = tape.node_shape(x);
    let row_len: usize = x_shape[1..].iter().product();
    let mut dx = vec![0.0f64; tensor::numel(x_shape)?];
    for (row, &index) in idx.iter().enumerate() {
        let source = index as usize * row_len;
        for element in 0..row_len {
            dx[row * row_len + element] = delta[source + element];
        }
    }
    accumulate(grads, x, &dx);
    Ok(())
}

pub(crate) fn vjp_gather_last(
    tape: &Tape,
    delta: &[f64],
    x: NodeId,
    idx: &[u32],
    n: usize,
    k: usize,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let x_shape = tape.node_shape(x);
    let rows = x_shape[0];
    let mut dx = vec![0.0f64; tensor::numel(x_shape)?];
    for row in 0..rows {
        for column in 0..k {
            dx[row * n + idx[row * k + column] as usize] += delta[row * k + column];
        }
    }
    accumulate(grads, x, &dx);
    Ok(())
}

pub(crate) fn vjp_sum_axis(
    tape: &Tape,
    delta: &[f64],
    x: NodeId,
    axis: usize,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let shape = tape.node_shape(x);
    let (outer, axis_len, inner) = split_axis(shape, axis);
    let mut dx = vec![0.0f64; tensor::numel(shape)?];
    for outer_index in 0..outer {
        for axis_index in 0..axis_len {
            for inner_index in 0..inner {
                dx[(outer_index * axis_len + axis_index) * inner + inner_index] =
                    delta[outer_index * inner + inner_index];
            }
        }
    }
    accumulate(grads, x, &dx);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{gather_last, gather_rows, permute, reshape, scatter_add_rows, sum_axis};
    use crate::tape::test_util::check_grad;
    use crate::tape::{Check, Tape};

    #[test]
    fn reshape_and_permute_match_manual_layout() {
        let mut tape = Tape::new();
        let x = tape
            .leaf(
                "x",
                &Check::Full,
                vec![2, 3],
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            )
            .unwrap();
        let reshaped = reshape(&mut tape, "reshape", &Check::Full, x, vec![3, 2]).unwrap();
        assert_eq!(
            tape.value(reshaped).unwrap().data(),
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        assert!(reshape(&mut tape, "bad", &Check::Full, x, vec![4, 2]).is_err());

        let cube = tape
            .leaf(
                "cube",
                &Check::Full,
                vec![2, 2, 2],
                (0..8).map(f64::from).collect(),
            )
            .unwrap();
        let permuted = permute(&mut tape, "permute", &Check::Full, cube, vec![2, 0, 1]).unwrap();
        assert_eq!(tape.shape(permuted), Some(&[2, 2, 2][..]));
        // out[a, b, c] = in[b, c, a]
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    let index = a * 4 + b * 2 + c;
                    let expected = (b * 4 + c * 2 + a) as f64;
                    assert_eq!(tape.value(permuted).unwrap().data()[index], expected);
                }
            }
        }
    }

    #[test]
    fn contiguous_swaps_are_involutions_for_scalar_and_wide_rows() {
        use super::swap_middle;
        for w in [1, 3, 11] {
            let shape = [2, 3, 7, w];
            let mut input = (0..42 * w).map(|i| i as f64).collect::<Vec<_>>();
            let mut output = vec![0.; input.len()];
            let p = if w == 1 {
                &[0, 2, 1][..]
            } else {
                &[0, 2, 1, 3][..]
            };
            assert!(swap_middle(&input, &mut output, &shape[..p.len()], p));
            for (i, &v) in output.iter().enumerate() {
                let k = i / w;
                assert_eq!(
                    v,
                    (((k / 21) * 21 + (k % 3) * 7 + k / 3 % 7) * w + i % w) as f64
                );
            }
            assert!(swap_middle(
                &output,
                &mut input,
                &[2, 7, 3, w][..p.len()],
                p
            ));
            assert!(input.iter().enumerate().all(|(k, &v)| v == k as f64));
        }
        assert!(swap_middle(&[], &mut [], &[0, usize::MAX, 2], &[0, 2, 1]));
    }

    #[test]
    fn reshape_reuses_storage_and_preserves_identity_gradient() {
        let mut tape = Tape::new();
        let input = tape
            .leaf(
                "input",
                &Check::Full,
                vec![2, 3],
                vec![0.5, -1.0, 2.0, 3.0, -4.0, 5.0],
            )
            .unwrap();
        let view = reshape(&mut tape, "view", &Check::Full, input, vec![3, 2]).unwrap();
        assert_eq!(
            tape.value(view).unwrap().data(),
            tape.value(input).unwrap().data()
        );
        assert_eq!(
            tape.value(view).unwrap().data().as_ptr(),
            tape.value(input).unwrap().data().as_ptr()
        );

        let cotangent = vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0];
        let gradients = tape.backward(&[(view, cotangent.clone())]).unwrap();
        assert_eq!(
            gradients[input.index()].as_deref(),
            Some(cotangent.as_slice())
        );
    }

    #[test]
    fn reshape_of_shared_parameter_does_not_mutate_or_alias_model_storage() {
        let parameter = std::sync::Arc::new(
            crate::tensor::Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
                .unwrap(),
        );
        let parameter_ptr = parameter.data().as_ptr();
        let mut tape = Tape::new();
        let leaf = tape
            .leaf_shared("parameter", &Check::Full, std::sync::Arc::clone(&parameter))
            .unwrap();
        let view = reshape(&mut tape, "view", &Check::Full, leaf, vec![3, 2]).unwrap();
        assert_eq!(tape.value(view).unwrap().data(), parameter.data());
        assert_ne!(tape.value(view).unwrap().data().as_ptr(), parameter_ptr);
        assert_eq!(parameter.data().as_ptr(), parameter_ptr);

        let cotangent = vec![6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let gradients = tape.backward(&[(view, cotangent.clone())]).unwrap();
        assert_eq!(
            gradients[leaf.index()].as_deref(),
            Some(cotangent.as_slice())
        );
    }

    #[test]
    fn gather_rows_supports_rank_one_and_repeats() {
        let mut tape = Tape::new();
        let vector = tape
            .leaf("v", &Check::Full, vec![4], vec![10.0, 11.0, 12.0, 13.0])
            .unwrap();
        let gathered = gather_rows(&mut tape, "gather", &Check::Full, vector, &[2, 0, 2]).unwrap();
        assert_eq!(tape.value(gathered).unwrap().data(), &[12.0, 10.0, 12.0]);
        assert!(gather_rows(&mut tape, "bad", &Check::Full, vector, &[4]).is_err());

        // Repeated indices accumulate adjoints.
        let grads = tape.backward(&[(gathered, vec![1.0, 1.0, 1.0])]).unwrap();
        assert_eq!(
            grads[vector.index()].as_deref(),
            Some(&[1.0, 0.0, 2.0, 0.0][..])
        );
    }

    #[test]
    fn scatter_add_rows_accumulates_duplicates() {
        let mut tape = Tape::new();
        let x = tape
            .leaf(
                "x",
                &Check::Full,
                vec![3, 2],
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            )
            .unwrap();
        let scattered =
            scatter_add_rows(&mut tape, "scatter", &Check::Full, x, &[1, 1, 3], 4).unwrap();
        assert_eq!(tape.shape(scattered), Some(&[4, 2][..]));
        assert_eq!(
            tape.value(scattered).unwrap().data(),
            &[0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 5.0, 6.0]
        );
        let grads = tape.backward(&[(scattered, vec![1.0; 8])]).unwrap();
        assert_eq!(
            grads[x.index()].as_deref(),
            Some(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0][..])
        );
        assert!(scatter_add_rows(&mut tape, "bad", &Check::Full, x, &[1, 1, 4], 4).is_err());
    }

    #[test]
    fn gather_last_matches_manual_loop() {
        let mut tape = Tape::new();
        let x = tape
            .leaf(
                "x",
                &Check::Full,
                vec![2, 3],
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            )
            .unwrap();
        let gathered =
            gather_last(&mut tape, "gather_last", &Check::Full, x, &[2, 0, 1, 1], 2).unwrap();
        assert_eq!(tape.value(gathered).unwrap().data(), &[3.0, 1.0, 5.0, 5.0]);
        let grads = tape
            .backward(&[(gathered, vec![1.0, 10.0, 100.0, 1000.0])])
            .unwrap();
        assert_eq!(
            grads[x.index()].as_deref(),
            Some(&[10.0, 0.0, 1.0, 0.0, 1100.0, 0.0][..])
        );
    }

    #[test]
    fn index_operator_gradients_match_finite_differences() {
        let error = check_grad(
            &[(vec![4, 2], vec![0.3, -0.7, 1.1, 0.2, -1.3, 0.9, 0.5, -0.4])],
            |tape, ids| {
                let gathered =
                    gather_rows(tape, "gather", &Check::Full, ids[0], &[2, 0, 2, 3]).unwrap();
                scatter_add_rows(tape, "scatter", &Check::Full, gathered, &[1, 0, 1, 2], 3).unwrap()
            },
        );
        assert!(error <= 1e-9, "gather/scatter gradient error {error}");

        let error = check_grad(
            &[
                (vec![2, 3], vec![0.3, -0.7, 1.1, 0.2, -1.3, 0.9]),
                (vec![2, 2], vec![0.25, -0.5, 0.75, -0.25]),
            ],
            |tape, ids| {
                let gathered =
                    gather_last(tape, "gather_last", &Check::Full, ids[0], &[0, 1, 0, 1], 2)
                        .unwrap();
                crate::tape::ops_elementwise::mul(tape, "mul", &Check::Full, gathered, ids[1])
                    .unwrap()
            },
        );
        assert!(error <= 1e-9, "gather_last gradient error {error}");
    }

    #[test]
    fn sum_axis_gradients_and_axes() {
        let values = vec![
            0.3, -0.7, 1.1, 0.2, -1.3, 0.9, 0.5, -0.4, 0.8, -1.2, 0.6, -0.9,
        ];
        for axis in [0isize, 1, -1] {
            let error = check_grad(&[(vec![2, 3, 2], values.clone())], |tape, ids| {
                sum_axis(tape, "sum", &Check::Full, ids[0], axis).unwrap()
            });
            assert!(error <= 1e-9, "sum_axis({axis}) gradient error {error}");
        }
        let mut tape = Tape::new();
        let x = tape
            .leaf(
                "x",
                &Check::Full,
                vec![2, 3],
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            )
            .unwrap();
        let summed = sum_axis(&mut tape, "sum", &Check::Full, x, 0).unwrap();
        assert_eq!(tape.value(summed).unwrap().data(), &[5.0, 7.0, 9.0]);
        assert!(sum_axis(&mut tape, "bad", &Check::Full, x, 2).is_err());
        assert!(sum_axis(&mut tape, "bad", &Check::Full, x, -3).is_err());
    }

    #[test]
    fn permute_gradient_matches_finite_difference() {
        let error = check_grad(
            &[(
                vec![2, 2, 2],
                (0..8).map(|value| value as f64 * 0.2).collect(),
            )],
            |tape, ids| permute(tape, "permute", &Check::Full, ids[0], vec![1, 2, 0]).unwrap(),
        );
        assert!(error <= 1e-9, "permute gradient error {error}");
    }
}
