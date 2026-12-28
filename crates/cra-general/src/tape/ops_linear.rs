//! Fused linear operator with bias.

use super::{
    Check, NodeId, Tape, Vjp, accumulate, cpu_linear_forward_with_workers, cpu_linear_worker_count,
    for_each_linear_output_chunk, for_each_linear_row_chunk,
};
use crate::error::{Error, Result};

/// `y[r, o] = sum_i x[r, i] * weight[o, i] + bias[o]`.
///
/// This is a composite operator: the reference `nn.Linear` call is a single
/// `_check_finite` point, so the output label reported to callers is the exact
/// Python name (for example `read gate projection` or `pair value output`).
pub(crate) fn linear(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    input: NodeId,
    weight: NodeId,
    bias: Option<NodeId>,
) -> Result<NodeId> {
    let input_shape = tape.node_shape(input).to_vec();
    if input_shape.len() != 2 {
        return Err(Error::Shape(format!(
            "{label} input must be rank-2 [rows, in], got {input_shape:?}"
        )));
    }
    let weight_shape = tape.node_shape(weight).to_vec();
    if weight_shape.len() != 2 {
        return Err(Error::Shape(format!(
            "{label} weight must be rank-2 [out, in], got {weight_shape:?}"
        )));
    }
    let (rows, in_dim) = (input_shape[0], input_shape[1]);
    let (out_dim, weight_in) = (weight_shape[0], weight_shape[1]);
    if weight_in != in_dim {
        return Err(Error::Shape(format!(
            "{label} input has width {in_dim} but weight has width {weight_in}"
        )));
    }
    if let Some(bias) = bias {
        let bias_shape = tape.node_shape(bias);
        if bias_shape != [out_dim] {
            return Err(Error::Shape(format!(
                "{label} bias must have shape [{out_dim}], got {bias_shape:?}"
            )));
        }
    }

    let value = {
        let x = tape.node_value(input).data();
        let w = tape.node_value(weight).data();
        let b = bias.map(|node| tape.node_value(node).data());
        let host = || {
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            if tape.accelerate && rows.saturating_mul(in_dim).saturating_mul(out_dim) >= 4096 {
                use cra_accelerate::{Op::*, product};
                if let Some(mut y) = product(x, Plain, w, Transpose, rows, out_dim, in_dim) {
                    if let Some(bias) = b {
                        for row in y.chunks_exact_mut(out_dim) {
                            for (v, &shift) in row.iter_mut().zip(bias) {
                                *v += shift;
                            }
                        }
                    }
                    return y;
                }
            }
            cpu_linear_forward_with_workers(
                x,
                w,
                b,
                rows,
                in_dim,
                out_dim,
                cpu_linear_worker_count(rows, in_dim, out_dim),
            )
        };
        #[cfg(all(feature = "cuda", unix))]
        {
            if let Some(cuda) = tape
                .cuda
                .as_ref()
                .filter(|_| rows > 0 && in_dim > 0 && out_dim > 0)
            {
                cuda.linear(x, w, b, rows, in_dim, out_dim)
                    .map_err(|error| Error::Value(format!("CUDA {label}: {error}")))?
            } else {
                host()
            }
        }
        #[cfg(not(all(feature = "cuda", unix)))]
        {
            host()
        }
    };

    tape.push(
        label,
        check,
        vec![rows, out_dim],
        value,
        Vjp::Linear {
            input,
            weight,
            bias,
        },
    )
}

pub(crate) fn vjp_linear(
    tape: &Tape,
    delta: &[f64],
    input: NodeId,
    weight: NodeId,
    bias: Option<NodeId>,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let input_shape = tape.node_shape(input);
    let (rows, in_dim) = (input_shape[0], input_shape[1]);
    let out_dim = tape.node_shape(weight)[0];
    let x = tape.node_value(input).data();
    let w = tape.node_value(weight).data();

    #[cfg(all(feature = "cuda", unix))]
    if let Some(cuda) = tape
        .cuda
        .as_ref()
        .filter(|_| rows > 0 && in_dim > 0 && out_dim > 0)
    {
        let result = cuda
            .linear_vjp(x, w, delta, rows, in_dim, out_dim, bias.is_some())
            .map_err(|error| Error::Value(format!("CUDA linear backward: {error}")))?;
        let dx: Vec<f64> = result.input.into_iter().map(f64::from).collect();
        let dw: Vec<f64> = result.weight.into_iter().map(f64::from).collect();
        accumulate(grads, input, &dx);
        accumulate(grads, weight, &dw);
        if let (Some(id), Some(db)) = (bias, result.bias) {
            let db: Vec<f64> = db.into_iter().map(f64::from).collect();
            accumulate(grads, id, &db);
        }
        return Ok(());
    }

    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    if tape.accelerate && rows.saturating_mul(in_dim).saturating_mul(out_dim) >= 4096 {
        use cra_accelerate::{Op::*, product};
        if let (Some(dx), Some(dw)) = (
            product(delta, Plain, w, Plain, rows, in_dim, out_dim),
            product(delta, Transpose, x, Plain, out_dim, in_dim, rows),
        ) {
            accumulate(grads, input, &dx);
            accumulate(grads, weight, &dw);
            if let Some(bias) = bias {
                let mut db = vec![0.; out_dim];
                for row in delta.chunks_exact(out_dim) {
                    for (v, &g) in db.iter_mut().zip(row) {
                        *v += g;
                    }
                }
                accumulate(grads, bias, &db);
            }
            return Ok(());
        }
    }
    let workers = cpu_linear_worker_count(rows, in_dim, out_dim);
    let (dx, dw, db) = vjp_linear_cpu(x, w, delta, rows, in_dim, out_dim, bias.is_some(), workers);
    accumulate(grads, input, &dx);
    accumulate(grads, weight, &dw);

    if let (Some(bias), Some(db)) = (bias, db) {
        accumulate(grads, bias, &db);
    }
    Ok(())
}

fn vjp_linear_cpu(
    input: &[f64],
    weight: &[f64],
    delta: &[f64],
    rows: usize,
    input_width: usize,
    output_width: usize,
    has_bias: bool,
    workers: usize,
) -> (Vec<f64>, Vec<f64>, Option<Vec<f64>>) {
    if workers <= 1 {
        // Keep the original loop nest for small CPU projections: besides
        // avoiding thread setup, it provides the best contiguous access for
        // the common narrow CRA projections.
        let mut dx = vec![0.0f64; rows * input_width];
        for row in 0..rows {
            for out in 0..output_width {
                let gradient = delta[row * output_width + out];
                for inner in 0..input_width {
                    dx[row * input_width + inner] += gradient * weight[out * input_width + inner];
                }
            }
        }
        let mut dw = vec![0.0f64; output_width * input_width];
        for row in 0..rows {
            for out in 0..output_width {
                let gradient = delta[row * output_width + out];
                for inner in 0..input_width {
                    dw[out * input_width + inner] += gradient * input[row * input_width + inner];
                }
            }
        }
        let db = has_bias.then(|| {
            let mut db = vec![0.0f64; output_width];
            for row in 0..rows {
                for out in 0..output_width {
                    db[out] += delta[row * output_width + out];
                }
            }
            db
        });
        return (dx, dw, db);
    }

    let mut dx = vec![0.0f64; rows * input_width];
    for_each_linear_row_chunk(
        &mut dx,
        input_width,
        workers.min(rows),
        |start_row, values| {
            for (local_row, input_gradient) in values.chunks_mut(input_width).enumerate() {
                let row = start_row + local_row;
                for out in 0..output_width {
                    let gradient = delta[row * output_width + out];
                    for (inner, value) in input_gradient.iter_mut().enumerate() {
                        *value += gradient * weight[out * input_width + inner];
                    }
                }
            }
        },
    );

    let mut dw = vec![0.0f64; output_width * input_width];
    for_each_linear_row_chunk(
        &mut dw,
        input_width,
        workers.min(output_width),
        |start_out, values| {
            for (local_out, weight_gradient) in values.chunks_mut(input_width).enumerate() {
                let out = start_out + local_out;
                for row in 0..rows {
                    let gradient = delta[row * output_width + out];
                    for (inner, value) in weight_gradient.iter_mut().enumerate() {
                        *value += gradient * input[row * input_width + inner];
                    }
                }
            }
        },
    );

    let db = has_bias.then(|| {
        let mut db = vec![0.0f64; output_width];
        let bias_workers = cpu_linear_worker_count(rows, 1, output_width);
        for_each_linear_output_chunk(&mut db, bias_workers, |start, values| {
            for (offset, value) in values.iter_mut().enumerate() {
                let out = start + offset;
                let mut sum = 0.0;
                for row in 0..rows {
                    sum += delta[row * output_width + out];
                }
                *value = sum;
            }
        });
        db
    });
    (dx, dw, db)
}

#[cfg(test)]
mod tests {
    use super::{linear, vjp_linear_cpu};
    use crate::error::Error;
    use crate::tape::test_util::check_grad;
    use crate::tape::{Check, Tape};

    #[test]
    fn parallel_cpu_linear_forward_and_vjp_match_scalar_bits() {
        let (rows, input_width, output_width) = (9, 13, 17);
        let mut input: Vec<f64> = (0..rows * input_width)
            .map(|i| ((i % 19) as f64 - 9.0) * 0.03125)
            .collect();
        let mut weight: Vec<f64> = (0..output_width * input_width)
            .map(|i| ((i % 23) as f64 - 11.0) * 0.015625)
            .collect();
        let bias: Vec<f64> = (0..output_width)
            .map(|i| (i as f64 - 8.0) * 0.125)
            .collect();
        let mut delta: Vec<f64> = (0..rows * output_width)
            .map(|i| ((i % 17) as f64 - 8.0) * 0.0625)
            .collect();
        input[0] = -0.0;
        weight[0] = -0.0;
        delta[0] = -0.0;

        let mut scalar_forward = vec![0.0f64; rows * output_width];
        for row in 0..rows {
            for out in 0..output_width {
                let mut sum = bias[out];
                for inner in 0..input_width {
                    sum += input[row * input_width + inner] * weight[out * input_width + inner];
                }
                scalar_forward[row * output_width + out] = sum;
            }
        }
        let parallel_forward = crate::tape::cpu_linear_forward_with_workers(
            &input,
            &weight,
            Some(&bias),
            rows,
            input_width,
            output_width,
            4,
        );
        assert_eq!(
            scalar_forward
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            parallel_forward
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        let mut scalar_dx = vec![0.0f64; rows * input_width];
        for row in 0..rows {
            for out in 0..output_width {
                let gradient = delta[row * output_width + out];
                for inner in 0..input_width {
                    scalar_dx[row * input_width + inner] +=
                        gradient * weight[out * input_width + inner];
                }
            }
        }
        let mut scalar_dw = vec![0.0f64; output_width * input_width];
        for row in 0..rows {
            for out in 0..output_width {
                let gradient = delta[row * output_width + out];
                for inner in 0..input_width {
                    scalar_dw[out * input_width + inner] +=
                        gradient * input[row * input_width + inner];
                }
            }
        }
        let mut scalar_db = vec![0.0f64; output_width];
        for row in 0..rows {
            for out in 0..output_width {
                scalar_db[out] += delta[row * output_width + out];
            }
        }
        let parallel = vjp_linear_cpu(
            &input,
            &weight,
            &delta,
            rows,
            input_width,
            output_width,
            true,
            4,
        );
        for (left, right) in [(&scalar_dx, &parallel.0), (&scalar_dw, &parallel.1)] {
            assert_eq!(
                left.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                right
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        let parallel_bias = parallel.2.expect("bias gradient");
        assert_eq!(
            scalar_db
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            parallel_bias
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn forward_matches_naive_loop() {
        let mut tape = Tape::new();
        let input = tape
            .leaf(
                "input",
                &Check::Full,
                vec![2, 3],
                vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.0],
            )
            .unwrap();
        let weight = tape
            .leaf(
                "weight",
                &Check::Full,
                vec![2, 3],
                vec![1.0, 0.0, -1.0, 0.5, 2.0, 0.0],
            )
            .unwrap();
        let bias = tape
            .leaf("bias", &Check::Full, vec![2], vec![0.25, -0.5])
            .unwrap();
        let output = linear(
            &mut tape,
            "projection",
            &Check::Full,
            input,
            weight,
            Some(bias),
        )
        .unwrap();
        assert_eq!(tape.shape(output), Some(&[2, 2][..]));
        assert_eq!(
            tape.value(output).unwrap().data(),
            &[
                1.0 - 3.0 + 0.25,
                0.5 + 4.0 - 0.5,
                -1.0 + 0.0 - 2.0 + 0.25,
                -0.5 + 1.0 + 0.0 - 0.5
            ]
        );
    }

    #[test]
    fn linear_gradient_matches_finite_differences() {
        let error = check_grad(
            &[
                (vec![2, 3], vec![0.3, -0.7, 1.1, 0.2, -1.3, 0.9]),
                (
                    vec![4, 3],
                    vec![
                        0.2, -0.1, 0.4, 0.5, 0.1, -0.3, -0.2, 0.6, 0.15, 0.05, -0.25, 0.35,
                    ],
                ),
                (vec![4], vec![0.1, -0.2, 0.3, -0.4]),
            ],
            |tape, ids| {
                linear(
                    tape,
                    "projection",
                    &Check::Full,
                    ids[0],
                    ids[1],
                    Some(ids[2]),
                )
                .unwrap()
            },
        );
        assert!(error <= 1e-9, "linear gradient error {error}");
    }

    #[test]
    fn linear_without_bias_has_no_bias_gradient() {
        let mut tape = Tape::new();
        let input = tape
            .leaf("input", &Check::Full, vec![1, 2], vec![1.0, -2.0])
            .unwrap();
        let weight = tape
            .leaf("weight", &Check::Full, vec![1, 2], vec![3.0, 4.0])
            .unwrap();
        let output = linear(&mut tape, "projection", &Check::Full, input, weight, None).unwrap();
        assert_eq!(tape.value(output).unwrap().data(), &[-5.0]);
        let grads = tape.backward(&[(output, vec![2.0])]).unwrap();
        assert_eq!(grads[input.index()].as_deref(), Some(&[6.0, 8.0][..]));
        assert_eq!(grads[weight.index()].as_deref(), Some(&[2.0, -4.0][..]));
    }

    #[test]
    fn overflow_is_reported_with_the_caller_label() {
        let mut tape = Tape::new();
        let input = tape
            .leaf("input", &Check::Full, vec![1, 2], vec![1.0, 1.0])
            .unwrap();
        let weight = tape
            .leaf("weight", &Check::Full, vec![1, 2], vec![1e308, 1e308])
            .unwrap();
        let error = linear(
            &mut tape,
            "read gate projection",
            &Check::Full,
            input,
            weight,
            None,
        )
        .unwrap_err();
        assert_eq!(error, Error::NonFinite("read gate projection".to_owned()));

        let unchecked = linear(
            &mut tape,
            "read gate projection",
            &Check::None,
            input,
            weight,
            None,
        )
        .unwrap();
        assert!(tape.value(unchecked).unwrap().data()[0].is_infinite());
    }

    #[test]
    fn shape_mismatches_are_rejected() {
        let mut tape = Tape::new();
        let input = tape
            .leaf("input", &Check::Full, vec![1, 2], vec![1.0, 2.0])
            .unwrap();
        let weight = tape
            .leaf("weight", &Check::Full, vec![1, 3], vec![1.0, 2.0, 3.0])
            .unwrap();
        assert!(matches!(
            linear(&mut tape, "bad", &Check::Full, input, weight, None),
            Err(Error::Shape(_))
        ));
        let weight_ok = tape
            .leaf("weight_ok", &Check::Full, vec![1, 2], vec![1.0, 2.0])
            .unwrap();
        let bias = tape
            .leaf("bias", &Check::Full, vec![2], vec![1.0, 2.0])
            .unwrap();
        assert!(matches!(
            linear(&mut tape, "bad", &Check::Full, input, weight_ok, Some(bias)),
            Err(Error::Shape(_))
        ));
    }
}

#[cfg(all(test, feature = "accelerate", target_os = "macos"))]
#[test]
fn accelerated_forward_and_gradients_match_portable_f64() {
    let evaluate = |fast: bool, has_bias: bool| {
        let mut tape = Tape::new();
        tape.accelerate = fast;
        let (m, k, n) = (23, 31, 19);
        let values = |len| {
            (0..len)
                .map(|i| (i as f64 * 0.04).sin())
                .collect::<Vec<_>>()
        };
        let x = tape.constant(vec![m, k], values(m * k)).unwrap();
        let w = tape.constant(vec![n, k], values(n * k)).unwrap();
        let b = has_bias.then(|| tape.constant(vec![n], values(n)).unwrap());
        let y = linear(&mut tape, "linear", &Check::Full, x, w, b).unwrap();
        let mut result = tape.node_value(y).data().to_vec();
        let mut gradients = vec![None; tape.len()];
        vjp_linear(&tape, &values(m * n), x, w, b, &mut gradients).unwrap();
        result.extend(gradients.into_iter().flatten().flatten());
        result
    };
    for bias in [false, true] {
        let reference = evaluate(false, bias);
        let fast = evaluate(true, bias);
        assert_eq!(reference.len(), fast.len());
        for (a, b) in reference.iter().zip(fast) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
