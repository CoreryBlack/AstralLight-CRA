//! Fused linear operator with bias.

use super::{Check, NodeId, Tape, Vjp, accumulate};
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
        let mut value = vec![0.0f64; rows * out_dim];
        for row in 0..rows {
            for out in 0..out_dim {
                let mut sum = b.map_or(0.0, |values| values[out]);
                for inner in 0..in_dim {
                    sum += x[row * in_dim + inner] * w[out * in_dim + inner];
                }
                value[row * out_dim + out] = sum;
            }
        }
        value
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

    let mut dx = vec![0.0f64; rows * in_dim];
    for row in 0..rows {
        for out in 0..out_dim {
            let gradient = delta[row * out_dim + out];
            for inner in 0..in_dim {
                dx[row * in_dim + inner] += gradient * w[out * in_dim + inner];
            }
        }
    }
    accumulate(grads, input, &dx);

    let mut dw = vec![0.0f64; out_dim * in_dim];
    for row in 0..rows {
        for out in 0..out_dim {
            let gradient = delta[row * out_dim + out];
            for inner in 0..in_dim {
                dw[out * in_dim + inner] += gradient * x[row * in_dim + inner];
            }
        }
    }
    accumulate(grads, weight, &dw);

    if let Some(bias) = bias {
        let mut db = vec![0.0f64; out_dim];
        for row in 0..rows {
            for out in 0..out_dim {
                db[out] += delta[row * out_dim + out];
            }
        }
        accumulate(grads, bias, &db);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::linear;
    use crate::error::Error;
    use crate::tape::test_util::check_grad;
    use crate::tape::{Check, Tape};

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
