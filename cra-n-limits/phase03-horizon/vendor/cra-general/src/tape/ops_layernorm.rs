//! Per-row LayerNorm and its reverse-mode derivative.

use super::{Check, NodeId, Tape, Vjp, accumulate};
use crate::error::{Error, Result};
use crate::tensor::numel;

/// Normalize the last axis of `input` and apply learned `scale` and `bias`.
///
/// Leading dimensions are treated as independent rows. Statistics use the
/// population variance, matching the usual Transformer LayerNorm definition.
pub(crate) fn layer_norm(
    tape: &mut Tape,
    label: &str,
    check: &Check,
    input: NodeId,
    scale: NodeId,
    bias: NodeId,
    epsilon: f64,
) -> Result<NodeId> {
    let input_shape = tape.node_shape(input).to_vec();
    if input_shape.is_empty() {
        return Err(Error::Shape(format!(
            "{label} input must have at least one dimension"
        )));
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(Error::Config(format!(
            "{label} epsilon must be finite and positive"
        )));
    }
    let width = *input_shape.last().expect("non-empty shape");
    if width == 0 {
        return Err(Error::Shape(format!(
            "{label} normalized width must be positive"
        )));
    }
    if tape.node_shape(scale) != [width] || tape.node_shape(bias) != [width] {
        return Err(Error::Shape(format!(
            "{label} scale and bias must both have shape [{width}]"
        )));
    }
    let element_count = numel(&input_shape)?;
    let rows = element_count / width;
    let source = tape.node_value(input).data();
    let scale_values = tape.node_value(scale).data();
    let bias_values = tape.node_value(bias).data();
    let mut normalized = vec![0.0; element_count];
    let mut inverse_std = vec![0.0; rows];
    let mut output = vec![0.0; element_count];

    for row in 0..rows {
        let start = row * width;
        let end = start + width;
        let mean = source[start..end].iter().sum::<f64>() / width as f64;
        let variance = source[start..end]
            .iter()
            .map(|value| {
                let centered = value - mean;
                centered * centered
            })
            .sum::<f64>()
            / width as f64;
        let inv = 1.0 / (variance + epsilon).sqrt();
        inverse_std[row] = inv;
        for column in 0..width {
            let index = start + column;
            let x_hat = (source[index] - mean) * inv;
            normalized[index] = x_hat;
            output[index] = x_hat * scale_values[column] + bias_values[column];
        }
    }

    tape.push(
        label,
        check,
        input_shape,
        output,
        Vjp::LayerNorm {
            input,
            scale,
            bias,
            normalized,
            inverse_std,
            width,
        },
    )
}

pub(crate) fn vjp_layer_norm(
    tape: &Tape,
    delta: &[f64],
    input: NodeId,
    scale: NodeId,
    bias: NodeId,
    normalized: &[f64],
    inverse_std: &[f64],
    width: usize,
    grads: &mut [Option<Vec<f64>>],
) -> Result<()> {
    let scale_values = tape.node_value(scale).data();
    let rows = inverse_std.len();
    let mut dx = vec![0.0; delta.len()];
    let mut dscale = vec![0.0; width];
    let mut dbias = vec![0.0; width];

    for row in 0..rows {
        let start = row * width;
        let mut sum_g = 0.0;
        let mut sum_g_xhat = 0.0;
        for column in 0..width {
            let index = start + column;
            let g = delta[index] * scale_values[column];
            sum_g += g;
            sum_g_xhat += g * normalized[index];
            dscale[column] += delta[index] * normalized[index];
            dbias[column] += delta[index];
        }
        let mean_g = sum_g / width as f64;
        let mean_g_xhat = sum_g_xhat / width as f64;
        for column in 0..width {
            let index = start + column;
            let g = delta[index] * scale_values[column];
            dx[index] = inverse_std[row] * (g - mean_g - normalized[index] * mean_g_xhat);
        }
    }

    accumulate(grads, input, &dx);
    accumulate(grads, scale, &dscale);
    accumulate(grads, bias, &dbias);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::layer_norm;
    use crate::tape::Check;
    use crate::tape::test_util::check_grad;

    #[test]
    fn layer_norm_vjp_matches_finite_differences_for_all_inputs() {
        let inputs = [
            (vec![2, 3], vec![0.2, -0.7, 1.1, 1.3, 0.4, -0.2]),
            (vec![3], vec![0.8, 1.1, -0.6]),
            (vec![3], vec![-0.1, 0.3, 0.7]),
        ];
        let error = check_grad(&inputs, |tape, ids| {
            layer_norm(
                tape,
                "test layer norm",
                &Check::Full,
                ids[0],
                ids[1],
                ids[2],
                1e-5,
            )
            .unwrap()
        });
        assert!(error < 2e-7, "maximum finite-difference error: {error}");
    }
}
