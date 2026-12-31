//! Channel-wise products let the recurrent history and current evidence
//! select local features before the shared output matrix. The last three
//! rows of each filter tensor are interactions, never extra time lags.
#[derive(Debug)]
pub(super) struct Operands {
    recurrent: Vec<f64>,
    local: Vec<f64>,
}

/// y = s + f + a*s*f + b*x*f + c*x*s. With zero coefficients the
/// recurrent and local signals retain their additive interpretation.
pub(super) fn combine(s: &mut [f64], f: &[f64], x: &[f64], coeff: &[f64]) {
    let d = s.len();
    let (a, rest) = coeff.split_at(d);
    let (b, c) = rest.split_at(d);
    for j in 0..d {
        s[j] += f[j] + (a[j] * s[j] + b[j] * x[j]) * f[j] + c[j] * x[j] * s[j];
    }
}

impl Operands {
    pub(super) fn new(out: &mut [f64], local: Vec<f64>, x: &[f64], coeff: &[f64]) -> Self {
        let d = coeff.len() / 3;
        let recurrent = out.to_vec();
        for ((s, f), v) in out
            .chunks_exact_mut(d)
            .zip(local.chunks_exact(d))
            .zip(x.chunks_exact(d))
        {
            combine(s, f, v, coeff);
        }
        Self { recurrent, local }
    }

    pub(super) fn backward(
        &self,
        x: &[f64],
        coeff: &[f64],
        dy: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let d = coeff.len() / 3;
        let mut dc = vec![0.; 3 * d];
        let mut ds = vec![0.; dy.len()];
        let mut df = vec![0.; dy.len()];
        for start in (0..dy.len()).step_by(d) {
            for j in 0..d {
                let i = start + j;
                let (v, s, f, g) = (x[i], self.recurrent[i], self.local[i], dy[i]);
                ds[i] = g * (1. + coeff[j] * f + coeff[2 * d + j] * v);
                df[i] = g * (1. + coeff[j] * s + coeff[d + j] * v);
                dc[j] += g * s * f;
                dc[d + j] += g * v * f;
                dc[2 * d + j] += g * v * s;
            }
        }
        (ds, df, dc)
    }

    // The recurrent adjoint initializes dX, then both local paths add to it.
    pub(super) fn accumulate_input(&self, coeff: &[f64], dy: &[f64], dx: &mut [f64]) {
        let d = coeff.len() / 3;
        for start in (0..dy.len()).step_by(d) {
            for j in 0..d {
                let i = start + j;
                dx[i] +=
                    dy[i] * (coeff[d + j] * self.local[i] + coeff[2 * d + j] * self.recurrent[i]);
            }
        }
    }
}
