//! Inference on one complete observed window. Apply the learned operations
//! directly, without allocating tape nodes or retaining backward state.
//! The training graph remains the numerical oracle, including for controls.
use super::{
    frequency::{self, PHASE, STREAMS},
    linalg::{dot, mm, mm_t, transpose},
    network::Network,
    *,
};
use crate::multimodal::dual;

fn add(x: &mut [f64], y: &[f64], scale: f64) {
    debug_assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += b * scale;
    }
}
fn bias(x: &mut [f64], b: &[f64]) {
    for row in x.chunks_exact_mut(b.len()) {
        add(row, b, 1.);
    }
}
fn normalize(row: &mut [f64]) -> Result<()> {
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for x in row.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    if !sum.is_finite() {
        return Err(Error::NonFinite("attention weights".into()));
    }
    for x in row {
        *x /= sum;
    }
    Ok(())
}

// Both attention heads see exactly n observed rows. The memory layout
// stays [group, row, head, channel] throughout.
fn attention(q: &[f64], k: &[f64], v: &[f64], n: usize, d: usize) -> Result<Vec<f64>> {
    let width = d / 2;
    let scale = math::inv_sqrt(width);
    let mut y = vec![0.; v.len()];
    let mut scratch = vec![0.; n];
    for (i, row) in y.chunks_exact_mut(width).enumerate() {
        let start = i * width;
        let base = i / (2 * n) * n * d + i % 2 * width;
        let query = &q[start..start + width];
        for (j, u) in scratch.iter_mut().enumerate() {
            *u = dot(query, &k[base + j * d..][..width]) * scale;
        }
        normalize(&mut scratch)?;
        for (j, &a) in scratch.iter().enumerate() {
            add(row, &v[base + j * d..][..width], a);
        }
    }
    Ok(y)
}

/// Batched [n, a, b] -> [n, b, a].
fn swap(data: &[f64], a: usize, b: usize) -> Vec<f64> {
    let mut out = vec![0.; data.len()];
    for (x, y) in data.chunks_exact(a * b).zip(out.chunks_exact_mut(a * b)) {
        for (i, row) in x.chunks_exact(b).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                y[j * a + i] = v;
            }
        }
    }
    out
}

impl Network {
    fn mlp(&self, left: &str, right: &str, x: &[f64]) -> Vec<f64> {
        let mut y = self.affine(left, x);
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        gaussian::forward(&mut y);
        #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
        for v in &mut y {
            *v = math::erf::gelu(*v);
        }
        self.affine(right, &y)
    }
    /// The full native-grid main path emits A + Phi and the unexchanged
    /// tokens. The branch consumes tokens only when its gate opens.
    pub(super) fn primary(&self, x: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let (n, l, d) = (self.config.space.rows(), HISTORY, self.config.width);
        check(x, n * l, "native-grid observations")?;
        let parts = frequency::components(x);
        let mut states = Vec::with_capacity(STREAMS);
        let mut trend = Vec::with_capacity(STREAMS);
        let mut seasonal = Vec::with_capacity(STREAMS);
        for i in 0..STREAMS {
            let (raw, avg) = network::multistream::taps(x, &parts, i);
            let h = mm_t(&raw, self.param("conv.weight"), 3);
            let t = swap(&mm_t(&avg, self.param("conv.weight"), 3), l, d);
            let mut s = swap(&h, l, d);
            add(&mut s, &t, -1.);
            states.push(h);
            trend.push(t);
            seasonal.push(s);
        }
        let propagate = |name: &str, j: usize, x: &[f64]| {
            self.mlp(&format!("{name}.{j}.in"), &format!("{name}.{j}.out"), x)
        };
        for i in 1..STREAMS {
            let u = propagate("seasonal", i, &seasonal[i - 1]);
            add(&mut seasonal[i], &u, 1.);
            let j = STREAMS - i;
            let u = propagate("trend", j, &trend[j]);
            add(&mut trend[j - 1], &u, 1.);
        }
        let mut y = vec![0.; n * HORIZON];
        let mut tokens = vec![0.; n * d * STREAMS];
        for i in 0..STREAMS {
            add(&mut seasonal[i], &trend[i], 1.);
            let u = swap(&seasonal[i], d, l);
            let ff = self.mlp("shared_in", "shared_out", &u);
            add(&mut states[i], &ff, 1.);
            let f = swap(&states[i], l, d);
            let t = self.affine(&format!("time.{i}"), &f);
            let a = self.affine("readout", &swap(&t, d, HORIZON));
            add(&mut y, &a, 1.);
            let k = self.affine(&format!("pool.{i}"), &f);
            for (row, sequence) in k.chunks_exact(d).zip(tokens.chunks_exact_mut(d * STREAMS)) {
                sequence[i * d..][..d].copy_from_slice(row);
            }
        }
        self.add_phase(x, &mut y);
        check(&y, n * HORIZON, "neural main output")?;
        check(&tokens, n * d * STREAMS, "observed tokens")?;
        Ok((y, tokens))
    }

    fn param(&self, key: &str) -> &[f64] {
        // Shape and key set were checked together by schema().
        self.weights.tensor(key).unwrap().data()
    }
    fn affine(&self, name: &str, x: &[f64]) -> Vec<f64> {
        let b = self.param(&format!("{name}.bias"));
        let w = self.param(&format!("{name}.weight"));
        let mut y = mm_t(x, w, w.len() / b.len());
        bias(&mut y, b);
        y
    }
    fn norm(&self, name: &str, x: &[f64]) -> Vec<f64> {
        let d = self.config.width;
        let w = self.param(&format!("{name}.norm.weight"));
        let b = self.param(&format!("{name}.norm.bias"));
        let mut h = Vec::with_capacity(x.len());
        for row in x.chunks_exact(d) {
            let mu = row.iter().sum::<f64>() / d as f64;
            let var = row.iter().map(|a| (a - mu).powi(2)).sum::<f64>() / d as f64;
            let factor = 1. / (var + 1e-5).sqrt();
            for (i, &v) in row.iter().enumerate() {
                h.push((v - mu) * factor * w[i] + b[i]);
            }
        }
        h
    }
    /// Fourier projections and the replicated-endpoint moving average are
    /// fixed linear maps. Their composition with the first two weight
    /// matrices is determined by the 50 coordinate vectors.
    fn encode(&self, x: &[f64]) -> Vec<f64> {
        let d = self.config.width;
        let encoding = self.encoding.get_or_init(|| {
            let mut eye = vec![0.; HISTORY * HISTORY];
            for i in 0..HISTORY {
                eye[i * HISTORY + i] = 1.;
            }
            let f = frequency::features(&eye, false);
            let mut y = mm_t(&f.seasonal, self.param("seasonal.weight"), HISTORY);
            add(
                &mut y,
                &mm_t(&f.trend, self.param("trend.weight"), HISTORY),
                1.,
            );
            y
        });
        debug_assert_eq!(encoding.len(), HISTORY * STREAMS * d);
        let mut y = mm(x, encoding, HISTORY);
        bias(&mut y, self.param("seasonal.bias"));
        bias(&mut y, self.param("trend.bias"));
        y
    }
    fn exchange(&self, name: &str, x: &mut [f64], n: usize) -> Result<()> {
        if self.config.interaction == Interaction::Local {
            return Ok(());
        }
        let d = self.config.width;
        let h = self.norm(name, x);
        let mut q = self.affine(&format!("{name}.q"), &h);
        let mut k = self.affine(&format!("{name}.k"), &h);
        let y = match self.config.interaction {
            Interaction::Cra { .. } if name == "stream" => {
                for u in q.iter_mut().chain(&mut k) {
                    *u = math::sigmoid(*u);
                }
                let mut y = vec![0.; h.len()];
                dual::forward(n, 4, &q, &k, &h, &mut y);
                y
            }
            Interaction::Cra { slots } => {
                for row in q.chunks_exact_mut(slots) {
                    normalize(row)?;
                }
                // Complete observed bank, normalizing over electrodes per slot.
                let mut prob = transpose(&k, slots);
                for row in prob.chunks_exact_mut(n) {
                    normalize(row)?;
                }
                let bank = mm(&prob, &h, n);
                mm(&q, &bank, slots)
            }
            Interaction::Transformer => {
                let v = self.affine(&format!("{name}.v"), &h);
                attention(&q, &k, &v, n, d)?
            }
            Interaction::Local => unreachable!(),
        };
        add(x, &self.affine(&format!("{name}.out"), &y), 1.);
        Ok(())
    }
    fn read_space(&self, encoded: &[f64], y: &mut [f64]) -> Result<()> {
        let n = self.config.space.rows();
        let d = self.config.width;
        let mut z = vec![0.; n * d];
        for (rows, out) in encoded.chunks_exact(STREAMS * d).zip(z.chunks_exact_mut(d)) {
            for row in rows.chunks_exact(d) {
                add(out, row, 1. / STREAMS as f64);
            }
        }
        self.exchange("space", &mut z, n)?;
        let mut ff = self.affine("feed_in", &self.norm("space", &z));
        ff.iter_mut().for_each(|v| *v = math::erf::gelu(*v));
        add(&mut z, &self.affine("feed_out", &ff), 1.);
        add(
            y,
            &self.affine("interaction", &z),
            math::sigmoid(self.param("interaction.gate")[0]),
        );
        Ok(())
    }
    fn add_phase(&self, x: &[f64], y: &mut [f64]) {
        if self.config.phase {
            let f = frequency::phase_only(x);
            let mut p = self.affine("phase_in", &f.descriptors);
            p.iter_mut().for_each(|v| *v = math::erf::gelu(*v));
            let mut response = self.affine("phase_out", &p);
            let gain = math::sigmoid(self.param("phase.gate")[0]);
            // Fold the fixed anchor and learned complex gain into one synthesis.
            for (g, c) in response.chunks_exact_mut(2).zip(f.coeff.chunks_exact(2)) {
                let anchor = if self.config.encoder.compact() {
                    0.05
                } else {
                    0.
                };
                let a = gain - anchor + gain * 0.1 * g[0].tanh();
                let b = gain * 0.1 * g[1].tanh();
                g[0] = a * c[0] - b * c[1];
                g[1] = a * c[1] + b * c[0];
            }
            add(y, &mm_t(&response, frequency::future(), 2 * PHASE), 1.);
        }
    }
    pub(super) fn interaction(&self, mut tokens: Vec<f64>) -> Result<Vec<f64>> {
        let n = self.config.space.rows();
        check(
            &tokens,
            n * STREAMS * self.config.width,
            "observed stream tokens",
        )?;
        self.exchange("stream", &mut tokens, STREAMS)?;
        let mut y = vec![0.; n * HORIZON];
        self.read_space(&tokens, &mut y)?;
        check(&y, n * HORIZON, "neural interaction")?;
        Ok(y)
    }
    pub(super) fn infer(&self, x: &[f64], mut y: Vec<f64>) -> Result<Vec<f64>> {
        let n = self.config.space.rows();
        check(x, n * HISTORY, "wave observations")?;
        check(&y, n * HORIZON, "initial forecast")?;
        let mut encoded = self.encode(x);
        self.exchange("stream", &mut encoded, STREAMS)?;
        add(&mut y, &self.affine("temporal", &encoded), 1.);
        self.read_space(&encoded, &mut y)?;
        self.add_phase(x, &mut y);
        check(&y, n * HORIZON, "wave correction")?;
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_window_agrees_with_batched_training_graph() {
        for space in [Space::Projection, Space::Electrode, Space::Contrast] {
            let n = space.rows();
            let x = (0..n * HISTORY)
                .map(|i| ((i as f64).cos() + 0.3) * 1.9)
                .collect::<Vec<_>>();
            let base = vec![0.12; n * HORIZON];
            for interaction in [
                Interaction::Cra { slots: 5 },
                Interaction::Transformer,
                Interaction::Local,
            ] {
                for (width, phase) in [(4, false), (16, true), (32, true)] {
                    let mut net = Network::new(
                        NetworkConfig {
                            encoder: Encoder::Compact,
                            interaction,
                            width,
                            phase,
                            space,
                        },
                        98,
                    )
                    .unwrap();
                    if phase {
                        net.weights.tensor_mut("phase.gate").unwrap().data_mut()[0] = 0.7;
                    }
                    let oracle = net.graph(&x.repeat(2), base.repeat(2)).unwrap();
                    let output = net.infer(&x, base.clone()).unwrap();
                    assert_eq!(output, net.infer(&x, base.clone()).unwrap());
                    for (&a, &b) in output.iter().zip(&oracle.outputs()[n * HORIZON..]) {
                        assert!((a - b).abs() < 1e-10, "{a} {b} {interaction:?}");
                    }
                }
            }
        }
    }
}
