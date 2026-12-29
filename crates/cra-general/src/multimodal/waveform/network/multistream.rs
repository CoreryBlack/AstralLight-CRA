//! Full four-stream reference. Each stream preserves the native time grid.
//! Only the two exchange operators change in the matched CRA experiment.
//! The path is entirely differentiable for the fitted weights. Inputs are
//! observations, so their fixed Fourier transforms need no tape nodes.
use super::*;
const L: usize = HISTORY;

// Each position is a circular 3-tap receptive field. MA-25 applies *after*
// convolution with repeated endpoints. Applying it to each tap separately
// and then the shared kernel is identical by linearity. In particular this
// differs from smoothing the original stream and then wrapping its ends.
pub(in crate::multimodal::waveform) fn taps(
    x: &[f64],
    parts: &[f64],
    stream: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut raw = Vec::with_capacity(x.len() * 3);
    let mut smoothed = Vec::with_capacity(x.len() * 3);
    for (full, sub) in x.chunks_exact(L).zip(parts.chunks_exact(3 * L)) {
        let a = if stream == 0 {
            full
        } else {
            &sub[(stream - 1) * L..stream * L]
        };
        let window = |i: usize| [a[(i + L - 1) % L], a[i], a[(i + 1) % L]];
        let mut sum = window(0).map(|u| 12. * u);
        for i in 0..=12 {
            let r = window(i);
            for j in 0..3 {
                sum[j] += r[j];
            }
        }
        for i in 0..L {
            raw.extend(window(i));
            smoothed.extend(sum.map(|v| v / 25.));
            let l = window(i.saturating_sub(12));
            let r = window((i + 13).min(L - 1));
            for j in 0..3 {
                sum[j] += r[j] - l[j];
            }
        }
    }
    (raw, smoothed)
}

impl Builder {
    fn activate(&mut self, x: NodeId) -> Result<NodeId> {
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        {
            gaussian::apply(&mut self.tape, x)
        }
        #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
        {
            element::gelu(&mut self.tape, "native GELU", &Full, x)
        }
    }
    fn transpose_rows(&mut self, x: NodeId, a: usize, b: usize) -> Result<NodeId> {
        let grouped = self.view(x, vec![self.rows, a, b])?;
        let t = ops_index::permute(
            &mut self.tape,
            "time-feature swap",
            &Full,
            grouped,
            vec![0, 2, 1],
        )?;
        self.view(t, vec![self.rows * b, a])
    }
    fn conv(&mut self, x: Vec<f64>) -> Result<NodeId> {
        let t = self.tape.constant(vec![self.rows * L, 3], x)?;
        linear(
            &mut self.tape,
            "circular convolution",
            &Full,
            t,
            self.params["conv.weight"],
            None,
        )
    }
    fn block(&mut self, name: &str, x: NodeId) -> Result<NodeId> {
        let h = self.affine(&format!("{name}.in"), x)?;
        let h = self.activate(h)?;
        self.affine(&format!("{name}.out"), h)
    }
    pub(super) fn multistream(&mut self, x: &[f64]) -> Result<(NodeId, NodeId)> {
        let d = self.config.width;
        let parts = frequency::components(x);
        let mut h = Vec::with_capacity(STREAMS);
        let mut s = Vec::with_capacity(STREAMS);
        let mut t = Vec::with_capacity(STREAMS);
        for i in 0..STREAMS {
            let (raw, mean) = taps(x, &parts, i);
            let a = self.conv(raw)?;
            let b = self.conv(mean)?;
            let neg = element::scale(&mut self.tape, "remove trend", &Full, b, -1.)?;
            let seasonal = self.add(a, neg)?;
            h.push(a);
            s.push(self.transpose_rows(seasonal, L, d)?);
            t.push(self.transpose_rows(b, L, d)?);
        }
        for i in 1..STREAMS {
            let extra = self.block(&format!("seasonal.{i}"), s[i - 1])?;
            s[i] = self.add(s[i], extra)?;
            let j = STREAMS - i;
            let extra = self.block(&format!("trend.{j}"), t[j])?;
            t[j - 1] = self.add(t[j - 1], extra)?;
        }
        let mut time = None;
        let mut tokens = None;
        for i in 0..STREAMS {
            let joined = self.add(s[i], t[i])?;
            let values = self.transpose_rows(joined, d, L)?;
            let z = self.affine("shared_in", values)?;
            let z = self.activate(z)?;
            let z = self.affine("shared_out", z)?;
            let f = self.add(h[i], z)?;
            let f = self.transpose_rows(f, L, d)?;
            let head = self.affine(&format!("time.{i}"), f)?;
            let head = self.transpose_rows(head, d, H)?;
            let a = self.affine("readout", head)?;
            time = Some(match time {
                Some(prev) => self.add(prev, a)?,
                None => a,
            });
            let pool = self.affine(&format!("pool.{i}"), f)?;
            let pool = self.view(pool, vec![self.rows, d])?;
            tokens = Some(match tokens {
                Some(prev) => {
                    element::concat_last(&mut self.tape, "stack stream tokens", &Full, prev, pool)?
                }
                None => pool,
            });
        }
        let a = self.view(time.unwrap(), vec![self.rows, H])?;
        let tokens = self.view(tokens.unwrap(), vec![self.rows * STREAMS, d])?;
        Ok((a, tokens))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn config(arm: Interaction, space: Space) -> NetworkConfig {
        NetworkConfig {
            encoder: Encoder::MultiStream,
            interaction: arm,
            width: 8,
            phase: true,
            space,
        }
    }
    #[test]
    fn direct_model_has_published_shape_and_consistent_stages() {
        for arm in [Interaction::Transformer, Interaction::Cra { slots: 4 }] {
            let m = Network::new(config(arm, Space::Projection), 7).unwrap();
            if arm == Interaction::Transformer {
                assert_eq!(
                    m.weights.iter().map(|(_, a)| a.numel()).sum::<usize>(),
                    37478
                );
            }
            let x = (0..Z * L)
                .map(|i| (i as f64 * 0.117).cos())
                .collect::<Vec<_>>();
            let graph = m.graph(&x, vec![0.; Z * H]).unwrap();
            let (a, k) = m.primary(&x).unwrap();
            let interaction = m.interaction(k).unwrap();
            for ((p, b), c) in graph.outputs().iter().zip(a).zip(interaction) {
                assert!((p - b - c).abs() < 1e-10);
            }
        }
    }
    #[test]
    fn offset_padding_and_circular_convolution_do_not_commute() {
        let x = (0..L).map(|i| i as f64).collect::<Vec<_>>();
        let (raw, ma) = taps(&x, &[0.; 3 * L], 0);
        for i in 0..L {
            for j in 0..3 {
                assert_eq!(raw[i * 3 + j], x[(i + j + L - 1) % L]);
                let value = (i..i + 25)
                    .map(|a| raw[a.saturating_sub(12).min(L - 1) * 3 + j])
                    .sum::<f64>()
                    / 25.;
                assert!((ma[i * 3 + j] - value).abs() < 1e-12);
            }
        }
    }
    #[test]
    fn all_native_pathways_have_the_expected_directional_derivative() {
        let mut rng = SplitMix64::new(17);
        for arm in [Interaction::Cra { slots: 4 }, Interaction::Transformer] {
            let mut m = Network::new(config(arm, Space::Electrode), 8).unwrap();
            let x = (0..CHANNELS * L)
                .map(|_| rng.uniform(0.3))
                .collect::<Vec<_>>();
            let dy = (0..CHANNELS * H)
                .map(|_| rng.uniform(0.2))
                .collect::<Vec<_>>();
            let eval = |m: &Network| m.graph(&x, vec![0.; dy.len()]).unwrap();
            let grads = eval(&m).gradients(dy.clone()).unwrap();
            let dir = grads
                .iter()
                .map(|(name, g)| {
                    (
                        name.clone(),
                        g.iter().map(|_| rng.uniform(0.2)).collect::<Vec<_>>(),
                    )
                })
                .collect::<Values>();
            let exact = grads
                .iter()
                .map(|(n, g)| linalg::dot(g, &dir[n]))
                .sum::<f64>();
            let mut step = |dt: f64| {
                for (n, v) in &dir {
                    for (u, b) in m
                        .weights
                        .tensor_mut(n)
                        .unwrap()
                        .data_mut()
                        .iter_mut()
                        .zip(v)
                    {
                        *u += dt * b;
                    }
                }
                linalg::dot(eval(&m).outputs(), &dy)
            };
            let eps = 1e-6;
            let est = (step(eps) - step(-2. * eps)) / (2. * eps);
            assert!(
                (est - exact).abs() < 1e-6 * (1. + exact.abs()),
                "{arm:?} {est} vs {exact}"
            );
        }
    }
}
