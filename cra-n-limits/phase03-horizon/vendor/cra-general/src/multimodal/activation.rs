//! Position-wise MLP options. The choice is shared across every block,
//! retained in the snapshot and applied identically by all inference paths.
use super::*;
use crate::tape::ops_elementwise::pointwise;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    #[default]
    Gelu,
    Silu,
    SquaredRelu,
}

impl Activation {
    pub(super) fn default_choice(&self) -> bool {
        *self == Self::Gelu
    }

    pub(super) fn apply(self, x: &mut [f64]) {
        match self {
            Self::Gelu => {
                for a in x {
                    *a = math::erf::gelu(*a);
                }
            }
            Self::Silu => {
                for a in x {
                    *a *= math::sigmoid(*a);
                }
            }
            Self::SquaredRelu => {
                for a in x {
                    let r = a.max(0.);
                    *a = r * r;
                }
            }
        }
    }

    pub(super) fn train(self, tape: &mut Tape, x: NodeId) -> Result<NodeId> {
        match self {
            Self::Gelu => gelu(tape, "activation", &Full, x),
            Self::Silu => pointwise(tape, "silu", &Full, x, |x| {
                let s = math::sigmoid(x);
                (x * s, s * (1. + x * (1. - s)))
            }),
            Self::SquaredRelu => pointwise(tape, "squared relu", &Full, x, |x| {
                let r = x.max(0.);
                (r * r, 2. * r)
            }),
        }
    }
}

impl Decoder {
    pub fn with_activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }
    pub fn activation(&self) -> Activation {
        self.activation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::test_util::check_grad;
    #[test]
    fn activations_match_analytic_gradients_and_streaming() -> Result<()> {
        for a in [Activation::Gelu, Activation::Silu, Activation::SquaredRelu] {
            let error = check_grad(
                &[(vec![2, 3], vec![0.4, -0.5, 0.2, 1.3, -1.8, 0.01])],
                |t, ids| a.train(t, ids[0]).unwrap(),
            );
            assert!(error < 1e-8, "{a:?} {error}");
            let cfg = Config {
                mixer: Mixer::Carry {
                    groups: 2,
                    slots: 0,
                },
                layers: 2,
                width: 24,
                context: 64,
                ff: 48,
                patch_width: 1,
            };
            let model = Decoder::new(cfg, 42)?.with_activation(a);
            let model = Decoder::from_json(&model.to_json()?)?;
            assert_eq!(model.activation(), a);
            let b = Batch {
                size: 1,
                text: b"0123456789?".to_vec(),
                patches: None,
                positions: vec![10],
            };
            let expected = model.logits(&b)?;
            let mut s = model.session();
            s.prefill(&[], &b.text[..10])?;
            for (x, y) in s.byte(b'?')?.iter().zip(expected.data()) {
                assert!((x - y).abs() < 1e-10);
            }
        }
        Ok(())
    }
}
