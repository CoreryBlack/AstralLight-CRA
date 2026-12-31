//! Exact, incremental causal attention for both Transformer baselines.
//! Store each head contiguously so long prefixes use matrix-vector kernels.
use crate::{Result, math};

pub(super) struct Head {
    slope: f64,
    k: Vec<f64>,
    v: Vec<f64>,
}
impl Head {
    pub(super) fn new(slope: f64) -> Self {
        Self {
            slope,
            k: vec![],
            v: vec![],
        }
    }
    pub(super) fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
    }
    pub(super) fn scalars(&self) -> usize {
        self.k.len() + self.v.len()
    }
    pub(super) fn append(&mut self, k: &[f64], v: &[f64]) {
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
    }
    pub(super) fn step(&mut self, q: &[f64], k: &[f64], v: &[f64], y: &mut [f64]) -> Result<()> {
        self.append(k, v);
        let width = q.len();
        let n = self.k.len() / width;
        let scalar = || {
            self.k
                .chunks_exact(width)
                .map(|row| q.iter().zip(row).map(|(a, b)| a * b).sum::<f64>())
                .collect::<Vec<_>>()
        };
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        use cra_accelerate::{Op::*, product};
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        let mut scores = if self.k.len() >= 1024 {
            product(q, Plain, &self.k, Transpose, 1, n, width).unwrap_or_else(scalar)
        } else {
            scalar()
        };
        #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
        let mut scores = scalar();
        let scale = math::inv_sqrt(width);
        for (j, x) in scores.iter_mut().enumerate() {
            *x = *x * scale - self.slope * (n - 1 - j) as f64;
        }
        let probs = math::softmax_forward(&scores)?;
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        if self.v.len() >= 1024 {
            if let Some(out) = product(&probs, Plain, &self.v, Plain, 1, width, n) {
                y.copy_from_slice(&out);
                return Ok(());
            }
        }
        for (p, row) in probs.into_iter().zip(self.v.chunks_exact(width)) {
            for (dst, &x) in y.iter_mut().zip(row) {
                *dst += p * x;
            }
        }
        Ok(())
    }
}
