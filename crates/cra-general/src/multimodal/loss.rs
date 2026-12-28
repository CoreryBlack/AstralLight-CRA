//! Full-vocabulary next-byte loss with optional paired-view agreement.
//! Positive pairs are specified by the training sampler. They never
//! change logits or require a second view at inference time.
use crate::{Error, Result, math};

pub(super) fn loss_seed(
    logits: &[f64],
    targets: &[u8],
    pairs: &[(usize, usize)],
    weight: f64,
) -> Result<(f64, Vec<f64>)> {
    if !weight.is_finite() || weight < 0. {
        return Err(Error::Config("invalid agreement weight".into()));
    }
    if targets.is_empty() || logits.len() != targets.len() * 256 {
        return Err(Error::Shape("one target per selected row required".into()));
    }
    let mut probabilities = Vec::with_capacity(logits.len());
    let mut loss = 0.;
    for (row, &target) in logits.chunks_exact(256).zip(targets) {
        let p = math::softmax_forward(row)?;
        let best = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z = p[row.iter().position(|&x| x == best).unwrap()];
        loss += best - row[target as usize] - z.ln();
        probabilities.extend(p);
    }
    let mut seed = probabilities;
    if weight > 0. && !pairs.is_empty() {
        let reference = seed.clone();
        // KL(p || m) + KL(q || m), m=(p+q)/2, divided by the total
        // number of supervised rows. Derivatives through m cancel.
        for &(a, b) in pairs {
            if a == b || a >= targets.len() || b >= targets.len() || targets[a] != targets[b] {
                return Err(Error::Shape("invalid agreement pair".into()));
            }
            for (left, right) in [(a, b), (b, a)] {
                let p = &reference[left * 256..(left + 1) * 256];
                let q = &reference[right * 256..(right + 1) * 256];
                let mut log_ratio = [0.; 256];
                let mut kl = 0.;
                for j in 0..256 {
                    if p[j] > 0. {
                        log_ratio[j] = (2. * p[j] / (p[j] + q[j])).ln();
                        kl += p[j] * log_ratio[j];
                    }
                }
                loss += weight * kl;
                for j in 0..256 {
                    seed[left * 256 + j] += weight * p[j] * (log_ratio[j] - kl);
                }
            }
        }
    }
    if !loss.is_finite() {
        return Err(Error::NonFinite("byte loss".into()));
    }
    for (row, &target) in seed.chunks_exact_mut(256).zip(targets) {
        row[target as usize] -= 1.;
        for g in row {
            *g /= targets.len() as f64;
        }
    }
    Ok((loss / targets.len() as f64, seed))
}

/// Row indices refer to flattened, supervised next-byte targets. Use
/// equal targets for agreement and two distinct targets at the first
/// differing answer byte for query sensitivity.
#[derive(Default, Clone, Copy)]
pub struct PairLoss<'a> {
    pub same: &'a [(usize, usize)],
    pub different: &'a [(usize, usize)],
    pub agreement: f64,
    pub contrast: f64,
}

impl PairLoss<'_> {
    pub(super) fn validate(self, targets: &[u8]) -> Result<()> {
        if ![self.agreement, self.contrast]
            .iter()
            .all(|x| x.is_finite() && *x >= 0.)
        {
            return Err(Error::Config("invalid paired loss weights".into()));
        }
        for (pairs, equal) in [(self.same, true), (self.different, false)] {
            for &(a, b) in pairs {
                if a >= targets.len()
                    || b >= targets.len()
                    || a == b
                    || (targets[a] == targets[b]) != equal
                {
                    return Err(Error::Shape("invalid supervision pair".into()));
                }
            }
        }
        Ok(())
    }
    pub(super) fn seed(self, logits: &[f64], targets: &[u8]) -> Result<(f64, Vec<f64>)> {
        self.validate(targets)?;
        let (mut loss, mut grad) = loss_seed(logits, targets, self.same, self.agreement)?;
        if self.contrast > 0. {
            // Compare the correct assignment to swapping the two answers.
            // Any identical bias (e.g. preference for one visible object)
            // cancels between the two questions.
            let scale = 2. * self.contrast / targets.len() as f64;
            for &(i, j) in self.different {
                let a = targets[i] as usize;
                let b = targets[j] as usize;
                let (ia, ib, ja, jb) = (256 * i + a, 256 * i + b, 256 * j + a, 256 * j + b);
                let margin = (logits[ia] - logits[ib]) + (logits[jb] - logits[ja]);
                loss += scale * ((-margin).max(0.) + (-margin.abs()).exp().ln_1p());
                let g = scale * math::sigmoid(-margin);
                grad[ia] -= g;
                grad[jb] -= g;
                grad[ib] += g;
                grad[ja] += g;
            }
        }
        if !loss.is_finite() {
            return Err(Error::NonFinite("paired loss".into()));
        }
        Ok((loss, grad))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contrast_gradient_and_shared_bias_cancellation() {
        let objective = PairLoss {
            different: &[(0, 1)],
            contrast: 0.7,
            ..Default::default()
        };
        let mut x = vec![0.; 512];
        x[0] = 1.;
        x[257] = 0.2;
        let loss = |x: &[f64]| objective.seed(x, &[0, 1]).unwrap();
        let grad = loss(&x).1;
        for i in [0, 1, 256, 257, 40] {
            let e = 1e-5;
            x[i] += e;
            let above = loss(&x).0;
            x[i] -= 2. * e;
            let below = loss(&x).0;
            x[i] += e;
            assert!((grad[i] - (above - below) / (2. * e)).abs() < 1e-8);
        }
        let extra = |x: &[f64]| loss(x).0 - loss_seed(x, &[0, 1], &[], 0.).unwrap().0;
        let start = extra(&x);
        x[0] += 23.;
        x[256] += 23.;
        assert!((extra(&x) - start).abs() < 1e-12);
        assert!(objective.seed(&x, &[0, 0]).is_err());
    }
    #[test]
    fn exact_symmetric_loss_derivative_includes_both_views() {
        let mut logits: Vec<_> = (0..512).map(|i| 3. * (i as f64 * 0.1).cos()).collect();
        let f = |x: &[f64]| loss_seed(x, b"xx", &[(0, 1)], 2.7).unwrap();
        let (value, grad) = f(&logits);
        assert!(value > loss_seed(&logits, b"xx", &[], 0.).unwrap().0);
        let eps = 1e-5;
        for i in [0, 5, 120, 254, 256, 278, 376, 443, 511] {
            logits[i] += eps;
            let a = f(&logits).0;
            logits[i] -= 2. * eps;
            let b = f(&logits).0;
            logits[i] += eps;
            assert!(((a - b) / (2. * eps) - grad[i]).abs() < 1e-8);
        }
        logits.copy_within(..256, 256);
        assert_eq!(f(&logits), loss_seed(&logits, b"xx", &[], 0.).unwrap());
        assert!(loss_seed(&logits, b"xy", &[(0, 1)], 1.).is_err());
        assert!(loss_seed(&logits, b"xx", &[(0, 2)], 1.).is_err());
        logits[0] = 1e10;
        let (loss, grad) = f(&logits);
        assert!(loss.is_finite() && math::all_finite(&grad));
    }
}
