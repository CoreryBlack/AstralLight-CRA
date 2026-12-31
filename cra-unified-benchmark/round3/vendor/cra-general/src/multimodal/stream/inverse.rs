//! A reverse query can test the same observed phrase under each forward
//! selector. Forked computations see only the projected image, the proposed
//! selector and previous phrase bytes. They never mutate the main history.
use super::*;

#[derive(Debug, Clone, Copy, serde::Serialize, PartialEq)]
pub struct InverseRead {
    pub expected_gain: f64,
    pub conditional_gap: f64,
    pub projections: usize,
    pub mixture: Option<f64>,
    pub readout_products: usize,
    pub cached: bool,
    pub patch_rows: usize,
    pub peak_branch_bytes: usize,
    pub merged: bool,
    pub changed: bool,
}

pub(super) struct Evidence {
    max_patches: usize,
    max_bytes: usize,
    images: Vec<f64>,
    text: Vec<u8>,
    rejected: bool,
    last: Option<InverseRead>,
}
impl Evidence {
    pub(super) fn new((max_patches, max_bytes): (usize, usize)) -> Self {
        Self {
            max_patches,
            max_bytes,
            images: vec![],
            text: vec![],
            rejected: false,
            last: None,
        }
    }
    pub(super) fn clear(&mut self) {
        self.text.clear();
        self.images.clear();
        self.last = None;
        self.rejected = false;
    }
    pub(super) fn bytes(&self) -> usize {
        self.text.len()
    }
    pub(super) fn scalars(&self) -> usize {
        self.images.len()
    }
    pub(super) fn append(&mut self, image: &[f64], text: &[u8], d: usize) {
        self.last = None;
        if self.rejected {
            return;
        }
        if self.images.len() / d + image.len() / d > self.max_patches
            || self.text.len() + text.len() > self.max_bytes
            || (!text.is_empty() && self.images.is_empty() && image.is_empty())
        {
            self.clear();
            self.rejected = true;
            return;
        }
        self.images.extend_from_slice(image);
        self.text.extend_from_slice(text);
    }
}

fn log_sum(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

fn merge(scores: &mut [f64], [a, b]: [usize; 2], logp: [f64; 2], weight: Option<f64>) {
    let z = log_sum(logp[0], logp[1]);
    if let Some(alpha) = weight {
        if alpha <= 0. {
            return;
        }
        let high = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mass = high + scores.iter().map(|x| (x - high).exp()).sum::<f64>().ln();
        let extra = mass + alpha.ln() - (-alpha).ln_1p();
        scores[a] = log_sum(scores[a], extra + (logp[0] - z));
        scores[b] = log_sum(scores[b], extra + (logp[1] - z));
    } else {
        let total = log_sum(scores[a], scores[b]);
        scores[a] = total + (logp[0] - z);
        scores[b] = total + (logp[1] - z);
    }
}

impl Session<'_> {
    pub fn inverse_read(&self) -> Option<InverseRead> {
        self.inverse.as_deref()?.last
    }

    pub(super) fn try_inverse(&mut self, scores: &mut [f64]) -> Result<()> {
        let (Some(evidence), Some(profile)) =
            (self.inverse.as_deref(), self.decoder.inverse.as_ref())
        else {
            return Ok(());
        };
        if evidence.rejected || self.decision.is_some_and(|a| a.merged) {
            return Ok(());
        }
        let Policy::Learned { cost } = self.route else {
            return Ok(());
        };
        let d = self.decoder.config.width;
        let p = evidence.images.len() / d;
        let Some(plan) = profile.plan(p, &evidence.text, cost) else {
            return Ok(());
        };
        let estimate = profile.estimate(p, &evidence.text, &evidence.images, &plan);
        let mut peak = 0;
        let mut logp = [0.; 2];
        let cached = estimate.is_some_and(|(_, ok)| ok);
        if let Some((margin, true)) = estimate {
            let z = log_sum(margin, 0.);
            logp = [margin - z, -z];
        } else {
            let mut branch = self.decoder.session();
            branch.route = Policy::Off;
            branch.inverse = None;
            for (j, &id) in plan.selectors.iter().enumerate() {
                if j > 0 {
                    branch.reset()
                }
                for patch in evidence.images.chunks_exact(d) {
                    branch.step(patch.to_vec(), false, None)?;
                }
                let mut prev = id;
                for &byte in &evidence.text[..plan.length] {
                    let start = usize::from(prev) * d;
                    let logits = branch.step(
                        self.embeddings[start..start + d].to_vec(),
                        true,
                        Some(prev),
                    )?;
                    let high = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mass = logits.iter().map(|x| (x - high).exp()).sum::<f64>();
                    logp[j] += (logits[byte as usize] - high) - mass.ln();
                    prev = byte;
                    peak = peak.max(branch.cached_bytes());
                }
            }
        }
        let gap = (logp[0] - logp[1]).abs();
        if !gap.is_finite() {
            return Err(Error::NonFinite("inverse read".into()));
        }
        // Uninformative or vanishing evidence keeps the original logits.
        // The conservative control redistributes the mass assigned to
        // the proposals. The mixture can also repair an out-of-support
        // winner. Both retain strictly positive mass on the full head.
        let merged = gap > 1e-8 && logp[0].max(logp[1]) > -(plan.length as f64) * 256f64.ln();
        let old = crate::multimodal::concept::winner(scores);
        if merged {
            let [a, b] = plan.selectors.map(usize::from);
            merge(scores, [a, b], logp, plan.weight);
            if !scores[a].is_finite() || !scores[b].is_finite() {
                return Err(Error::NonFinite("inverse merge".into()));
            }
        }
        self.inverse.as_mut().unwrap().last = Some(InverseRead {
            expected_gain: plan.gain,
            conditional_gap: gap,
            projections: if cached { 0 } else { 2 * plan.length },
            readout_products: estimate.map_or(0, |_| p * d),
            cached,
            mixture: plan.weight,
            patch_rows: if cached { 0 } else { 2 * p },
            peak_branch_bytes: peak,
            merged,
            changed: old != crate::multimodal::concept::winner(scores),
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixtures_repair_unrelated_winners_and_match_the_probability_formula() {
        for scale in [0., 1., -1., 4000.] {
            let mut scores = [scale; 256];
            scores[3] += 8.;
            let before = math::softmax_forward(&scores).unwrap();
            merge(
                &mut scores,
                [0, 20],
                [0.75f64.ln(), 0.25f64.ln()],
                Some(0.9),
            );
            let after = math::softmax_forward(&scores).unwrap();
            for (i, &p) in after.iter().enumerate() {
                let candidate = match i {
                    0 => 0.75,
                    20 => 0.25,
                    _ => 0.,
                };
                assert!(p > 0. && (p - 0.9 * candidate - 0.1 * before[i]).abs() < 1e-12);
            }
            assert!(after[0] > after[3]);
        }
    }
}
