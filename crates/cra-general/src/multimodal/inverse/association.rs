//! Amortize the two forward hypotheses by learning an association between
//! a phrase and the *relative* projected evidence. Supervision is derived
//! from paired forward demonstrations. A cheap margin is calibrated online
//! before each update, never on evaluation data.
use super::*;

pub(super) const LIMIT: usize = 2048;

#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Readout {
    pub weights: Vec<f64>,
    updates: u32,
}
#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Calibration {
    bins: [Accuracy; 8],
}
impl Calibration {
    pub(super) fn valid(&self) -> bool {
        self.bins.iter().all(Accuracy::valid)
    }
    fn bin(x: f64) -> usize {
        (x.abs() as usize).min(7)
    }
    fn reliable(&self, x: f64) -> bool {
        let b = &self.bins[Self::bin(x)];
        b.n >= 64 && b.mean >= 0.96
    }
}

pub(super) fn features(images: &[f64], patches: usize) -> Option<Vec<f64>> {
    if patches == 0 || images.is_empty() || images.len() > LIMIT || images.len() % patches != 0 {
        return None;
    }
    let d = images.len() / patches;
    let mut x = images.to_vec();
    // Center projected patches, with no assumptions about the layout
    // or number of images. A common offset cannot identify a selector.
    if patches > 1 {
        let mut mean = vec![0.; d];
        for row in x.chunks_exact(d) {
            for (sum, &v) in mean.iter_mut().zip(row) {
                *sum += v / patches as f64;
            }
        }
        for row in x.chunks_exact_mut(d) {
            for (v, &u) in row.iter_mut().zip(&mean) {
                *v -= u;
            }
        }
    }
    let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    for v in &mut x {
        *v /= norm;
    }
    Some(x)
}

impl Readout {
    fn score(&self, x: &[f64]) -> f64 {
        self.weights.iter().zip(x).map(|(&u, &v)| u * v).sum()
    }
    pub(super) fn train(&mut self, cal: &mut Calibration, x: &[f64], first: bool) {
        self.weights.resize(x.len(), 0.);
        let z = self.score(x);
        let y = if first { 1. } else { -1. };
        cal.bins[Calibration::bin(z)].update(z * y > 0.);
        let update = y * math::sigmoid(-y * z);
        // Online logistic regression with a unit-norm training vector.
        // Decay slowly to adapt to the evolving input projection.
        for (w, &v) in self.weights.iter_mut().zip(x) {
            *w = 0.9999 * *w + update * v;
        }
        self.updates = self.updates.saturating_add(1);
    }
    pub(super) fn valid(&self, len: usize, count: u32) -> bool {
        self.updates > 0
            && self.updates <= count
            && len <= LIMIT
            && self.weights.len() == len
            && self.weights.iter().all(|x| x.abs() <= 10001.)
    }
    pub(super) fn products(&self) -> u64 {
        self.updates as u64 * self.weights.len() as u64
    }
}
impl Profile {
    pub(in crate::multimodal) fn estimate(
        &self,
        p: usize,
        question: &[u8],
        images: &[f64],
        plan: &Plan,
    ) -> Option<(f64, bool)> {
        if !self.mode.amortized() {
            return None;
        }
        let family = self.families.iter().find(|f| {
            !f.overflow
                && f.selectors == plan.selectors
                && f.patches == p
                && f.length == question.len()
        })?;
        let readout = family.phrases.get(&digest(question))?.readout.as_ref()?;
        let x = features(images, p)?;
        let margin = readout.score(&x);
        let cached = margin.abs() > 1e-8
            && (self.mode == InverseMode::Associative
                || family.calibration.as_ref()?.reliable(margin));
        Some((margin, cached))
    }

    pub(in crate::multimodal) fn has_readouts(&self) -> bool {
        self.mode.amortized() || self.families.iter().any(|f| f.calibration.is_some())
    }
    pub(super) fn size(&self) -> (usize, u64) {
        self.families
            .iter()
            .flat_map(|f| f.phrases.values())
            .filter_map(|v| v.readout.as_ref())
            .fold((0, 0), |(p, c), r| (p + r.weights.len(), c + r.products()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relative_evidence_is_invariant_to_global_bias_and_changes_with_order() {
        let mut r = Readout::default();
        let mut cal = Calibration::default();
        let x = features(&[1., 0., 0., 1.], 2).unwrap();
        let y = features(&[7., 10., 8., 9.], 2).unwrap();
        assert!(features(&[1., 0., 1., 0.], 2).is_none());
        for _ in 0..1024 {
            r.train(&mut cal, &x, true);
            r.train(&mut cal, &y, false);
        }
        assert!(r.score(&x) > 4.);
        assert_eq!(r.score(&x), -r.score(&y));
        // This trajectory has just crossed into a higher confidence
        // interval. Its previous interval must not certify the new one.
        assert_eq!(cal.bins[Calibration::bin(r.score(&x))].n, 43);
        assert!(!cal.reliable(r.score(&x)));
        assert!(r.valid(4, 2048));
        assert_eq!(r.products(), 8192);
        for _ in 0..64 {
            r.train(&mut cal, &x, true);
        }
        assert!(cal.reliable(r.score(&x)));
    }
}
