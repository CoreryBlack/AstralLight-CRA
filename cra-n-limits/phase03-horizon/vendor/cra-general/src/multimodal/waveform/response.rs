//! A low-rank bilinear update to the source-fitted temporal map.
//!
//! A single window supplies two spatial signals: the common component
//! and the nine contrasts. Fourteen relative log powers modulate the
//! last ten whitened innovations in each. Only source windows determine
//! scales, whitening matrices and ridge coefficients. Prediction neither
//! estimates a subject covariance nor needs a stimulus identifier.
use super::*;
use linalg::{dot, mm, mm_t, transpose, whitening};
const L: usize = HISTORY;
const H: usize = HORIZON;
const C: usize = CHANNELS;
const B: usize = 14;
const R: usize = 10;
const P: usize = B * R;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Response {
    pub ridge: f64,
    mean: [f64; B],
    scale: [f64; B],
    common: Mode,
    contrast: Mode,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Mode {
    /// [10, 50] inverse Cholesky rows and [140, 25] output.
    innovation: Vec<f64>,
    weights: Vec<f64>,
}

fn split(x: &[f64], width: usize) -> (Vec<f64>, Vec<f64>) {
    let mean = linear::means(x, width);
    let difference = x
        .iter()
        .zip(mean.iter().cycle())
        .map(|(x, m)| x - m)
        .collect();
    (mean, difference)
}

fn profile(x: &[f64]) -> [f64; B] {
    let data = frequency::analysis(x);
    let (mean, contrast) = split(&data, L + 2);
    let mut z = [0.; B];
    let edges = [0, 1, 2, 4, 7, 13, 21, 26];
    for (values, out) in [&mean, &contrast]
        .into_iter()
        .zip(z.chunks_exact_mut(B / 2))
    {
        for row in values.chunks_exact(L + 2) {
            for (e, v) in edges.windows(2).zip(out.iter_mut()) {
                let bins = &row[2 * e[0]..2 * e[1]];
                *v += dot(bins, bins);
            }
        }
        let count = (values.len() / (L + 2)) as f64;
        for v in out {
            *v /= count;
        }
    }
    let floor = 1e-18 / (L * L) as f64;
    let mu = (z.iter().sum::<f64>() / B as f64).max(floor).ln();
    z.map(|v| v.max(floor).ln() - mu)
}

fn standardize(z: &mut [f64; B], mean: &[f64; B], scale: &[f64; B]) {
    for i in 0..B {
        z[i] = ((z[i] - mean[i]) / scale[i]).clamp(-3., 3.);
    }
}

impl Mode {
    fn new(w: &[f64]) -> Self {
        Self {
            innovation: w[(L - R) * L..].to_vec(),
            weights: vec![],
        }
    }
    fn validate(&self) -> Result<()> {
        check(&self.innovation, R * L, "innovations")?;
        check(&self.weights, P * H, "response coefficients")
    }
    fn features(&self, x: &[f64], z: &[f64; B], out: &mut Vec<f64>) {
        let values = mm_t(x, &self.innovation, L);
        for row in values.chunks_exact(R) {
            for &g in z {
                out.extend(row.iter().map(|u| u * g));
            }
        }
    }
}

/// Only input-side transforms are reusable. Each band keeps its own output
/// coefficients. These values belong to a single observed window.
pub(super) struct Features {
    pub(super) mean: Vec<f64>,
    common: Vec<f64>,
    contrast: Vec<f64>,
}

// Bounded scratch space even for a fit on many subjects. Equalize
// the RMS per window during training. It cancels at inference.
struct Fit {
    gram: Vec<f64>,
    cross: Vec<f64>,
    inputs: Vec<f64>,
    targets: Vec<f64>,
}
impl Fit {
    fn new() -> Self {
        Self {
            gram: vec![0.; P * P],
            cross: vec![0.; P * H],
            inputs: vec![],
            targets: vec![],
        }
    }
    fn add(&mut self, mode: &Mode, z: &[f64; B], mut x: Vec<f64>, mut r: Vec<f64>) {
        let scale = (dot(&x, &x) / x.len() as f64).sqrt().max(1e-9);
        for v in x.iter_mut().chain(&mut r) {
            *v /= scale;
        }
        mode.features(&x, z, &mut self.inputs);
        self.targets.extend(r);
        if self.inputs.len() >= P * 2048 {
            self.flush();
        }
    }
    fn flush(&mut self) {
        if self.inputs.is_empty() {
            return;
        }
        let n = self.inputs.len() / P;
        let t = transpose(&self.inputs, P);
        for (a, b) in self.gram.iter_mut().zip(mm(&t, &self.inputs, n)) {
            *a += b;
        }
        for (a, b) in self.cross.iter_mut().zip(mm(&t, &self.targets, n)) {
            *a += b;
        }
        self.inputs.clear();
        self.targets.clear();
    }
    fn solve(mut self, ridge: f64) -> Result<Vec<f64>> {
        self.flush();
        let scale = (0..P).map(|i| self.gram[i * P + i]).sum::<f64>() / P as f64;
        if scale <= 0. || !scale.is_finite() {
            return Err(Error::Config("degenerate spectral response".into()));
        }
        for i in 0..P {
            self.gram[i * P + i] += ridge * scale;
        }
        let w = whitening(&self.gram, P)?;
        Ok(mm(&transpose(&w, P), &mm(&w, &self.cross, P), P))
    }
}

impl Response {
    pub fn fit(
        t: &Temporal,
        common: &[f64],
        contrast: &[f64],
        rows: &[Example],
        ridge: f64,
    ) -> Result<Self> {
        if t.input() != Input::RawSpatial || rows.len() < 64 || !(ridge > 0. && ridge.is_finite()) {
            return Err(Error::Config("response requires raw spatial input, at least 64 source examples and positive ridge".into()));
        }
        let mut result = Self {
            ridge,
            mean: [0.; B],
            scale: [0.; B],
            common: Mode::new(common),
            contrast: Mode::new(contrast),
        };
        let mut z = Vec::with_capacity(rows.len());
        for r in rows {
            if r.reference.band() != t.band() {
                return Err(Error::Config("wrong response band".into()));
            }
            let features = profile(r.history.samples());
            for (v, x) in result.mean.iter_mut().zip(features) {
                *v += x / rows.len() as f64;
            }
            z.push(features);
        }
        for row in &z {
            for (i, v) in result.scale.iter_mut().enumerate() {
                *v += (row[i] - result.mean[i]).powi(2) / rows.len() as f64;
            }
        }
        result.scale = result.scale.map(|x| x.sqrt() + 1e-5);
        let mut a = Fit::new();
        let mut b = Fit::new();
        for (item, mut state) in rows.iter().zip(z) {
            standardize(&mut state, &result.mean, &result.scale);
            let x = item.history.samples();
            let mut residual = t.linear(x);
            for (v, y) in residual.iter_mut().zip(item.reference.samples()) {
                *v = y - *v;
            }
            let (m, c) = split(x, L);
            let (u, v) = split(&residual, H);
            a.add(&result.common, &state, m, u);
            b.add(&result.contrast, &state, c, v);
        }
        result.common.weights = a.solve(ridge)?;
        result.contrast.weights = b.solve(ridge)?;
        result.validate()?;
        Ok(result)
    }
    pub fn validate(&self) -> Result<()> {
        if !(self.ridge > 0. && self.ridge.is_finite()) || self.scale.iter().any(|v| *v <= 0.) {
            return Err(Error::Config("invalid spectral response".into()));
        }
        check(&self.mean, B, "spectral means")?;
        check(&self.scale, B, "spectral scales")?;
        self.common.validate()?;
        self.contrast.validate()
    }
    pub fn parameters(&self) -> usize {
        self.common.weights.len() + self.contrast.weights.len()
    }
    pub(super) fn same_basis(&self, other: &Self) -> bool {
        let same = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        same(&self.mean, &other.mean)
            && same(&self.scale, &other.scale)
            && same(&self.common.innovation, &other.common.innovation)
            && same(&self.contrast.innovation, &other.contrast.innovation)
    }
    pub(super) fn prepare(&self, x: &[f64]) -> Features {
        debug_assert_eq!(x.len(), C * L);
        let mut z = profile(x);
        standardize(&mut z, &self.mean, &self.scale);
        let (mean, difference) = split(x, L);
        let mut common = Vec::with_capacity(P);
        let mut contrast = Vec::with_capacity(C * P);
        self.common.features(&mean, &z, &mut common);
        self.contrast.features(&difference, &z, &mut contrast);
        Features {
            mean,
            common,
            contrast,
        }
    }
    pub(super) fn add(&self, x: &Features, y: &mut [f64]) {
        let a = mm(&x.common, &self.common.weights, P);
        let b = mm(&x.contrast, &self.contrast.weights, P);
        for ((v, d), u) in y.iter_mut().zip(b).zip(a.iter().cycle()) {
            *v += d + u;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spectral_state_is_invariant_to_gain_and_electrode_order() {
        let x = (0..C * L)
            .map(|i| (i as f64 * 1.7).sin() + 0.012 * (i as f64))
            .collect::<Vec<_>>();
        let mut y = x.iter().map(|x| 3.1 * x).collect::<Vec<_>>();
        y.rotate_right(L);
        for (a, b) in profile(&x).into_iter().zip(profile(&y)) {
            assert!((a - b).abs() < 1e-9);
        }
        assert_eq!(profile(&vec![0.; C * L]), [0.; B]);
    }
}
