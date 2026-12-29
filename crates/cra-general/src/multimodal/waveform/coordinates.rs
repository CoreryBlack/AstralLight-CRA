//! Parameterize only the neural correction in either the 40 projected
//! coordinates or the physically realizable nine-dimensional column space.
//! Both use the same frozen map and two-space objective.
use super::*;
use linalg::{mm, transpose};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Space {
    #[default]
    Projection,
    Electrode,
    /// A single common signal and nine zero-mean spatial contrasts.
    Contrast,
}
impl Space {
    pub(super) fn rows(self) -> usize {
        match self {
            Self::Projection => COORDINATES,
            Self::Electrode => CHANNELS,
            Self::Contrast => CHANNELS + 1,
        }
    }
    pub(super) fn projected(&self) -> bool {
        *self == Self::Projection
    }
}

/// Center each time point over electrodes. This self-adjoint map is used
/// in both directions so common-mode noise cannot appear twice.
fn split(x: &mut [f64], n: usize) -> Vec<f64> {
    let mut mean = vec![0.; n];
    for row in x.chunks_exact(n) {
        for (v, &u) in mean.iter_mut().zip(row) {
            *v += u;
        }
    }
    for v in &mut mean {
        *v /= CHANNELS as f64;
    }
    for row in x.chunks_exact_mut(n) {
        for (v, u) in row.iter_mut().zip(&mean) {
            *v -= u;
        }
    }
    mean
}

impl Projection {
    pub(super) fn observations(&self, space: Space, x: &[f64]) -> Vec<f64> {
        if space.projected() {
            return self.project(x, HISTORY);
        }
        let mut values = x.to_vec();
        for (i, row) in values.chunks_exact_mut(HISTORY).enumerate() {
            for x in row {
                *x = (*x - self.sensor_mean[i]) / self.sensor_scale[i];
            }
        }
        if space == Space::Contrast {
            let mean = split(&mut values, HISTORY);
            values.extend(mean);
        }
        values
    }
    /// Apply D^-1 W^T Dx to a standardized electrode *difference*.
    /// Neither centering constant participates in this linear operation.
    pub(super) fn correction(&self, space: Space, dx: &[f64]) -> Vec<f64> {
        if space.projected() {
            return dx.to_vec();
        }
        let mut v = dx[..CHANNELS * HORIZON].to_vec();
        if space == Space::Contrast {
            split(&mut v, HORIZON);
            for row in v.chunks_exact_mut(HORIZON) {
                for (u, d) in row.iter_mut().zip(&dx[CHANNELS * HORIZON..]) {
                    *u += d;
                }
            }
        }
        for (row, s) in v.chunks_exact_mut(HORIZON).zip(self.sensor_scale) {
            for x in row {
                *x *= s;
            }
        }
        let mut z = mm(&self.rows, &v, CHANNELS);
        for (row, &s) in z.chunks_exact_mut(HORIZON).zip(&self.scale) {
            for x in row {
                *x /= s;
            }
        }
        z
    }
    pub(super) fn pullback(&self, space: Space, mut dy: Vec<f64>) -> Vec<f64> {
        if space.projected() {
            return dy;
        }
        for (row, &s) in dy.chunks_exact_mut(HORIZON).zip(&self.scale) {
            for x in row {
                *x /= s;
            }
        }
        let mut v = mm(&transpose(&self.rows, CHANNELS), &dy, COORDINATES);
        for (row, s) in v.chunks_exact_mut(HORIZON).zip(self.sensor_scale) {
            for x in row {
                *x *= s;
            }
        }
        if space == Space::Contrast {
            let mean = split(&mut v, HORIZON);
            v.extend(mean.into_iter().map(|x| x * CHANNELS as f64));
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sensor_corrections_have_an_exact_pullback_and_no_null_space() {
        let (s, h, r) = super::super::tests::calibration();
        let p = Projection::fit(&[&s]).unwrap();
        let dy = p.target(&r).unwrap();
        for space in [Space::Electrode, Space::Contrast] {
            let x = p.observations(space, h.samples());
            let dx = &x[..space.rows() * HORIZON];
            let corr = p.correction(space, dx);
            let z = p.pullback(space, dy.clone());
            assert!((linalg::dot(&corr, &dy) - linalg::dot(dx, &z)).abs() < 1e-10);
            let recon = p.project(&p.decode(&corr), HORIZON);
            for (a, b) in corr.into_iter().zip(recon) {
                assert!((a - b).abs() < 1e-10);
            }
        }
    }
}
