//! Fit each person's within/between-block covariance before pooling, so
//! a high-amplitude subject does not dominate the spatial projection.
use super::linear::Moments;
use super::*;
use linalg::{dot, mm, transpose};

const C: usize = CHANNELS;
const Z: usize = COORDINATES;
const FLOOR: f64 = 1e-6;

/// Explicitly labelled, source-only data. Arrange trials class-major,
/// then by block, with the same native class order for all sources.
pub struct Source<'a> {
    trials: &'a [Trial<'a>],
    origins: &'a [usize],
}
impl<'a> Source<'a> {
    pub fn new(trials: &'a [Trial<'a>], origins: &'a [usize]) -> Result<Self> {
        if trials.len() % Z != 0
            || trials.len() / Z < 2
            || origins.is_empty()
            || origins.windows(2).any(|p| p[0] >= p[1])
            || origins[0] < WARMUP
            || trials
                .iter()
                .any(|t| origins[origins.len() - 1] > t.n - HORIZON)
        {
            return Err(Error::Config(
                "need 40 classes, at least two aligned blocks and ordered complete source windows"
                    .into(),
            ));
        }
        Ok(Self { trials, origins })
    }

    pub fn statistics(&self, band: Band) -> Result<SubjectStatistics> {
        self.compute(band, false)
    }
    /// Retain the common-mode sufficient statistics for a two-map fit.
    pub fn spatial_statistics(&self, band: Band) -> Result<SubjectStatistics> {
        self.compute(band, true)
    }
    fn compute(&self, band: Band, spatial: bool) -> Result<SubjectStatistics> {
        let blocks = self.trials.len() / Z;
        let count = self.trials.len() * self.origins.len();
        let mut within = Vec::with_capacity(C * C * Z);
        let mut between = Vec::with_capacity(C * C * Z);
        let mut sum = [0.; C];
        let mut second = vec![0.; C * C];
        let mut raw = Vec::with_capacity(count * C * HISTORY);
        let mut short = Vec::with_capacity(count * C * HISTORY);
        let mut targets = Vec::with_capacity(count * C * HORIZON);
        let mut reference = vec![0.; C * WARMUP];
        let mut total = vec![0.; C * WARMUP];
        let mut buf = [0.; WARMUP + HORIZON];
        for trials in self.trials.chunks_exact(blocks) {
            let mut wit = vec![0.; C * C];
            let mut all = vec![0.; C * C];
            for &at in self.origins {
                total.fill(0.);
                for &trial in trials {
                    let h = trial.history(at)?;
                    raw.extend_from_slice(h.samples());
                    short.extend_from_slice(&band.filter(&h)?);
                    for (c, row) in trial.data.chunks_exact(trial.n).enumerate() {
                        buf.copy_from_slice(&row[at - WARMUP..at + HORIZON]);
                        CausalFilter::new(band).apply(&mut buf);
                        targets.extend_from_slice(&buf[WARMUP..]);
                        let x = &buf[..WARMUP];
                        sum[c] += x.iter().sum::<f64>();
                        reference[c * WARMUP..(c + 1) * WARMUP].copy_from_slice(x);
                    }
                    // The mean and variance for the standardizer use the
                    // uncentered references. Spatial covariance is centered.
                    outer_rows(&reference, &mut second);
                    for row in reference.chunks_exact_mut(WARMUP) {
                        let mu = row.iter().sum::<f64>() / WARMUP as f64;
                        for x in row {
                            *x -= mu;
                        }
                    }
                    for (s, &v) in total.iter_mut().zip(&reference) {
                        *s += v;
                    }
                    outer_rows(&reference, &mut wit);
                }
                outer_rows(&total, &mut all);
            }
            // The common scale of all origins and samples cancels here.
            let power = (0..C).map(|i| wit[i * C + i]).sum::<f64>() / C as f64;
            if !power.is_finite() || power <= 0. {
                return Err(Error::Value("invalid within-source power".into()));
            }
            for (same, any) in wit.into_iter().zip(all) {
                within.push(same / power);
                between.push((any - same) / (power * (blocks - 1) as f64));
            }
        }
        let n = (count * WARMUP) as f64;
        for v in sum.iter_mut().chain(&mut second) {
            *v /= n;
        }
        let stats = SubjectStatistics {
            band,
            within,
            between,
            sum,
            second,
            raw: Moments::new(&raw, &targets),
            filtered: Moments::new(&short, &targets),
            count,
            spatial: spatial.then(|| {
                let mean_x = linear::means(&raw, HISTORY);
                let mean_u = linear::means(&short, HISTORY);
                let mean_y = linear::means(&targets, HORIZON);
                [
                    Moments::new(&mean_x, &mean_y),
                    Moments::new(&mean_u, &mean_y),
                ]
            }),
        };
        stats.validate()?;
        Ok(stats)
    }
}
fn outer_rows(a: &[f64], out: &mut [f64]) {
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    {
        use cra_accelerate::{Op::*, product};
        if let Some(b) = product(a, Plain, a, Transpose, C, C, WARMUP) {
            for (v, x) in out.iter_mut().zip(b) {
                *v += x;
            }
            return;
        }
    }
    for (i, x) in a.chunks_exact(WARMUP).enumerate() {
        for (j, y) in a.chunks_exact(WARMUP).take(i + 1).enumerate() {
            let p = dot(x, y);
            out[i * C + j] += p;
            if i != j {
                out[j * C + i] += p;
            }
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubjectStatistics {
    pub(super) band: Band,
    within: Vec<f64>,
    between: Vec<f64>,
    sum: [f64; C],
    second: Vec<f64>,
    pub(super) raw: Moments,
    pub(super) filtered: Moments,
    count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) spatial: Option<[Moments; 2]>,
}
impl SubjectStatistics {
    pub fn band(&self) -> Band {
        self.band
    }
    pub fn windows(&self) -> usize {
        self.count
    }
    pub(super) fn validate(&self) -> Result<()> {
        if self.count < 2 * Z || self.count % Z != 0 {
            return Err(Error::Shape("source window count".into()));
        }
        check(&self.within, C * C * Z, "within-block covariance")?;
        check(&self.between, C * C * Z, "between-block covariance")?;
        check(&self.sum, C, "reference mean")?;
        check(&self.second, C * C, "reference second moment")?;
        if let Some(means) = &self.spatial {
            means[0].validate()?;
            means[1].validate()?;
        }
        self.raw.validate()?;
        self.filtered.validate()
    }
}

/// Frozen source-only map. Spatial rows have shape [40, 9]. The
/// reconstruction is the fixed Moore-Penrose inverse of these rows.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Projection {
    pub(super) band: Band,
    pub(super) rows: Vec<f64>,
    inverse: Vec<f64>,
    mean: Vec<f64>,
    pub(super) scale: Vec<f64>,
    pub(super) sensor_mean: [f64; C],
    pub(super) sensor_scale: [f64; C],
}
impl Projection {
    pub fn fit(subjects: &[&SubjectStatistics]) -> Result<Self> {
        let band = subjects
            .first()
            .ok_or_else(|| Error::Config("missing sources".into()))?
            .band;
        let mut within = vec![0.; C * C * Z];
        let mut between = vec![0.; C * C * Z];
        let mut sensor_mean = [0.; C];
        let mut cov = vec![0.; C * C];
        for &s in subjects {
            s.validate()?;
            if s.band != band {
                return Err(Error::Config("mixed source bands".into()));
            }
            for (sum, values) in [
                (&mut within[..], &s.within[..]),
                (&mut between, &s.between),
                (&mut sensor_mean, &s.sum),
                (&mut cov, &s.second),
            ] {
                for (u, x) in sum.iter_mut().zip(values) {
                    *u += x / subjects.len() as f64;
                }
            }
        }
        let mut rows = Vec::with_capacity(Z * C);
        for (a, b) in between
            .chunks_exact(C * C)
            .zip(within.chunks_exact_mut(C * C))
        {
            let avg = (0..C).map(|i| b[i * C + i]).sum::<f64>() / C as f64;
            for x in b.iter_mut() {
                *x *= 0.99;
            }
            for i in 0..C {
                b[i * C + i] += 0.01 * avg;
            }
            rows.extend(linalg::principal(a, b, C)?);
        }
        let inverse = linalg::left_inverse(&rows, C)?;
        for i in 0..C {
            for j in 0..C {
                cov[i * C + j] -= sensor_mean[i] * sensor_mean[j];
            }
        }
        let sensor_scale = std::array::from_fn(|i| cov[i * C + i].max(0.).sqrt().max(FLOOR));
        let mean = mm(&rows, &sensor_mean, C);
        let scale = mm(&rows, &cov, C)
            .chunks_exact(C)
            .zip(rows.chunks_exact(C))
            .map(|(x, y)| dot(x, y).max(0.).sqrt().max(FLOOR))
            .collect();
        let map = Self {
            band,
            rows,
            inverse,
            mean,
            scale,
            sensor_mean,
            sensor_scale,
        };
        map.validate()?;
        Ok(map)
    }
    pub fn band(&self) -> Band {
        self.band
    }
    pub fn validate(&self) -> Result<()> {
        check(&self.rows, C * Z, "spatial projection")?;
        check(&self.inverse, C * Z, "waveform inverse")?;
        check(&self.mean, Z, "projection mean")?;
        check(&self.scale, Z, "projection scale")?;
        check(&self.sensor_mean, C, "electrode mean")?;
        check(&self.sensor_scale, C, "electrode scale")?;
        if self
            .scale
            .iter()
            .chain(&self.sensor_scale)
            .any(|&s| s < FLOOR)
        {
            return Err(Error::Config("invalid source scale".into()));
        }
        let product = mm(&self.inverse, &self.rows, Z);
        for (i, &v) in product.iter().enumerate() {
            if !v.is_finite() || (v - f64::from(i % (C + 1) == 0)).abs() > 1e-8 {
                return Err(Error::Config(
                    "spatial reconstruction fails identity".into(),
                ));
            }
        }
        Ok(())
    }

    pub(super) fn project(&self, x: &[f64], n: usize) -> Vec<f64> {
        let mut y = mm(&self.rows, x, C);
        for ((row, mu), sigma) in y.chunks_exact_mut(n).zip(&self.mean).zip(&self.scale) {
            for value in row {
                *value = (*value - mu) / sigma;
            }
        }
        y
    }
    pub fn input(&self, h: &History) -> Result<Vec<f64>> {
        self.validate()?;
        let x = self.project(&self.band.filter(h)?, HISTORY);
        check(&x, Z * HISTORY, "projected input")?;
        Ok(x)
    }
    /// Project an arbitrary physical trajectory for scoring.
    pub fn project_physical(&self, y: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        check(y, C * HORIZON, "electrode trajectory")?;
        let z = self.project(y, HORIZON);
        check(&z, Z * HORIZON, "projected trajectory")?;
        Ok(z)
    }
    pub fn target(&self, y: &Reference) -> Result<Vec<f64>> {
        self.validate()?;
        if y.band != self.band {
            return Err(Error::Config("target band mismatch".into()));
        }
        let t = self.project(&y.values, HORIZON);
        check(&t, Z * HORIZON, "projected target")?;
        Ok(t)
    }
    pub(super) fn decode(&self, y: &[f64]) -> Vec<f64> {
        let mut z = y.to_vec();
        for ((row, mu), sigma) in z.chunks_exact_mut(HORIZON).zip(&self.mean).zip(&self.scale) {
            for value in row {
                *value = *value * sigma + mu;
            }
        }
        mm(&self.inverse, &z, Z)
    }
    pub fn reconstruct(&self, y: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        check(y, Z * HORIZON, "standardized prediction")?;
        let u = self.decode(y);
        check(&u, C * HORIZON, "reconstructed electrodes")?;
        Ok(u)
    }
    pub(super) fn standardized_gradient(&self, dx: &[f64]) -> Vec<f64> {
        let mut delta = dx.to_vec();
        for (row, s) in delta.chunks_exact_mut(HORIZON).zip(self.sensor_scale) {
            for v in row {
                *v /= s;
            }
        }
        let mut y = mm(&transpose(&self.inverse, Z), &delta, C);
        for (row, &s) in y.chunks_exact_mut(HORIZON).zip(&self.scale) {
            for v in row {
                *v *= s;
            }
        }
        y
    }
}
