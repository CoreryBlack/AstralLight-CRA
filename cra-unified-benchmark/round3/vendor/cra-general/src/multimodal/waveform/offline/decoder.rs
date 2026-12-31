//! Stage 2. Leave one target block out, estimate linear filters and
//! templates only on the other measured blocks. No Stage 1 parameters
//! or running statistics enter this module.
use super::*;
use linalg::{dot, mm, principal, transpose};
use std::f64::consts::TAU;
const C: usize = CHANNELS;
const K: usize = COORDINATES;
const HARMONICS: usize = 5;

// Confirmed against Freq_Phase.mat and all 70 BETA wof headers. The
// order is deliberately not changed in either the trials or the labels.
fn frequency(cohort: Cohort, k: usize) -> f64 {
    match cohort {
        Cohort::Benchmark => 8. + (k % 8) as f64 + 0.2 * (k / 8) as f64,
        Cohort::Beta => 8. + 0.2 * ((k + 3) % 40) as f64,
    }
}
fn center(x: &mut [f64]) {
    let mu = x.iter().sum::<f64>() / x.len() as f64;
    for v in x {
        *v -= mu;
    }
}
struct Basis {
    q: Vec<f64>,
    n: usize,
}
impl Basis {
    fn new(cohort: Cohort, k: usize, n: usize) -> Result<Self> {
        let mut q = vec![];
        for h in 1..=HARMONICS {
            for phase in [0., 0.25] {
                let mut a = (0..n)
                    .map(|t| {
                        (TAU * (frequency(cohort, k) * h as f64 * t as f64 / SAMPLE_RATE as f64
                            + phase))
                            .sin()
                    })
                    .collect::<Vec<_>>();
                center(&mut a);
                // Reorthogonalize these ten short reference columns.
                for _ in 0..2 {
                    for u in q.chunks_exact(n) {
                        let s = dot(&a, u);
                        for (x, b) in a.iter_mut().zip(u) {
                            *x -= s * b;
                        }
                    }
                }
                let norm = dot(&a, &a).sqrt();
                if norm < 1e-10 {
                    return Err(Error::Config("singular TDCA reference".into()));
                }
                q.extend(a.into_iter().map(|v| v / norm));
            }
        }
        Ok(Self { q, n })
    }
    fn project(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.; x.len()];
        for (row, out) in x.chunks_exact(self.n).zip(y.chunks_exact_mut(self.n)) {
            for u in self.q.chunks_exact(self.n) {
                let s = dot(row, u);
                for (a, b) in out.iter_mut().zip(u) {
                    *a += s * b;
                }
            }
        }
        y
    }
    fn energy(&self, x: &[f64]) -> f64 {
        self.q.chunks_exact(self.n).map(|u| dot(u, x).powi(2)).sum()
    }
}
fn sum(x: &mut [f64], y: &[f64], scale: f64) {
    for (u, v) in x.iter_mut().zip(y) {
        *u += v * scale;
    }
}
fn gram(x: &[f64], n: usize) -> Vec<f64> {
    mm(x, &transpose(x, n), n)
}
fn solve(a: &[f64], b: &mut [f64]) -> Result<Vec<f64>> {
    let tr = (0..C).map(|k| b[k * C + k]).sum::<f64>() / C as f64;
    for i in 0..C {
        b[i * C + i] += 1e-6 * tr;
    }
    principal(a, b, C)
}
fn centered(source: &[f64], n: usize) -> Vec<f64> {
    let mut x = Vec::with_capacity(C * n);
    for row in source.chunks_exact(HISTORY + HORIZON) {
        let i = x.len();
        x.extend_from_slice(&row[..n]);
        center(&mut x[i..]);
    }
    x
}

/// Score all classes in native order. No trial or true class identifier
/// is provided to `score`. Delay zero, one discriminant direction per band.
struct Filters {
    metric: Vec<f64>,
    spatial: Vec<f64>,
    trca_templates: Vec<Vec<f64>>,
    tdca_templates: Vec<Vec<f64>>,
    n: usize,
}
impl Filters {
    fn fit(refs: &[Basis], x: &[Vec<f64>], blocks: usize, held: usize, n: usize) -> Result<Self> {
        let mut w = Vec::with_capacity(K * C);
        let mut sb = vec![0.; C * C];
        let mut sw = vec![0.; C * C];
        let mut overall = vec![0.; C * 2 * n];
        let mut templates = vec![];
        let mut projection = vec![];
        let m = (blocks - 1) as f64;
        for (k, trials) in x.chunks_exact(blocks).enumerate() {
            let mut mean = vec![0.; C * n];
            let mut within = vec![0.; C * C];
            let mut aux = vec![0.; C * C];
            for (b, row) in trials.iter().enumerate() {
                if b == held {
                    continue;
                }
                sum(&mut mean, row, 1. / m);
                sum(&mut within, &gram(row, n), 1.);
                sum(&mut aux, &gram(&refs[k].project(row), n), 1.);
            }
            // Sum over different blocks using the Gram of the sum.
            let mut cross = gram(&mean, n);
            for (v, q) in cross.iter_mut().zip(&within) {
                *v = *v * m * m - q;
            }
            let mut regular = within.clone();
            w.extend(solve(&cross, &mut regular)?);
            // Center within class, then between classes. The two halves
            // of [X, XQQ^T] are concatenated along time.
            let projected = refs[k].project(&mean);
            let mut augmented = gram(&mean, n);
            sum(&mut augmented, &gram(&projected, n), 1.);
            sum(&mut sw, &within, 1.);
            sum(&mut sw, &aux, 1.);
            sum(&mut sw, &augmented, -m);
            sum(&mut sb, &augmented, 1.);
            sum(&mut overall[..C * n], &mean, 1. / K as f64);
            sum(&mut overall[C * n..], &projected, 1. / K as f64);
            templates.push(mean);
            projection.push(projected);
        }
        for part in overall.chunks_exact(C * n) {
            sum(&mut sb, &gram(part, n), -(K as f64));
        }
        let spatial = solve(&sb, &mut sw)?;
        // eTRCA correlation between all forty projected rows is equivalent
        // to this 9 x 9 metric. No 40 x time scratch per candidate.
        let metric = mm(&transpose(&w, C), &w, K);
        let mut trca_templates = vec![];
        let mut tdca_templates = vec![];
        for (x, projected) in templates.iter().zip(&projection) {
            let mut t = mm(&metric, x, C);
            let norm = dot(x, &t).sqrt().max(1e-12);
            for a in &mut t {
                *a /= norm;
            }
            trca_templates.push(t);
            let mut a = mm(&spatial, x, C);
            let b = mm(&spatial, projected, C);
            let scale = (dot(&a, &a) + dot(&b, &b)).sqrt().max(1e-12);
            // P is an orthogonal projector, so <Px, Py> = <x, Py>.
            for (u, v) in a.iter_mut().zip(&b) {
                *u = (*u + v) / scale;
            }
            tdca_templates.push(a);
        }
        Ok(Self {
            metric,
            spatial,
            trca_templates,
            tdca_templates,
            n,
        })
    }
    fn score(&self, refs: &[Basis], trial: &[f64], weight: f64, out: &mut CandidateScores) {
        let x = centered(trial, self.n);
        let norm = dot(&x, &mm(&self.metric, &x, C)).sqrt().max(1e-12);
        let v = mm(&self.spatial, &x, C);
        let vv = dot(&v, &v);
        for (i, basis) in refs.iter().enumerate() {
            let trca = dot(&x, &self.trca_templates[i]) / norm;
            let tdca = dot(&v, &self.tdca_templates[i]) / (vv + basis.energy(&v)).sqrt().max(1e-12);
            out.etr[i] += weight * trca;
            out.td[i] += weight * tdca;
        }
    }
}

#[derive(Clone)]
struct CandidateScores {
    etr: [f64; K],
    td: [f64; K],
}
#[derive(Serialize, Debug)]
pub struct Accuracy {
    pub n: usize,
    pub correct: usize,
    pub accuracy: f64,
    pub nominal_bits_per_min: f64,
}
pub fn bits_per_minute(p: f64, seconds: f64) -> Result<f64> {
    if !seconds.is_finite() || seconds <= 0. || !(0.0..=1.).contains(&p) {
        return Err(Error::Value("invalid ITR arguments".into()));
    }
    if p <= 1. / K as f64 {
        return Ok(0.);
    }
    let tail = if p == 1. {
        0.
    } else {
        (1. - p) * ((1. - p) / (K - 1) as f64).log2()
    };
    Ok(60. / seconds * ((K as f64).log2() + p * p.log2() + tail))
}
impl Accuracy {
    fn measure<'a>(
        rows: impl Iterator<Item = &'a [f64; K]>,
        blocks: usize,
        seconds: f64,
    ) -> Result<Self> {
        let mut correct = 0;
        for (j, x) in rows.enumerate() {
            check(x, K, "decoder scores")?;
            let mut best = 0;
            for k in 1..K {
                if x[k] > x[best] {
                    best = k;
                }
            }
            correct += usize::from(best == j / blocks);
        }
        let n = K * blocks;
        let accuracy = correct as f64 / n as f64;
        Ok(Self {
            n,
            correct,
            accuracy,
            nominal_bits_per_min: bits_per_minute(accuracy, seconds)?,
        })
    }
}
#[derive(Serialize, Debug)]
pub struct Decoding {
    pub condition: &'static str,
    pub etrca: Accuracy,
    pub tdca: Accuracy,
}
pub(super) struct Decoder {
    refs: [Vec<Basis>; 3],
    scores: [Vec<CandidateScores>; 5],
    blocks: usize,
}
impl Decoder {
    pub(super) fn new(cohort: Cohort) -> Result<Self> {
        let build = |n| {
            (0..K)
                .map(|k| Basis::new(cohort, k, n))
                .collect::<Result<Vec<_>>>()
        };
        let blocks = cohort.blocks();
        let empty = CandidateScores {
            etr: [0.; K],
            td: [0.; K],
        };
        Ok(Self {
            refs: [
                build(HISTORY)?,
                build(HISTORY + PREFIX)?,
                build(HISTORY + HORIZON)?,
            ],
            scores: std::array::from_fn(|_| vec![empty.clone(); blocks * K]),
            blocks,
        })
    }
    pub(super) fn update(
        &mut self,
        band: Band,
        measured: &[Vec<f64>],
        predicted: &[Vec<f64>],
    ) -> Result<()> {
        let weight = (band as usize as f64 + 1.).powf(-1.25) + 0.25;
        for (i, n) in [HISTORY, HISTORY + PREFIX, HISTORY + HORIZON]
            .into_iter()
            .enumerate()
        {
            let data = measured.iter().map(|x| centered(x, n)).collect::<Vec<_>>();
            for held in 0..self.blocks {
                let f = Filters::fit(&self.refs[i], &data, self.blocks, held, n)?;
                for trial in (held..self.blocks * K).step_by(self.blocks) {
                    f.score(
                        &self.refs[i],
                        &predicted[trial],
                        weight,
                        &mut self.scores[i][trial],
                    );
                    if i != 0 {
                        f.score(
                            &self.refs[i],
                            &measured[trial],
                            weight,
                            &mut self.scores[i + 2][trial],
                        );
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn finish(self) -> Result<Vec<Decoding>> {
        let tasks = [
            ("history200", 0.7),
            ("pred52", 0.7),
            ("pred100", 0.7),
            ("oracle52", 0.752),
            ("oracle100", 0.8),
        ];
        self.scores
            .into_iter()
            .zip(tasks)
            .map(|(v, (condition, t))| {
                Ok(Decoding {
                    condition,
                    etrca: Accuracy::measure(v.iter().map(|x| &x.etr), self.blocks, t)?,
                    tdca: Accuracy::measure(v.iter().map(|x| &x.td), self.blocks, t)?,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn time_calibration_has_finite_limits() {
        assert_eq!(bits_per_minute(0.025, 0.7).unwrap(), 0.);
        assert_eq!(bits_per_minute(0., 0.7).unwrap(), 0.);
        assert!((bits_per_minute(1., 0.7).unwrap() - 60. * 40f64.log2() / 0.7).abs() < 1e-12);
        assert!(bits_per_minute(1., 0.).is_err());
    }
    #[test]
    fn cohort_order_and_reference_orthogonality() {
        for cohort in [Cohort::Beta, Cohort::Benchmark] {
            let mut bins = (0..40)
                .map(|k| (5. * frequency(cohort, k)).round() as usize)
                .collect::<Vec<_>>();
            bins.sort_unstable();
            assert_eq!(bins, (40..80).collect::<Vec<_>>());
            let b = Basis::new(cohort, 6, 50).unwrap();
            for (i, row) in gram(&b.q, 50).chunks_exact(10).enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    assert!((v - f64::from(i == j)).abs() < 1e-12);
                }
            }
        }
        assert_ne!(frequency(Cohort::Beta, 0), frequency(Cohort::Benchmark, 0));
    }
    #[test]
    fn filters_are_independent_of_held_block() {
        let mut rng = crate::rng::SplitMix64::new(13);
        let mut x = (0..K * 4)
            .map(|_| (0..C * 50).map(|_| rng.uniform(1.)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let refs = (0..K)
            .map(|k| Basis::new(Cohort::Beta, k, 50).unwrap())
            .collect::<Vec<_>>();
        let a = Filters::fit(&refs, &x, 4, 2, 50).unwrap();
        for trial in x.iter_mut().skip(2).step_by(4) {
            trial.fill(f64::NAN);
        }
        let b = Filters::fit(&refs, &x, 4, 2, 50).unwrap();
        assert_eq!(a.metric, b.metric);
        assert_eq!(a.spatial, b.spatial);
        assert_eq!(a.tdca_templates, b.tdca_templates);
        assert_eq!(a.trca_templates, b.trca_templates);
    }
}
