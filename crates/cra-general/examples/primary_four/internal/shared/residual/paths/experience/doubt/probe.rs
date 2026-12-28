//! Before asking, construct a pair of conditional predictions for the most
//! discriminating slot. Only a returned observation can resolve the contrast.
use super::*;
#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq)]
pub(super) struct Gaussian {
    mean: f64,
    variance: f64,
}
impl Gaussian {
    fn loss(self, v: f64) -> f64 {
        0.5 * (self.variance.ln() + (v - self.mean).powi(2) / self.variance)
    }
    fn divergence(self, other: Self) -> f64 {
        0.5 * ((other.variance / self.variance).ln()
            + (self.variance + (self.mean - other.mean).powi(2)) / other.variance
            - 1.)
            .max(0.)
    }
}
#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq)]
pub(super) struct Test {
    pub id: usize,
    pub axes: [usize; 2],
    pub slot: usize,
    // Conditional marginal predictions under the ordinary and extra-variation models.
    pub predictions: [[Gaussian; 2]; 2],
    pub separation: f64,
}
impl Test {
    pub fn observe(&self, o: &Observation) -> Fallible<f64> {
        if o.id != self.id {
            return Err("wrong experimental response".into());
        }
        let evidence = |i: usize| {
            let y = o.delta[self.slot][self.axes[i]];
            let [usual, extra] = self.predictions[i];
            usual.loss(y) - extra.loss(y)
        };
        // Positive values favor the rival. This is a contrast of two marginal
        // scores; no independence or calibrated probability is assumed.
        Ok(evidence(1) - evidence(0))
    }
}

struct Kernel {
    l: Vec<Row>,
    z: Vec<[f64; 2]>,
    weight: f64,
    jitter: f64,
}
impl Kernel {
    fn new(r: &[Row], h: &[Row], x: &[Row], axes: [usize; 2], weight: f64, jitter: f64) -> Self {
        let mut l = vec![[0.; 32]; r.len()];
        let mut z = vec![[0.; 2]; r.len()];
        for i in 0..r.len() {
            for j in 0..=i {
                let t = dot(&h[i], &h[j]) / 32. + weight * dot(&r[i], &r[j])
                    - dot(&l[i][..j], &l[j][..j]);
                l[i][j] = if i == j {
                    (t + jitter).max(jitter).sqrt()
                } else {
                    t / l[j][j]
                };
            }
            for a in 0..2 {
                z[i][a] =
                    (x[i][axes[a]] - (0..i).map(|k| l[i][k] * z[k][a]).sum::<f64>()) / l[i][i];
            }
        }
        Self {
            l,
            z,
            weight,
            jitter,
        }
    }
    fn predict(&self, r: &[Row], h: &[Row], read: &Row, past: &Row) -> [Gaussian; 2] {
        let mut k = [0.; 32];
        let mut mean = [0.; 2];
        for i in 0..r.len() {
            k[i] = (dot(past, &h[i]) / 32. + self.weight * dot(read, &r[i])
                - dot(&k[..i], &self.l[i][..i]))
                / self.l[i][i];
            for a in 0..2 {
                mean[a] += k[i] * self.z[i][a];
            }
        }
        let variance = (dot(past, past) / 32. + self.weight * dot(read, read) - dot(&k, &k)
            + self.jitter)
            .max(self.jitter);
        mean.map(|mean| Gaussian { mean, variance })
    }
}
pub(super) struct Plan<'a> {
    axes: [usize; 2],
    r: Vec<Row>,
    h: Vec<Row>,
    kernels: [Kernel; 2],
    context: state::Context<'a>,
    state: &'a State,
    bank: &'a [Prior],
    conflict: f64,
    persistence: f64,
}
impl<'a> Plan<'a> {
    pub fn new(
        bank: &'a [Prior],
        obs: &[Observation],
        state: &'a State,
        view: &Reading,
        noise: f64,
        persistence: usize,
    ) -> Self {
        let (r, h, x) = views::arrays(bank, obs);
        let leader = state.order[0];
        let axes = [leader, view.opposition(leader)];
        let energy = |v: &[Row]| v.iter().map(|a| dot(a, a)).sum::<f64>();
        let weight = energy(&h) / (32. * energy(&r)).max(1e-16) * 0.001;
        let jitter = (energy(&h) * 1e-12 / (32 * r.len()) as f64).max(1e-18);
        let kernels = [weight, weight + noise].map(|w| Kernel::new(&r, &h, &x, axes, w, jitter));
        Self {
            axes,
            r,
            h,
            kernels,
            context: state::Context::new(bank, obs),
            state,
            bank,
            conflict: view.margin(axes[1], axes[0]),
            persistence: persistence as f64,
        }
    }
    pub fn propose(&self, id: usize) -> (Test, Vec<f64>) {
        let q = &self.bank[id];
        let test = (0..4)
            .map(|slot| {
                let [normal, changed] = self
                    .kernels
                    .each_ref()
                    .map(|k| k.predict(&self.r, &self.h, &q.read[slot], &q.change[slot]));
                let predictions = std::array::from_fn(|j| [normal[j], changed[j]]);
                let separation = predictions
                    .iter()
                    .map(|[a, b]| (a.divergence(*b) + b.divergence(*a)).ln_1p())
                    .sum();
                Test {
                    id,
                    axes: self.axes,
                    slot,
                    predictions,
                    separation,
                }
            })
            .max_by(|a, b| a.separation.total_cmp(&b.separation))
            .unwrap();
        let mut x = self.context.describe(id, self.state, false);
        let mut signal = vec![test.separation];
        for [a, b] in test.predictions {
            signal.extend([
                a.divergence(b).ln_1p(),
                b.divergence(a).ln_1p(),
                ((a.mean - b.mean).powi(2) / a.variance).ln_1p(),
                (b.variance / a.variance).ln(),
            ]);
        }
        for v in [1., self.conflict.tanh(), self.persistence] {
            x.extend(signal.iter().map(|f| v * f));
        }
        (test, x)
    }
}

// The volume score uses every slot. The Schur complement is evaluated
// sequentially on four vectors without observing the candidate's response.
impl Kernel {
    fn log_volume(&self, r: &[Row], h: &[Row], q: &Prior) -> f64 {
        let n = r.len();
        let mut l = [[0.; 32]; 4];
        let mut out = 0.;
        for i in 0..4 {
            for j in 0..=n + i {
                let (read, past, prev) = if j < n {
                    (&r[j], &h[j], &self.l[j])
                } else {
                    (&q.read[j - n], &q.change[j - n], &l[j - n])
                };
                let v = dot(&q.change[i], past) / 32. + self.weight * dot(&q.read[i], read)
                    - dot(&l[i][..j], &prev[..j]);
                if j == n + i {
                    let variance = (v + self.jitter).max(self.jitter);
                    out += variance.ln();
                    l[i][j] = variance.sqrt();
                } else {
                    let val = v / prev[j];
                    l[i][j] = val;
                }
            }
        }
        out
    }
}
impl Plan<'_> {
    pub fn volume(&self, id: usize) -> f64 {
        let [base, extra] = self
            .kernels
            .each_ref()
            .map(|k| k.log_volume(&self.r, &self.h, &self.bank[id]));
        extra - base
    }
}
