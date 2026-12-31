use super::*;

// The V5.3 peer readout, using only observations already returned.
pub struct State {
    pub order: Vec<usize>,
    pub scores: Row,
    pub v: Vec<f64>,
}
fn energy(x: &[Row]) -> f64 {
    x.iter().map(|a| dot(a, a)).sum::<f64>()
}
fn peer(r: &[Row], h: &[Row], x: &[Row]) -> Row {
    let mut l = [[0.; 32]; 32];
    let mut z = [[0.; 32]; 32];
    let n = x.len();
    let norm = energy(h).max(1e-20) / 32.;
    let rho = norm / energy(r).max(1e-20);
    let mut out = [0.; 32];
    for i in 0..n {
        for j in 0..=i {
            let t = dot(&h[i], &h[j]) / 32. + rho * 0.001 * dot(&r[i], &r[j])
                - dot(&l[i][..j], &l[j][..j])
                + dot(&x[i], &x[j]) / 32.;
            l[i][j] = if i == j {
                (t + norm * 1e-9 / n as f64).sqrt()
            } else {
                t / l[j][j]
            };
        }
        for (j, p) in out.iter_mut().enumerate() {
            let a = (0..i).map(|k| l[i][k] * z[k][j]).sum::<f64>();
            z[i][j] = (x[i][j] - a) / l[i][i];
            *p += z[i][j].powi(2) / 32.;
        }
    }
    out.map(|p| p / (1. - p).max(1e-12))
}
impl State {
    pub fn new(bank: &[Prior], obs: &[Observation]) -> Self {
        assert!((2..=8).contains(&obs.len()));
        let mut r = vec![];
        let mut h = vec![];
        let mut x = vec![];
        let (mut missed, mut old, mut drift, mut residual) = (0., 0., 0., 0.);
        for o in obs {
            let p = &bank[o.id];
            r.extend_from_slice(&p.read);
            h.extend_from_slice(&p.change);
            x.extend_from_slice(&o.delta);
            missed += f64::from(o.emitted != Some(o.feedback));
            old += (p.base - p.feedback as f64).abs().ln_1p();
            drift += (o.raw - p.base).abs().ln_1p();
            residual += (o.raw - o.feedback as f64).abs().ln_1p();
        }
        let scores = peer(&r, &h, &x);
        let mut order: Vec<_> = (0..32).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let sum = scores.iter().sum::<f64>().max(1e-15);
        let top = order[0];
        let peak = scores[top];
        let second = scores[order[1]];
        let mass = scores.map(|x| x / sum);
        let n = obs.len() as f64;
        let gap = (peak.ln_1p() - second.ln_1p()).max(0.);
        let alive = scores.iter().filter(|&&x| x > 1e-10).count() as f64;
        let entropy = -mass.iter().map(|&p| p * p.max(1e-15).ln()).sum::<f64>();
        let v = vec![
            n,
            peak.ln_1p(),
            second.ln_1p(),
            gap,
            peak / sum,
            second / sum,
            entropy,
            mass.iter().map(|v| v * v).sum(),
            alive,
            sum.ln_1p(),
            missed / n,
            old / n,
            drift / n,
            residual / n,
            (residual - old) / n,
            gap * n,
            n * peak / sum,
            (energy(&x) / energy(&h).max(1e-15)).ln_1p(),
        ];
        Self { order, scores, v }
    }
    pub fn winner(&self) -> Option<usize> {
        (self.scores[self.order[0]] > self.scores[self.order[1]]).then_some(self.order[0])
    }
    pub fn target(&self, check: &[Option<usize>; 2]) -> [f64; 2] {
        let avg = check
            .iter()
            .flatten()
            .map(|id| 1. / (1 + self.order.iter().position(|j| j == id).unwrap()) as f64)
            .sum::<f64>()
            / 2.;
        let winner = self.winner();
        [
            avg,
            f64::from(winner.is_some() && check.iter().all(|&w| w == winner)),
        ]
    }
}

// Orthonormal spans of the recorded reads and past changes. These quantify
// the possible novelty of a question without looking at its current response.
#[derive(Default, Clone)]
struct Basis {
    q: Vec<Row>,
}
impl Basis {
    fn extend(&mut self, slots: &Slots) -> [f64; 3] {
        let (mut total, mut unexplained, mut volume) = (0., 0., 0.);
        for r in slots {
            let mut a = *r;
            total += dot(r, r);
            for _ in 0..2 {
                for b in &self.q {
                    let d = dot(&a, b);
                    for k in 0..32 {
                        a[k] -= d * b[k];
                    }
                }
            }
            let norm = dot(&a, &a);
            unexplained += norm;
            volume += (norm + 1e-14).ln();
            if norm > 1e-20 && self.q.len() < 32 {
                self.q.push(a.map(|v| v / norm.sqrt()));
            }
        }
        [(total + 1e-15).ln(), (unexplained + 1e-15).ln(), volume]
    }
}
pub struct Context<'a> {
    bank: &'a [Prior],
    ids: Vec<usize>,
    read: Basis,
    change: Basis,
}
impl<'a> Context<'a> {
    pub fn new(bank: &'a [Prior], obs: &[Observation]) -> Self {
        let mut read = Basis::default();
        let mut change = Basis::default();
        let ids = obs.iter().map(|o| o.id).collect::<Vec<_>>();
        for &i in &ids {
            read.extend(&bank[i].read);
            change.extend(&bank[i].change);
        }
        Self {
            bank,
            ids,
            read,
            change,
        }
    }
    pub fn describe(&self, id: usize, now: &State, history_only: bool) -> Vec<f64> {
        let p = &self.bank[id];
        let r = self.read.clone().extend(&p.read);
        let h = self.change.clone().extend(&p.change);
        let n = self.ids.len() as f64;
        let mut a = vec![
            r[0],
            r[1],
            r[2],
            h[0],
            h[1],
            h[2],
            (p.then - p.base).abs().ln_1p(),
            (p.base - p.feedback as f64).abs().ln_1p(),
            (p.key[0] as f64).ln_1p(),
            (p.key[2] as f64).ln_1p(),
            self.ids
                .iter()
                .filter(|&&j| self.bank[j].key[1] == p.key[1])
                .count() as f64
                / n,
        ];
        for k in 0..4 {
            a.push(f64::from(p.key[1] == k));
        }
        let mut out = a.clone();
        out.extend(a.iter().map(|u| u * n));
        // The final descriptors are tied to the current two leading hypotheses.
        for &j in &now.order[..2] {
            let s = p.change.iter().map(|u| u[j] * u[j]).sum::<f64>();
            let recent = self
                .ids
                .iter()
                .flat_map(|&k| self.bank[k].change.iter())
                .map(|u| u[j] * u[j])
                .sum::<f64>()
                / n;
            out.push(if history_only {
                0.
            } else {
                (s + 1e-12).ln() - (recent + 1e-12).ln()
            });
        }
        let interactions = if history_only {
            [0.; 3]
        } else {
            [now.v[4], now.v[10], now.v[14]]
        };
        for val in interactions {
            out.extend(a[..7].iter().map(|x| x * val));
        }
        out
    }
}
