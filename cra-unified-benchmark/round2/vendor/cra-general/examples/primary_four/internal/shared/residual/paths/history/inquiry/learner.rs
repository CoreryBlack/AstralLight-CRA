//! Same predictive calculation for every scalar in the record. A coordinate's
//! identity or arithmetic operation is not a diagnostic feature.
use super::{
    Design, Experience, Fallible, LIMIT, METHODS, Reading, SIZE, Start, Step, Trial, receive, send,
};
use cra_general::rng::SplitMix64;
use std::io::BufRead;
const D: usize = 34;
type Col = [f64; D];
type Small = [f64; LIMIT];
type Matrix = [[f64; LIMIT]; LIMIT];

struct Memory {
    scale: Col,
    change: [Col; SIZE],
    shared: [[f64; SIZE]; SIZE],
    prior: [Col; SIZE],
}
impl Memory {
    fn from(xs: &[Experience]) -> Fallible<Self> {
        if xs.len() != SIZE {
            return Err("bad experience count".into());
        }
        let prior: [Col; SIZE] = std::array::from_fn(|q| std::array::from_fn(|j| xs[q].past.at(j)));
        let mut change: [Col; SIZE] =
            std::array::from_fn(|q| std::array::from_fn(|j| xs[q].other.at(j) - prior[q][j]));
        let rms = |v: &[Col; SIZE], j: usize| {
            (v.iter().map(|x| x[j] * x[j]).sum::<f64>() / SIZE as f64).sqrt()
        };
        let scale: Col =
            std::array::from_fn(|j| rms(&change, j).max(rms(&prior, j) * 0.005).max(1e-7));
        let base: Col = std::array::from_fn(|j| rms(&prior, j).max(1e-7));
        let mut gram = [[0.; SIZE]; SIZE];
        for a in &mut change {
            for j in 0..D {
                a[j] /= scale[j];
            }
        }
        for i in 0..SIZE {
            for k in 0..=i {
                let sum = (0..D)
                    .map(|j| {
                        change[i][j] * change[k][j] + prior[i][j] * prior[k][j] / base[j].powi(2)
                    })
                    .sum::<f64>();
                gram[i][k] = sum / (2 * D) as f64;
                gram[k][i] = gram[i][k];
            }
        }
        Ok(Self {
            scale,
            prior,
            change,
            shared: gram,
        })
    }
    fn kernel(&self, i: usize, k: usize, j: usize, extra: bool) -> f64 {
        self.change[i][j] * self.change[k][j]
            + if extra {
                4.0 * self.shared[i][k]
            } else {
                0.10 * self.shared[i][k]
            }
            + if i == k { 0.04 } else { 0. }
    }
}
fn dot(x: &Small, y: &Small, n: usize) -> f64 {
    (0..n).map(|i| x[i] * y[i]).sum()
}
struct Forecast {
    logp: f64,
    mean: [f64; SIZE],
    var: [f64; SIZE],
    proj: [Small; SIZE],
    extra: bool,
}
struct History<'a> {
    m: &'a Memory,
    ids: Vec<usize>,
    y: Vec<Col>,
}
impl<'a> History<'a> {
    fn new(m: &'a Memory, init: &[Reading; 2]) -> Self {
        let mut h = Self {
            m,
            ids: vec![],
            y: vec![],
        };
        h.push([0, 1], init);
        h
    }
    fn push(&mut self, pair: [usize; 2], readings: &[Reading; 2]) {
        for (i, r) in pair.into_iter().zip(readings) {
            self.ids.push(i);
            self.y.push(std::array::from_fn(|j| {
                (r.at(j) - self.m.prior[i][j]) / self.m.scale[j]
            }));
        }
    }
    fn forecast(&self, j: usize, extra: bool, project: bool) -> Forecast {
        let n = self.ids.len();
        let mut l: Matrix = [[0.; LIMIT]; LIMIT];
        let mut z = [0.; LIMIT];
        let mut f = Forecast {
            logp: 0.,
            mean: [0.; SIZE],
            var: [0.; SIZE],
            proj: [[0.; LIMIT]; SIZE],
            extra,
        };
        for i in 0..n {
            for k in 0..=i {
                let v = self.m.kernel(self.ids[i], self.ids[k], j, extra) - dot(&l[i], &l[k], k);
                l[i][k] = if i == k { v.sqrt() } else { v / l[k][k] };
            }
            z[i] = (self.y[i][j] - dot(&l[i], &z, i)) / l[i][i];
            f.logp -= l[i][i].ln() + 0.5 * z[i] * z[i];
        }
        if project {
            for q in 0..SIZE {
                if self.ids.contains(&q) {
                    continue;
                }
                let p = &mut f.proj[q];
                for k in 0..n {
                    p[k] = (self.m.kernel(q, self.ids[k], j, extra) - dot(p, &l[k], k)) / l[k][k];
                }
                f.mean[q] = dot(p, &z, n);
                f.var[q] = self.m.kernel(q, q, j, extra) - dot(p, p, n);
            }
        }
        f
    }
    // Bhattacharyya distance for joint two-question predictions. In open
    // loop even the design parameters are independent of the new readings.
    fn contrast(
        &self,
        j: usize,
        p: &Forecast,
        q: &Forecast,
        a: usize,
        b: usize,
        open: bool,
    ) -> f64 {
        let cov = |f: &Forecast| {
            self.m.kernel(a, b, j, f.extra) - dot(&f.proj[a], &f.proj[b], self.ids.len())
        };
        let (c, d) = (cov(p), cov(q));
        let (u, v, w) = (
            (p.var[a] + q.var[a]) / 2.,
            (p.var[b] + q.var[b]) / 2.,
            (c + d) / 2.,
        );
        let det = (u * v - w * w).max(1e-18);
        let norm = ((p.var[a] * p.var[b] - c * c) * (q.var[a] * q.var[b] - d * d))
            .max(1e-36)
            .sqrt();
        let mut g = 0.5 * (det / norm).ln();
        if !open {
            let (x, y) = (q.mean[a] - p.mean[a], q.mean[b] - p.mean[b]);
            g += (v * x * x + u * y * y - 2. * w * x * y) / (8. * det);
        }
        g.max(0.)
    }
    fn step(&self, method: usize, rng: &mut SplitMix64) -> Step {
        let free: Vec<_> = (0..SIZE).filter(|q| !self.ids.contains(q)).collect();
        let last = self.ids.len() == LIMIT;
        let open = method == 1;
        let mut options = vec![];
        if !last {
            if method >= 2 {
                let a = rng.next_u64() as usize % free.len();
                let b = (a + 1 + rng.next_u64() as usize % (free.len() - 1)) % free.len();
                options.push([free[a].min(free[b]), free[a].max(free[b])]);
            } else {
                for (i, &a) in free.iter().enumerate() {
                    for &b in &free[i + 1..] {
                        options.push([a, b]);
                    }
                }
            }
        }
        let mut utility = vec![0.; options.len()];
        let mut evidence = vec![];
        let mut hypotheses = vec![];
        for j in 0..D {
            let p = self.forecast(j, false, !last);
            let q = self.forecast(j, true, !last);
            let e = q.logp - p.logp;
            evidence.push(e);
            if last {
                continue;
            }
            let odds = if open {
                1.
            } else {
                (e - (D as f64).ln()).clamp(-32., 32.).exp()
            };
            let weight = odds / (1. + odds).powi(2);
            for (g, &[a, b]) in utility.iter_mut().zip(&options) {
                *g += weight * self.contrast(j, &p, &q, a, b, open);
            }
            hypotheses.push((p, q, weight));
        }
        let next = utility
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map(|(k, &gain)| {
                let pair = options[k];
                let [a, b] = pair;
                let j = (0..D)
                    .max_by(|&x, &y| {
                        let u = |i: usize| {
                            let (p, q, w) = &hypotheses[i];
                            w * self.contrast(i, p, q, a, b, open)
                        };
                        u(x).total_cmp(&u(y))
                    })
                    .unwrap();
                let (p, q, _) = &hypotheses[j];
                let predict =
                    |f: &Forecast| pair.map(|i| self.m.prior[i][j] + self.m.scale[j] * f.mean[i]);
                let variance = |f: &Forecast| pair.map(|i| self.m.scale[j].powi(2) * f.var[i]);
                Design {
                    pair,
                    utility: gain,
                    witness: j,
                    predicted: predict(p),
                    alternative: predict(q),
                    variance: [variance(p), variance(q)],
                }
            });
        Step { evidence, next }
    }
}
fn drive(
    start: &Start,
    mut exchange: impl FnMut(usize, Step) -> Fallible<Option<[Reading; 2]>>,
) -> Fallible<()> {
    let m = Memory::from(&start.memory)?;
    for method in 0..METHODS.len() {
        let mut h = History::new(&m, &start.initial);
        let mut rng = SplitMix64::new(start.lottery.wrapping_add(method as u64));
        loop {
            let step = h.step(method, &mut rng);
            if !step.evidence.iter().all(|x| x.is_finite()) {
                return Err("nonfinite evidence".into());
            }
            let choice = step.next.as_ref().map(|v| v.pair);
            match (choice, exchange(method, step)?) {
                (None, None) => break,
                (Some(pair), Some(values)) => h.push(pair, &values),
                _ => return Err("out of sequence".into()),
            }
        }
    }
    Ok(())
}
pub(super) fn stream() -> Fallible<()> {
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    loop {
        let mut s = String::new();
        if input.read_line(&mut s)? == 0 {
            break;
        }
        let start: Start = serde_json::from_str(&s)?;
        drive(&start, |_, step| {
            send(&mut output, &step)?;
            if step.next.is_some() {
                Ok(Some(receive(&mut input)?))
            } else {
                Ok(None)
            }
        })?;
    }
    Ok(())
}
pub(super) fn verify(path: &std::path::Path) -> Fallible<()> {
    let mut count = 0;
    for line in std::io::BufReader::new(std::fs::File::open(path)?).lines() {
        let t: Trial = serde_json::from_str(&line?)?;
        let mut cursor = [0; METHODS.len()];
        drive(&t.start, |method, step| {
            let at = cursor[method];
            cursor[method] += 1;
            if serde_json::to_vec(&step)? != serde_json::to_vec(&t.methods[method][at])? {
                return Err("prediction was not made from the visible prefix".into());
            }
            Ok(t.responses[method].get(at).cloned())
        })?;
        count += 1;
    }
    if count == 0 {
        return Err("empty replay".into());
    }
    println!("replayed {count} windows from visible prefixes");
    Ok(())
}
