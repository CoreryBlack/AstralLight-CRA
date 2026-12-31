//! No filesystem, model, intervention, operation or receipt source access.
//! The first one or two batches are anonymous reference experience. The last batch
//! is only assigned to frozen centroids, never used to scale or fit them.
use super::{Fallible, K, ROWS, WINDOW, Window, Write, hash};
use cra_general::rng::SplitMix64;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write as _};
const WIDTH: usize = 7;
type Point = [f64; WIDTH];
const MODES: [[bool; WIDTH]; 5] = [
    [true; WIDTH],
    [true, false, false, false, false, false, false],
    [true, true, true, true, true, false, false],
    [false, false, false, true, false, true, true],
    [true, true, true, true, true, true, false],
];
pub(super) const NAMES: [&str; 5] = [
    "all",
    "current_correctness",
    "outcomes",
    "without_feedback",
    "without_peers",
];

fn value(w: &Write, i: usize) -> f64 {
    w.codes[i] as f64 * w.scale as f64
}
pub(super) fn features(w: &Window) -> Point {
    let mut v = [0.; WIDTH];
    let mut change = [0.; 32];
    let mut peers = [0.; 3];
    for [prior, now] in &w.pairs {
        v[0] += f64::from(now.emitted != Some(now.observed));
        v[1] += f64::from(prior.emitted != Some(prior.observed));
        v[2] += ((now.raw - now.observed as f64).abs().ln_1p()
            + (prior.raw - prior.observed as f64).abs().ln_1p())
            / 2.;
        v[3] += (now.raw - prior.raw).abs().ln_1p();
        v[4] += f64::from(prior.observed != now.observed);
        for (i, c) in change.iter_mut().enumerate() {
            *c += (value(&prior.write, i) - value(&now.write, i)).powi(2);
            for t in [prior, now] {
                for (j, p) in t.probes.iter().enumerate() {
                    peers[j] += (value(&t.write, i) - value(p, i)).powi(2);
                }
            }
        }
    }
    for x in &mut v[..5] {
        *x /= WINDOW as f64;
    }
    v[5] = change.into_iter().fold(0., f64::max) / change.iter().sum::<f64>().max(1e-20);
    let nearest = peers.into_iter().fold(f64::INFINITY, f64::min);
    v[6] = (nearest / peers.iter().sum::<f64>().max(1e-20)).sqrt();
    v
}
fn dist(a: &Point, b: &Point) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}
#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub(super) struct Assignment {
    pub cluster: usize,
    pub margin: f64,
}
fn assign(x: &Point, centers: &[Point; K]) -> Assignment {
    let mut d = std::array::from_fn::<_, K, _>(|j| (dist(x, &centers[j]), j));
    d.sort_by(|a, b| a.0.total_cmp(&b.0));
    Assignment {
        cluster: d[0].1,
        margin: (d[1].0 - d[0].0) / d[1].0.max(1e-20),
    }
}
fn normalized(x: &Point, mean: &Point, scale: &Point) -> Point {
    std::array::from_fn(|j| (x[j] - mean[j]) * scale[j])
}
#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub(super) struct Model {
    mean: Point,
    scale: Point,
    centers: [Point; K],
    sse: f64,
}
impl Model {
    pub(super) fn predict(&self, x: &Point) -> Assignment {
        assign(&normalized(x, &self.mean, &self.scale), &self.centers)
    }
}
fn fit(xs: &[Point], mask: [bool; WIDTH]) -> Model {
    let n = xs.len() as f64;
    let mean = std::array::from_fn(|j| {
        if mask[j] {
            xs.iter().map(|x| x[j]).sum::<f64>() / n
        } else {
            0.
        }
    });
    let scale = std::array::from_fn(|j| {
        if !mask[j] {
            return 0.;
        }
        let sd = (xs.iter().map(|x| (x[j] - mean[j]).powi(2)).sum::<f64>() / n).sqrt();
        if sd < 1e-10 { 0. } else { 1. / sd }
    });
    let data: Vec<_> = xs.iter().map(|x| normalized(x, &mean, &scale)).collect();
    let mut rng = SplitMix64::new(5207);
    let mut best = Model {
        mean,
        scale,
        centers: [[0.; WIDTH]; K],
        sse: f64::INFINITY,
    };
    for _ in 0..24 {
        let mut centers = [data[rng.next_u64() as usize % data.len()]; K];
        let mut d = vec![f64::INFINITY; data.len()];
        for j in 1..K {
            for (a, x) in d.iter_mut().zip(&data) {
                *a = a.min(dist(x, &centers[j - 1]));
            }
            let mut pick = rng.unit() * d.iter().sum::<f64>();
            for (i, &weight) in d.iter().enumerate() {
                pick -= weight;
                if pick < 0. {
                    centers[j] = data[i];
                    break;
                }
            }
        }
        for _ in 0..100 {
            let mut sums = [[0.; WIDTH]; K];
            let mut counts = [0; K];
            for x in &data {
                let j = assign(x, &centers).cluster;
                for (s, &y) in sums[j].iter_mut().zip(x) {
                    *s += y;
                }
                counts[j] += 1;
            }
            let prev = centers;
            for j in 0..K {
                if counts[j] > 0 {
                    centers[j] = sums[j].map(|v| v / counts[j] as f64);
                }
            }
            if prev == centers {
                break;
            }
        }
        let sse = data
            .iter()
            .map(|x| dist(x, &centers[assign(x, &centers).cluster]))
            .sum();
        if sse < best.sse {
            best.centers = centers;
            best.sse = sse;
        }
    }
    best
}
#[derive(Serialize, Deserialize)]
pub(super) struct Prediction {
    pub digest: String,
    pub choices: Vec<Assignment>,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Output {
    pub models: Vec<Model>,
    pub rows: Vec<Prediction>,
}
pub(super) fn run(personal: bool) -> Fallible<()> {
    let n = if personal { ROWS } else { 2 * ROWS };
    let mut lines = std::io::stdin().lock().lines();
    let mut points = vec![];
    let mut digests = vec![];
    for _ in 0..n {
        let line = lines.next().ok_or("incomplete reference")??;
        points.push(features(&serde_json::from_str(&line)?));
        digests.push(hash(line.as_bytes()));
    }
    let models: Vec<_> = MODES.map(|m| fit(&points, m)).into();
    let predict = |digest, x: &Point| Prediction {
        digest,
        choices: models.iter().map(|m| m.predict(x)).collect(),
    };
    let mut rows: Vec<_> = digests
        .into_iter()
        .zip(&points)
        .map(|(d, x)| predict(d, x))
        .collect();
    for line in lines {
        let s = line?;
        let x = features(&serde_json::from_str(&s)?);
        rows.push(predict(hash(s.as_bytes()), &x));
    }
    if rows.len() != n + ROWS {
        return Err("unexpected blind set size".into());
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    serde_json::to_writer(&mut out, &Output { models, rows })?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_variance_abstains() {
        let x = [1.; WIDTH];
        assert_eq!(fit(&[x; 10], MODES[0]).predict(&x).margin, 0.);
    }
    #[test]
    fn removed_coordinates_cannot_affect_fit() {
        let xs: Vec<_> = (0..70).map(|i| [i as f64; WIDTH]).collect();
        let mut ys = xs.clone();
        for y in &mut ys {
            for i in [0, 1, 2, 4] {
                y[i] = -300.;
            }
        }
        let a = fit(&xs, MODES[3]);
        let b = fit(&ys, MODES[3]);
        assert_eq!(a, b);
        assert_eq!(a.predict(&xs[1]), b.predict(&ys[1]));
    }
}
