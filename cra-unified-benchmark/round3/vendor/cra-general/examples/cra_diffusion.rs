//! Frozen-trace diagnostic. Predict has no label input. No model update.
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
};
type Row = [f64; 32];
#[derive(Deserialize)]
struct Prior {
    read: [Row; 4],
    change: [Row; 4],
}
#[derive(Deserialize)]
struct Obs {
    id: usize,
    delta: [Row; 4],
}
#[derive(Deserialize)]
struct Model {
    view: View,
    cut: f64,
}
#[derive(Deserialize)]
struct View {
    history: f64,
    ridge: f64,
    exponent: f64,
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn dot_all(v: &[Row]) -> f64 {
    v.iter().map(|x| dot(x, x)).sum()
}
// Snapshot of V5.3 views.rs. Check all leaders against the archived predictions.
fn contrast(r: &[Row], h: &[Row], x: &[Row], a: f64, b: f64, c: f64) -> Row {
    let n = x.len();
    let norm = dot_all(h).max(1e-20);
    let lambda = norm / dot_all(r).max(1e-20) * b;
    let eps = (norm + c * dot_all(x)) * 1e-12 / n as f64;
    let mut z = [[0.; 32]; 32];
    let mut l = [[0.; 32]; 32];
    let mut out = [0.; 32];
    for i in 0..n {
        for j in 0..=i {
            let y = a * dot(&h[i], &h[j]) + c * dot(&x[i], &x[j]) + lambda * dot(&r[i], &r[j])
                - dot(&l[i][..j], &l[j][..j]);
            l[i][j] = if i == j {
                (y + eps).sqrt()
            } else {
                y / l[j][j]
            };
        }
        for k in 0..32 {
            z[i][k] = (x[i][k] - (0..i).map(|j| l[i][j] * z[j][k]).sum::<f64>()) / l[i][i];
            out[k] += z[i][k] * z[i][k];
        }
    }
    out.map(|p| p / (1. - p * c).max(1e-8))
}
fn measure(bank: &[Prior], o: &[Obs], v: &View) -> Row {
    let (mut r, mut h, mut x) = (vec![], vec![], vec![]);
    for q in o {
        r.extend(bank[q.id].read);
        h.extend(bank[q.id].change);
        x.extend(q.delta);
    }
    let u = contrast(&r, &h, &x, v.history, v.ridge, 1.);
    let w = contrast(&r, &h, &h, v.history, v.ridge, 1.);
    std::array::from_fn(|j| (u[j] / w[j].max(1e-12).powf(v.exponent) + 1e-12).ln())
}
fn order(s: &Row) -> [usize; 32] {
    let mut ids = std::array::from_fn(|i| i);
    ids.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
    ids
}
struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.u().ln()).sqrt() * (self.u() * std::f64::consts::TAU).cos()
    }
    fn draw(&mut self, s: &Row) -> usize {
        let max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w = s.map(|x| (x - max).exp());
        let mut u = self.u() * w.iter().sum::<f64>();
        for (j, x) in w.iter().enumerate() {
            u -= x;
            if u <= 0. {
                return j;
            }
        }
        31
    }
}
// VE diffusion: X_v = one_hot(J) + W_v. Reverse via exact posterior
// over J followed by Brownian bridge. Full chain starts at the true noisy marginal.
fn gaussian(s: &Row, anchor: Option<usize>, rng: &mut Rng) -> usize {
    let k = anchor.unwrap_or_else(|| rng.draw(s));
    let mut v: f64 = if anchor.is_some() { 0.25 } else { 4. };
    let mut x: Row = std::array::from_fn(|j| f64::from(k == j) + v.sqrt() * rng.normal());
    for step in 0..4 {
        let j = rng.draw(&std::array::from_fn(|i| s[i] + x[i] / v));
        if step == 3 {
            return j;
        }
        let next = v / 4.;
        for (i, z) in x.iter_mut().enumerate() {
            *z = 0.25 * *z + 0.75 * f64::from(i == j) + (next * 0.75).sqrt() * rng.normal();
        }
        v = next;
    }
    unreachable!()
}
// Forward transition retains a categorical edge with probability rho, else uniform.
// Reverse by sampling its clean endpoint, then the previous endpoint conditioned on both.
fn discrete(s: &Row, rng: &mut Rng) -> usize {
    let keep = [1., 0.75, 0.5, 0.25, 0.];
    let mut k = (rng.u() * 32.) as usize;
    for t in (1..=4).rev() {
        let q = |a: f64, i: usize, j: usize| a * f64::from(i == j) + (1. - a) / 32.;
        let clean = rng.draw(&std::array::from_fn(|j| s[j] + q(keep[t], k, j).ln()));
        if t == 1 {
            return clean;
        }
        k = rng.draw(&std::array::from_fn(|i| {
            (q(keep[t - 1], clean, i) * q(keep[t] / keep[t - 1], i, k)).ln()
        }));
    }
    unreachable!()
}
const NAMES: [&str; 12] = [
    "first",
    "pair",
    "uniform",
    "jitter",
    "direct",
    "gaussian",
    "discrete",
    "local",
    "top",
    "direct_nr",
    "gaussian_nr",
    "discrete_nr",
];
const RUNS: usize = 16;
#[derive(Serialize, Deserialize)]
struct Event {
    a: usize,
    b: usize,
    joint: usize,
    accept: bool,
    sets: Vec<[u32; 12]>,
}
fn bit(j: usize) -> u32 {
    1 << j
}
fn propose(s: &Row, a: usize, b: usize, seed: u64) -> [u32; 12] {
    let mut sets = [bit(a) | bit(b); 12];
    sets[0] = bit(a);
    let top = order(s);
    for m in 2..12 {
        let mut rng = Rng(seed ^ (m as u64 * 1000000007));
        for _ in 0..4 {
            let k = match m {
                2 => (rng.u() * 32.) as usize,
                3 => order(&s.map(|x| x + rng.normal()))[0],
                4 => rng.draw(s),
                5 => gaussian(s, None, &mut rng),
                6 => discrete(s, &mut rng),
                7 => gaussian(s, Some(a), &mut rng),
                9..=11 => {
                    let free = std::array::from_fn(|i| {
                        if sets[m] & bit(i) == 0 {
                            s[i]
                        } else {
                            f64::NEG_INFINITY
                        }
                    });
                    match m {
                        9 => rng.draw(&free),
                        10 => gaussian(&free, None, &mut rng),
                        _ => discrete(&free, &mut rng),
                    }
                }
                _ => *top.iter().find(|&&k| sets[m] & bit(k) == 0).unwrap(),
            };
            sets[m] |= bit(k);
        }
    }
    sets
}
fn read<T: serde::de::DeserializeOwned>(file: &Path) -> T {
    serde_json::from_slice(&fs::read(file).unwrap()).unwrap()
}
fn lines<T: serde::de::DeserializeOwned>(file: &Path) -> Vec<T> {
    BufReader::new(fs::File::open(file).unwrap())
        .lines()
        .map(|x| serde_json::from_str(&x.unwrap()).unwrap())
        .collect()
}
fn predict(dir: &Path, model: &Path, out: &Path, seed: u64) {
    let model: Model = read(model);
    let bank: Vec<Prior> = read(&dir.join("fresh.json"));
    let obs: Vec<Vec<Obs>> = lines(&dir.join("observed.jsonl"));
    let past: Vec<serde_json::Value> = lines(&dir.join("predictions.jsonl"));
    assert_eq!((obs.len(), past.len()), (512, 512));
    let mut w = fs::File::create_new(out).unwrap();
    for (i, o) in obs.iter().enumerate() {
        assert_eq!(o.len(), 8);
        let l = measure(&bank, &o[..4], &model.view);
        let r = measure(&bank, &o[4..], &model.view);
        let j = measure(&bank, o, &model.view);
        let sorted = order(&j);
        let (a, b, joint) = (order(&l)[0], order(&r)[0], sorted[0]);
        let accept = j[joint] - j[sorted[1]] >= model.cut;
        let c = &past[i]["c"];
        assert!(c["a"] == a && c["joint"] == joint && c["accept"] == accept);
        if seed < 100 {
            assert_eq!(c["b"], b);
        }
        // log product of two half-window scores. Never expose joint scores to the proposals.
        let s = std::array::from_fn(|k| l[k] + r[k]);
        let sets = (0..RUNS)
            .map(|t| propose(&s, a, b, seed * 10000000 + i as u64 * 100 + t as u64))
            .collect();
        let e = Event {
            a,
            b,
            joint,
            accept,
            sets,
        };
        writeln!(w, "{}", serde_json::to_string(&(e, sorted)).unwrap()).unwrap();
    }
}
#[derive(Deserialize)]
struct Key {
    row: usize,
    condition: String,
}
#[derive(Default, Serialize, Clone)]
struct Count {
    n: usize,
    miss: usize,
    covered: usize,
    rescued: usize,
    hit: usize,
    lost: usize,
    won: usize,
    unique: usize,
    normal: usize,
    alarm: usize,
}
fn score(dir: &Path, pred: &Path, out: &Path) {
    let keys: Vec<Key> = lines(&dir.join("sealed.jsonl"));
    let rows: Vec<(Event, [usize; 32])> = lines(pred);
    assert_eq!((keys.len(), rows.len()), (512, 512));
    let mut result = std::collections::BTreeMap::new();
    for mode in 0..=NAMES.len() {
        let mut runs = vec![Count::default(); RUNS];
        for (k, (e, rank)) in keys.iter().zip(&rows) {
            for (t, c) in runs.iter_mut().enumerate() {
                let set = if mode == NAMES.len() {
                    u32::MAX
                } else {
                    e.sets[t][mode]
                };
                let pick = *rank.iter().find(|&&j| set & bit(j) != 0).unwrap();
                if k.condition == "growth" {
                    c.normal += 1;
                    c.alarm += usize::from(e.accept && pick == e.joint);
                    continue;
                }
                c.n += 1;
                c.unique += set.count_ones() as usize;
                let hit = pick == k.row;
                c.hit += hit as usize;
                c.lost += usize::from(e.a == k.row && !hit);
                c.won += usize::from(e.a != k.row && hit);
                if e.a != e.b && e.a != k.row && e.b != k.row {
                    c.miss += 1;
                    c.covered += usize::from(set & bit(k.row) != 0);
                    c.rescued += hit as usize;
                }
            }
        }
        result.insert(NAMES.get(mode).copied().unwrap_or("joint"), runs);
    }
    serde_json::to_writer(fs::File::create_new(out).unwrap(), &result).unwrap();
}
fn main() {
    let a = std::env::args().collect::<Vec<_>>();
    match a[1].as_str() {
        "predict" => predict(
            Path::new(&a[2]),
            Path::new(&a[3]),
            Path::new(&a[4]),
            a[5].parse().unwrap(),
        ),
        "score" => score(Path::new(&a[2]), Path::new(&a[3]), Path::new(&a[4])),
        _ => panic!("predict DIR MODEL OUT SEED | score DIR PRED OUT"),
    }
}
#[test]
fn reverse_preserves_marginal() {
    let mut s = [0.; 32];
    s[3] = 31f64.ln();
    let mut rng = Rng(888);
    for mode in 0..2 {
        let hits = (0..10000)
            .filter(|_| {
                if mode == 0 {
                    discrete(&s, &mut rng) == 3
                } else {
                    gaussian(&s, None, &mut rng) == 3
                }
            })
            .count();
        assert!((4800..5200).contains(&hits));
    }
}
#[test]
fn bounded() {
    for set in propose(&[0.; 32], 3, 4, 21).iter().skip(1) {
        assert!(set.count_ones() <= 6 && set & 24 == 24)
    }
}
#[test]
fn unique_proposals() {
    for seed in 0..100 {
        let sets = propose(&[0.; 32], 3, 4, seed);
        for x in &sets[8..] {
            assert_eq!(x.count_ones(), 6);
        }
    }
}
