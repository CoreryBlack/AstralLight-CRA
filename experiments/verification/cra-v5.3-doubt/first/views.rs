use super::*;
fn dot_all(v: &[Row]) -> f64 {
    v.iter().map(|x| dot(x, x)).sum()
}
pub(super) fn arrays(bank: &[Prior], obs: &[Observation]) -> (Vec<Row>, Vec<Row>, Vec<Row>) {
    let mut r = vec![];
    let mut h = vec![];
    let mut y = vec![];
    for o in obs {
        r.extend(bank[o.id].read);
        h.extend(bank[o.id].change);
        y.extend(o.delta);
    }
    (r, h, y)
}
// Condition each current column on a variable mixture of the observations and history.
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
pub(super) fn pilot(root: &Path) -> Fallible<()> {
    let mut results = std::collections::BTreeMap::<_, [usize; 5]>::new();
    for (seed_idx, s) in [11, 23, 37].iter().enumerate() {
        let f = root.join(s.to_string());
        let bank: Vec<Prior> = policy::read(&f.join("bank.json"))?;
        let keys = BufReader::new(fs::File::open(f.join("key.jsonl"))?).lines();
        for (k, c) in keys.zip(BufReader::new(fs::File::open(f.join("decisions.jsonl"))?).lines()) {
            let k: Key = serde_json::from_str(&k?)?;
            if k.condition != "weak" {
                continue;
            }
            let c: Commit = serde_json::from_str(&c?)?;
            let pred = &c.choices[0];
            let stuck = pred.levels[..3]
                .iter()
                .all(|l| l.ranking[0] == pred.levels[0].ranking[0] && l.ranking[0] != k.row);
            let mut assess = |name: String, score: Row| {
                let best = (0..32)
                    .max_by(|&i, &j| score[i].total_cmp(&score[j]))
                    .unwrap();
                let stats = results.entry(name).or_default();
                if best == k.row {
                    stats[0] += 1;
                    stats[1 + seed_idx] += 1;
                    stats[4] += usize::from(stuck);
                }
            };
            let (r, h, x) = arrays(&bank, &c.outcomes[..8]);
            assess("base".into(), State::new(&bank, &c.outcomes[..8]).scores);
            for b in [1e-8, 1e-5, 0.001, 0.05, 1.] {
                for (a, c) in [(1., 0.), (1., 1.), (0., 1.), (0.1, 1.)] {
                    let u = contrast(&r, &h, &x, a, b, c);
                    let old = contrast(&r, &h, &h, a, b, c);
                    let rms: Row =
                        std::array::from_fn(|j| h.iter().map(|y| y[j].powi(2)).sum::<f64>());
                    for (name, den, p) in [
                        ("raw", old, 0.),
                        ("cond", old, 0.5),
                        ("rel", old, 1.),
                        ("hist", rms, 0.5),
                        ("full", rms, 1.),
                    ] {
                        assess(
                            format!("a{a} b{b} c{c} {name}"),
                            std::array::from_fn(|j| u[j] / den[j].max(1e-12).powf(p)),
                        );
                    }
                }
            }
        }
    }
    for (k, v) in results {
        println!("{} {:?} {k}", v[0], v);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(super) struct View {
    pub history: f64,
    pub ridge: f64,
    pub exponent: f64,
}
pub(super) fn library() -> Vec<View> {
    let mut all = vec![];
    for history in [1., 0.1] {
        for ridge in [1e-3, 1e-5, 1e-8] {
            for exponent in [0., 0.5, 1.] {
                all.push(View {
                    history,
                    ridge,
                    exponent,
                });
            }
        }
    }
    all
}
#[derive(Clone, Copy)]
pub(super) struct Reading {
    pub scores: Row,
    pub order: [usize; 32],
}
impl Reading {
    pub fn from_scores(scores: Row) -> Self {
        assert!(scores.iter().all(|x| x.is_finite() && *x >= 0.));
        let mut order = std::array::from_fn(|i| i);
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        Self { scores, order }
    }
    pub fn first(&self) -> Option<usize> {
        (self.scores[self.order[0]] > self.scores[self.order[1]]).then_some(self.order[0])
    }
    pub fn gap(&self) -> f64 {
        self.margin(self.order[0], self.order[1])
    }
    pub fn margin(&self, j: usize, k: usize) -> f64 {
        ((self.scores[j] + 1e-12) / (self.scores[k] + 1e-12)).ln()
    }
    pub fn rank(&self, j: usize) -> usize {
        self.order.iter().position(|&v| v == j).unwrap() + 1
    }
    pub fn opposition(&self, j: usize) -> usize {
        self.order[usize::from(self.order[0] == j)]
    }
}
impl View {
    pub fn measure(&self, bank: &[Prior], obs: &[Observation]) -> Reading {
        let (r, h, x) = arrays(bank, obs);
        let now = contrast(&r, &h, &x, self.history, self.ridge, 1.);
        let scale = if self.exponent == 0. {
            [1.; 32]
        } else {
            contrast(&r, &h, &h, self.history, self.ridge, 1.)
        };
        Reading::from_scores(std::array::from_fn(|j| {
            now[j] / scale[j].max(1e-12).powf(self.exponent)
        }))
    }
}
