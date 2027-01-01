//! Matched sequence induction shared by two neural backbones. This module
//! sees symbol arrays only. No task IDs, arithmetic functions or test labels.
use super::*;
use crate::lm::relation::DeltaTrace;
use serde::{Deserialize, Serialize};
const CONTEXTS: usize = 4;
pub const WIDTH: usize = 9;
pub const REMOVE: usize = 4096;
pub const PARAMS: usize = CONTEXTS * 10 + 2;
type X = [u8; Q];
type Label = [u8; Y];
type Pair = [u8; 2];
#[derive(Clone, Default, Serialize, Deserialize)]
struct Column {
    // local affine response or shared bilinear response + affine modulation
    w: [f64; 10],
    symbol: u8,
    recurrent: bool,
    validated: bool,
}
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Code {
    channels: Vec<Column>,
    ports: Vec<Ports>,
    control: usize,
    filter: f64,
    center: f64,
    alphabet: Vec<u8>,
    pad: Pair,
}
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Transfer {
    pub code: Code,
    facts: BTreeMap<X, Label>,
    graphs: BTreeMap<u8, Machine>,
    gaps: BTreeMap<u8, Vec<(Pair, u8)>>,
    pub targeted: usize,
    seed: u64,
    pub steps: usize,
    pub tries: usize,
    pub hints: usize,
    pub imagined: usize,
    pub unseen: usize,
    pub unfilled: usize,
    pub fits: usize,
    pub validations: Vec<[usize; 3]>,
}
#[derive(Serialize, Deserialize, Clone, Copy)]
pub struct Cue {
    pub seq: [usize; WIDTH],
    pub label: usize,
}
fn dot<const K: usize>(w: &[f64; K], x: &[f64; K]) -> f64 {
    w.iter().zip(x).map(|(a, b)| a * b).sum()
}
// Reuse the native square-root online delta update, with neither a matrix
// inverse nor a stored design matrix. Training-only factors are dropped.
fn adapt<const K: usize>(it: impl Iterator<Item = ([f64; K], f64)>) -> Result<[f64; K]> {
    let mut history = DeltaTrace::new(K, 0)?;
    let mut w = [0.; K];
    for (x, y) in it {
        let grad = history.update(&x, y - dot(&w, &x))?;
        for (j, d) in grad.into_iter().enumerate() {
            w[j] += d;
        }
    }
    Ok(w)
}
fn scores(x: f64) -> [f64; V] {
    std::array::from_fn(|k| -(x - k as f64).powi(2))
}
pub fn top(logits: &[f64]) -> u8 {
    (0..logits.len())
        .max_by(|&i, &j| logits[i].total_cmp(&logits[j]))
        .unwrap() as u8
}
impl Column {
    fn edge(&self, p: Pair, state: u8, center: f64) -> (u8, u8) {
        let w = self.w;
        let a = w[0] * p[0] as f64 + w[1] * p[1] as f64 + w[2] * state as f64 + w[3];
        let h = top(&[-(a - center).powi(2), -(a + w[4] - center).powi(2)]);
        (top(&scores(a + w[4] * h as f64)), h)
    }
    fn polar(&self, u: f64, v: f64) -> (f64, f64) {
        let w = self.w;
        let q = [1., u, v, u * u, u * v, v * v];
        let z = q.iter().zip(w).map(|(x, a)| x * a).sum();
        (z, w[6] + w[7] * u + w[8] * v)
    }
}
impl Code {
    pub fn summary(&self) -> Value {
        serde_json::to_value(self).unwrap()
    }
    fn channel(&self, x: &X) -> Option<&Column> {
        self.channels
            .iter()
            .find(|c| c.symbol == x[self.control] && c.validated)
    }
    pub fn recurrent(&self, x: &X) -> bool {
        self.channel(x).is_some_and(|c| c.recurrent)
    }
    pub fn key(&self, x: &X, t: usize) -> Pair {
        self.ports.get(t).map_or(self.pad, |&p| key(x, p))
    }
    fn fields(&self, x: &X) -> (f64, f64) {
        let mut r = [0.; 2];
        for p in self.ports.iter().rev() {
            for (j, v) in key(x, *p).iter().enumerate() {
                r[j] = r[j] * self.filter + *v as f64;
            }
        }
        (r[0], r[1])
    }
    fn fold(&self, y: &Label) -> f64 {
        y.iter().rev().fold(0., |h, &k| self.filter * h + k as f64)
    }
    // Negative squared-distance logits for the next symbol, conditioned
    // only on the already generated higher-ranked symbols. No scalar answer
    // division, rounding to integer, digit extraction, or complete-answer search.
    fn global(&self, c: &Column, x: &X) -> Label {
        let (u, v) = self.fields(x);
        let (z, g) = c.polar(u, v);
        let mut y = [0; Y];
        let mut h = 0.;
        for i in (0..Y).rev() {
            let q = self.filter.powi(i as i32);
            let lower = (0..i)
                .map(|k| self.filter.powi(k as i32) * self.center)
                .sum::<f64>();
            let logits: [f64; V] =
                std::array::from_fn(|k| -(z - g * (h + q * k as f64 + lower)).powi(2));
            y[i] = top(&logits);
            h += q * y[i] as f64;
        }
        y
    }
    pub fn compact(&self, x: &X, reset: bool) -> (Label, Label) {
        let Some(c) = self.channel(x) else {
            return ([EMPTY; Y], [EMPTY; Y]);
        };
        if !c.recurrent {
            return (self.global(c, x), [EMPTY; Y]);
        }
        let (mut y, mut s, mut h) = ([0; Y], [0; Y], 0);
        for j in 0..Y {
            if reset {
                h = 0
            }
            (y[j], h) = c.edge(self.key(x, j), h, self.center);
            s[j] = h;
        }
        (y, s)
    }
    // The backbone only receives learned port positions, the input and its own
    // previous predictions. Never include a numeric response here.
    pub fn request(&self, x: &X, j: usize, state: u8, ask: bool, prior: u8) -> [usize; WIDTH] {
        if self.recurrent(x) {
            return self.local(x, self.key(x, j), state, ask, EMPTY);
        }
        let mut ids = [V - 1; WIDTH];
        ids[0] = x[self.control] as usize;
        for t in 0..3 {
            let p = self.key(x, t);
            ids[1 + 2 * t] = p[0] as usize;
            ids[2 + 2 * t] = p[1] as usize;
        }
        ids[7] = j;
        ids[8] = prior.min((V - 1) as u8) as usize;
        ids
    }
    fn local(&self, x: &X, p: Pair, s: u8, ask: bool, hint: u8) -> [usize; WIDTH] {
        let mut a = [V - 1; WIDTH];
        a[0] = x[self.control] as usize;
        a[1] = p[0] as usize;
        a[2] = p[1] as usize;
        a[3] = s as usize;
        a[4] = usize::from(ask);
        a[5] = hint.min((V - 1) as u8) as usize;
        a
    }
    pub fn strip(&mut self) {
        for c in &mut self.channels {
            c.w = [0.; 10]
        }
        self.filter = 0.;
        self.center = 0.;
        self.alphabet.clear();
    }
}
impl Transfer {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            ..Default::default()
        }
    }
    pub fn empty(&self) -> bool {
        self.facts.is_empty() && self.graphs.is_empty() && self.gaps.is_empty()
    }
    pub fn summary(&self) -> Value {
        json!({"step":self.steps,"targeted":self.targeted,"gaps":self.gaps.iter().map(|(k,v)|(*k,v.len())).collect::<Vec<_>>(),"observed":self.facts.len(),"hints":self.hints,"generated":self.imagined,"unseen":self.unseen,"fail":self.unfilled,"tried":self.tries,"graphs":self.graphs.iter().map(|(&k,g)|(k,g.describe())).collect::<Vec<_>>(),"adapt":self.fits,"check":self.validations,"code":self.code.summary()})
    }
    fn rebuild(&mut self) -> Result<()> {
        let facts: Vec<_> = self.facts.iter().map(|(&x, &y)| (x, y)).collect();
        let Some(control) = induce::group(&facts) else {
            return Ok(());
        };
        let mut split: BTreeMap<u8, (Vec<Fact>, Vec<Fact>)> = BTreeMap::new();
        for &(x, y) in &facts {
            let mut rng = SplitMix64::new(
                x.iter()
                    .fold(self.seed, |a, v| a.wrapping_mul(0x100000001b3) ^ *v as u64),
            );
            let (learn, hold) = split.entry(x[control]).or_default();
            if rng.next_u64() % 5 == 0 {
                hold.push((x, y))
            } else {
                learn.push((x, y))
            }
        }
        if split.len() != CONTEXTS {
            return Ok(());
        }
        let mut code = Code {
            control,
            ..Default::default()
        };
        code.alphabet = split
            .values()
            .flat_map(|v| v.0.iter().flat_map(|r| r.1))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        code.center =
            (*code.alphabet.first().unwrap() as f64 + *code.alphabet.last().unwrap() as f64) * 0.5;
        let mut graphs = BTreeMap::new();
        let mut port_votes = BTreeMap::<Vec<Ports>, usize>::new();
        for (&ctx, (learn, hold)) in &split {
            let g = Machine::fit(learn, hold, &mut self.tries);
            if g.addresses.len() == Y {
                *port_votes.entry(g.addresses.clone()).or_default() += 1;
            }
            graphs.insert(ctx, g);
        }
        let Some((mut path, _)) = port_votes.into_iter().max_by_key(|(_, v)| *v) else {
            return Ok(());
        };
        // Collapse a terminal control-only pair to an observed constant
        // pair. The replacement must pass end-to-end holdout validation.
        if path.last().unwrap().contains(&control) {
            path.pop();
        }
        if path.len() != Y - 1 {
            return Ok(());
        }
        let Some(pad) = path
            .iter()
            .map(|&p| key(&facts[0].0, p))
            .zip(&path)
            .find_map(|(k, &p)| facts.iter().all(|(x, _)| key(x, p) == k).then_some(k))
        else {
            return Ok(());
        };
        code.ports = path;
        code.pad = pad;
        let mut scales = vec![];
        let mut checks = vec![];
        for (&ctx, g) in &graphs {
            if g.addresses.len() != Y {
                continue;
            }
            let edges = g
                .edges
                .iter()
                .filter(|((p, _), _)| p.iter().all(|v| code.alphabet.contains(v)))
                .collect::<Vec<_>>();
            let classes = edges
                .iter()
                .map(|((_, s), _)| s)
                .collect::<std::collections::BTreeSet<_>>();
            if classes.len() != 2 {
                continue;
            }
            let w = adapt(edges.into_iter().map(|(&(k, h), &(y, s))| {
                (
                    [
                        k[0] as f64,
                        k[1] as f64,
                        f64::from(h != 0),
                        1.,
                        f64::from(s != 0),
                    ],
                    y as f64,
                )
            }))?;
            let mut c = Column {
                symbol: ctx,
                recurrent: true,
                validated: true,
                ..Default::default()
            };
            c.w[..5].copy_from_slice(&w);
            let (fit, hold) = &split[&ctx];
            let hits = |f: &Fact| {
                let mut h = 0;
                for t in 0..Y {
                    let (y, z) = c.edge(code.key(&f.0, t), h, code.center);
                    if y != f.1[t] {
                        return false;
                    }
                    h = z;
                }
                true
            };
            let good = hold.iter().filter(|r| hits(r)).count();
            checks.push([ctx as usize, good, hold.len()]);
            if good == hold.len() && good >= 16 && fit.iter().all(hits) && w[2].abs() > 1e-6 {
                scales.push((w[4] / w[2]).abs());
                code.channels.push(c);
            }
        }
        if scales.is_empty() {
            return Ok(());
        }
        code.filter = scales.iter().sum::<f64>() / scales.len() as f64;
        if !code.filter.is_finite() || code.filter <= 1. {
            return Ok(());
        }
        for (&ctx, (fit, hold)) in &split {
            if code.channels.iter().any(|c| c.symbol == ctx) {
                continue;
            }
            let set: Vec<_> = fit
                .iter()
                .map(|(x, y)| {
                    let (u, v) = code.fields(x);
                    (u, v, code.fold(y))
                })
                .collect();
            let a = set.iter().map(|v| v.0).sum::<f64>() / set.len() as f64;
            let b = set.iter().map(|v| v.1).sum::<f64>() / set.len() as f64;
            // Normalized multiplicative neuron. Constrain the mean gain to
            // one to remove the homogeneous zero solution.
            let w =
                adapt(set.iter().map(|&(u, v, y)| {
                    ([1., u, v, u * u, u * v, v * v, (a - u) * y, (b - v) * y], y)
                }))?;
            let mut c = Column {
                symbol: ctx,
                ..Default::default()
            };
            c.w[..6].copy_from_slice(&w[..6]);
            c.w[6] = 1. - a * w[6] - b * w[7];
            c.w[7] = w[6];
            c.w[8] = w[7];
            let hits = |r: &Fact| code.global(&c, &r.0) == r.1;
            let good = hold.iter().filter(|r| hits(r)).count();
            checks.push([ctx as usize, good, hold.len()]);
            c.validated = good >= 16 && good == hold.len() && fit.iter().all(hits);
            code.channels.push(c);
        }
        self.fits += 1;
        self.validations = checks;
        self.gaps.clear();
        for c in code.channels.iter().filter(|c| c.recurrent && c.validated) {
            let covered = graphs[&c.symbol]
                .edges
                .keys()
                .map(|(p, s)| (*p, u8::from(*s != 0)))
                .collect::<std::collections::BTreeSet<_>>();
            let mut missing = vec![];
            for &u in &code.alphabet {
                for &v in &code.alphabet {
                    for h in 0..2 {
                        if !covered.contains(&([u, v], h)) {
                            missing.push(([u, v], h));
                        }
                    }
                }
            }
            if !missing.is_empty() {
                self.gaps.insert(c.symbol, missing);
            }
        }
        self.graphs = graphs;
        self.code = code;
        Ok(())
    }
    pub fn prepare(&mut self, rows: &[Fact], j: usize, explore: bool) -> Vec<Cue> {
        let mut rng = SplitMix64::new(self.seed.wrapping_mul(101107) ^ self.steps as u64);
        let mut data = vec![];
        for (x, y) in rows {
            let draw = (0..8).map(|_| rng.next_u64() as usize).collect::<Vec<_>>();
            if let Some(c) = self.code.channel(x).filter(|c| c.recurrent) {
                let ask = draw[0] % 3 == 0;
                let t = draw[1] % Y;
                let mut p = self.code.key(x, t);
                let mut h = if t == 0 {
                    0
                } else {
                    self.code.compact(x, false).1[t - 1]
                };
                let g = self.graphs.get(&c.symbol);
                let proposal = explore && self.steps >= 512 && draw[2] % 2 == 0;
                if proposal {
                    let a = &self.code.alphabet;
                    p = [a[draw[3] % a.len()], a[draw[4] % a.len()]];
                    h = (draw[5] % 2) as u8;
                    if let Some(missing) = self.gaps.get(&c.symbol) {
                        (p, h) = missing[draw[7] % missing.len()];
                        self.targeted += 1;
                    }
                    self.imagined += 1;
                }
                let (response, next) = c.edge(p, h, self.code.center);
                let direct = g.and_then(|graph| {
                    graph.edges.iter().find_map(|(&(k, i), &o)| {
                        (k == p && u8::from(i != 0) == h).then_some((o.0, u8::from(o.1 != 0)))
                    })
                });
                if g.is_some() && direct.is_none() {
                    self.unseen += 1;
                    if response as usize >= V {
                        self.unfilled += 1;
                    }
                }
                let mut hint = EMPTY;
                if let Some((v, s)) = direct {
                    if draw[6] % REMOVE >= self.steps {
                        hint = if ask { s } else { v };
                        self.hints += 1;
                    }
                }
                let label = if ask {
                    next
                } else if proposal {
                    response
                } else {
                    y[t]
                };
                data.push(Cue {
                    seq: self.code.local(x, p, h, ask, hint),
                    label: label as usize,
                });
            } else {
                let mut seq =
                    self.code
                        .request(x, j, 0, false, if j == 0 { EMPTY } else { y[j - 1] });
                if self.code.channels.is_empty() {
                    for i in 0..Q {
                        seq[i] = x[i] as usize
                    }
                    seq[8] = j
                }
                if let Some(g) = self.graphs.get(&x[self.code.control]) {
                    if let Some(r) = g.route(x, j, ModeX::Full) {
                        if draw[6] % REMOVE >= self.steps {
                            seq[8] = r.value as usize;
                            self.hints += 1;
                        }
                    }
                }
                data.push(Cue {
                    seq,
                    label: y[j] as usize,
                });
            }
        }
        data
    }
    pub fn feedback(&mut self, rows: &[Fact]) -> Result<()> {
        self.steps += 1;
        if self.steps <= REMOVE {
            self.facts.extend(rows.iter().copied());
            if matches!(self.steps, 256 | 512 | 1024 | 2048 | 4096) {
                self.rebuild()?;
            }
            if self.steps == REMOVE {
                self.facts.clear();
                self.graphs.clear();
                self.gaps.clear();
            }
        }
        Ok(())
    }
    pub fn read_legacy(&self, x: &X) -> Label {
        std::array::from_fn(|i| {
            self.graphs
                .get(&x[self.code.control])
                .and_then(|g| g.route(x, i, ModeX::Full))
                .map_or(EMPTY, |v| v.value)
        })
    }
}
