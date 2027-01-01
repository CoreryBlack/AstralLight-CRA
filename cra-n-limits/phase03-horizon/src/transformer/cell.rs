use crate::discover::{
    Deploy, Family, Intervention, Pair, Query, Read,
    evolution::Proposal,
    horizon::{Learner, Predictor, Study},
    network::{Graph, Shape},
};
use cra_general::{
    Result,
    lm::{
        port_cell::{V, atoms},
        working::EventBatch,
    },
    rng::SplitMix64,
    train::ports::PairRule,
};
use serde::{Deserialize, Serialize};
const HEAD: usize = D / H;

const LAYERS: usize = 2;
const EXTRA: usize = 22;
type X = [f64; D];
type Y = [f64; V];

// Size and offsets of a pre-norm block. All heads learn their own clipped
// relative bias. There are no fixed absolute position features.
const N1: usize = 0;
const Q: usize = 2 * D;
const K: usize = Q + (D + 1) * D;
const V0: usize = K + (D + 1) * D;
const O: usize = V0 + (D + 1) * D;
const REL: usize = O + (D + 1) * D;
const N2: usize = REL + T * H;
const FF: usize = N2 + 2 * D;
const BACK: usize = FF + (D + 1) * F;
const SIZE: usize = BACK + (F + 1) * D;
const LAST: usize = LAYERS * SIZE;
const OUT: usize = LAST + 2 * D;
const TOK: usize = OUT + (D + 1) * V;
const SHARED: usize = TOK + V * D;
const DIRECT: usize = SHARED + EXTRA * D;
const _: () = assert!(SHARED <= 2175 && DIRECT <= 2407 && D % H == 0);

fn make(seed: u64, direct: bool) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed ^ 0xf9980d2645);
    let mut w = vec![0.; if direct { DIRECT } else { SHARED }];
    for p in (0..LAST).step_by(SIZE) {
        for u in [N1, N2] {
            w[p + u..p + u + D].fill(1.);
        }
        for (u, n, m) in [
            (Q, D, D),
            (K, D, D),
            (V0, D, D),
            (O, D, D),
            (FF, D, F),
            (BACK, F, D),
        ] {
            let limit = (6. / (n + m) as f64).sqrt();
            for x in &mut w[p + u..p + u + n * m] {
                *x = rng.uniform(limit);
            }
        }
    }
    w[LAST..LAST + D].fill(1.);
    for z in &mut w[OUT..OUT + V * D] {
        *z = rng.uniform((6. / (D + V) as f64).sqrt());
    }
    for z in &mut w[TOK..] {
        *z = rng.uniform(0.6);
    }
    w
}
#[inline]
fn dense<const A: usize, const B: usize>(w: &[f64], off: usize, x: &[f64; A]) -> [f64; B] {
    let a = &w[off..off + (A + 1) * B];
    let mut y = [0.; B];
    y.copy_from_slice(&a[A * B..]);
    for i in 0..A {
        for j in 0..B {
            y[j] += x[i] * a[B * i + j];
        }
    }
    y
}
#[inline]
fn linear_vjp<const A: usize, const B: usize>(
    w: &[f64],
    g: &mut [f64],
    off: usize,
    x: &[f64; A],
    dy: &[f64; B],
) -> [f64; A] {
    let mut dx = [0.; A];
    let a = &w[off..off + (A + 1) * B];
    let h = &mut g[off..off + (A + 1) * B];
    for i in 0..A {
        for j in 0..B {
            h[i * B + j] += x[i] * dy[j];
            dx[i] += a[i * B + j] * dy[j];
        }
    }
    for j in 0..B {
        h[A * B + j] += dy[j];
    }
    dx
}
#[derive(Copy, Clone, Default)]
struct Norm {
    z: X,
    inv: f64,
    out: X,
}
impl Norm {
    fn forward(x: X, w: &[f64], offset: usize) -> Self {
        let mean = x.iter().sum::<f64>() / (D as f64);
        let inv = 1.
            / (x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (D as f64) + 1e-5).sqrt();
        let z = std::array::from_fn(|i| (x[i] - mean) * inv);
        let out = std::array::from_fn(|i| z[i] * w[offset + i] + w[offset + D + i]);
        Self { z, inv, out }
    }
    fn backward(&self, w: &[f64], g: &mut [f64], offset: usize, dy: X) -> X {
        let mut h = [0.; D];
        let (mut a, mut b) = (0., 0.);
        for i in 0..D {
            g[offset + i] += dy[i] * self.z[i];
            g[offset + D + i] += dy[i];
            h[i] = dy[i] * w[offset + i];
            a += h[i];
            b += h[i] * self.z[i];
        }
        std::array::from_fn(|i| self.inv * (h[i] - (a + b * self.z[i]) / D as f64))
    }
}
#[derive(Copy, Clone)]
struct Row {
    n: Norm,
    q: X,
    k: X,
    v: X,
    mix: X,
    ff: Norm,
    hidden: [f64; F],
}
struct Block {
    rows: Vec<Row>,
    prob: Vec<[f64; H]>,
}
fn softmax(x: &mut [f64]) {
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut z = 0.;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        z += *v;
    }
    for v in x.iter_mut() {
        *v /= z;
    }
}
#[inline]
fn add<const N: usize>(x: &mut [f64; N], y: [f64; N]) {
    for (u, v) in x.iter_mut().zip(y) {
        *u += v;
    }
}
#[inline]
fn slot(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}
impl Block {
    fn forward(w: &[f64], values: &mut [X]) -> Self {
        let n = values.len();
        assert!(n <= 64);
        let mut rows = Vec::<Row>::with_capacity(n);
        let mut prob = vec![[0.; H]; n * (n + 1) / 2];
        for (i, x) in values.iter_mut().enumerate() {
            let u = Norm::forward(*x, w, N1);
            let q = dense(w, Q, &u.out);
            let key = if !SHIFT {
                u.out
            } else if i == 0 {
                [0.; D]
            } else {
                rows[i - 1].n.out
            };
            rows.push(Row {
                n: u,
                q,
                k: dense(w, K, &key),
                v: dense(w, V0, &u.out),
                mix: [0.; D],
                ff: Norm::default(),
                hidden: [0.; F],
            });
            let mut mix = [0.; D];
            for h in 0..H {
                let mut a = [0.; 64];
                let range = h * HEAD..(h + 1) * HEAD;
                for j in 0..=i {
                    let dot: f64 = range.clone().map(|c| q[c] * rows[j].k[c]).sum();
                    a[j] = dot * (1.0 / (HEAD as f64).sqrt()) + w[REL + h * T + (i - j).min(T - 1)];
                }
                softmax(&mut a[..=i]);
                for j in 0..=i {
                    prob[slot(i, j)][h] = a[j];
                    for c in range.clone() {
                        mix[c] += a[j] * rows[j].v[c];
                    }
                }
            }
            add(x, dense(w, O, &mix));
            let ff = Norm::forward(*x, w, N2);
            let hidden = dense::<D, F>(w, FF, &ff.out).map(f64::tanh);
            add(x, dense(w, BACK, &hidden));
            rows[i].ff = ff;
            rows[i].mix = mix;
            rows[i].hidden = hidden;
        }
        Self { rows, prob }
    }
    fn backward(&self, w: &[f64], g: &mut [f64], dy: &mut [X]) {
        let n = self.rows.len();
        let mut ds = vec![[[0.; D]; 3]; n];
        for (i, row) in self.rows.iter().enumerate() {
            let mut d = linear_vjp(w, g, BACK, &row.hidden, &dy[i]);
            for (h, x) in d.iter_mut().zip(row.hidden) {
                *h *= 1. - x * x;
            }
            let df = linear_vjp(w, g, FF, &row.ff.out, &d);
            add(&mut dy[i], row.ff.backward(w, g, N2, df));
            let da = linear_vjp(w, g, O, &row.mix, &dy[i]);
            for h in 0..H {
                let range = h * HEAD..(h + 1) * HEAD;
                for j in 0..=i {
                    let a = self.prob[slot(i, j)][h];
                    let dot: f64 = range
                        .clone()
                        .map(|p| da[p] * (self.rows[j].v[p] - row.mix[p]))
                        .sum();
                    let score = a * dot;
                    g[REL + h * T + (i - j).min(T - 1)] += score;
                    for c in range.clone() {
                        ds[j][2][c] += a * da[c];
                        ds[i][0][c] += (1.0 / (HEAD as f64).sqrt()) * score * self.rows[j].k[c];
                        ds[j][1][c] += (1.0 / (HEAD as f64).sqrt()) * score * row.q[c];
                    }
                }
            }
        }
        for (i, row) in self.rows.iter().enumerate() {
            let mut d = [0.; D];
            add(&mut d, linear_vjp(w, g, Q, &row.n.out, &ds[i][0]));

            if SHIFT && i == 0 {
                let _ = linear_vjp(w, g, K, &[0.; D], &ds[0][1]);
            }
            if let Some(key) = ds.get(i + usize::from(SHIFT)) {
                add(&mut d, linear_vjp(w, g, K, &row.n.out, &key[1]));
            }
            add(&mut d, linear_vjp(w, g, V0, &row.n.out, &ds[i][2]));
            add(&mut dy[i], row.n.backward(w, g, N1, d));
        }
    }
}
type Item = [usize; 3];
const NONE: usize = usize::MAX;
fn word(k: usize) -> Item {
    [k, NONE, NONE]
}
fn frame(q: &Query) -> Vec<Item> {
    q.frames
        .iter()
        .map(|v| {
            [
                V + v[0] as usize,
                V + 10 + v[1] as usize,
                V + 20 + q.context as usize,
            ]
        })
        .collect()
}
fn gain(t: Item) -> f64 {
    if t[1] == NONE {
        1.
    } else {
        1. / 3.0_f64.sqrt()
    }
}
struct Tape {
    ids: Vec<Item>,
    layers: [Block; LAYERS],
    norm: Vec<Norm>,
}
impl Tape {
    fn forward(w: &[f64], ids: Vec<Item>) -> Self {
        let mut x = Vec::with_capacity(ids.len());
        for &id in &ids {
            let mut a = [0.; D];
            for tok in id.into_iter().filter(|&t| t != NONE) {
                let start = TOK + tok * D;
                for j in 0..D {
                    a[j] += w[start + j] * gain(id);
                }
            }
            x.push(a);
        }
        let layers = std::array::from_fn(|i| Block::forward(&w[i * SIZE..], &mut x));
        let norm = x.into_iter().map(|v| Norm::forward(v, w, LAST)).collect();
        Self { ids, layers, norm }
    }
    fn logits(&self, w: &[f64], i: usize) -> Y {
        dense(w, OUT, &self.norm[i].out)
    }
    fn end(&self) -> usize {
        self.ids.len() - 1
    }
    fn backward(&self, w: &[f64], g: &mut [f64], dy: &[Y]) {
        assert!(dy.len() == 1 || dy.len() == self.ids.len());
        let n = self.ids.len();
        let mut dx = vec![[0.; D]; n];
        for (i, r) in dy.iter().enumerate() {
            let p = i + n - dy.len();
            let h = linear_vjp(w, g, OUT, &self.norm[p].out, r);
            dx[p] = self.norm[p].backward(w, g, LAST, h);
        }
        for i in (0..LAYERS).rev() {
            self.layers[i].backward(&w[i * SIZE..], &mut g[i * SIZE..], &mut dx);
        }
        for (id, x) in self.ids.iter().zip(dx) {
            for &token in id.iter().filter(|&&k| k != NONE) {
                for j in 0..D {
                    g[TOK + token * D + j] += x[j] * gain(*id);
                }
            }
        }
    }
    fn activations(&self) -> usize {
        self.layers
            .iter()
            .map(|b| {
                b.rows.capacity() * size_of::<Row>() + b.prob.capacity() * size_of::<[f64; H]>()
            })
            .sum::<usize>()
            + self.ids.capacity() * size_of::<Item>()
            + self.norm.capacity() * size_of::<Norm>()
    }
}

fn tokens(b: &EventBatch, i: usize, window: usize) -> Vec<Item> {
    b.steps
        .iter()
        .skip(b.steps.len().saturating_sub(window))
        .map(|row| word(row[i] as usize))
        .collect()
}
fn logits_loss(mut y: Y, label: usize, n: usize, scale: f64) -> (f64, Y) {
    assert!(label < n);
    y[n..].fill(0.);
    softmax(&mut y[..n]);
    let loss = -y[label].ln() * scale;
    y[label] -= 1.;
    (loss, y.map(|x| x * scale))
}
fn winner(y: Y, n: usize) -> u8 {
    (0..n).max_by(|&i, &j| y[i].total_cmp(&y[j])).unwrap() as u8
}
fn port(w: &[f64]) -> (Vec<Tape>, Vec<f64>) {
    let v: Vec<_> = atoms()
        .into_iter()
        .map(|x| Tape::forward(w, x.into_iter().map(word).collect()))
        .collect();
    let y = v.iter().flat_map(|s| s.logits(w, s.end())).collect();
    (v, y)
}
fn memory(w: &[f64], b: &EventBatch, y: &[i64], g: &mut [f64]) -> f64 {
    let mut loss = 0.;
    let n = b.steps[0].len();
    assert_eq!(n, y.len());
    for (i, &label) in y.iter().enumerate() {
        let tape = Tape::forward(w, tokens(b, i, 64));
        let (v, d) = logits_loss(tape.logits(w, tape.end()), label as usize, V, 1. / n as f64);
        loss += v;
        tape.backward(w, g, &[d]);
    }
    loss
}
fn direct(w: &[f64], d: &Study, g: &mut [f64], t: usize) -> f64 {
    let mut loss = 0.;
    let m = 16;
    for k in 0..m {
        let s = &d.labeled[(t * m + k) % d.labeled.len()];
        let tape = Tape::forward(w, frame(&s.query));
        let scale = 1. / (m * s.observed.len()) as f64;
        let mut delta = Vec::new();
        for (j, &target) in s.observed.iter().enumerate() {
            let (v, dy) = logits_loss(tape.logits(w, j), target as usize, 10, scale);
            loss += v;
            delta.push(dy);
        }
        tape.backward(w, g, &delta);
    }
    loss
}
fn adam(w: &mut [f64], a: &mut [f64], b: &mut [f64], t: usize, g: &[f64], lr: f64) {
    assert_eq!(w.len(), g.len());
    let n = g.iter().map(|x| x * x).sum::<f64>().sqrt().max(1.);
    let d = 1. - 0.9f64.powi(t as i32);
    let e = 1. - 0.95f64.powi(t as i32);
    for i in 0..g.len() {
        let x = g[i] / n;
        a[i] = 0.9 * a[i] + 0.1 * x;
        b[i] = 0.95 * b[i] + 0.05 * x * x;
        w[i] -= lr * (a[i] / d) / ((b[i] / e).sqrt() + 1e-8);
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Transformer {
    w: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    graph: Option<Graph>,
    first: Vec<f64>,
    second: Vec<f64>,
    age: usize,
    tick: usize,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct File {
    pub w: Vec<f64>,
    pub read: Option<Read>,
}
pub struct Fixed {
    w: Vec<f64>,
    port: Vec<f64>,
    graph: Option<Deploy>,
}
impl Learner for Transformer {
    type Image = Transformer;
    type Deploy = File;
    type Open = Fixed;
    fn start(initial: u64, graph: Option<Graph>) -> Self {
        let w = make(initial, graph.is_none());
        let n = w.len();
        let p = graph.as_ref().map_or(0, |g| g.params.len());
        Self {
            w,
            a: vec![0.; n],
            b: vec![0.; n],
            graph,
            first: vec![0.; p],
            second: vec![0.; p],
            age: 0,
            tick: 0,
        }
    }
    fn snapshot(&self) -> Self {
        self.clone()
    }
    fn resume(m: &Self) -> Result<Self> {
        Ok(m.clone())
    }
    fn topology(&self) -> Option<Shape> {
        self.graph.as_ref().map(|g| g.spec)
    }
    fn mixed(&self) -> [bool; 2] {
        self.graph.as_ref().map_or([false; 2], Graph::mixed)
    }
    fn footprint(&self) -> (usize, usize) {
        self.graph.as_ref().map_or((0, 0), Graph::footprint)
    }
    fn edit(&mut self, p: &mut Proposal) {
        let (g, a, b) = p.transfer(self.graph.as_ref().unwrap(), &self.first, &self.second);
        self.graph = Some(g);
        self.first = a;
        self.second = b;
    }
    fn build(&self, d: &Study) -> File {
        let read = self.graph.as_ref().map(|g| {
            let code = g.calibrate(d.table.rows(Some(g.spec)), &port(&self.w).1);
            Read::Network(g.clone(), code)
        });
        File {
            w: self.w.clone(),
            read,
        }
    }
    fn sizes(f: &File) -> [usize; 3] {
        match &f.read {
            Some(Read::Network(g, c)) => [f.w.len(), g.params.len(), c.scalars()],
            _ => [f.w.len(), 0, 0],
        }
    }
    fn open(f: File) -> Result<Fixed> {
        let (z, graph) = if let Some(read) = f.read {
            assert_eq!(f.w.len(), SHARED);
            (
                port(&f.w).1,
                Some(Deploy {
                    base: Default::default(),
                    family: Family::Prior,
                    routing_key: 0,
                    read,
                }),
            )
        } else {
            assert_eq!(f.w.len(), DIRECT);
            (vec![], None)
        };
        Ok(Fixed {
            w: f.w,
            graph,
            port: z,
        })
    }
    fn clocks(&self) -> [usize; 2] {
        [self.age, self.tick]
    }
    fn update(
        &mut self,
        math: Option<&Study>,
        events: Option<(&EventBatch, &[i64])>,
        lr: f64,
        rule: PairRule,
    ) -> Result<[f64; 2]> {
        assert_eq!(rule, PairRule::Mean);
        let mut loss = [-1.; 2];
        let mut g = vec![0.; self.w.len()];
        if let Some(d) = math {
            if let Some(graph) = &mut self.graph {
                let (t, y) = port(&self.w);
                let (v, dy, p) = graph.objective(d.table.rows(Some(graph.spec)), &y);
                loss[0] = v;
                assert_eq!(dy.len(), V * t.len());
                for (s, dd) in t.iter().zip(dy.as_chunks::<V>().0) {
                    s.backward(&self.w, &mut g, &[*dd]);
                }
                adam(
                    &mut graph.params,
                    &mut self.first,
                    &mut self.second,
                    self.age + 1,
                    &p,
                    lr * 2.5,
                );
            } else {
                loss[0] = direct(&self.w, d, &mut g, self.age);
            }
            self.age += 1;
        }
        if let Some((x, y)) = events {
            if math.is_some() {
                let mut h = vec![0.; g.len()];
                loss[1] = memory(&self.w, x, y, &mut h);
                for (p, d) in g.iter_mut().zip(h) {
                    *p = 0.5 * (*p + d);
                }
            } else {
                loss[1] = memory(&self.w, x, y, &mut g);
            }
        }
        self.tick += 1;
        adam(&mut self.w, &mut self.a, &mut self.b, self.tick, &g, lr);
        Ok(loss)
    }
}
impl Predictor for Fixed {
    fn solve(&self, q: &Query, p: Intervention) -> Result<Vec<Pair>> {
        if let Some(net) = &self.graph {
            return Ok(net.predict(&self.port, q, p).0);
        }
        assert_eq!(p, Intervention::Original);
        let tape = Tape::forward(&self.w, frame(q));
        // The second byte is a format filler. Direct has no explicit state.
        Ok((0..q.frames.len())
            .map(|i| [winner(tape.logits(&self.w, i), 10), 0])
            .collect())
    }
    fn respond(&self, b: &EventBatch, window: usize) -> Result<(Vec<u8>, usize)> {
        let mut max_cache = 0;
        let mut out = Vec::new();
        for k in 0..b.steps[0].len() {
            let s = Tape::forward(&self.w, tokens(b, k, window));
            out.push(winner(s.logits(&self.w, s.end()), V));
            max_cache = max_cache.max(s.activations());
        }
        Ok((out, max_cache))
    }
    fn feature_bytes(&self) -> usize {
        self.port.len() * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn differential_and_causal() {
        let mut w = make(57, true);
        let ids = vec![
            word(14),
            [23, 27, 36],
            word(7),
            word(2),
            word(4),
            word(13),
            word(3),
        ];
        let t = Tape::forward(&w, ids.clone());
        let loss = |w: &[f64]| {
            let v = Tape::forward(w, ids.clone());
            logits_loss(v.logits(w, v.end()), 4, V, 1.).0
        };
        let mut g = vec![0.; w.len()];
        let d = logits_loss(t.logits(&w, t.end()), 4, V, 1.).1;
        t.backward(&w, &mut g, &[d]);
        for i in 0..w.len() {
            let prev = w[i];
            let h = 2e-6;
            w[i] = prev + h;
            let a = loss(&w);
            w[i] = prev - h;
            let b = loss(&w);
            w[i] = prev;
            let num = (a - b) / (2. * h);
            assert!((g[i] - num).abs() < 2e-7, "component {i} {} {num}", g[i]);
        }
        for i in 0..ids.len() {
            let u = Tape::forward(&w, ids[..=i].to_vec());
            assert_eq!(t.logits(&w, i), u.logits(&w, i));
        }
    }
}
