//! Two output ports are an upper bound. A port can receive raw messages,
//! messages from a previously computed port, its category, or delayed state.
//! No symbolic opcode, table of input pairs, base, or privileged output order.
use crate::{
    lm::port_cell::{N, V, Z},
    rng::SplitMix64,
    train::roles::Transition,
};
use serde::{Deserialize, Serialize};

mod residual;
mod mixing;
mod separation;
pub use residual::Residual;
const FEAT: usize = 3;
const WIDTH: usize = 6;
const STACK: usize = 20;
const OUTS: usize = 2;
const K: usize = Z * N;
const _: () = assert!(N <= STACK && FEAT * 4 + WIDTH <= STACK && FEAT * 4 <= V);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Act {
    Pass,
    Squash,
    Soft,
    Rect,
}
impl Act {
    fn forward(self, z: f64) -> f64 {
        match self {
            Self::Pass => z,
            Self::Squash => z.tanh(),
            Self::Soft => z / (1. + z.abs()),
            Self::Rect => z.max(0.) + 0.05 * z.min(0.),
        }
    }
    fn slope(self, y: f64) -> f64 {
        match self {
            Self::Pass => 1.,
            Self::Squash => 1. - y * y,
            Self::Soft => (1. - y.abs()).powi(2),
            Self::Rect => {
                if y > 0. {
                    1.
                } else {
                    0.05
                }
            }
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Objective {
    Category,
    Cohesion,
    Contrast,
    Local,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Link {
    None,
    Class,
    Hidden,
    Both,
}
impl Link {
    pub fn class(self) -> bool {
        matches!(self, Self::Class | Self::Both)
    }
    pub fn hidden(self) -> bool {
        matches!(self, Self::Hidden | Self::Both)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    pub memory: bool,
    pub continuous: bool,
    pub first: u8,
    pub link: Link,
    // bits for the current two observations and the local history, per port
    pub inputs: [u8; OUTS],
    pub activation: [Act; OUTS],
    pub depth: [u8; OUTS],
    pub width: [u8; OUTS],
    pub rule: [Objective; OUTS],
    pub shared: bool,
}
impl Shape {
    pub fn fixed(memory: bool) -> Self {
        Self {
            memory,
            continuous: false,
            first: 0,
            link: Link::None,
            inputs: [if memory { 7 } else { 3 }; 2],
            activation: [Act::Squash; 2],
            depth: [2; 2],
            width: [WIDTH as u8; 2],
            rule: [Objective::Category; 2],
            shared: false,
        }
    }
    pub fn canonical(mut self) -> Self {
        if !self.memory {
            self.inputs[0] &= 3;
            self.link = Link::None;
            self.inputs[1] = 0;
            self.width[1] = 0;
            self.depth[1] = 0;
            self.activation[1] = Act::Pass;
            self.rule[1] = Objective::Category;
            self.shared = false;
        }
        if self.link == Link::None {
            self.first = 0;
            self.shared = false;
        }
        if !self.link.class() {
            self.shared = false;
        }
        for k in 0..self.ports() {
            let j = self.first as usize ^ k;
            if self.inputs[j] == 0 && (k == 0 || self.link == Link::None) {
                self.inputs[j] = 3;
            }
            if self.activation[j] == Act::Pass {
                self.depth[j] = 1;
            }
        }
        // Apply the same 520-scalar trainable graph limit before instantiation.
        // Only a maximally connected pair of wide classifiers can exceed it.
        if self.memory
            && self.width == [6; 2]
            && self.depth == [2; 2]
            && self.rule == [Objective::Category; 2]
        {
            let n = (self.inputs[0].count_ones() + self.inputs[1].count_ones()) as usize * FEAT
                + usize::from(self.link.class()) * FEAT
                + usize::from(self.link.hidden()) * 6;
            if (n + 2) * 6 + 2 * (42 + 140) > 520 {
                self.width[1 - self.first as usize] = 4;
            }
        }
        self
    }
    pub fn ports(&self) -> usize {
        1 + usize::from(self.memory)
    }
}
type State = [f64; STACK];
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Affine {
    pub start: usize,
    pub n: usize,
    pub m: usize,
    pub activation: Act,
}
impl Affine {
    fn new(
        weights: &mut Vec<f64>,
        n: usize,
        m: usize,
        activation: Act,
        rng: &mut SplitMix64,
    ) -> Self {
        assert!(n <= STACK && m <= STACK && n > 0 && m > 0);
        let start = weights.len();
        let gain = (6. / (n + m) as f64).sqrt();
        for _ in 0..m {
            weights.push(0.);
            weights.extend((0..n).map(|_| rng.uniform(gain)));
        }
        Self {
            start,
            n,
            m,
            activation,
        }
    }
    fn eval(&self, w: &[f64], x: &State) -> State {
        let mut y = [0.; STACK];
        for (out, row) in y[..self.m]
            .iter_mut()
            .zip(w[self.start..].chunks_exact(self.n + 1))
        {
            let mut u = row[0];
            for (a, b) in row[1..].iter().zip(x) {
                u += a * b;
            }
            *out = self.activation.forward(u)
        }
        y
    }
    fn reverse(&self, w: &[f64], x: &State, y: &State, dy: &State, grad: &mut [f64]) -> State {
        let mut dx = [0.; STACK];
        for i in 0..self.m {
            let d = dy[i] * self.activation.slope(y[i]);
            let j = self.start + i * (self.n + 1);
            grad[j] += d;
            for k in 0..self.n {
                grad[j + 1 + k] += d * x[k];
                dx[k] += d * w[j + 1 + k];
            }
        }
        dx
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Port {
    target: usize,
    feeds: Vec<(usize, usize)>,
    latent: usize,
    layers: Vec<Affine>,
    // Category heads get backprop. Cohesion heads fit nearest prototypes on support.
    head: Vec<Affine>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Graph {
    pub spec: Shape,
    pub params: Vec<f64>,
    nodes: Vec<Port>,
    pub residual: Residual,
}
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Codes {
    // Only simple classifier weights persist, never support examples.
    seen: Vec<bool>,
    prototypes: Vec<f64>,
}
impl Codes {
    pub fn scalars(&self) -> usize {
        self.prototypes.len()
    }
}
#[derive(Clone)]
struct Frame {
    mixed:bool,
    local: [State; 3],
}
impl Frame {
    fn last(&self, p: &Port) -> &State {
        &self.local[p.layers.len()]
    }
}
impl Graph {
    pub fn new(spec: Shape, seed: u64) -> Self {
        let spec = spec.canonical();
        let mut rng = SplitMix64::new(seed);
        let mut params = vec![];
        let mut nodes = vec![];
        assert!(spec.first < 2);
        for rank in 0..spec.ports() {
            let target = rank ^ spec.first as usize;
            let w = spec.width[target] as usize;
            let depth = spec.depth[target] as usize;
            assert!(w <= WIDTH && (1..=2).contains(&depth));
            let mut feeds: Vec<_> = (0..3)
                .filter(|k| spec.inputs[target] & (1 << k) != 0)
                .map(|k| (1 + k, k * FEAT))
                .collect();
            if rank > 0 && spec.link.class() {
                feeds.push((
                    4 + spec.first as usize,
                    if spec.shared { 2 * FEAT } else { 3 * FEAT },
                ));
            }
            let latent = if spec.continuous {
                assert!(!spec.memory && spec.rule[0] == Objective::Category);
                w
            } else if rank > 0 && spec.link.hidden() {
                spec.width[spec.first as usize] as usize
            } else {
                0
            };
            let mut n = feeds.len() * FEAT + latent;
            let mut layers = vec![];
            for _ in 0..depth {
                layers.push(Affine::new(
                    &mut params,
                    n,
                    w,
                    spec.activation[target],
                    &mut rng,
                ));
                n = w;
            }
            let mut head = vec![];
            if spec.rule[target] == Objective::Category {
                for _ in 0..Z {
                    head.push(Affine::new(&mut params, w, N, Act::Pass, &mut rng));
                }
            }
            nodes.push(Port {
                target,
                feeds,
                latent,
                layers,
                head,
            });
        }
        assert!(params.len() <= 520);
        Self {
            spec,
            params,
            nodes,
            residual: Residual::Off,
        }
    }
    pub fn footprint(&self) -> (usize, usize) {
        let mut neurons = 0;
        let mut edges = 0;
        for p in &self.nodes {
            for op in &p.layers {
                neurons += op.m;
                edges += op.n * op.m;
            }
            let w = self.spec.width[p.target] as usize;
            // Count a categorical classifier per cue including prototypes.
            neurons += K;
            edges += K * w;
        }
        (neurons, edges)
    }
    pub fn layout(&self) -> Vec<(usize, Vec<(usize, usize)>, usize, Vec<Affine>)> {
        self.nodes
            .iter()
            .map(|n| (n.target, n.feeds.clone(), n.latent, n.layers.clone()))
            .collect()
    }
    fn base(r: Transition, col: usize, offset: usize) -> usize {
        (r[0] as usize * N + r[col] as usize) * V + offset
    }
    fn forward(
        &self,
        p: &Port,
        tokens: &[f64],
        r: Transition,
        latent: &State,
        cut: bool,
        remove: u8,
    ) -> Frame {
        let mut local = [[0.; STACK]; 3];
        for (j, &(col, addr)) in p.feeds.iter().enumerate() {
            if (cut && col >= 4) || (remove != 0 && col == remove as usize) {
                continue;
            }
            let i = Self::base(r, col, addr);
            local[0][j * FEAT..j * FEAT + FEAT].copy_from_slice(&tokens[i..i + FEAT]);
        }
        let base = p.feeds.len() * FEAT;
        if !cut {
            local[0][base..base + p.latent].copy_from_slice(&latent[..p.latent]);
        }
        for (j, op) in p.layers.iter().enumerate() {
            local[j+1]=if j==0&&self.mixed()[r[0]as usize]{
                mixing::eval(p,&self.params,&local[j])
            }else{op.eval(&self.params,&local[j])};
            if j==0 && self.shears(){
                let read =
                    residual::Read::new(self.residual, p, &self.params, &local[0], &local[1]);
                read.apply(&mut local[1], op.m, 1.);
            }
        }
        Frame { local,mixed:self.mixed()[r[0] as usize]}
    }
    fn traces(&self, rows: &[Transition], tokens: &[f64]) -> Vec<Vec<Frame>> {
        let mut lat = vec![[0.; STACK]; rows.len()];
        self.nodes
            .iter()
            .map(|p| {
                rows.iter()
                    .zip(&mut lat)
                    .map(|(&r, h)| {
                        let f = self.forward(p, tokens, r, h, false, 0);
                        *h = *f.last(p);
                        f
                    })
                    .collect()
            })
            .collect()
    }
    pub fn calibrate(&self, rows: &[Transition], tokens: &[f64]) -> Codes {
        let mut codes = Codes {
            seen: vec![false; K * OUTS],
            prototypes: vec![],
        };
        let traces = self.traces(rows, tokens);
        for (i, p) in self.nodes.iter().enumerate() {
            let mut counts = [0; K];
            let start = codes.prototypes.len();
            let w = self.spec.width[p.target] as usize;
            if p.head.is_empty() {
                codes.prototypes.resize(start + K * w, 0.);
            }
            for (f, r) in traces[i].iter().zip(rows) {
                let y = r[0] as usize * N + r[4 + p.target] as usize;
                codes.seen[i * K + y] = true;
                counts[y] += 1;
                if p.head.is_empty() {
                    let s = &mut codes.prototypes[start + y * w..start + (y + 1) * w];
                    for (u, v) in s.iter_mut().zip(f.last(p)) {
                        *u += v;
                    }
                }
            }
            if p.head.is_empty() {
                for (c, row) in counts
                    .iter()
                    .zip(codes.prototypes[start..].chunks_exact_mut(w))
                {
                    for v in row {
                        *v /= (*c).max(1) as f64;
                    }
                }
            }
        }
        codes
    }
    /// The only cross-step input is the previous emitted code. No supplied targets.
    pub fn tick(
        &self,
        codes: &Codes,
        tokens: &[f64],
        x: [u8; 4],
        cut: bool,
        remove: u8,
    ) -> ([u8; 2], f64) {
        self.run_tick(codes, tokens, x, cut, remove, |_, _, _, _| {})
    }
    /// Read-only diagnostics. Record this actual forward pass and independently
    /// re-evaluate its local coupling. The observer cannot alter an activation.
    pub fn inspect_tick(
        &self,
        codes: &Codes,
        tokens: &[f64],
        x: [u8; 4],
    ) -> ([u8; 2], Vec<serde_json::Value>) {
        assert!(!self.spec.continuous);
        let mut log = vec![];
        let (result, _) = self.run_tick(codes, tokens, x, false, 0, |p, f, chosen, scores| {
            let op = &p.layers[0];
            let original=if f.mixed{mixing::eval(p,&self.params,&f.local[0])}else{op.eval(&self.params,&f.local[0])};
            let mut verify = original;
            let r = residual::Read::new(self.residual, p, &self.params, &f.local[0], &original);
            r.apply(&mut verify, op.m, 1.);
            assert_eq!(verify, f.local[1]);
            r.apply(&mut verify, op.m, -1.);
            let err = verify
                .iter()
                .zip(original)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max);
            let mut ports: Vec<usize> = p.feeds.iter().map(|x| x.0).collect();
            if p.latent > 0 {
                ports.push(6);
            }
            assert_eq!(ports.len(), r.count);
            log.push(serde_json::json!({
                "target":p.target,"sources":ports,"weight":&r.weights[..r.count],
                "before":&original[..op.m],"after":&f.local[1][..op.m],"delta":&r.change[..op.m/2],
                "hidden":&f.last(p)[..op.m],"chosen":chosen,"reverse_error":err,
                "scores":&scores[..N]}));
        });
        (result, log)
    }
    fn run_tick(
        &self,
        codes: &Codes,
        tokens: &[f64],
        x: [u8; 4],
        cut: bool,
        remove: u8,
        mut observe: impl FnMut(&Port, &Frame, u8, &State),
    ) -> ([u8; 2], f64) {
        let mut r = [x[0], x[1], x[2], x[3], 0, 0];
        let c = r[0] as usize;
        let mut at = 0;
        let mut latent = [0.; STACK];
        let mut confidence = 1.0f64;
        for (i, p) in self.nodes.iter().enumerate() {
            let frame = self.forward(p, tokens, r, &latent, cut, remove);
            latent = *frame.last(p);
            let w = self.spec.width[p.target] as usize;
            let mut scores = if p.head.is_empty() {
                let mut v = [0.; STACK];
                for (j, z) in v[..N].iter_mut().enumerate() {
                    let k = at + (c * N + j) * w;
                    for (u, b) in codes.prototypes[k..k + w].iter().zip(latent) {
                        *z -= (u - b).powi(2);
                    }
                }
                at += K * w;
                v
            } else {
                p.head[c].eval(&self.params, &latent)
            };
            let mut best = None;
            for (j, v) in scores[..N].iter_mut().enumerate() {
                if !codes.seen[i * K + c * N + j] {
                    *v = f64::NEG_INFINITY;
                    continue;
                }
                if best.is_none_or(|(_, u)| *v > u) {
                    best = Some((j, *v));
                }
            }
            let (y, z) = best.unwrap_or((0, 0.));
            let den = scores[..N].iter().map(|v| (v - z).exp()).sum::<f64>();
            confidence = confidence.min(if den > 0. { 1. / den } else { 0. });
            r[4 + p.target] = y as u8;
            observe(p, &frame, y as u8, &scores);
        }
        ([r[4], r[5]], confidence)
    }

    pub fn objective(&self, rows: &[Transition], tokens: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let mut loss = 0.;
        let trace = self.traces(rows, tokens);
        let mut grad = vec![0.; self.params.len()];
        let mut token_grad = vec![0.; tokens.len()];
        let mut dy = vec![[0.; STACK]; rows.len()];
        let s = 1. / self.nodes.len() as f64;
        for (i, p) in self.nodes.iter().enumerate().rev() {
            let w = self.spec.width[p.target] as usize;
            let mut n = [0usize; Z];
            let mut seen = [0usize; K];
            for r in rows {
                n[r[0] as usize] += 1;
                seen[r[0] as usize * N + r[4 + p.target] as usize] += 1;
            }
            if p.head.is_empty() {
                let mut centers = [[0.; WIDTH]; K];
                let mut mu = [[0.; WIDTH]; Z];
                for (f, r) in trace[i].iter().zip(rows) {
                    let c = r[0] as usize;
                    let k = c * N + r[4 + p.target] as usize;
                    for (j, v) in f.last(p)[..w].iter().enumerate() {
                        centers[k][j] += v;
                        mu[c][j] += v;
                    }
                }
                for (m, c) in mu.iter_mut().zip(n) {
                    for v in m {
                        *v /= c.max(1) as f64;
                    }
                }
                for (a, z) in centers.iter_mut().zip(seen) {
                    for v in a {
                        *v /= z.max(1) as f64;
                    }
                }
                if matches!(self.spec.rule[p.target],Objective::Contrast|Objective::Local){
                    loss+=self.separation(rows,&trace[i],p,&centers,&seen,s,&mut dy);
                }
                let mut within = [0.; Z];
                let mut total = [1e-12; Z];
                for (f, r) in trace[i].iter().zip(rows) {
                    let c = r[0] as usize;
                    let k = c * N + r[4 + p.target] as usize;
                    for (j, x) in f.last(p)[..w].iter().enumerate() {
                        within[c] += (x - centers[k][j]).powi(2);
                        total[c] += (x - mu[c][j]).powi(2);
                    }
                }
                let mut gain = [0.; Z];
                for c in 0..Z {
                    let d = within[c] / total[c];
                    let a = s * n[c] as f64 / rows.len() as f64;
                    loss += a * (1. + 20. * d).ln();
                    gain[c] = 2. * a / (0.05 + d) / total[c];
                }
                for ((f, r), dl) in trace[i].iter().zip(rows).zip(&mut dy) {
                    let c = r[0] as usize;
                    let k = c * N + r[4 + p.target] as usize;
                    for (j, h) in f.last(p)[..w].iter().enumerate() {
                        dl[j] +=
                            gain[c] * ((h - centers[k][j]) - (h - mu[c][j]) * within[c] / total[c]);
                    }
                }
            } else {
                let scale = s / rows.len() as f64;
                for ((f, r), dl) in trace[i].iter().zip(rows).zip(&mut dy) {
                    let c = r[0] as usize;
                    let y = r[4 + p.target] as usize;
                    let op = &p.head[c];
                    let h = f.last(p);
                    let z = op.eval(&self.params, h);
                    let max = (0..N)
                        .filter(|&j| seen[c * N + j] > 0)
                        .map(|j| z[j])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let mut dz = [0.; STACK];
                    let mut den = 0.;
                    for j in 0..N {
                        if seen[c * N + j] > 0 {
                            dz[j] = (z[j] - max).exp();
                            den += dz[j];
                        }
                    }
                    loss += scale * (den.ln() + max - z[y]);
                    for v in &mut dz[..N] {
                        *v *= scale / den;
                    }
                    dz[y] -= scale;
                    let dh = op.reverse(&self.params, h, &z, &dz, &mut grad);
                    for (u, a) in dl.iter_mut().zip(dh).take(w) {
                        *u += a;
                    }
                }
            }
            for ((f, r), dh) in trace[i].iter().zip(rows).zip(&mut dy) {
                let d = self.back_port(p, f, *dh, &mut grad);
                for (j, &(col, addr)) in p.feeds.iter().enumerate() {
                    let k = Self::base(*r, col, addr);
                    for t in 0..FEAT {
                        token_grad[k + t] += d[j * FEAT + t];
                    }
                }
                *dh = [0.; STACK];
                let off = p.feeds.len() * FEAT;
                dh[..p.latent].copy_from_slice(&d[off..off + p.latent]);
            }
        }
        (loss, token_grad, grad)
    }
}

/// Opaque, immutable subroutine. No vocabulary, cue, centroids, label names,
/// task id or optimizer. It can only be called on the current CRA signals.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Unit {
    pub spec: Shape,
    pub kernel: Vec<f64>,
}
impl Graph {
    pub fn hidden_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.nodes
            .iter()
            .flat_map(|p| &p.layers)
            .flat_map(|m| m.start..m.start + (m.n + 1) * m.m)
    }
    pub fn unit(&self) -> Unit {
        Unit {
            spec: self.spec,
            kernel: self.hidden_indices().map(|i| self.params[i]).collect(),
        }
    }
    pub fn insert(&mut self, u: &Unit) {
        assert_eq!(u.spec, self.spec);
        let loc: Vec<_> = self.hidden_indices().collect();
        assert_eq!(loc.len(), u.kernel.len());
        for (i, x) in loc.into_iter().zip(&u.kernel) {
            self.params[i] = *x;
        }
    }
}

// Continuous-history control. Its state is a vector, not a discrete label.
// There is no evidence induction, no graph search and no true intermediate input.
impl Graph {
    pub fn unroll(
        &self,
        w: &[f64],
        query: &super::Query,
        probe: super::Intervention,
    ) -> Vec<super::Pair> {
        use super::Intervention::*;
        assert!(self.spec.continuous);
        let mut past = [0.; STACK];
        let node = &self.nodes[0];
        let c = query.context;
        query
            .frames
            .iter()
            .map(|&[a, b]| {
                let remove = match probe {
                    DropLeft => 1,
                    DropRight => 2,
                    _ => 0,
                };
                let now = self.forward(
                    node,
                    w,
                    [c, a, b, 0, 0, 0],
                    &past,
                    matches!(probe, Reset | NoInternal),
                    remove,
                );
                past = *now.last(node);
                let logits = node.head[c as usize].eval(&self.params, &past);
                let mut best = 0;
                for i in 1..N {
                    if logits[i] > logits[best] {
                        best = i;
                    }
                }
                [best as u8, 255]
            })
            .collect()
    }
    pub fn bptt(&self, examples: &[super::Episode], w: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        assert!(self.spec.continuous);
        let mut score = 0.;
        let mut dw = vec![0.; w.len()];
        let mut grad = vec![0.; self.params.len()];
        let node = &self.nodes[0];
        let d = node.latent;
        let scale = 1. / examples.iter().map(|r| r.query.frames.len()).sum::<usize>() as f64;
        for e in examples {
            let c = e.query.context;
            let mut h = [0.; STACK];
            let stack = e
                .query
                .frames
                .iter()
                .map(|&[a, b]| {
                    let f = self.forward(node, w, [c, a, b, 0, 0, 0], &h, false, 0);
                    h = *f.last(node);
                    f
                })
                .collect::<Vec<_>>();
            let mut incoming = [0.; STACK];
            for ((f, &[a, b]), &truth) in stack.iter().zip(&e.query.frames).zip(&e.observed).rev() {
                let y = truth as usize;
                let op = &node.head[c as usize];
                let h = f.last(node);
                let logit = op.eval(&self.params, h);
                let top = logit[..N].iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut dz = [0.; STACK];
                let mut den = 0.;
                for j in 0..N {
                    dz[j] = (logit[j] - top).exp();
                    den += dz[j];
                }
                score += scale * (top + den.ln() - logit[y]);
                for u in &mut dz[..N] {
                    *u *= scale / den;
                }
                dz[y] -= scale;
                let mut dh = op.reverse(&self.params, h, &logit, &dz, &mut grad);
                for j in 0..d {
                    dh[j] += incoming[j];
                }
                dh = self.back_port(node, f, dh, &mut grad);
                for (i, &(col, offset)) in node.feeds.iter().enumerate() {
                    let k = Self::base([c, a, b, 0, 0, 0], col, offset);
                    for j in 0..FEAT {
                        dw[k + j] += dh[i * FEAT + j];
                    }
                }
                let base = node.feeds.len() * FEAT;
                incoming[..d].copy_from_slice(&dh[base..base + d]);
            }
        }
        (score, dw, grad)
    }
}
mod reshape;
