//! Vector-Jacobian product of the *same* prior-context scan as scan.rs.
//! Accumulate the two losses at one weight point and one shared event
//! alphabet. Backpropagate through the real CRA encoding exactly once.
//! No surrogate, detached gradient, task parameters or extra optimizer.
use super::super::{Graph, Joint, JointFile, Learner, Plastic, Proposal, Shape, State, Study};
use super::*;
use crate::{
    Mask, Tensor,
    lm::{LmForward, loss::terminal_loss, port_cell::atoms},
    train::{ports::PairRule, validate_lr},
};
use std::collections::BTreeMap;

pub(super) struct Tick {
    pub state: Row,
    pub trace: Row,
    pub h: Row,
    pub key: Row,
    pub d: Row,
    pub message: Row,
    pub weights: Vec<[f64; HEADS]>,
    pub id: usize,
}
#[derive(Default, Clone, Copy)]
struct Adjoint {
    input: Row,
    query: Row,
    stimulus: Row,
    value: Row,
}
struct Grad {
    nodes: [Adjoint; V],
    addr: Vec<f64>,
    content: Vec<f64>,
    out: Vec<f64>,
    gain: Vec<f64>,
    l: Vec<f64>,
    r: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
    head: Vec<f64>,
    bias: Vec<f64>,
}
fn norm_back(x: Row, dy: Row) -> Row {
    let (z, k) = stat(x);
    let mean = dy.iter().sum::<f64>() / W as f64;
    let r = dy.iter().zip(z).map(|(y, w)| y * w).sum::<f64>() / W as f64;
    std::array::from_fn(|j| k * (dy[j] - mean - z[j] * r))
}
#[inline]
fn reverse<const A: usize, const B: usize>(
    w: &[f64],
    g: &mut [f64],
    x: [f64; A],
    dy: [f64; B],
) -> [f64; A] {
    let mut dx = [0.; A];
    assert_eq!(w.len(), A * B);
    assert_eq!(w.len(), g.len());
    for ((u, v), y) in w.chunks_exact(A).zip(g.chunks_exact_mut(A)).zip(dy) {
        for k in 0..A {
            dx[k] += u[k] * y;
            v[k] += x[k] * y;
        }
    }
    dx
}
#[inline]
fn add<const N: usize>(x: &mut [f64], y: [f64; N]) {
    assert_eq!(x.len(), N);
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
impl Grad {
    fn zero() -> Self {
        Self {
            nodes: [Adjoint::default(); V],
            addr: vec![0.; W * W],
            content: vec![0.; W * W],
            out: vec![0.; W * W],
            gain: vec![0.; 5 * W],
            l: vec![0.; W],
            r: vec![0.; W],
            a: vec![0.; 2 * W * W],
            b: vec![0.; W],
            c: vec![0.; W * W],
            d: vec![0.; W],
            head: vec![0.; W * V],
            bias: vec![0.; V],
        }
    }
    fn write_back(
        &mut self,
        p: &Weights,
        e: &Event,
        t: &Tick,
        ds: Row,
        dz: Row,
    ) -> (Row, Row, Row) {
        // Recompute the write from an observed forward state, never the next label.
        let mut xy = [0.; W * 2];
        for k in 0..W {
            xy[k] = t.h[k] + p.l[k];
            xy[k + W] = e.input[k] + p.r[k];
        }
        let u: Row = affine(p.a, Some(p.b), xy);
        let hidden = u.map(gelu);
        let v: Row = affine(p.c, Some(p.d), hidden);
        let value = v.map(f64::tanh);
        let ctx: Row = affine(p.content, None, t.state);
        let wr: Row = std::array::from_fn(|j| sigmoid(e.stimulus[j] + ctx[j]));
        let change: Row =
            std::array::from_fn(|j| t.state[j] * (1. - wr[j]) + value[j] * wr[j] - t.state[j]);
        let past: Row = affine(p.address, None, t.trace);
        let diff: Row = affine(p.content, None, change);
        let mut dstate = [0.; W];
        let mut dtrace = [0.; W];
        let mut dc = [0.; W];
        let mut dh = [0.; W];
        let src = [t.trace, t.state, change, e.input];
        let g = &mut self.nodes[t.id];
        for j in 0..W {
            let a = sigmoid(past[j] + diff[j] + e.stimulus[j]);
            let z = (p.gain[j] * t.trace[j]
                + p.gain[W + j] * t.state[j]
                + p.gain[2 * W + j] * change[j]
                + p.gain[3 * W + j] * e.input[j])
                .tanh();
            dh[j] = dz[j] * (t.trace[j] - z) * a * (1. - a);
            let b = dz[j] * (1. - a) * (1. - z * z);
            for k in 0..4 {
                self.gain[W * (k + 1) + j] += b * src[k][j];
            }
            dtrace[j] = dz[j] * a + b * p.gain[j];
            dstate[j] = b * p.gain[W + j];
            dc[j] = b * p.gain[2 * W + j];
            g.input[j] += b * p.gain[3 * W + j];
            g.stimulus[j] += dh[j];
        }
        add(&mut dc, reverse(p.content, &mut self.content, change, dh));
        add(&mut dtrace, reverse(p.address, &mut self.addr, t.trace, dh));
        let mut dv = [0.; W];
        let mut dw = [0.; W];
        for j in 0..W {
            let s = ds[j] + dc[j];
            dstate[j] += s * (1. - wr[j]) - dc[j];
            dw[j] = s * (value[j] - t.state[j]) * wr[j] * (1. - wr[j]);
            g.stimulus[j] += dw[j];
            dv[j] = s * wr[j] * (1. - value[j] * value[j]);
        }
        add(
            &mut dstate,
            reverse(p.content, &mut self.content, t.state, dw),
        );
        add(&mut self.d, dv);
        let mut dh = reverse(p.c, &mut self.c, hidden, dv);
        for j in 0..W {
            dh[j] *= crate::math::erf::gelu_deriv(u[j]);
        }
        add(&mut self.b, dh);
        let dx = reverse(p.a, &mut self.a, xy, dh);
        for j in 0..W {
            self.l[j] += dx[j];
            self.r[j] += dx[j + W];
            g.input[j] += dx[j + W];
        }
        (dstate, dtrace, dx[..W].try_into().unwrap())
    }
    fn backward(&mut self, p: &Weights, k: &Kernel, tape: &[Tick], logits: [f64; V]) {
        let n = tape.len();
        let mut dk = vec![[0.; W]; n];
        let mut ds = [0.; W];
        let mut dz = [0.; W];
        for (i, t) in tape.iter().enumerate().rev() {
            let e = &k.events[t.id];
            let dh = if i + 1 == n {
                let mut hidden: Row = affine(p.output, None, t.h);
                add(&mut hidden, e.input);
                add(&mut self.bias, logits);
                let du = reverse(p.w, &mut self.head, hidden, logits);
                add(&mut self.nodes[t.id].input, du);
                reverse(p.output, &mut self.out, t.h, du)
            } else {
                let (s, z, h) = self.write_back(p, e, t, ds, dz);
                ds = s;
                dz = z;
                h
            };
            let mut dq = [0.; W];
            for h in 0..HEADS {
                let span = h * WIDTH..(h + 1) * WIDTH;
                for j in 0..=i {
                    let a = t.weights[j][h];
                    let v = &k.events[tape[j].id].value;
                    let dot = span
                        .clone()
                        .map(|u| (v[u] - t.message[u]) * dh[u] * e.gate[u])
                        .sum::<f64>();
                    let ds = a * dot * (1. / (WIDTH as f64).sqrt());
                    for u in span.clone() {
                        self.nodes[tape[j].id].value[u] += a * dh[u] * e.gate[u];
                        dk[j][u] += ds * e.query[u];
                        dq[u] += ds * tape[j].key[u];
                    }
                }
            }
            let dnorm = reverse(p.address, &mut self.addr, normalize(t.state), dk[i]);
            add(&mut ds, norm_back(t.state, dnorm));
            let code: Row = std::array::from_fn(|j| t.d[j] * t.trace[j]);
            let dc = reverse(p.output, &mut self.out, code, dh.map(|z| z / W as f64));
            let mut da = [0.; W];
            for j in 0..W {
                dz[j] += dc[j] * t.d[j];
                da[j] = dc[j] * t.trace[j] * (1. - t.d[j] * t.d[j]);
            }
            let gated: Row = std::array::from_fn(|j| t.state[j] * e.gate[j]);
            let mut dx = reverse(p.address, &mut self.addr, gated, da);
            add(&mut dx, dh);
            for j in 0..W {
                let dg = dh[j] * t.message[j] + dx[j] * t.state[j];
                dq[j] += dg * e.gate[j] * (1. - e.gate[j]);
                ds[j] += dx[j] * e.gate[j];
            }
            add(&mut self.nodes[t.id].query, dq);
        }
    }
    fn finish(
        mut self,
        p: &Weights,
        k: &Kernel,
        tape: LmForward,
    ) -> Result<BTreeMap<String, Vec<f64>>> {
        let orig = tape.value("core.output").unwrap();
        let mut raw = Vec::with_capacity(W * V);
        for (i, row) in orig.data().chunks_exact(W).enumerate() {
            let node = self.nodes[i];
            let e = &k.events[i];
            let mut du = node.input;
            add(
                &mut du,
                reverse(p.address, &mut self.addr, e.input, node.stimulus),
            );
            add(
                &mut du,
                reverse(p.content, &mut self.content, e.input, node.query),
            );
            add(
                &mut du,
                reverse(p.output, &mut self.out, e.input, node.value),
            );
            raw.extend(norm_back(row.try_into().unwrap(), du));
        }
        let zero = Tensor::zeros(tape.logits().shape().to_vec())?;
        let inner = Tensor::from_vec(orig.shape().to_vec(), raw)?;
        let mut g = tape
            .backward_with_named_cotangents(&zero, &[("core.output", &inner)])?
            .params;
        for (key, d) in [
            ("core.address.weight", self.addr),
            ("core.content.weight", self.content),
            ("core.stream_output.weight", self.out),
            ("core.pair_left_role", self.l),
            ("core.pair_right_role", self.r),
            ("core.pair_value.0.weight", self.a),
            ("core.pair_value.0.bias", self.b),
            ("core.pair_value.2.weight", self.c),
            ("core.pair_value.2.bias", self.d),
            ("lm_head.weight", self.head),
            ("lm_head.bias", self.bias),
            ("position_embedding.weight", self.gain),
        ] {
            let dest = g.get_mut(key).unwrap();
            assert_eq!(dest.len(), d.len());
            for (a, b) in dest.iter_mut().zip(d) {
                *a += b;
            }
        }
        Ok(g)
    }
}

fn derivatives(
    lm: &GeneralCraLm,
    math: Option<(&Graph, &Study)>,
    events: Option<(&EventBatch, &[i64])>,
) -> Result<([f64; 2], BTreeMap<String, Vec<f64>>, Vec<f64>)> {
    let alphabet = TokenBatch::from_i64(vec![V, 1], (0..V as i64).collect(), None)?;
    let tape = lm.forward_controlled(&alphabet, ReadMode::Full)?;
    let k = Kernel::encode(lm, tape.value("core.output").unwrap().data());
    let w = Weights::load(lm);
    let weight = if math.is_some() && events.is_some() {
        0.5
    } else {
        1.
    };
    let mut g = Grad::zero();
    let mut loss = [-1., -1.];
    let mut change = vec![];
    if let Some((graph, d)) = math {
        let entries = atoms();
        let mut ticks = Vec::with_capacity(entries.len());
        let mut flat = Vec::with_capacity(entries.len() * V);
        for seq in entries {
            let mut t = Vec::with_capacity(seq.len());
            flat.extend(k.record::<true>(&w, &seq, lm.config().max_tokens, &mut t)?);
            ticks.push(t);
        }
        let rows = d.table.rows(Some(graph.spec));
        if rows.is_empty() {
            return Err(Error::Value("no stable transitions in this prefix".into()));
        }
        let (v, dz, update) = graph.objective(rows, &flat);
        if !v.is_finite() || !dz.iter().chain(&update).all(|d| d.is_finite()) {
            return Err(Error::Value("nonfinite graph gradient".into()));
        }
        loss[0] = v;
        change = update;
        for (t, d) in ticks.iter().zip(dz.as_chunks::<V>().0) {
            g.backward(&w, &k, t, d.map(|x| weight * x));
        }
    }
    if let Some((b, y)) = events {
        let n = y.len();
        if n == 0
            || b.steps.is_empty()
            || b.steps.len() > 64
            || b.events != alphabet
            || b.steps
                .iter()
                .any(|x| x.len() != n || x.iter().any(|&i| i as usize >= V))
        {
            return Err(Error::Value("invalid joint sample".into()));
        }
        let mut ticks = Vec::with_capacity(n);
        let mut flat = Vec::with_capacity(n * V);
        for k0 in 0..n {
            let seq: Vec<_> = b.steps.iter().map(|v| v[k0] as usize).collect();
            let mut t = Vec::with_capacity(seq.len());
            flat.extend(k.record::<true>(&w, &seq, lm.config().max_tokens, &mut t)?);
            ticks.push(t);
        }
        let z = terminal_loss(
            &Tensor::from_vec(vec![n, 1, V], flat)?,
            &Mask::new(vec![n, 1], vec![true; n])?,
            y,
        )?;
        loss[1] = z.mean;
        for (t, d) in ticks.iter().zip(z.cotangent.data().as_chunks::<V>().0) {
            g.backward(&w, &k, t, d.map(|x| weight * x));
        }
    }
    Ok((loss, g.finish(&w, &k, tape)?, change))
}

/// Same parameter storage, topology and optimizer. Only specialize the
/// prior-context CPU reverse pass. The reference implementation is retained.
pub struct Fused(pub Plastic);
impl Learner for Fused {
    type Image = State;
    type Deploy = JointFile;
    type Open = Joint;
    fn start(seed: u64, graph: Option<Graph>) -> Self {
        Self(Plastic::start(seed, graph))
    }
    fn snapshot(&self) -> State {
        self.0.snapshot()
    }
    fn resume(s: &State) -> Result<Self> {
        Ok(Self(s.load()?))
    }
    fn topology(&self) -> Option<Shape> {
        self.0.topology()
    }
    fn mixed(&self) -> [bool; 2] {
        self.0.mixed()
    }
    fn footprint(&self) -> (usize, usize) {
        self.0.footprint()
    }
    fn edit(&mut self, p: &mut Proposal) {
        self.0.edit(p)
    }
    fn build(&self, d: &Study) -> JointFile {
        self.0.build(d)
    }
    fn open(file: JointFile) -> Result<Joint> {
        file.open()
    }
    fn sizes(file: &JointFile) -> [usize; 3] {
        file.sizes()
    }
    fn clocks(&self) -> [usize; 2] {
        self.0.clocks()
    }
    fn update(
        &mut self,
        math: Option<&Study>,
        events: Option<(&EventBatch, &[i64])>,
        lr: f64,
        rule: PairRule,
    ) -> Result<[f64; 2]> {
        if rule != PairRule::Mean {
            return self.0.update(math, events, lr, rule);
        }
        if math.is_none() && events.is_none() {
            return Err(Error::Value("no sample".into()));
        }
        let t = self.0.base.trainer();
        t.reject_cpu_update_with_device_optimizer()?;
        validate_lr(lr)?;
        let q = math.map(|d| (self.0.graph.as_ref().unwrap(), d));
        let (loss, g, dg) = derivatives(t.model(), q, events)?;
        t.optimizer.step_linked(lr, &g, t.model.weights_mut())?;
        if math.is_some() {
            self.0.apply_graph(lr, dg);
        }
        Ok(loss)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::port_cell::events;
    use crate::train::native::discover::{Evidence, Family, policy::Arm};
    #[test]
    fn compare_full_vjp() -> Result<()> {
        for seed in [0, 17, 995] {
            let lm = GeneralCraLm::fresh(V, W, 5, seed)?;
            let mode = Family::Prior.mode(0);
            let mut graph = Graph::new(Arm::Locked.anchor().unwrap(), seed);
            if seed != 0 {
                graph.flip_interaction(1);
            }
            let mut table = Evidence::default();
            table.history = (0..2)
                .flat_map(|c| {
                    (0..50).map(move |j| [c, j % 10, (j * 3) % 10, j / 30, (j / 2) % 10, j % 2])
                })
                .collect();
            let d = Study {
                labeled: &[],
                table,
            };
            for width in [1, 3, 5, 6, 11] {
                let q = events(
                    &(0..16)
                        .map(|i| (0..width).map(|t| (t * 5 + i * t + i * i) % V).collect())
                        .collect::<Vec<_>>(),
                )?;
                let labels = (0..16).map(|u| (u % V) as i64).collect::<Vec<_>>();
                let f = lm.forward_events(&events(&atoms())?, ReadMode::Full, mode)?;
                let (a, x, dg) = graph.objective(&d.table.history, f.logits().data());
                let dx = f.action_gradient(x)?;
                let (b, dy) = lm
                    .forward_events(&q, ReadMode::Full, mode)?
                    .backward(&labels)?;
                for (m, n) in [(true, false), (false, true), (true, true)] {
                    let (score, g, diff) =
                        derivatives(&lm, m.then_some((&graph, &d)), n.then_some((&q, &labels)))?;
                    if m {
                        assert_eq!(a, score[0]);
                        assert_eq!(diff, dg);
                    }
                    if n {
                        assert_eq!(b, score[1]);
                    }
                    assert_eq!(g.len(), dx.len());
                    let mut checked = 0;
                    for (tag, v) in &g {
                        for (j, &actual) in v.iter().enumerate() {
                            let reference = match (m, n) {
                                (true, true) => 0.5 * (dx[tag][j] + dy[tag][j]),
                                (false, true) => dy[tag][j],
                                _ => dx[tag][j],
                            };
                            assert!(
                                (reference - actual).abs() <= 1e-10 * (1. + reference.abs()),
                                "seed {seed}, length {width}, {m}/{n} {tag} {j} {reference} {actual}"
                            );
                            checked += 1;
                        }
                    }
                    assert_eq!(checked, 2175);
                }
            }
        }
        Ok(())
    }
}
