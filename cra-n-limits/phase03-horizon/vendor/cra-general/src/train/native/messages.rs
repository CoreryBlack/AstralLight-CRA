//! Neural message passing for acquired DAGs. During inference only graph
//! addresses and external inputs are needed. A scalar weight parameterizes
//! a distribution over an ordered set of latent states via radial basis logits.
use super::*;
use crate::{
    reversible::Unit,
    tape::{
        Check::Full,
        NodeId, Tape,
        ops_elementwise::softmax,
        ops_index::{gather_rows, reshape},
        ops_linear::linear,
        ops_pair::matmul,
    },
};
use std::collections::{BTreeMap, BTreeSet};
const CHANNELS: usize = 4;
const SPACING: f64 = 0.020;
type Tie = (String, usize, usize);
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Binding {
    ties: Vec<Tie>,
    classes: usize,
    saved: Vec<Acquired>,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Route {
    Learned,
    RotateChannels,
    RotateInputs,
}
impl Binding {
    pub(super) fn values(&self, m: &GeneralCraLm) -> Result<Vec<f64>> {
        let v = m.config().vocab_size;
        if !(2..=v).contains(&self.classes)
            || self.ties.len() != BANK + v + CHANNELS * self.classes * self.classes
        {
            return Err(invalid());
        }
        self.ties
            .iter()
            .map(|(k, i, j)| {
                let a = m.weights().tensor(k).ok_or_else(invalid)?.data();
                if *i >= a.len() || i == j {
                    return Err(invalid());
                }
                a.get(*j).copied().ok_or_else(invalid)
            })
            .collect()
    }
}
struct Pass {
    tape: Tape,
    leaf: NodeId,
    root: NodeId,
    probs: Vec<f64>,
}
fn expand(t: &mut Tape, w: NodeId, n: usize) -> Result<NodeId> {
    // -6*(x/spacing-center)^2, dropping the term common to all classes.
    let c: Vec<_> = (0..n).map(|i| i as f64 - (n - 1) as f64 / 2.).collect();
    let a = t.constant(vec![n, 1], c.iter().map(|x| 12. * x / SPACING).collect())?;
    let b = t.constant(vec![n], c.iter().map(|x| -6. * x * x).collect())?;
    let z = linear(t, "state preference", &Full, w, a, Some(b))?;
    softmax(t, "latent belief", &Full, z)
}
fn propagate(weights: &[f64], v: usize, n: usize, plan: &Plan, route: Route) -> Result<Pass> {
    let mut t = Tape::new();
    let leaf = t.leaf(
        "shared transition coordinates",
        &Full,
        vec![weights.len(), 1],
        weights.to_vec(),
    )?;
    let bank = expand(&mut t, leaf, n)?;
    let batch = plan.inputs[0].len();
    let mut h = vec![];
    for (i, ids) in plan.inputs.iter().enumerate() {
        let ids = if route == Route::RotateInputs && i + 2 < plan.inputs.len() {
            &plan.inputs[(i + 1) % (plan.inputs.len() - 2)]
        } else {
            ids
        };
        h.push(gather_rows(&mut t, "operand belief", &Full, bank, ids)?);
    }
    let mut kernels = [None; CHANNELS];
    for &(k, l, r) in &plan.nodes {
        if k >= CHANNELS || l >= h.len() || r >= h.len() {
            return Err(invalid());
        }
        let k = if route == Route::RotateChannels {
            (k + 1) % CHANNELS
        } else {
            k
        };
        let kernel = match kernels[k] {
            Some(p) => p,
            None => {
                let off = v + k * n * n;
                let ids: Vec<_> = (off as u32..(off + n * n) as u32).collect();
                let p = gather_rows(&mut t, "channel", &Full, bank, &ids)?;
                kernels[k] = Some(p);
                p
            }
        };
        let a = reshape(&mut t, "left", &Full, h[l], vec![batch, n, 1])?;
        let b = reshape(&mut t, "right", &Full, h[r], vec![batch, 1, n])?;
        let joint = matmul(&mut t, "joint belief", &Full, a, b)?;
        let joint = reshape(&mut t, "ordered pair", &Full, joint, vec![batch, n * n])?;
        h.push(matmul(
            &mut t,
            "shared neural transition",
            &Full,
            joint,
            kernel,
        )?);
    }
    let root = *h.get(plan.root).ok_or_else(invalid)?;
    let probs = t.node_value(root).data().to_vec();
    Ok(Pass {
        tape: t,
        leaf,
        root,
        probs,
    })
}
impl NativeCra {
    /// Tie nearby weights in the original task view. Released coordinates hold
    /// inherited N channels plus the learned input and binary transition logits.
    pub fn with_messages(mut self, original: &GeneralCraLm, classes: usize) -> Result<Self> {
        let v = original.config().vocab_size;
        if !(2..=v).contains(&classes)
            || original.config() != self.model().config()
            || self.trainer.step_count() != 0
            || self.state.fusion.is_some()
        {
            return Err(invalid());
        }
        let w = original.config().width;
        let base = self
            .model()
            .weights()
            .tensor(POSITION)
            .ok_or_else(invalid)?
            .data()[w..w + BANK]
            .to_vec();
        let count = BANK + v + CHANNELS * classes * classes;
        let ties = Unit::reserve(original, &[], count);
        if ties.len() != count {
            return Err(invalid());
        }
        let mut model = original.clone();
        for (a, (k, _, j)) in ties.iter().enumerate() {
            let z = &mut model
                .weights_mut()
                .tensor_mut(k)
                .ok_or_else(invalid)?
                .data_mut()[*j];
            *z = if a < BANK { base[a] } else { z.tanh() * 0.001 };
        }
        self.trainer = Trainer::new(model, *self.trainer.config())?;
        self.state.fusion = Some(Binding {
            ties,
            classes,
            saved: vec![],
        });
        Ok(self)
    }
    pub fn retained_model(&self) -> Result<GeneralCraLm> {
        let mut m = self.model().clone();
        if let Some(bind) = &self.state.fusion {
            bind.values(&m)?;
            for (k, i, j) in &bind.ties {
                let a = m
                    .weights_mut()
                    .tensor_mut(k)
                    .ok_or_else(invalid)?
                    .data_mut();
                a[*j] = a[*i];
            }
        }
        Ok(m)
    }
    pub fn remember(&mut self) -> Result<usize> {
        let g = self.state.task.as_ref().ok_or_else(invalid)?.clone();
        let b = self.state.fusion.as_mut().ok_or_else(invalid)?;
        b.saved.push(g);
        Ok(b.saved.len() - 1)
    }
    pub fn recall(&mut self, id: usize) -> Result<()> {
        self.state.task = Some(
            self.state
                .fusion
                .as_ref()
                .and_then(|b| b.saved.get(id))
                .ok_or_else(invalid)?
                .clone(),
        );
        Ok(())
    }
    pub fn message_step<const K: usize>(
        &mut self,
        rows: &[Vec<f64>],
        encode: impl Fn(f64) -> u32,
        null: u32,
        feedback: Option<Feedback<'_>>,
        route: Route,
    ) -> Result<Output<K>> {
        let binding = self.state.fusion.as_ref().ok_or_else(invalid)?;
        let n = binding.classes;
        let v = self.model().config().vocab_size;
        let d = rows.first().ok_or_else(invalid)?.len();
        if !(2..=256).contains(&d)
            || null as usize >= v
            || rows
                .iter()
                .any(|x| x.len() != d || x.iter().any(|z| !z.is_finite()))
        {
            return Err(invalid());
        }
        let weights = binding.values(self.model())?;
        let pass = if let Some(g) = self.state.task.as_ref().filter(|g| g.arity() == d) {
            let (_, nodes, root, reference) = g.plan();
            let mut inputs: Vec<Vec<u32>> = (0..d)
                .map(|i| rows.iter().map(|x| encode(x[i])).collect())
                .collect();
            inputs.push(vec![encode(1.); rows.len()]);
            inputs.push(vec![encode(reference); rows.len()]);
            if inputs.iter().flatten().any(|&x| x as usize >= v) {
                return Err(invalid());
            }
            Some(propagate(
                &weights[BANK..],
                v,
                n,
                &Plan {
                    inputs,
                    nodes,
                    root,
                },
                route,
            )?)
        } else {
            None
        };
        let mut logits = vec![-80.; rows.len() * v];
        for (i, row) in logits.chunks_mut(v).enumerate() {
            for (j, z) in row[..n].iter_mut().enumerate() {
                *z = pass
                    .as_ref()
                    .map_or(1. / n as f64, |p| p.probs[i * n + j])
                    .max(1e-30)
                    .ln()
            }
        }
        let mut change = Change::default();
        if let Some(f) = feedback {
            validate_lr(f.lr)?;
            if f.labels.len() != rows.len() || f.labels.iter().any(|&y| y < 0 || y as usize >= n) {
                return Err(invalid());
            }
            let mut grad = vec![0.; weights.len() - BANK];
            if let Some(p) = pass {
                let mut seed = vec![0.; rows.len() * n];
                let mut loss = 0.;
                for (i, &y) in f.labels.iter().enumerate() {
                    let at = i * n + y as usize;
                    seed[at] = -1. / (rows.len() as f64 * p.probs[at].max(1e-30));
                    loss -= logits[i * v + y as usize] / rows.len() as f64;
                }
                grad = p.tape.backward(&[(p.root, seed)])?[p.leaf.index()]
                    .take()
                    .ok_or_else(invalid)?;
                change.loss = Some(loss);
            }
            let mut pending = self.state.clone();
            if let Some(e) = f.experiment {
                let (net, morph) = self.components()?;
                pending.observe(&net, &morph, rows, e, &mut change)?;
            }
            self.commit_messages(grad, f.lr, &mut change)?;
            self.state = pending;
        }
        change.methods = self.methods();
        change.nodes = self.nodes();
        Ok(Output {
            logits,
            features: vec![[null; K]; rows.len()],
            change,
        })
    }
    fn commit_messages(&mut self, grad: Vec<f64>, lr: f64, change: &mut Change) -> Result<()> {
        let b = self.state.fusion.as_ref().ok_or_else(invalid)?;
        if grad.len() + BANK != b.ties.len() {
            return Err(invalid());
        }
        let mut grads: BTreeMap<String, Vec<f64>> = self
            .model()
            .weights()
            .iter()
            .map(|(name, t)| (name.to_owned(), vec![0.; t.numel()]))
            .collect();
        for ((k, _, j), g) in b.ties[BANK..].iter().zip(grad) {
            grads.get_mut(k).ok_or_else(invalid)?[*j] = g
        }
        let t = &mut self.trainer;
        change.grad_norm = Some(
            t.optimizer
                .step_linked(lr, &grads, t.model.weights_mut())?
                .grad_norm,
        );
        Ok(())
    }
}

/// Short-lived teacher. No teacher, numeric outcomes or replay examples
/// are serialized or consulted by the neural forward pass.
pub struct Lessons {
    targets: Vec<Option<usize>>,
    pub probes: usize,
}
impl Lessons {
    pub fn supervised(&self) -> usize {
        self.targets.iter().flatten().count()
    }
}
impl NativeCra {
    /// Find congruent responses by recombining *previously observed* outcomes.
    /// No oracle calls, computation of a complete task graph or new labels.
    pub fn lessons(
        &self,
        observations: &[(f64, usize)],
        symbols: &[f64],
        representable: impl Fn(f64) -> bool,
        encode: impl Fn(f64) -> u32,
    ) -> Result<Lessons> {
        let (reader, _) = self.components()?;
        let v = self.model().config().vocab_size;
        let n = self.state.fusion.as_ref().ok_or_else(invalid)?.classes;
        let key = |x: f64| if x == 0. { 0 } else { x.to_bits() };
        let mut known = BTreeMap::new();
        for &(x, y) in observations {
            if !x.is_finite() || y >= n || known.insert(key(x), y).is_some_and(|z| z != y) {
                return Err(invalid());
            }
        }
        let mut active = BTreeSet::new();
        for g in self
            .state
            .task
            .iter()
            .chain(&self.state.fusion.as_ref().unwrap().saved)
        {
            for (k, _, _) in g.plan().1 {
                active.insert(k);
            }
        }
        if active.is_empty() {
            return Err(invalid());
        }
        let mut targets = vec![None; v + CHANNELS * n * n];
        let mut conflicts = BTreeSet::new();
        let at = |k: usize, a: usize, b: usize| v + (k * n + a) * n + b;
        let mut probes = 0;
        let mut generated = BTreeSet::new();
        {
            let mut response = |k, x, y| {
                probes += 1;
                let z = crate::reversible::fold::circuit::morph::run(&reader, k, x, y)?;
                if representable(z) {
                    generated.insert(key(z));
                }
                known.get(&key(z)).copied()
            };
            for &k in &active {
                for (&x, &a) in &known {
                    for (&y, &b) in &known {
                        if let Some(c) = response(k, f64::from_bits(x), f64::from_bits(y)) {
                            let id = at(k, a, b);
                            if targets[id].replace(c).is_some_and(|z| z != c) {
                                conflicts.insert(id);
                            }
                        }
                    }
                }
            }
            for &id in &conflicts {
                targets[id] = None;
            }
            // An input without a direct observation can borrow a code only when the
            // pattern of consequences under known contexts identifies a unique state.
            // A response becomes a new possible input only if the public codec
            // can represent it. No task/test set or environment is consulted.
        }
        let candidates = generated;
        let mut response = |k, x, y| {
            probes += 1;
            let z = crate::reversible::fold::circuit::morph::run(&reader, k, x, y)?;
            known.get(&key(z)).copied()
        };
        let mut expanded = known.clone();
        for x in symbols
            .iter()
            .copied()
            .chain(candidates.into_iter().map(f64::from_bits))
        {
            let id = encode(x) as usize;
            if id >= v || !x.is_finite() {
                return Err(invalid());
            }
            let mut possible = vec![true; n];
            for &k in &active {
                for (&y, &b) in &known {
                    if let Some(z) = response(k, x, f64::from_bits(y)) {
                        for a in 0..n {
                            if targets[at(k, a, b)].is_some_and(|c| c != z) {
                                possible[a] = false
                            }
                        }
                    }
                }
            }
            let mut ids = (0..n).filter(|&i| possible[i]);
            let target = known.get(&key(x)).copied().or_else(|| {
                let first = ids.next()?;
                ids.next().is_none().then_some(first)
            });
            if let Some(y) = target {
                expanded.insert(key(x), y);
                if targets[id].replace(y).is_some_and(|p| p != y) {
                    conflicts.insert(id);
                }
            }
        }
        // Recheck transitions using the expanded set of equivalent inputs.
        // Conflicting transitions abstain, including conflicts in the first pass.
        for &k in &active {
            for (&x, &a) in &expanded {
                for (&y, &b) in &expanded {
                    probes += 1;
                    if let Some(c) = crate::reversible::fold::circuit::morph::run(
                        &reader,
                        k,
                        f64::from_bits(x),
                        f64::from_bits(y),
                    )
                    .and_then(|z| expanded.get(&key(z)).copied())
                    {
                        let id = at(k, a, b);
                        if targets[id].replace(c).is_some_and(|z| z != c) {
                            conflicts.insert(id);
                        }
                    }
                }
            }
        }
        for id in conflicts {
            targets[id] = None;
        }
        Ok(Lessons { targets, probes })
    }
    /// Local latent-state supervision fades out before end-to-end training.
    pub fn rehearse(&mut self, lessons: &Lessons, lr: f64) -> Result<f64> {
        validate_lr(lr)?;
        let b = self.state.fusion.as_ref().ok_or_else(invalid)?;
        let weights = b.values(self.model())?;
        let total = lessons.supervised();
        if total == 0 || lessons.targets.len() + BANK != weights.len() {
            return Err(invalid());
        }
        let mut loss = 0.;
        let grad = lessons
            .targets
            .iter()
            .zip(&weights[BANK..])
            .map(|(y, x)| {
                let Some(y) = y else { return 0. };
                let err = x - SPACING * (*y as f64 - (b.classes - 1) as f64 / 2.);
                loss += err * err / total as f64;
                2. * err / total as f64
            })
            .collect();
        self.commit_messages(grad, lr, &mut Change::default())?;
        Ok(loss)
    }
    /// Acquire a graph in a new environment with neural parameters frozen.
    pub fn investigate(&mut self, rows: &[Vec<f64>], e: Experiment<'_>) -> Result<Change> {
        let d = rows.first().ok_or_else(invalid)?.len();
        if !(2..=256).contains(&d)
            || rows
                .iter()
                .any(|x| x.len() != d || x.iter().any(|a| !a.is_finite()))
        {
            return Err(invalid());
        }
        let (net, morph) = self.components()?;
        let mut state = self.state.clone();
        let mut log = Change::default();
        state.observe(&net, &morph, rows, e, &mut log)?;
        self.state = state;
        log.nodes = self.nodes();
        log.methods = self.methods();
        Ok(log)
    }
}

impl Lessons {
    /// Expose the same local supervision to matched architecture controls.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.targets
            .iter()
            .enumerate()
            .filter_map(|(i, &y)| Some((i, y?)))
    }
}
impl NativeCra {
    /// Replay only graph addresses with a replacement local classifier.
    /// Used to isolate topology from differences in transition learning.
    pub fn classify_nodes(
        &self,
        x: &[f64],
        encode: impl Fn(f64) -> u32,
        mut predict: impl FnMut(usize) -> usize,
    ) -> Result<usize> {
        let b = self.state.fusion.as_ref().ok_or_else(invalid)?;
        let g = self.state.task.as_ref().ok_or_else(invalid)?;
        if x.len() != g.arity() {
            return Err(invalid());
        }
        let (_, nodes, root, reference) = g.plan();
        let v = self.model().config().vocab_size;
        let n = b.classes;
        let mut h = Vec::new();
        for a in x.iter().copied().chain([1., reference]) {
            let id = encode(a) as usize;
            if id >= v {
                return Err(invalid());
            }
            h.push(predict(id))
        }
        for (k, l, r) in nodes {
            let a = *h.get(l).ok_or_else(invalid)?;
            let z = *h.get(r).ok_or_else(invalid)?;
            if k >= CHANNELS || a >= n || z >= n {
                return Err(invalid());
            }
            h.push(predict(v + (k * n + a) * n + z))
        }
        h.get(root).copied().filter(|&y| y < n).ok_or_else(invalid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_parent_and_kernel_accumulate_gradients() -> Result<()> {
        let plan = Plan {
            inputs: vec![vec![0], vec![1]],
            nodes: vec![(0, 0, 1), (0, 2, 2), (0, 2, 3)],
            root: 4,
        };
        let mut w = vec![0.; 2 + CHANNELS * 4];
        w[..6].copy_from_slice(&[0.001, -0.002, -0.003, 0.001, 0.002, 0.004]);
        let run = |x: &[f64]| propagate(x, 2, 2, &plan, Route::Learned);
        let p = run(&w)?;
        let g = p.tape.backward(&[(p.root, vec![1., 0.])])?[p.leaf.index()]
            .take()
            .unwrap();
        for i in 0..w.len() {
            let mut x = w.clone();
            x[i] += 1e-7;
            let plus = run(&x)?.probs[0];
            x[i] -= 2e-7;
            let fd = (plus - run(&x)?.probs[0]) / 2e-7;
            assert!((g[i] - fd).abs() < 1e-5);
            assert_eq!(g[i] != 0., i < 6);
        }
        Ok(())
    }
}
