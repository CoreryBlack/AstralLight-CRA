//! Counterfactual credit from subsequent independent outcomes.
//! Training never reads the environment's topology or the evaluation depths.
use super::*;
const D: usize = 12;
const B: usize = 48;
type Vector = [f64; D];
fn dot(a: &Vector, b: &Vector) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn value(w: &[f64; 4], x: &[f64; 4]) -> f64 {
    w.iter().zip(x).map(|(a, b)| a * b).sum()
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arm {
    Adaptive,
    Keep,
    NoWake,
    NoHiddenWake,
    Single,
    Lazy,
}
#[derive(Default, Serialize, Debug)]
pub struct Log {
    pub work: usize,
    pub queries: usize,
    pub rounds: usize,
    pub slept: usize,
    pub wakes: usize,
    pub chosen: usize,
    pub verified: bool,
    pub exhausted: bool,
    pub full: usize,
    pub comparisons: usize,
}
struct Trial {
    id: usize,
    x: [f64; 4],
    wake: bool,
}
#[derive(Default)]
pub struct Experience {
    pub log: Log,
    trials: Vec<Trial>,
    workspace: Option<Graph>,
}
#[derive(Default, Serialize)]
pub struct Credit {
    pub positive: usize,
    pub null: usize,
    pub deep: usize,
    pub wake: usize,
    pub weak: usize,
    pub far: usize,
    pub branch: usize,
    pub max_path: usize,
    pub weak_wake: usize,
    pub cut: usize,
    pub normal: usize,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Lesson {
    All,
    Local,
    Shuffled,
    Audit,
}
impl Experience {
    /// One intervention per recorded activation. The only label is the change
    /// in external accuracy after silencing this activation. No path summation.
    pub fn settle(
        &self,
        m: &mut Morph,
        net: &Reader,
        g: &Graph,
        rows: &[(Vec<f64>, f64)],
        lesson: Lesson,
        rng: &mut SplitMix64,
    ) -> Credit {
        let mut info = Credit::default();
        if !self.log.verified || rows.is_empty() {
            return info;
        }
        let g = self.workspace.as_ref().unwrap_or(g);
        let Some(root) = g.root else { return info };
        let normal = rows
            .iter()
            .filter(|(x, y)| g.predict(net, x) == Some(*y))
            .count();
        info.normal = normal;
        let mut batch = vec![];
        for trial in &self.trials {
            let score = rows
                .iter()
                .filter(|(x, y)| g.muted(net, x, trial.id) == Some(*y))
                .count();
            let gain = (normal as f64 - score as f64) / rows.len() as f64;
            let positive = gain > 0.;
            let local = g
                .nodes
                .get(root.wrapping_sub(g.width))
                .is_some_and(|&Node(_, i, j)| i == trial.id || j == trial.id);
            batch.push((
                trial.x,
                if lesson == Lesson::Local && !local {
                    0.
                } else {
                    gain
                },
            ));
            if !positive {
                info.null += 1;
                continue;
            }
            info.positive += 1;
            let (depth, consumers) = g.span(trial.id);
            info.max_path = info.max_path.max(depth);
            info.branch = info.branch.max(consumers);
            if depth >= 3 {
                info.deep += 1;
                if trial.wake {
                    info.wake += 1;
                }
            }
            if depth >= 4 {
                info.far += 1;
            }
            if trial.x[2] <= 0. && depth >= 3 {
                info.weak += 1;
                if trial.wake {
                    info.weak_wake += 1;
                    info.cut += normal - score;
                }
            }
        }
        if lesson == Lesson::Audit {
            return info;
        }
        if lesson == Lesson::Shuffled {
            for j in 1..batch.len() {
                let k = rng.next_u64() as usize % (j + 1);
                let q = batch[k].1;
                batch[k].1 = batch[j].1;
                batch[j].1 = q;
            }
        }
        let w: [f64; 4] = m.old.w[4..8].try_into().unwrap();
        let mut update = [0.; 4];
        for (x, gain) in &batch {
            let pred = 1. / (1. + (-value(&w, x)).exp());
            for (u, v) in update.iter_mut().zip(x) {
                *u += (gain - pred) * v
            }
        }
        for (a, u) in m.old.w[4..8].iter_mut().zip(update) {
            *a += 0.6 * u / batch.len().max(1) as f64
        }
        info
    }
}
impl Graph {
    fn muted(&self, net: &Reader, x: &[f64], id: usize) -> Option<f64> {
        let mut vals: Vec<_> = x.iter().copied().map(Some).collect();
        for &Node(k, a, b) in &self.nodes {
            let v = if vals.len() == id {
                Some(0.)
            } else {
                vals[a].zip(vals[b]).and_then(|(u, v)| run(net, k, u, v))
            };
            vals.push(v)
        }
        vals[self.root?]
    }
    // Evaluation only. Report shortest causal distance and distinct live parents.
    fn span(&self, id: usize) -> (usize, usize) {
        let mut dist = vec![usize::MAX; self.width + self.nodes.len()];
        dist[self.root.unwrap()] = 0;
        let mut consumers = 0;
        for (j, &Node(_, a, b)) in self.nodes.iter().enumerate().rev() {
            let d = dist[self.width + j];
            if d == usize::MAX {
                continue;
            }
            if a == id || b == id {
                consumers += 1
            }
            for k in [a, b] {
                dist[k] = dist[k].min(d + 1)
            }
        }
        (dist[id], consumers)
    }
}
pub(super) struct Policy {
    arm: Arm,
    limit: usize,
    w: [f64; 4],
    e: Experience,
}
impl Morph {
    pub fn relay(
        &self,
        net: &Reader,
        g: &mut Graph,
        rng: &mut SplitMix64,
        x: &[f64],
        out: f64,
        mut act: impl FnMut(&[f64]) -> f64,
        arm: Arm,
        limit: usize,
    ) -> Result<(Report, Experience)> {
        let mut base = self.clone();
        base.w[2..].fill(0.);
        let policy = Policy {
            arm,
            limit,
            w: self.old.w[4..8].try_into().unwrap(),
            e: Experience::default(),
        };
        let mut search = Search {
            mode: Mode::Learned,
            w: [0.; 4],
            trace: Trace::default(),
            recall: None,
            relay: Some(policy),
            plastic: None,
        };
        let r = base.measure(net, g, rng, x, out, &mut act, Some(&mut search))?;
        let mut e = search.relay.unwrap().e;
        e.log.verified = r.accepted;
        Ok((r, e))
    }
}
struct Address {
    id: usize,
    v: [f64; B],
    live: bool,
    awoke: Option<usize>,
}
struct Edge {
    i: usize,
    j: usize,
    k: usize,
    v: [f64; B],
    ready: bool,
    features: [f64; 4],
    score: f64,
}
impl Policy {
    pub(super) fn remaining(w: [f64; 4], limit: usize) -> Self {
        Self {
            arm: Arm::Adaptive,
            limit,
            w,
            e: Experience::default(),
        }
    }
    pub(super) fn into_log(self) -> Log {
        self.e.log
    }
    fn spend(&mut self, n: usize) -> Option<()> {
        if self.e.log.work + n > self.limit {
            self.e.log.exhausted = true;
            return None;
        }
        self.e.log.work += n;
        Some(())
    }
    fn complete(&mut self, net: &Reader, p: &mut Edge, cells: &[Address]) -> Option<bool> {
        if !p.ready {
            self.spend(B - D)?;
            self.e.log.full += 1;
            for t in D..B {
                let Some(v) = run(net, p.k, cells[p.i].v[t], cells[p.j].v[t]) else {
                    return Some(false);
                };
                p.v[t] = v;
            }
            p.ready = true;
        }
        Some(true)
    }
    pub(super) fn search(
        &mut self,
        net: &Reader,
        base: &Graph,
        axes: &[Axis],
        rng: &mut SplitMix64,
        act: &mut impl FnMut(&[f64]) -> f64,
        r: &mut Report,
    ) -> Option<Graph> {
        let m = axes.len();
        let size = 1usize << m;
        let mut cells: Vec<_> = axes
            .iter()
            .map(|a| Address {
                id: a.id,
                v: [0.; B],
                live: true,
                awoke: None,
            })
            .collect();
        let mut table = vec![[0.; D]; size];
        let mut y = [0.; B];
        let mut blanks = vec![[0.; D]; m];
        for t in 0..B {
            let mut x: Vec<_> = (0..base.width)
                .map(|_| (rng.next_u64() % 5) as f64 - 2.)
                .collect();
            for c in &mut cells {
                c.v[t] = x[c.id]
            }
            if t < D {
                self.spend(m)?;
                for (j, c) in cells.iter().enumerate() {
                    let v = x[c.id];
                    x[c.id] = 0.;
                    blanks[j][t] = act(&x);
                    x[c.id] = v;
                    r.calls += 1;
                    self.e.log.queries += 1;
                }
            }
            let count = if t < D { size } else { 1 };
            self.spend(count)?;
            for mask in 0..count {
                for (j, c) in cells.iter().enumerate() {
                    x[c.id] = c.v[t] + ((mask >> j) & 1) as f64
                }
                let v = act(&x);
                r.calls += 1;
                self.e.log.queries += 1;
                if mask == 0 {
                    y[t] = v
                }
                if t < D {
                    table[mask][t] = v
                }
            }
        }
        // Reuse every measurement across the complete set of local contrasts.
        // The ablation pays for the identical observations but masks joint effects.
        self.spend(m * size * D / 2)?;
        for bit in 0..m {
            for mask in 0..size {
                if mask & (1 << bit) != 0 {
                    for t in 0..D {
                        table[mask][t] -= table[mask ^ (1 << bit)][t]
                    }
                }
            }
        }
        let target = table[0];
        let power = dot(&target, &target);
        let mut goals = vec![];
        for (mask, u) in table.into_iter().enumerate().skip(1) {
            if self.arm == Arm::Single && mask.count_ones() > 1 {
                continue;
            }
            if u.iter().all(|&x| x == u[0])
                || cells.iter().any(|c| c.v[..D] == u)
                || goals.iter().any(|(v, _)| *v == u)
            {
                continue;
            }
            goals.push((u, dot(&u, &u)));
        }
        for u in blanks {
            if u != target && !u.iter().all(|v| *v == u[0]) && !goals.iter().any(|(v, _)| *v == u) {
                goals.push((u, dot(&u, &u)));
            }
        }
        // Index response signatures. Collisions in the prefix are always
        // resolved on the entire vector before recording a prospect.
        let mut index = std::collections::HashMap::<[i64; 3], Vec<usize>>::new();
        for (j, (goal, _)) in goals.iter().enumerate() {
            index
                .entry(std::array::from_fn(|t| goal[t] as i64))
                .or_default()
                .push(j)
        }
        let mut h = base.clone();
        let mut first = 0;
        let mut pool: Vec<Edge> = vec![];
        let mut residual = target;
        let mut error = power;
        let mut selected: Vec<([f64; 4], usize)> = vec![];
        for _ in 0..24 {
            self.e.log.rounds += 1;
            let mut awake = vec![false; cells.len()];
            for (i, a) in cells.iter().enumerate() {
                for (j, b) in cells.iter().enumerate() {
                    if i.max(j) < first
                        || matches!(self.arm, Arm::NoWake | Arm::NoHiddenWake)
                            && (!a.live || !b.live)
                    {
                        continue;
                    }
                    'gate: for k in 0..4 {
                        self.spend(D)?;
                        let mut v = [0.; B];
                        for t in 0..D {
                            let Some(x) = run(net, k, a.v[t], b.v[t]) else {
                                continue 'gate;
                            };
                            v[t] = x
                        }
                        if cells.iter().any(|c| c.v[..D] == v[..D])
                            || pool.iter().any(|p| p.v[..D] == v[..D])
                        {
                            continue;
                        }
                        let u: Vector = v[..D].try_into().unwrap();
                        let n = dot(&u, &u);
                        if n == 0. {
                            continue;
                        }
                        self.spend(4)?;
                        let exact = index
                            .get(&std::array::from_fn(|t| u[t] as i64))
                            .is_some_and(|ids| ids.iter().any(|&id| goals[id].0 == u));
                        let mut hits = Vec::new();
                        if first == 0 && !goals.is_empty() {
                            for partner in &cells {
                                'next: for channel in 0..4 {
                                    let mut key = [0; 3];
                                    self.spend(4)?;
                                    for t in 0..3 {
                                        let Some(x) = run(net, channel, u[t], partner.v[t]) else {
                                            continue 'next;
                                        };
                                        key[t] = x as i64;
                                    }
                                    if let Some(ids) = index.get(&key) {
                                        for &id in ids {
                                            if hits.contains(&id) {
                                                continue;
                                            }
                                            self.spend(D)?;
                                            self.e.log.comparisons += 1;
                                            if (0..D).all(|t| {
                                                run(net, channel, u[t], partner.v[t])
                                                    == Some(goals[id].0[t])
                                            }) {
                                                hits.push(id)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let features = [
                            f64::from(exact),
                            (hits.len() as f64).sqrt(),
                            ((2. * dot(&u, &target) - n) / power.max(1.)).tanh(),
                            1.,
                        ];
                        let score = value(&self.w, &features);
                        let mut p = Edge {
                            i,
                            j,
                            k,
                            v,
                            features,
                            score,
                            ready: false,
                        };
                        if self.arm == Arm::Keep
                            || score >= 0. && self.arm != Arm::Lazy
                            || u == target
                        {
                            if !self.complete(net, &mut p, &cells)? {
                                continue;
                            }
                            if p.v == y {
                                let root = h.intern(Node(k, a.id, b.id));
                                let mut done = base.clone();
                                done.root = Some(done.copy_root(&h, root));
                                h.root = Some(root);
                                // Audit only a wake that precedes a live consumer.
                                // Archived addresses may be reused, so use actual
                                // selection order rather than persistent graph IDs.
                                let mut consumed = std::collections::HashMap::new();
                                consumed.insert(a.id, cells.len());
                                consumed.insert(b.id, cells.len());
                                for (pos, child) in cells.iter().enumerate().skip(m).rev() {
                                    if consumed.contains_key(&child.id) {
                                        let Node(_, u, v) = h.nodes[child.id - h.width];
                                        consumed.entry(u).or_insert(pos);
                                        consumed.entry(v).or_insert(pos);
                                    }
                                }
                                for (x, id) in selected {
                                    let c = cells.iter().find(|c| c.id == id);
                                    let wake = c.is_some_and(|c| {
                                        c.awoke
                                            .or_else(|| (!c.live).then_some(cells.len()))
                                            .is_some_and(|at| {
                                                consumed.get(&id).is_some_and(|&end| end >= at)
                                            })
                                    });
                                    self.e.trials.push(Trial { id, x, wake });
                                }
                                self.e.workspace = Some(h);
                                return Some(done);
                            }
                            awake[i] = true;
                            awake[j] = true;
                        }
                        pool.push(p)
                    }
                }
            }
            self.spend(pool.len() * 2)?;
            let energy = dot(&residual, &residual);
            let mut best = f64::NEG_INFINITY;
            let mut index = None;
            for (idx, p) in pool.iter().enumerate() {
                let u: Vector = p.v[..D].try_into().unwrap();
                let proj = if energy < 1e-9 {
                    0.
                } else {
                    dot(&residual, &u).abs() / (energy * dot(&u, &u)).sqrt()
                };
                let scale = dot(&u, &u);
                let fit = 2. * dot(&residual, &u).abs() / (scale + energy + 1e-12);

                let s = p.score + proj + 3. * fit.powi(12);
                if s > best {
                    best = s;
                    index = Some(idx)
                }
            }
            let mut win = pool.swap_remove(index?);
            if !self.complete(net, &mut win, &cells)? {
                continue;
            }
            awake[win.i] = true;
            awake[win.j] = true;
            let now = cells.len();
            for (pos, (c, active)) in cells.iter_mut().zip(awake).enumerate() {
                if self.arm == Arm::Keep || self.arm == Arm::NoHiddenWake && pos < m {
                    continue;
                }
                if c.live && !active {
                    self.e.log.slept += 1
                }
                if !c.live && active {
                    self.e.log.wakes += 1;
                    c.awoke.get_or_insert(now);
                }
                c.live = active;
            }
            if matches!(self.arm, Arm::NoWake | Arm::NoHiddenWake) {
                pool.retain(|p| cells[p.i].live && cells[p.j].live)
            }
            let id = h.intern(Node(win.k, cells[win.i].id, cells[win.j].id));
            let delta: Vector = std::array::from_fn(|j| target[j] - win.v[j]);
            let loss = dot(&delta, &delta);
            if loss < error {
                residual = delta;
                error = loss
            }
            // Keep a matched losing alternative as an intervention control;
            // a subsequent selection can still use this exact node.
            if !pool.is_empty() {
                let alt = &pool[rng.next_u64() as usize % pool.len()];
                let other = h.intern(Node(alt.k, cells[alt.i].id, cells[alt.j].id));
                if !selected.iter().any(|p| p.1 == other) {
                    selected.push((alt.features, other));
                }
            }
            if !selected.iter().any(|p| p.1 == id) {
                selected.push((win.features, id));
            }
            self.e.log.chosen += 1;
            first = cells.len();
            cells.push(Address {
                id,
                v: win.v,
                live: true,
                awoke: None,
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn span_ignores_archived_edges_and_counts_distinct_consumers() {
        let mut g = Graph {
            width: 2,
            ..Graph::default()
        };
        let a = g.intern(Node(0, 0, 1));
        let _unused = g.intern(Node(3, a, 0));
        let b = g.intern(Node(1, a, 1));
        let c = g.intern(Node(2, a, a));
        let d = g.intern(Node(0, b, c));
        g.root = Some(g.intern(Node(1, d, 0)));
        assert_eq!(g.span(a), (3, 2));
    }
    #[test]
    fn indirect_effect_is_measured_at_output() {
        let mut weights = vec![0.; 32];
        weights[1] = 1.;
        weights[2] = 1.;
        weights[7] = 1.;
        let net = Reader {
            votes: vec![],
            route: [0, 1, 2, 3],
            weights,
        };
        let mut g = Graph {
            width: 2,
            ..Graph::default()
        };
        let a = g.intern(Node(0, 0, 1));
        let unused = g.intern(Node(0, 1, 1));
        let b = g.intern(Node(0, a, 0));
        let c = g.intern(Node(0, b, 1));
        g.root = Some(g.intern(Node(0, c, 0)));
        let x = [2., 3.];
        assert_eq!(g.predict(&net, &x), Some(12.));
        assert_eq!(g.muted(&net, &x, unused), Some(12.));
        assert_eq!(g.muted(&net, &x, a), Some(7.));
    }
}
