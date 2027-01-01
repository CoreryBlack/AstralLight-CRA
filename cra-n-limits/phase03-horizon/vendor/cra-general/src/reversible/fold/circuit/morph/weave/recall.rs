//! Cost-bounded incremental search. Sleeping addresses retain their signal
//! but lose full expansion rights until another proposal makes use of them.
use super::*;
const PRE: usize = 8;
const OBS: usize = 16;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arm {
    Adaptive,
    Keep,
    NoWake,
    Direct,
}
#[derive(Default, Serialize, Debug)]
pub struct Ledger {
    pub calls: usize,
    pub ranked: usize,
    pub previews: usize,
    pub rounds: usize,
    pub sleeps: usize,
    pub wakes: usize,
    pub used: usize,
    pub late: usize,
    pub recalled: usize,
    pub weak_wake: usize,
    pub probe: Option<usize>,
    pub shared: usize,
    pub exhausted: bool,
}
pub(super) struct Policy {
    arm: Arm,
    w: [f64; 4],
    limit: usize,
    metered: bool,
    log: Ledger,
}
impl Morph {
    pub fn recall(
        &self,
        net: &Reader,
        g: &mut Graph,
        rng: &mut SplitMix64,
        x: &[f64],
        out: f64,
        mut act: impl FnMut(&[f64]) -> f64,
        arm: Arm,
        limit: usize,
        metered: bool,
    ) -> Result<(Report, Ledger)> {
        let mut base = self.clone();
        base.w[2..].fill(0.);
        let policy = Policy {
            arm,
            w: self.w[2..].try_into().unwrap(),
            limit,
            metered,
            log: Ledger::default(),
        };
        let mut search = Search {
            mode: Mode::Learned,
            w: [0.; 4],
            trace: Trace::default(),
            recall: Some(policy),
            relay: None,
            plastic: None,
        };
        let report = base.measure(net, g, rng, x, out, &mut act, Some(&mut search))?;
        let mut log = search.recall.unwrap().log;
        if !report.accepted {
            log.used = 0;
            log.late = 0;
            log.recalled = 0;
            log.shared = 0;
            log.weak_wake = 0;
            log.probe = None;
        }
        Ok((report, log))
    }
}
struct TraceCell {
    id: usize,
    v: Signal,
    awake: bool,
    woken: Option<usize>,
    parents: Option<[usize; 2]>,
    weak: bool,
}
struct Pending {
    i: usize,
    j: usize,
    k: usize,
    preview: [f64; PRE],
    norm: f64,
    fit: f64,
    affinity: [f64; 8],
}
struct OptionNode {
    i: usize,
    j: usize,
    k: usize,
    v: Signal,
    norm: f64,
    prior: f64,
    affinity: [f64; 8],
}
fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
struct Goals {
    target: Signal,
    changes: Vec<[f64; OBS]>,
}
fn gain(a: &[f64; 8], baseline: &[f64; 8]) -> f64 {
    a.iter()
        .zip(baseline)
        .map(|(x, b)| x - b)
        .fold(0., f64::max)
}
impl Goals {
    // Match an activation to either the outcome or the observed effect of
    // changing one port. The learner has no access to a reference subgraph.
    fn features(&self, v: &[f64], progress: &[f64; 8]) -> ([f64; 2], [f64; 8]) {
        let y = &self.target[..v.len()];
        let norm = inner(v, v);
        let power = inner(y, y);
        let error = (norm + power - 2. * inner(v, y)) / (power + 1e-12);
        let n = v.len().min(OBS);
        let u = &v[..n];
        let u2 = inner(u, u);
        let mut affinity = [0.; 8];
        for (slot, d) in affinity.iter_mut().zip(&self.changes) {
            let d = &d[..n];
            let d2 = inner(d, d);
            *slot = (2. * inner(u, d) / (d2 + u2 + 1e-12)).max(0.).powi(4);
        }
        ([1. / (1. + error), gain(&affinity, progress)], affinity)
    }
}
impl Policy {
    fn spent(&self) -> usize {
        self.log.calls
            + if self.metered {
                2 * self.log.previews + 8 * self.log.ranked
            } else {
                0
            }
    }

    fn rank(&self, f: [f64; 2], projection: f64) -> f64 {
        self.w[0] * projection
            + self.w[1] * f[0]
            + if self.arm == Arm::Direct {
                0.
            } else {
                self.w[2] * f[1]
            }
    }
    fn finish(
        &mut self,
        base: &Graph,
        h: &Graph,
        cells: &[TraceCell],
        root: usize,
        i: usize,
        j: usize,
    ) -> Graph {
        let mut probe = None;
        let mut downstream = vec![0; cells.len()];
        downstream[i] = cells.len();
        downstream[j] = cells.len();
        let mut counts = vec![0; cells.len()];
        counts[i] += 1;
        if i != j {
            counts[j] += 1;
        }
        for (pos, c) in cells.iter().enumerate().rev() {
            if counts[pos] == 0 {
                continue;
            }
            if let Some([a, b]) = c.parents {
                self.log.used += 1;
                self.log.late += usize::from(c.weak);
                if c.woken.is_some_and(|when| when <= downstream[pos]) {
                    self.log.recalled += 1;
                    if c.weak {
                        self.log.weak_wake += 1;
                        probe = Some(c.id);
                    }
                }
                downstream[a] = downstream[a].max(pos);
                downstream[b] = downstream[b].max(pos);
                self.log.shared += usize::from(counts[pos] > 1);
                counts[a] += 1;
                if b != a {
                    counts[b] += 1;
                }
            }
        }
        let mut done = base.clone();
        done.root = Some(done.copy_root(h, root));
        if let Some(id) = probe {
            self.log.probe = Some(done.copy_root(h, id));
        }
        done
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
        let mut h = base.clone();
        let mut cells: Vec<_> = axes
            .iter()
            .map(|a| TraceCell {
                id: a.id,
                v: [0.; S],
                awake: true,
                woken: None,
                parents: None,
                weak: false,
            })
            .collect();
        let mut goals = Goals {
            target: [0.; S],
            changes: vec![[0.; OBS]; axes.len()],
        };
        for t in 0..S {
            let mut q: Vec<_> = (0..base.width)
                .map(|_| (rng.next_u64() % 5) as f64 - 2.)
                .collect();
            goals.target[t] = act(&q);
            r.calls += 1;
            for (j, c) in cells.iter_mut().enumerate() {
                c.v[t] = q[c.id];
                if t < OBS {
                    q[c.id] += 1.;
                    goals.changes[j][t] = act(&q) - goals.target[t];
                    q[c.id] -= 1.;
                    r.calls += 1;
                }
            }
        }
        // Measure novelty relative to what the raw observations already
        // span. A linear response inside that span needs no new coordinate.
        let mut span: Vec<[f64; OBS]> = vec![];
        for cell in &cells {
            let mut u: [f64; OBS] = cell.v[..OBS].try_into().unwrap();
            for a in &span {
                let scale = inner(&u, a) / inner(a, a);
                for (x, y) in u.iter_mut().zip(a) {
                    *x -= scale * y
                }
            }
            if inner(&u, &u) > 1e-10 {
                span.push(u)
            }
        }
        goals.changes.retain(|response| {
            let mut u = *response;
            for a in &span {
                let scale = inner(&u, a) / inner(a, a);
                for (x, y) in u.iter_mut().zip(a) {
                    *x -= scale * y
                }
            }
            inner(&u, &u) > 1e-10
        });
        let mut progress = [0f64; 8];
        for c in &cells {
            let (_, affinity) = goals.features(&c.v, &progress);
            for (v, a) in progress.iter_mut().zip(affinity) {
                *v = v.max(a)
            }
        }
        let mut residual = goals.target;
        let mut basis: Vec<Signal> = vec![];
        let mut pool = vec![];
        let mut start = 0;
        let mut pending = Vec::<Pending>::new();
        for _ in 0..32 {
            self.log.rounds += 1;
            let energy = dot(&residual, &residual);
            let mut touched = vec![false; cells.len()];
            let mut previews = vec![];
            for (i, a) in cells.iter().enumerate() {
                if self.arm == Arm::NoWake && !a.awake {
                    continue;
                }
                for (j, b) in cells.iter().enumerate() {
                    if i.max(j) < start || self.arm == Arm::NoWake && !b.awake {
                        continue;
                    }
                    'channel: for k in 0..4 {
                        let mut v = [0.; S];
                        for t in 0..PRE {
                            if self.spent() >= self.limit {
                                self.log.exhausted = true;
                                return None;
                            }
                            self.log.calls += 1;
                            let Some(value) = run(net, k, a.v[t], b.v[t]) else {
                                continue 'channel;
                            };
                            v[t] = value;
                        }
                        let u = &v[..PRE];
                        let (f, affinity) = goals.features(u, &progress);
                        pending.push(Pending {
                            i,
                            j,
                            k,
                            preview: u.try_into().unwrap(),
                            norm: inner(u, u),
                            fit: f[0],
                            affinity,
                        });
                    }
                }
            }
            // All previews are paid for once. A weak edge keeps its partial
            // signal until the residual or feature coverage changes.
            if self.metered && self.spent() + 2 * pending.len() > self.limit {
                self.log.exhausted = true;
                return None;
            }
            self.log.previews += pending.len();
            let z = &residual[..PRE];
            let power = inner(z, z);
            for (pos, p) in pending.iter().enumerate() {
                let projection = inner(&p.preview, z).abs() / (power * p.norm + 1e-12).sqrt();
                let score = self.rank([p.fit, gain(&p.affinity, &progress)], projection);
                previews.push((score, pos));
            }
            previews.sort_by(|a, b| b.0.total_cmp(&a.0));
            // A learned price per unit of available channel work. With more
            // resources admit lower-ranked alternatives before the next step.
            let threshold = previews.first()?.0 - self.w[3].abs() * self.limit as f64 / 65536.;
            let mut promoted = vec![false; pending.len()];
            'candidate: for (score, pos) in previews {
                if self.arm != Arm::Keep && score < threshold {
                    break;
                }
                promoted[pos] = true;
                let Pending {
                    i, j, k, preview, ..
                } = pending[pos];
                let mut v = [0.; S];
                v[..PRE].copy_from_slice(&preview);
                for t in PRE..S {
                    if self.spent() >= self.limit {
                        self.log.exhausted = true;
                        return None;
                    }
                    self.log.calls += 1;
                    let Some(value) = run(net, k, cells[i].v[t], cells[j].v[t]) else {
                        continue 'candidate;
                    };
                    v[t] = value;
                }
                if cells.iter().any(|c| c.v == v) || pool.iter().any(|p: &OptionNode| p.v == v) {
                    continue;
                }
                let norm = dot(&v, &v);
                if norm == 0. {
                    continue;
                }
                for m in [i, j] {
                    if !cells[m].awake && !touched[m] {
                        let now = cells.len();
                        cells[m].woken.get_or_insert(now);
                        self.log.wakes += 1
                    }
                    touched[m] = true
                }
                if goals.target == v {
                    let root = h.intern(Node(k, cells[i].id, cells[j].id));
                    return Some(self.finish(base, &h, &cells, root, i, j));
                }
                let (features, affinity) = goals.features(&v, &progress);
                let prior = self.w[1] * features[0];
                pool.push(OptionNode {
                    i,
                    j,
                    k,
                    v,
                    norm,
                    prior,
                    affinity,
                });
            }
            let mut flags = promoted.into_iter();
            pending.retain(|_| !flags.next().unwrap());
            let mut best = f64::NEG_INFINITY;
            let mut index = None;
            for (idx, p) in pool.iter().enumerate() {
                if self.metered && self.spent() + 8 > self.limit {
                    self.log.exhausted = true;
                    return None;
                }
                self.log.ranked += 1;
                let projection = if energy < 1e-10 {
                    0.
                } else {
                    dot(&p.v, &residual).abs() / (energy * p.norm).sqrt()
                };
                let score = p.prior + self.rank([0., gain(&p.affinity, &progress)], projection);
                if score > best {
                    best = score;
                    index = Some(idx)
                }
            }
            let win = pool.swap_remove(index?);
            for (v, a) in progress.iter_mut().zip(win.affinity) {
                *v = v.max(a)
            }
            for m in [win.i, win.j] {
                if !cells[m].awake && !touched[m] {
                    let now = cells.len();
                    cells[m].woken.get_or_insert(now);
                    self.log.wakes += 1
                }
                touched[m] = true
            }
            for (m, c) in cells.iter_mut().enumerate() {
                if self.arm == Arm::Keep {
                    continue;
                }
                if c.awake && !touched[m] {
                    self.log.sleeps += 1
                }
                c.awake = touched[m]
            }
            if self.arm == Arm::NoWake {
                pending.retain(|p| cells[p.i].awake && cells[p.j].awake);
                pool.retain(|p| cells[p.i].awake && cells[p.j].awake)
            }
            let id = h.intern(Node(win.k, cells[win.i].id, cells[win.j].id));
            let mut direction = win.v;
            for u in &basis {
                remove(&mut direction, u)
            }
            if dot(&direction, &direction) > 1e-10 {
                remove(&mut residual, &direction);
                basis.push(direction)
            }
            start = cells.len();
            cells.push(TraceCell {
                id,
                v: win.v,
                awake: true,
                woken: None,
                parents: Some([win.i, win.j]),
                weak: 2. * dot(&win.v, &goals.target) <= win.norm,
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_new_response_fit_counts() {
        assert_eq!(gain(&[0.5; 8], &[0.75; 8]), 0.);
        assert_eq!(gain(&[0.75; 8], &[0.5; 8]), 0.25);
    }
    #[test]
    fn delayed_credit_requires_a_live_consumer_after_wake() {
        let base = Graph {
            width: 3,
            ..Graph::default()
        };
        let mut h = base.clone();
        let id = h.intern(Node(2, 0, 1));
        let b = h.intern(Node(0, id, 2));
        let spare = h.intern(Node(1, 0, 2));
        let root = h.intern(Node(2, b, 2));
        let cell = |id, parents, woken| TraceCell {
            id,
            v: [0.; S],
            awake: true,
            woken,
            parents,
            weak: true,
        };
        let mut cells = vec![
            cell(0, None, None),
            cell(1, None, None),
            cell(2, None, None),
            cell(id, Some([0, 1]), Some(5)),
            cell(b, Some([3, 2]), None),
            cell(spare, Some([0, 2]), Some(6)),
        ];
        let mut p = Policy {
            arm: Arm::Adaptive,
            w: [0.; 4],
            limit: 10,
            metered: false,
            log: Ledger::default(),
        };
        let done = p.finish(&base, &h, &cells, root, 4, 2);
        assert_eq!(done.nodes.len(), 3);
        assert_eq!((p.log.used, p.log.weak_wake, p.log.probe), (2, 0, None));
        p.log = Ledger::default();
        cells[3].woken = Some(4);
        p.finish(&base, &h, &cells, root, 4, 2);
        assert_eq!((p.log.used, p.log.weak_wake, p.log.probe), (2, 1, Some(id)));
    }
}
