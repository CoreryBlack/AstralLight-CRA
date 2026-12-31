//! Online structural ranking over the shared neural reader. A learned circuit
//! can be called on rebound inputs and inlined by value into another circuit.
pub mod retain;
use super::*;
use std::collections::BTreeSet;
type Path = Vec<Gate>;
type Features = [f64; 12];
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    Full,
    Frozen,
    AtomicOnly,
    Forget,
}
#[derive(Default, Serialize)]
pub struct Cost {
    pub channel: usize,
    pub rank: usize,
    pub gradient: usize,
    pub commits: usize,
    pub revoked: usize,
    pub reused: usize,
    pub recalled: usize,
}
impl Cost {
    pub fn total(&self) -> usize {
        self.channel + self.rank + self.gradient
    }
}
#[derive(Default)]
struct Evidence {
    rows: Vec<Receipt>,
    rejected: BTreeSet<Path>,
    consistent: bool,
    credit: Option<Features>,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct State {
    pub circuit: Circuit,
    policy: Features,
}
impl State {
    // Six categorical gate addresses replace six triples. Unused gates stay -1.
    pub fn pack(&self, f: &Fold, model: &GeneralCraLm) -> Result<GeneralCraLm> {
        let mut m = self.circuit.pack(f, model)?;
        let mut v = f.prior.bank(&m);
        let o = 2 * m.config().width;
        let dst = &mut v[o + 6..o + 24];
        for i in 0..CELLS {
            let t = &dst[3 * i..3 * i + 3];
            dst[i] = if t[0] < 0. {
                -1.
            } else {
                t[0] + 4. * (t[1] + 8. * t[2])
            };
        }
        dst[CELLS..].copy_from_slice(&self.policy);
        f.prior.commit(&mut m, &v)?;
        Ok(m)
    }
    pub fn unpack(f: &Fold, model: &GeneralCraLm) -> Result<(Self, GeneralCraLm)> {
        f.prior.check(model)?;
        let mut m = model.clone();
        let mut v = f.prior.bank(&m);
        let o = 2 * m.config().width;
        let dst = &mut v[o + 6..o + 24];
        let policy: Features = dst[CELLS..].try_into().map_err(|_| invalid())?;
        if !policy.iter().all(|x| x.is_finite()) {
            return Err(invalid());
        }
        for i in (0..CELLS).rev() {
            let n = dst[i];
            if !(-1.0..256.0).contains(&n) || n.fract() != 0. {
                return Err(invalid());
            }
            let k = n as usize;
            let t = if n < 0. {
                [-1.; 3]
            } else {
                [(k % 4) as f64, (k / 4 % 8) as f64, (k / 32) as f64]
            };
            dst[i * 3..i * 3 + 3].copy_from_slice(&t);
        }
        f.prior.commit(&mut m, &v)?;
        let (circuit, old) = Circuit::unpack(f, &m)?;
        Ok((Self { circuit, policy }, old))
    }
}
fn coverage(path: &[Gate]) -> usize {
    let mut seen = [false; 3];
    for g in path {
        for i in [g.left, g.right] {
            if i < 3 {
                seen[i] = true
            }
        }
    }
    seen.into_iter().filter(|&b| b).count()
}
fn features(path: &[Gate]) -> Features {
    let mut x = [0.; 12];
    x[path[0].channel] = 1.;
    x[4 + path.last().unwrap().channel] = 1.;
    x[7 + coverage(path)] = 1.;
    x[11] = path.len() as f64 - 1.;
    x
}
fn dot(a: Features, b: Features) -> f64 {
    a.into_iter().zip(b).map(|(u, v)| u * v).sum()
}

// Substitute one input of a previously verified function. The remaining
// ports keep distinct identities. Internal references shift by one.
fn graft(parent: &[Gate], head: Gate, slot: usize, perm: [usize; 3]) -> Path {
    let bind = |i: usize| {
        if i >= 3 {
            i + 1
        } else if i == slot {
            3
        } else {
            perm[i]
        }
    };
    let mut v = vec![head];
    v.extend(parent.iter().map(|g| Gate {
        channel: g.channel,
        left: bind(g.left),
        right: bind(g.right),
    }));
    v
}
pub struct Agent {
    pub state: State,
    pub cost: Cost,
    memory: [Evidence; ROOTS],
    mode: Mode,
    rng: SplitMix64,
    cap: usize,
    recall: Vec<Path>,
}
impl Agent {
    pub fn new(seed: u64, mode: Mode, cap: usize) -> Self {
        Self {
            state: State {
                circuit: Circuit::new(),
                policy: [0.; 12],
            },
            cost: Cost::default(),
            memory: Default::default(),
            mode,
            rng: SplitMix64::new(seed),
            cap,
            recall: vec![],
        }
    }
    /// Transfer ranking only to a new environment, without its routes or evidence.
    pub fn inherit_policy(&mut self, prior: &State) {
        self.state.policy = prior.policy;
    }
    fn room(&self, n: usize) -> bool {
        n <= self.cap - self.cost.total()
    }
    fn proposals(&self, cue: usize) -> BTreeSet<Path> {
        let c = &self.state.circuit;
        let free = CELLS - c.lengths().iter().sum::<usize>() + c.paths[cue].len();
        let mut out = BTreeSet::new();
        for channel in 0..CHANNELS {
            for left in 0..3 {
                for right in 0..3 {
                    let head = Gate {
                        channel,
                        left,
                        right,
                    };
                    out.insert(vec![head]);
                    for (k, p) in c.paths.iter().enumerate() {
                        if k == cue
                            || !self.memory[k].consistent
                            || self.memory[k].rows.len() < 2
                            || p.len() >= free
                            || (self.mode == Mode::AtomicOnly && p.len() > 1)
                        {
                            continue;
                        }
                        for slot in [p[0].left, p[0].right] {
                            for a in 0..3 {
                                for b in 0..3 {
                                    if a != b {
                                        out.insert(graft(p, head, slot, [a, b, 3 - a - b]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        out.retain(|p| !self.memory[cue].rejected.contains(p));
        out
    }
    // Pairwise logistic preference between a successful edit and the
    // centroid of edits it beat. Undo credit on later disconfirmation.
    fn update(&mut self, delta: Features, reverse: bool) {
        let gain = if reverse {
            -1.
        } else {
            1. / (1. + dot(self.state.policy, delta).exp())
        };
        let applied = delta.map(|x| gain * x);
        for (w, d) in self.state.policy.iter_mut().zip(applied) {
            *w += d
        }
        self.cost.gradient += 3;
    }
    pub fn observe(&mut self, net: &Reader, cue: usize, r: Receipt) -> Result<Option<Point>> {
        if cue >= ROOTS || !valid(r.observed) || !r.input.iter().copied().all(valid) {
            return Err(invalid());
        }
        let old = &self.state.circuit.paths[cue];
        if !self.room(old.len()) {
            return Ok(None);
        }
        self.cost.channel += old.len();
        let pred = net.propagate(old, r.input);
        let h = &mut self.memory[cue];
        h.rows.push(r);
        if self.mode == Mode::Forget {
            h.rejected.clear()
        }
        if matches_output(pred, r.observed) && (h.consistent || h.rows.len() == 1) {
            h.consistent = true;
            return Ok(pred);
        }
        if !matches_output(pred, r.observed) {
            h.rejected.insert(old.clone());
        }
        if h.consistent {
            self.cost.revoked += 1
        }
        h.consistent = false;
        if let Some(delta) = h.credit.take() {
            if self.room(3) {
                self.update(delta, true)
            }
        }
        // Recheck an inherited function under a different binding before growing
        // the graph. Its previous task identity never counts as evidence.
        if !self.recall.is_empty() {
            let c = &self.state.circuit;
            let free = CELLS - c.lengths().iter().sum::<usize>() + c.paths[cue].len();
            'reuse: for path in &self.recall {
                if path.len() > free || self.memory[cue].rejected.contains(path) {
                    continue;
                }
                for row in self.memory[cue].rows.iter().rev() {
                    if !self.room(path.len()) {
                        return Ok(pred);
                    }
                    self.cost.channel += path.len();
                    if !matches_output(net.propagate(path, row.input), row.observed) {
                        self.memory[cue].rejected.insert(path.clone());
                        continue 'reuse;
                    }
                }
                self.state.circuit.paths[cue] = path.clone();
                self.memory[cue].consistent = true;
                self.cost.commits += 1;
                self.cost.recalled += 1;
                return Ok(pred);
            }
        }
        // The score depends only on two channel ids, input coverage and depth.
        // Never cache across updates to the policy.
        let mut scores = [None; CHANNELS * CHANNELS * 3 * CELLS];
        let mut queue = vec![];
        for path in self.proposals(cue) {
            let s = if self.mode == Mode::Frozen {
                0.
            } else {
                let key = path[0].channel
                    + CHANNELS
                        * (path.last().unwrap().channel
                            + CHANNELS * (coverage(&path) - 1 + 3 * (path.len() - 1)));
                if let Some(v) = scores[key] {
                    v
                } else {
                    if !self.room(1) {
                        break;
                    }
                    self.cost.rank += 1;
                    let v = dot(self.state.policy, features(&path));
                    scores[key] = Some(v);
                    v
                }
            };
            queue.push((s, self.rng.next_u64(), path));
        }
        queue.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut sum = [0.; 12];
        let mut n = 0.;
        'search: for (_, _, path) in queue {
            for e in self.memory[cue].rows.iter().rev() {
                if !self.room(path.len()) {
                    break 'search;
                }
                self.cost.channel += path.len();
                if !matches_output(net.propagate(&path, e.input), e.observed) {
                    for (v, x) in sum.iter_mut().zip(features(&path)) {
                        *v += x
                    }
                    n += 1.;
                    self.memory[cue].rejected.insert(path);
                    continue 'search;
                }
            }
            if n > 0. && self.mode != Mode::Frozen && self.room(3) {
                let x = features(&path);
                let delta = std::array::from_fn(|i| x[i] - sum[i] / n);
                let before = self.state.policy;
                self.update(delta, false);
                self.memory[cue].credit =
                    Some(std::array::from_fn(|i| self.state.policy[i] - before[i]));
            }
            self.cost.commits += 1;
            self.cost.reused += usize::from(path.len() > 2);
            self.memory[cue].consistent = true;
            self.state.circuit.paths[cue] = path;
            break;
        }
        Ok(pred)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inlining_preserves_shared_sources_and_intermediates() {
        let head = Gate {
            channel: 0,
            left: 1,
            right: 0,
        };
        let p = [
            Gate {
                channel: 3,
                left: 0,
                right: 2,
            },
            Gate {
                channel: 1,
                left: 3,
                right: 0,
            },
        ];
        let q = graft(&p, head, 0, [2, 1, 0]);
        assert_eq!((q[1].left, q[1].right, q[2].left, q[2].right), (3, 0, 4, 3));
        assert_eq!(coverage(&q), 2);
    }
    #[test]
    fn retract_only_the_disproved_edits_credit() {
        let mut a = Agent::new(1, Mode::Full, 6);
        a.update([1.; 12], false);
        let credit = a.state.policy;
        a.update([0.; 12], false);
        assert_eq!(a.cost.total(), 6);
        assert!(!a.room(1));
        let mut b = Agent::new(2, Mode::Full, 10);
        b.inherit_policy(&a.state);
        b.state.policy[3] += 0.25;
        b.update(credit, true);
        assert_eq!(b.state.policy[3], 0.25);
        assert_eq!(b.state.policy[0], 0.);
    }
}
