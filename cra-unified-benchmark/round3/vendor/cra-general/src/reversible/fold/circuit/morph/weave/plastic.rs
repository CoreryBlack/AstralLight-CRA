//! Evolve observation and proposal operators over the same opaque channels as
//! forward inference. Signatures are conjectures, never committed as answers.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
const MAX: usize = 12;
type Sig = [f64; MAX];
type Key = [u64; MAX];
fn key(v: Sig) -> Key {
    v.map(|x| if x == 0. { 0 } else { x.to_bits() })
}
#[derive(Debug, Default, Clone, Serialize)]
pub struct Log {
    pub work: usize,
    pub queries: usize,
    pub axes: usize,
    pub signals: usize,
    pub bridges: usize,
    pub tests: usize,
    pub candidates: usize,
    pub exhausted: bool,
    pub fallback: bool,
}
pub(super) struct Policy {
    code: [usize; 6],
    limit: usize,
    extend: bool,
    legacy: Option<[f64; 4]>,
    log: Log,
}
impl Morph {
    pub fn plastic(
        &self,
        net: &Reader,
        g: &mut Graph,
        rng: &mut SplitMix64,
        x: &[f64],
        out: f64,
        mut act: impl FnMut(&[f64]) -> f64,
        limit: usize,
    ) -> Result<(Report, Log)> {
        let mut base = self.clone();
        base.w[2..].fill(0.);
        let genes = &self.old.w[8..14];
        if !matches!(self.old.w[15], 0. | 1.)
            || !matches!(self.old.w[14], 0. | 1.)
            || genes
                .iter()
                .zip([4., 4., 3., MAX as f64, 3., 4.])
                .any(|(&v, b)| !(0.0..b).contains(&v) || v.fract() != 0.)
        {
            return Err(invalid());
        }
        let mut search = Search {
            mode: Mode::Learned,
            w: [0.; 4],
            trace: Trace::default(),
            recall: None,
            relay: None,
            plastic: Some(Policy {
                code: std::array::from_fn(|i| genes[i] as usize),
                limit,
                extend: self.old.w[15] == 1.,
                legacy: (self.old.w[14] == 1.).then(|| self.old.w[4..8].try_into().unwrap()),
                log: Log::default(),
            }),
        };
        let r = base.measure(net, g, rng, x, out, &mut act, Some(&mut search))?;
        Ok((r, search.plastic.unwrap().log))
    }
}
impl Graph {
    pub fn max_consumers(&self) -> usize {
        let mut uses = vec![0; self.width + self.nodes.len()];
        let Some(root) = self.root else { return 0 };
        for (j, &Node(_, a, b)) in self.nodes.iter().enumerate().rev() {
            let id = self.width + j;
            if id == root || uses[id] > 0 {
                uses[a] += 1;
                if a != b {
                    uses[b] += 1
                }
            }
        }
        uses[self.width..].iter().copied().max().unwrap_or(0)
    }
}
impl Policy {
    fn pay(&mut self, n: usize) -> Option<()> {
        if n > self.limit - self.log.work {
            self.log.exhausted = true;
            return None;
        }
        self.log.work += n;
        Some(())
    }
    fn combine(&mut self, net: &Reader, k: usize, a: Sig, b: Sig) -> Option<Option<Sig>> {
        let d = self.code[3] + 1;
        self.pay(d + 1)?;
        let mut v = [0.; MAX];
        for t in 0..d {
            let Some(x) = run(net, k, a[t], b[t]).filter(|x| x.is_finite()) else {
                return Some(None);
            };
            v[t] = x;
        }
        Some(Some(v))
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
        let result = self.propose(net, base, axes, rng, act, r);
        if result.is_some() || self.log.exhausted {
            return result;
        }
        let weights = self.legacy?;
        self.log.fallback = true;
        let mut alt = relay::Policy::remaining(weights, self.limit - self.log.work);
        let g = alt.search(net, base, axes, rng, act, r);
        let log = alt.into_log();
        self.log.work += log.work;
        self.log.queries += log.queries;
        self.log.exhausted |= log.exhausted;
        g
    }
    fn propose(
        &mut self,
        net: &Reader,
        base: &Graph,
        axes: &[Axis],
        rng: &mut SplitMix64,
        act: &mut impl FnMut(&[f64]) -> f64,
        r: &mut Report,
    ) -> Option<Graph> {
        let [sense, _, flip, last, distribution, _] = self.code;
        let d = last + 1;
        let mut raw = vec![[0.; MAX]; axes.len()];
        let mut xs = vec![];
        for t in 0..d {
            let x: Vec<_> = (0..base.width)
                .map(|_| {
                    let span = [4, 2, 8][distribution];
                    let z = (rng.next_u64() % (span * 2)) as i32 - span as i32;
                    if z >= 0 { (z + 1) as f64 } else { z as f64 }
                })
                .collect();
            for (a, v) in axes.iter().zip(&mut raw) {
                v[t] = x[a.id]
            }
            xs.push(x)
        }
        let observe = |s: &mut Self, changes: &[(usize, f64)]| -> Option<Sig> {
            s.pay(d)?;
            let mut v = [0.; MAX];
            for (t, x) in xs.iter().enumerate() {
                let mut q = x.clone();
                for &(j, step) in changes {
                    if step == 0. {
                        q[axes[j].id] = 0.
                    } else {
                        q[axes[j].id] += step
                    }
                }
                v[t] = act(&q);
                r.calls += 1;
                s.log.queries += 1;
            }
            Some(v)
        };
        let mut observe = observe;
        let y = observe(self, &[])?;
        let mut blank = vec![];
        let mut stable = vec![];
        let mut singles = vec![];
        for j in 0..axes.len() {
            let v = observe(self, &[(j, 0.)])?;
            blank.push(v);
            if let Some(u) = self.combine(net, sense, y, v)? {
                blank.push(u)
            }
            let p = observe(self, &[(j, 1.)])?;
            let q = observe(self, &[(j, 2.)])?;
            if let (Some(u), Some(v)) = (
                self.combine(net, sense, p, y)?,
                self.combine(net, sense, q, p)?,
            ) {
                if u == v {
                    stable.push(j);
                    singles.push(p)
                }
            }
        }
        self.log.axes = stable.len();
        let mut grid = vec![y];
        for (j, &axis) in stable.iter().enumerate() {
            for mask in 0..1usize << j {
                let z = if mask == 0 {
                    singles[j]
                } else {
                    let mut changes = vec![(axis, 1.)];
                    for (i, &id) in stable[..j].iter().enumerate() {
                        if mask & (1 << i) != 0 {
                            changes.push((id, 1.))
                        }
                    }
                    observe(self, &changes)?
                };
                grid.push(z)
            }
        }
        for j in 0..stable.len() {
            for mask in 0..grid.len() {
                if mask & (1 << j) != 0 {
                    grid[mask] = self.combine(net, sense, grid[mask], grid[mask ^ (1 << j)])??
                }
            }
        }
        let responses: Vec<_> = grid.into_iter().chain(blank).collect();
        if flip == 2 {
            if let Some(g) = self.assemble(net, base, axes, &raw, y, &responses, false) {
                return Some(g);
            }
            if self.log.exhausted {
                return None;
            }
        }
        self.assemble(net, base, axes, &raw, y, &responses, flip != 0)
    }
    fn replay(
        &mut self,
        net: &Reader,
        h: &mut Graph,
        (a, u): (usize, Sig),
        (b, v): (usize, Sig),
        target: Sig,
    ) -> Option<Option<usize>> {
        for k in 0..4 {
            for (i, j, x, y) in [(a, b, u, v), (b, a, v, u)] {
                if self.combine(net, k, x, y)? == Some(target) {
                    return Some(Some(h.intern(Node(k, i, j))));
                }
            }
        }
        Some(None)
    }
    fn assemble(
        &mut self,
        net: &Reader,
        base: &Graph,
        axes: &[Axis],
        raw: &[Sig],
        y: Sig,
        responses: &[Sig],
        signed: bool,
    ) -> Option<Graph> {
        let [_, compose, _, last, _, minimum] = self.code;
        let d = last + 1;
        let mut goals = BTreeMap::new();
        for &v in responses {
            if v[..d].iter().all(|x| *x == v[0]) {
                continue;
            }
            goals.insert(key(v), v);
            if signed {
                let neg = v.map(|x| -x);
                goals.insert(key(neg), neg);
            }
        }
        self.log.signals += goals.len();
        // Distinct observations converging on the same latent signal.
        let mut links = BTreeMap::<Key, (Sig, BTreeSet<usize>)>::new();
        for &v in goals.values() {
            for (j, &x) in raw.iter().enumerate() {
                if let Some(z) = self.combine(net, compose, v, x)? {
                    links
                        .entry(key(z))
                        .or_insert_with(|| (z, BTreeSet::new()))
                        .1
                        .insert(j);
                }
            }
        }
        let mut wanted: BTreeSet<Key> = goals.keys().copied().collect();
        wanted.insert(key(y));
        // Keep a probe index, not a second population of trainable units.
        let mut h = base.clone();
        let mut pool: Vec<_> = axes
            .iter()
            .zip(raw.iter().copied())
            .map(|(a, v)| (a.id, v))
            .collect();
        let mut seen: BTreeSet<_> = pool.iter().map(|p| key(p.1)).collect();
        let mut bank: BTreeMap<_, _> = pool.iter().map(|&(id, v)| (key(v), (id, v))).collect();
        for &(a, u) in &pool {
            for &(b, v) in &pool {
                for k in 0..4 {
                    if let Some(z) = self.combine(net, k, u, v)? {
                        bank.entry(key(z))
                            .or_insert_with(|| (h.intern(Node(k, a, b)), z));
                    }
                }
            }
        }
        // Only retain a reconstructed bridge if forward execution agrees.
        // No table of inverse operations or channel identities.
        let mut targets = links
            .into_iter()
            .filter(|(id, (v, src))| {
                src.len() > minimum && !seen.contains(id) && !v[..d].iter().all(|x| *x == v[0])
            })
            .collect::<Vec<_>>();
        targets.sort_by_key(|(_, (_, src))| std::cmp::Reverse(src.len()));
        for (id, (v, _)) in targets {
            let mut found = bank.get(&id).copied();
            if found.is_none() {
                'lookup: for &(a, u) in bank.values() {
                    for k in 0..4 {
                        for (x, z) in [(v, u), (u, v)] {
                            let Some(q) = self.combine(net, k, x, z)? else {
                                continue;
                            };
                            let Some(&(b, w)) = bank.get(&key(q)) else {
                                continue;
                            };
                            if let Some(node) = self.replay(net, &mut h, (a, u), (b, w), v)? {
                                found = Some((node, v));
                                break 'lookup;
                            }
                        }
                    }
                }
            }
            if found.is_none() && self.extend && pool.len() == axes.len() {
                // Re-open an unresolved address, testing a further composition.
                // An inverse probe is only a hint. Both edges must replay forward.
                'outer: for &(a, u) in &pool {
                    for k in 0..4 {
                        for (x, z) in [(v, u), (u, v)] {
                            let Some(mid) = self.combine(net, k, x, z)? else {
                                continue;
                            };
                            for &(b, w) in &pool {
                                for j in 0..4 {
                                    for (x, z) in [(mid, w), (w, mid)] {
                                        let Some(q) = self.combine(net, j, x, z)? else {
                                            continue;
                                        };
                                        let Some(&(c, t)) = bank.get(&key(q)) else {
                                            continue;
                                        };
                                        let Some(node) =
                                            self.replay(net, &mut h, (b, w), (c, t), mid)?
                                        else {
                                            continue;
                                        };
                                        if let Some(root) =
                                            self.replay(net, &mut h, (a, u), (node, mid), v)?
                                        {
                                            found = Some((root, v));
                                            break 'outer;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(pair) = found {
                self.log.bridges += 1;
                seen.insert(id);
                pool.push(pair);
            }
        }
        for &pair in bank.values() {
            if wanted.contains(&key(pair.1)) && seen.insert(key(pair.1)) {
                pool.push(pair)
            }
        }
        // Any root must still be checked against actual feedback.
        if let Some(&(node, _)) = pool.iter().find(|(_, z)| *z == y) {
            self.log.tests += 1;
            let mut done = base.clone();
            done.root = Some(done.copy_root(&h, node));
            return Some(done);
        }
        for &(_, x) in &pool[..axes.len()] {
            for k in 0..4 {
                for (a, b) in [(y, x), (x, y)] {
                    if let Some(z) = self.combine(net, k, a, b)? {
                        wanted.insert(key(z));
                    }
                }
            }
        }
        let mut first = axes.len();
        while first < pool.len() {
            let end = pool.len();
            for i in 0..end {
                for j in 0..end {
                    if i.max(j) < first {
                        continue;
                    }
                    for k in 0..4 {
                        let Some(z) = self.combine(net, k, pool[i].1, pool[j].1)? else {
                            continue;
                        };
                        let id = key(z);
                        if !wanted.contains(&id) || !seen.insert(id) {
                            continue;
                        }
                        let node = h.intern(Node(k, pool[i].0, pool[j].0));
                        self.log.candidates += 1;
                        if z == y {
                            self.log.tests += 1;
                            let mut done = base.clone();
                            done.root = Some(done.copy_root(&h, node));
                            return Some(done);
                        }
                        pool.push((node, z))
                    }
                }
            }
            first = end
        }
        None
    }
}

// A candidate is always evaluated on a private copy. Only the winner's eight
// reused coordinates survive. The environment supplies failures and cost.
impl Morph {
    pub fn evolve_generator<E>(
        &mut self,
        random: &mut SplitMix64,
        mut evaluate: impl FnMut(&Self, usize, u64) -> std::result::Result<(usize, usize), E>,
    ) -> std::result::Result<(), E> {
        let mut code = [0usize; 8];
        for epoch in 0..8 {
            let mut trials = vec![code];
            if epoch == 0 {
                for i in 0..4 {
                    for j in 0..4 {
                        trials.push([
                            i,
                            j,
                            random.next_u64() as usize % 2,
                            3 + random.next_u64() as usize % 6,
                            random.next_u64() as usize % 3,
                            1,
                            0,
                            0,
                        ])
                    }
                }
            } else if epoch == 7 {
                // Re-estimate sampling after the available search paths change.
                for length in 0..MAX {
                    for scale in 0..3 {
                        let mut alt = code;
                        alt[3] = length;
                        alt[4] = scale;
                        if alt != code {
                            trials.push(alt)
                        }
                    }
                }
            } else if epoch >= 5 {
                let mut reuse = code;
                let switch = if epoch == 5 { 7 } else { 6 };
                reuse[switch] = 1;
                trials.push(reuse);
            } else {
                for (i, count) in [4, 4, 3, 12, 3, 4].into_iter().enumerate() {
                    for k in 0..count {
                        if code[i] != k {
                            let mut alt = code;
                            alt[i] = k;
                            trials.push(alt)
                        }
                    }
                }
            }
            let stream = random.next_u64();
            let mut ranking = vec![];
            for trial in trials {
                let mut candidate = self.clone();
                candidate.old.w[8..16].copy_from_slice(&trial.map(|v| v as f64));

                let (failed, cost) = evaluate(&candidate, epoch, stream)?;
                ranking.push((failed, cost, trial));
            }
            ranking.sort();
            code = ranking[0].2;
        }
        self.old.w[8..16].copy_from_slice(&code.map(|x| x as f64));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> Morph {
        Morph {
            old: Flux::new(Circuit::new()),
            w: [0.; 6],
        }
    }
    #[test]
    fn failed_experiment_cannot_commit_a_partial_policy() {
        let mut m = model();
        let original = m.old.clone();
        let result = m.evolve_generator(&mut SplitMix64::new(1), |_, epoch, _| {
            if epoch == 2 {
                Err("no outcome")
            } else {
                Ok((0, 1))
            }
        });
        assert_eq!(result, Err("no outcome"));
        assert_eq!(m.old, original);
    }
    #[test]
    fn matched_streams_and_private_trials_preserve_other_coordinates() {
        let mut m = model();
        m.old.w[6] = 3.;
        m.old.w[7] = -2.;
        let mut seeds = [None; 8];
        m.evolve_generator(&mut SplitMix64::new(3), |trial, epoch, key| {
            assert_eq!(*seeds[epoch].get_or_insert(key), key);
            let mistakes = trial.old.w[8..16].iter().filter(|&&v| v != 1.).count();
            Ok::<_, ()>((mistakes, 0))
        })
        .unwrap();
        assert_eq!(m.old.w[6], 3.);
        assert_eq!(m.old.w[7], -2.);
        assert_eq!(m.old.w[8..16], [1.; 8]);
    }
    #[test]
    fn zero_budget_does_not_query_or_reuse_another_workspace() {
        let mut policy = Policy {
            code: [1, 1, 2, 4, 0, 1],
            limit: 0,
            extend: false,
            legacy: Some([0.; 4]),
            log: Log::default(),
        };
        let net = Reader {
            votes: vec![],
            route: [0, 1, 2, 3],
            weights: vec![0.; 32],
        };
        let g = Graph {
            width: 1,
            ..Graph::default()
        };
        let axis = Axis {
            id: 0,
            x: [0.; 6],
            d: [0.; 6],
        };
        assert!(
            policy
                .search(
                    &net,
                    &g,
                    &[axis],
                    &mut SplitMix64::new(2),
                    &mut |_| panic!(),
                    &mut Report::default()
                )
                .is_none()
        );
        assert!(policy.log.exhausted && !policy.log.fallback);
        assert_eq!(policy.log.work, 0);
    }
}
