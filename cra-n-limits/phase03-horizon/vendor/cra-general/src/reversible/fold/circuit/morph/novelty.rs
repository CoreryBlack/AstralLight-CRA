//! Induce response operations from an unsuccessful episode. All acquired
//! methods and subsequent task graphs execute through the same Reader.
use super::*;
use std::collections::BTreeSet;
const D: usize = 9;
type Signal = [f64; D];

#[derive(Default, Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Archive {
    methods: Vec<Method>,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Method {
    // Predict each withheld reading from the other three. No scalar weights.
    gaps: Vec<Graph>,
}
#[derive(Default, Serialize, Debug)]
pub struct Meter {
    pub work: usize,
    pub queries: usize,
    pub failed_checks: usize,
    pub exhausted: bool,
    pub split: Vec<usize>,
    pub method: Option<usize>,
    pub synthesized: usize,
    pub rejected: usize,
    pub overlaps: usize,
}
struct Fuel<'a> {
    log: &'a mut Meter,
    left: usize,
}
impl Fuel<'_> {
    fn use_n(&mut self, n: usize) -> Option<()> {
        if n > self.left {
            self.log.exhausted = true;
            return None;
        }
        self.left -= n;
        self.log.work += n;
        Some(())
    }
    fn read(&mut self, x: &[f64], act: &mut impl FnMut(&[f64]) -> f64) -> Option<f64> {
        self.use_n(1)?;
        self.log.queries += 1;
        let v = act(x);
        v.is_finite().then_some(v)
    }
}
fn signature(v: Signal) -> [u64; D] {
    v.map(|x| if x == 0. { 0 } else { x.to_bits() })
}
fn splice(dst: &mut Graph, src: &Graph, args: &[usize]) -> Option<usize> {
    if src.width != args.len() {
        return None;
    }
    let mut addresses = args.to_vec();
    for &Node(k, a, b) in &src.nodes {
        let id = dst.intern(Node(k, *addresses.get(a)?, *addresses.get(b)?));
        addresses.push(id);
    }
    addresses.get(src.root?).copied()
}
// Saturate a bounded set of distinct behaviours. Parents can be prior
// intermediate results, including the same result on both ports.
fn synthesize(net: &Reader, inputs: &[Signal], target: Signal, fuel: &mut Fuel) -> Option<Graph> {
    let mut g = Graph {
        width: inputs.len(),
        ..Default::default()
    };
    let mut values = inputs.to_vec();
    let mut seen: BTreeSet<_> = values.iter().copied().map(signature).collect();
    if let Some(i) = values.iter().position(|v| v == &target) {
        g.root = Some(i);
        return Some(g);
    }
    // Build a signal index. Probe backwards with every available channel,
    // never assume that a channel is its own or any other channel's inverse.
    let mut bank: std::collections::BTreeMap<_, _> = values
        .iter()
        .enumerate()
        .map(|(i, v)| (signature(*v), i))
        .collect();
    let mut start = 0;
    while start < values.len() {
        let end = values.len();
        for j in start..end {
            for i in 0..=j {
                for (a, b) in [(i, j), (j, i)] {
                    for k in 0..4 {
                        let Some(v) = apply(net, k, &values[a], &values[b], fuel)? else {
                            continue;
                        };
                        if !seen.insert(signature(v)) {
                            continue;
                        }
                        let id = g.width + g.nodes.len();
                        g.nodes.push(Node(k, a, b));
                        if v == target {
                            return Some(trim(&g, id, fuel));
                        }
                        bank.insert(signature(v), id);
                        values.push(v);
                    }
                }
            }
        }
        // A response can be useful even if no previous node matches it.
        for a in 0..values.len() {
            if let Some(id) = join(net, &mut g, &bank, &values, a, target, fuel)? {
                return Some(trim(&g, id, fuel));
            }
        }
        for extra in [false, true] {
            for a in 0..inputs.len() {
                for k in 0..4 {
                    for (x, y) in [(&target, &values[a]), (&values[a], &target)] {
                        let Some(intermediate) = apply(net, k, x, y, fuel)? else {
                            continue;
                        };
                        let range = if extra {
                            inputs.len()..values.len()
                        } else {
                            0..inputs.len()
                        };
                        for b in range {
                            let count = g.nodes.len();
                            if let Some(mid) =
                                join(net, &mut g, &bank, &values, b, intermediate, fuel)?
                            {
                                if let Some(id) = confirm(
                                    net,
                                    &mut g,
                                    (a, &values[a]),
                                    (mid, &intermediate),
                                    target,
                                    fuel,
                                )? {
                                    return Some(trim(&g, id, fuel));
                                }
                            }
                            g.nodes.truncate(count);
                        }
                    }
                }
            }
        }
        start = end;
    }
    None
}
fn trim(g: &Graph, id: usize, fuel: &mut Fuel) -> Graph {
    let mut compact = Graph {
        width: g.width,
        ..Default::default()
    };
    compact.root = Some(copy(&mut compact, g, id));
    fuel.log.synthesized += 1;
    compact
}
fn apply(
    net: &Reader,
    k: usize,
    a: &Signal,
    b: &Signal,
    fuel: &mut Fuel,
) -> Option<Option<Signal>> {
    fuel.use_n(D + 1)?;
    let mut v = [0.; D];
    for t in 0..D {
        let Some(z) = run(net, k, a[t], b[t]).filter(|z| z.is_finite()) else {
            return Some(None);
        };
        v[t] = z;
    }
    Some(Some(v))
}
fn confirm(
    net: &Reader,
    g: &mut Graph,
    (a, u): (usize, &Signal),
    (b, v): (usize, &Signal),
    target: Signal,
    fuel: &mut Fuel,
) -> Option<Option<usize>> {
    for k in 0..4 {
        for (i, j, x, y) in [(a, b, u, v), (b, a, v, u)] {
            if apply(net, k, x, y, fuel)? == Some(target) {
                return Some(Some(g.intern(Node(k, i, j))));
            }
        }
    }
    Some(None)
}
fn join(
    net: &Reader,
    g: &mut Graph,
    bank: &std::collections::BTreeMap<[u64; D], usize>,
    values: &[Signal],
    a: usize,
    target: Signal,
    fuel: &mut Fuel,
) -> Option<Option<usize>> {
    for k in 0..4 {
        for (x, y) in [(&target, &values[a]), (&values[a], &target)] {
            let Some(q) = apply(net, k, x, y, fuel)? else {
                // A reverse direction may be undefined on some probes.
                // Reuse the current address and require full forward agreement.
                for op in 0..4 {
                    if apply(net, op, &values[a], &values[a], fuel)? == Some(target) {
                        return Some(Some(g.intern(Node(op, a, a))));
                    }
                }
                continue;
            };
            if let Some(&b) = bank.get(&signature(q)) {
                if let Some(id) = confirm(net, g, (a, &values[a]), (b, &values[b]), target, fuel)? {
                    return Some(Some(id));
                }
            }
        }
    }
    Some(None)
}
fn copy(dst: &mut Graph, src: &Graph, id: usize) -> usize {
    if id < src.width {
        return id;
    }
    let Node(k, a, b) = src.nodes[id - src.width];
    let (i, j) = (copy(dst, src, a), copy(dst, src, b));
    dst.intern(Node(k, i, j))
}
fn rest(row: [f64; 4], gap: usize) -> [f64; 3] {
    std::array::from_fn(|i| row[i + usize::from(i >= gap)])
}
impl Method {
    fn fill(&self, net: &Reader, row: [f64; 4], gap: usize, fuel: &mut Fuel) -> Option<f64> {
        let g = self.gaps.get(gap)?;
        fuel.use_n(g.nodes.len())?;
        g.predict(net, &rest(row, gap)).map(|x| {
            if (x - x.round()).abs() <= 8. * f64::EPSILON * x.abs().max(1.) {
                x.round()
            } else {
                x
            }
        })
    }
    fn verify(&self, net: &Reader, row: [f64; 4], fuel: &mut Fuel) -> Option<bool> {
        // A zero channel denominator may make one completion unusable.
        // Try other learned directions, without substituting a missing value.
        for gap in 0..4 {
            if let Some(v) = self.fill(net, row, gap, fuel) {
                return Some(v == row[gap]);
            }
        }
        None
    }
    fn agrees(&self, net: &Reader, row: [f64; 4], fuel: &mut Fuel) -> bool {
        (0..4).all(|i| self.fill(net, row, i, fuel) == Some(row[i]))
    }
}
impl Archive {
    pub fn len(&self) -> usize {
        self.methods.len()
    }
    pub fn is_empty(&self) -> bool {
        self.methods.is_empty()
    }
    /// Collect split interventions around a failed input. The evaluator never
    /// supplies a formula, operation identifier, active ports or target graph.
    // Missing output counts as a failed attempt. Never change the archive
    // while an existing explanation still matches the episode.
    pub fn after_failure(
        &mut self,
        net: &Reader,
        paths: &[&Graph],
        feedback: &[(Vec<f64>, f64)],
        trace: &[Vec<f64>],
        rng: &mut SplitMix64,
        act: impl FnMut(&[f64]) -> f64,
        limit: usize,
        shuffle: bool,
    ) -> Option<Meter> {
        if paths.is_empty() || trace.is_empty() || feedback.is_empty() {
            return None;
        }
        let width = feedback[0].0.len();
        if width == 0
            || trace.iter().any(|x| x.len() != width)
            || feedback
                .iter()
                .any(|(x, v)| x.len() != width || !v.is_finite())
        {
            return None;
        }
        if !feedback
            .iter()
            .any(|(x, v)| paths.iter().all(|g| g.predict(net, x) != Some(*v)))
        {
            return None;
        }
        Some(self.induce(net, trace, rng, act, limit, shuffle))
    }
    fn induce(
        &mut self,
        net: &Reader,
        trace: &[Vec<f64>],
        rng: &mut SplitMix64,
        mut act: impl FnMut(&[f64]) -> f64,
        limit: usize,
        shuffle: bool,
    ) -> Meter {
        let mut log = Meter::default();
        let mut fuel = Fuel {
            log: &mut log,
            left: limit,
        };
        let mut rows = vec![];
        for _ in 0..(D + 12) {
            if trace.is_empty() {
                return log;
            }
            let x = &trace[rng.next_u64() as usize % trace.len()][..];
            let mut q = x.to_vec();
            let mut a = q.clone();
            let mut b = q.clone();
            for i in 0..x.len() {
                q[i] = (rng.next_u64() % 4 + 1) as f64;
                if rng.next_u64() & 1 == 0 {
                    a[i] = q[i]
                } else {
                    b[i] = q[i]
                }
            }
            let mut row = [0.; 4];
            for (j, v) in [x, &a, &b, &q].into_iter().enumerate() {
                let Some(z) = fuel.read(v, &mut act) else {
                    return log;
                };
                row[j] = z;
            }
            rows.push(row);
        }
        if shuffle {
            let outputs: Vec<_> = rows.iter().map(|r| r[3]).collect();
            let n = rows.len();
            for (i, row) in rows.iter_mut().enumerate() {
                row[3] = outputs[(i + 1) % n]
            }
        }
        if self
            .methods
            .iter()
            .any(|m| rows.iter().all(|r| m.agrees(net, *r, &mut fuel)))
        {
            return log;
        }
        let mut gaps = vec![];
        for gap in 0..4 {
            let input: Vec<Signal> = (0..3)
                .map(|i| std::array::from_fn(|t| rest(rows[t], gap)[i]))
                .collect();
            let target = std::array::from_fn(|t| rows[t][gap]);
            let Some(g) = synthesize(net, &input, target, &mut fuel) else {
                return log;
            };
            gaps.push(g)
        }
        let trial = Method { gaps };
        if rows[D..].iter().all(|r| trial.agrees(net, *r, &mut fuel)) {
            self.methods.push(trial)
        } else {
            fuel.log.failed_checks += 1
        }
        log
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Acquired {
    graph: Graph,
    reference: f64,
    method: Option<usize>,
    groups: Vec<Vec<usize>>,
    shared: Vec<usize>,
    overlapping: bool,
}
impl Acquired {
    pub fn predict(&self, net: &Reader, x: &[f64]) -> Option<f64> {
        let mut v = x.to_vec();
        v.extend([1., self.reference]);
        self.graph.predict(net, &v)
    }
    pub fn challenge(
        &self,
        archive: &Archive,
        net: &Reader,
        x: &[f64],
        answer: f64,
        mut act: impl FnMut(&[f64]) -> f64,
    ) -> Option<bool> {
        if self.groups.len() < 2 || self.graph.width != x.len() + 2 {
            return None;
        }
        let mut left = vec![0.; x.len()];
        let mut right = x.to_vec();
        for &i in &self.groups[0] {
            left[i] = x[i];
            right[i] = 0.;
        }
        let mut common = vec![0.; x.len()];
        for &i in &self.shared {
            common[i] = x[i];
            right[i] = x[i];
        }
        let baseline = if self.shared.is_empty() {
            self.reference
        } else {
            act(&common)
        };
        self.check(archive, net, [baseline, act(&left), act(&right), answer])
    }
    pub fn nodes(&self) -> usize {
        self.graph.nodes.len()
    }
    /// Predict a withheld candidate response without querying the environment
    /// at the candidate point. Missing/undefined inverse evidence abstains.
    pub fn check(&self, archive: &Archive, net: &Reader, row: [f64; 4]) -> Option<bool> {
        let method = archive.methods.get(self.method?)?;
        let mut log = Meter::default();
        let mut fuel = Fuel {
            log: &mut log,
            left: 1000,
        };
        method.verify(net, row, &mut fuel)
    }
}
#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Learned,
    Flat,
    Raw,
    NoCheck,
    Direct,
    Mixed,
    Disjoint,
}
fn samples(x: &[Signal], t: usize, ids: &[usize]) -> Vec<f64> {
    let mut q = vec![0.; x.len()];
    for &i in ids {
        q[i] = x[i][t]
    }
    q
}
impl Archive {
    pub fn acquire(
        &self,
        net: &Reader,
        width: usize,
        rng: &mut SplitMix64,
        mut act: impl FnMut(&[f64]) -> f64,
        mode: Mode,
        limit: usize,
    ) -> (Option<Acquired>, Meter) {
        let mut log = Meter::default();
        let mut fuel = Fuel {
            log: &mut log,
            left: limit,
        };
        let model = self.solve(net, width, rng, &mut act, mode, &mut fuel);
        (model, log)
    }
    fn solve(
        &self,
        net: &Reader,
        n: usize,
        rng: &mut SplitMix64,
        act: &mut impl FnMut(&[f64]) -> f64,
        mode: Mode,
        fuel: &mut Fuel,
    ) -> Option<Acquired> {
        if !(2..=256).contains(&n) {
            return None;
        }
        let raw: Vec<Signal> = (0..n)
            .map(|_| std::array::from_fn(|_| (rng.next_u64() % 6 + 1) as f64))
            .collect();
        let base = fuel.read(&vec![0.; n], act)?;
        let mut all = [0.; D];
        let mut active = vec![];
        for t in 0..D {
            let mut x: Vec<_> = raw.iter().map(|v| v[t]).collect();
            all[t] = fuel.read(&x, act)?;
            for i in 0..n {
                let old = x[i];
                x[i] = 0.;
                if fuel.read(&x, act)? != all[t] && !active.contains(&i) {
                    active.push(i)
                }
                x[i] = old
            }
        }
        if mode == Mode::Flat {
            let mut vars = vec![[1.; D], [base; D]];
            vars.extend(active.iter().map(|&i| raw[i]));
            let g = synthesize(net, &vars, all, fuel)?;
            let mut graph = Graph {
                width: n + 2,
                ..Default::default()
            };
            let mut ids = vec![n, n + 1];
            ids.extend(&active);
            graph.root = Some(splice(&mut graph, &g, &ids)?);
            let candidate = Acquired {
                graph,
                reference: base,
                groups: vec![],
                shared: vec![],
                overlapping: false,
                method: None,
            };
            self.validate(net, &candidate, rng, act, mode, fuel)?;
            return Some(candidate);
        }
        if active.len() < 2 || self.methods.is_empty() {
            return None;
        }
        // Disagreements with a previously induced operation connect addresses.
        let mut evidence = vec![];
        for t in 0..3 {
            let mut singles = vec![];
            let mut q: Vec<_> = raw.iter().map(|r| r[t]).collect();
            for &i in &active {
                q[i] = 0.;
                singles.push(fuel.read(&q, act)?);
                q[i] = raw[i][t]
            }
            for (j, &b) in active.iter().enumerate() {
                q[b] = 0.;
                for (i, &a) in active[..j].iter().enumerate() {
                    q[a] = 0.;
                    let both = fuel.read(&q, act)?;
                    q[a] = raw[a][t];
                    evidence.push((i, j, [all[t], singles[i], singles[j], both]));
                }
                q[b] = raw[b][t]
            }
        }
        let mut best = None;
        for (idx, m) in self.methods.iter().enumerate() {
            let mut groups: Vec<_> = (0..active.len()).collect();
            let mut errors = 0;
            for &(i, j, row) in &evidence {
                if m.fill(net, row, 3, fuel) != Some(row[3]) {
                    errors += 1;
                    let (a, b) = (groups[i], groups[j]);
                    for id in &mut groups {
                        if *id == a {
                            *id = b
                        }
                    }
                }
            }
            if best.as_ref().is_none_or(|(cost, _, _)| errors < *cost) {
                best = Some((errors, idx, groups))
            }
        }
        let (_, idx, groups) = best?;
        fuel.log.method = Some(idx);
        let method = &self.methods[idx];
        let mut graph = Graph {
            width: n + 2,
            ..Default::default()
        };
        let mut shared = vec![];
        let mut blocks = vec![];
        // Keep the dependency graph as well as its connected components.
        // Components can have different separators in the very same task.
        let mut links = vec![BTreeSet::new(); active.len()];
        for &(i, j, row) in &evidence {
            if method.fill(net, row, 3, fuel) != Some(row[3]) {
                links[i].insert(j);
                links[j].insert(i);
            }
        }
        let mut left: BTreeSet<_> = (0..active.len()).collect();
        let mut residual = all;
        let mut deferred = vec![];
        let mut acc = None;
        let mut overlapping = false;
        while !left.is_empty() {
            let i = *left
                .iter()
                .min_by_key(|&&i| links[i].intersection(&left).count())?;
            let component: Vec<_> = left
                .iter()
                .copied()
                .filter(|&j| groups[j] == groups[i])
                .collect();
            let whole = mode == Mode::Disjoint
                || component
                    .iter()
                    .all(|&j| links[j].intersection(&left).count() + 1 == component.len());
            let (block, context) = if whole {
                for j in &component {
                    left.remove(j);
                }
                (
                    component.iter().map(|&j| active[j]).collect::<Vec<_>>(),
                    vec![],
                )
            } else {
                left.remove(&i);
                let context: Vec<_> = links[i].intersection(&left).map(|&j| active[j]).collect();
                let mut block = context.clone();
                block.push(active[i]);
                overlapping = true;
                (block, context)
            };
            let remaining: Vec<_> = left.iter().map(|&j| active[j]).collect();
            let mut pivot = [base; D];
            let mut rest = [base; D];
            let mut part = [0.; D];
            for t in 0..D {
                if !context.is_empty() {
                    pivot[t] = fuel.read(&samples(&raw, t, &context), act)?
                }
                if !remaining.is_empty() {
                    rest[t] = fuel.read(&samples(&raw, t, &remaining), act)?
                }
                part[t] = if mode == Mode::Raw {
                    all[t]
                } else {
                    method.fill(net, [pivot[t], 0., rest[t], residual[t]], 1, fuel)?
                };
            }
            if blocks.is_empty() {
                shared = context.clone();
            }
            fuel.log.overlaps += context.len();
            fuel.log.split.push(block.len());
            let mut realize = |ids: &[usize], values: Signal| -> Option<usize> {
                let mut inputs = vec![[base; D], [1.; D]];
                inputs.extend(ids.iter().map(|&j| raw[j]));
                let local = synthesize(net, &inputs, values, fuel)?;
                let mut ports = vec![n + 1, n];
                ports.extend(ids);
                splice(&mut graph, &local, &ports)
            };
            let id = realize(&block, part)?;
            blocks.push(block);
            if remaining.len() == context.len() {
                acc = Some(id);
                break;
            }
            let common = realize(&context, pivot)?;
            deferred.push((common, id));
            residual = rest;
        }
        for (common, id) in deferred.into_iter().rev() {
            acc = Some(splice(&mut graph, &method.gaps[3], &[common, id, acc?])?);
        }
        graph.root = acc;
        let candidate = Acquired {
            graph,
            reference: base,
            groups: blocks,
            overlapping,
            shared,
            method: Some(idx),
        };
        self.validate(net, &candidate, rng, act, mode, fuel)?;
        Some(candidate)
    }
    fn validate(
        &self,
        net: &Reader,
        c: &Acquired,
        rng: &mut SplitMix64,
        act: &mut impl FnMut(&[f64]) -> f64,
        mode: Mode,
        fuel: &mut Fuel,
    ) -> Option<()> {
        let n = c.graph.width - 2;
        if mode == Mode::NoCheck {
            return Some(());
        }
        let per = if c.shared.is_empty() { 2 } else { 3 };
        let mut choice_rng = SplitMix64::new(rng.next_u64());
        let mut remaining = 8 * per;
        while remaining > 0 {
            let x: Vec<_> = (0..n).map(|_| (rng.next_u64() % 13) as f64 - 6.).collect();
            fuel.use_n(c.nodes())?;
            let answer = c.predict(net, &x)?;
            let indirect = matches!(mode, Mode::Learned | Mode::Raw | Mode::Disjoint)
                || mode == Mode::Mixed && remaining > 4 * per;
            remaining -= if indirect { per } else { 1 };
            let ok = if indirect {
                let mut mask = x.clone();
                if c.groups.len() < 2 {
                    return None;
                }
                let group = if !c.overlapping {
                    &c.groups[choice_rng.next_u64() as usize % c.groups.len()]
                } else {
                    &c.groups[0]
                };
                let mut only = vec![0.; n];
                for &tag in group {
                    mask[tag] = 0.;
                    only[tag] = x[tag];
                }
                let mut common = vec![0.; n];
                for &tag in &c.shared {
                    mask[tag] = x[tag];
                    common[tag] = x[tag];
                }
                let baseline = if c.shared.is_empty() {
                    c.reference
                } else {
                    fuel.read(&common, act)?
                };
                let left = fuel.read(&only, act)?;
                let right = fuel.read(&mask, act)?;
                let method = &self.methods[c.method?];
                method.verify(net, [baseline, left, right, answer], fuel) == Some(true)
            } else {
                fuel.read(&x, act)? == answer
            };
            if !ok {
                fuel.log.rejected += 1;
                return None;
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reader() -> Reader {
        // The order deliberately differs from the experimental checkpoints.
        let mut w = vec![0.; 32];
        w[1] = 1.;
        w[2] = 1.;
        w[7] = 1.;
        w[9] = 1.;
        w[10] = -1.;
        w[15] = 1.;
        w[16] = 1.;
        w[23] = 1.;
        w[25] = 1.;
        w[30] = 1.;
        Reader {
            votes: vec![],
            route: [2, 0, 3, 1],
            weights: w,
        }
    }
    #[test]
    fn a_surviving_explanation_prevents_growth() {
        let good = Graph {
            width: 2,
            nodes: vec![],
            root: Some(0),
        };
        let mut archive = Archive::default();
        assert!(
            archive
                .after_failure(
                    &reader(),
                    &[&Graph::default(), &good],
                    &[(vec![1., 2.], 1.)],
                    &[vec![1., 2.]],
                    &mut SplitMix64::new(0),
                    |_| panic!(),
                    5000,
                    false
                )
                .is_none()
        );
        assert!(archive.is_empty());
    }
    #[test]
    fn failed_probe_never_commits_partial_methods() {
        let mut archive = Archive::default();
        let mut calls = 0;
        let m = archive
            .after_failure(
                &reader(),
                &[&Graph::default()],
                &[(vec![1., 2.], 3.)],
                &[vec![1., 2.]],
                &mut SplitMix64::new(1),
                |x| {
                    calls += 1;
                    x[0] + x[1]
                },
                17,
                false,
            )
            .unwrap();
        assert!(archive.is_empty() && m.exhausted);
        assert_eq!((calls, m.work), (17, 17));
    }
    #[test]
    fn recovered_methods_survive_channel_reordering_and_reload() {
        let net = reader();
        let mut archive = Archive::default();
        let mut rng = SplitMix64::new(109);
        let trace: Vec<_> = (0..64).map(|_| draw(&mut rng, 6)).collect();
        let y = |x: &[f64]| 3. + x.iter().map(|v| v * v).sum::<f64>();
        archive
            .after_failure(
                &net,
                &[&Graph::default()],
                &[(vec![0.; 6], 3.)],
                &trace,
                &mut rng,
                y,
                98304,
                false,
            )
            .unwrap();
        assert_eq!(archive.len(), 1);
        let archive: Archive =
            serde_json::from_slice(&serde_json::to_vec(&archive).unwrap()).unwrap();
        let f = |x: &[f64]| 5. + x[0] * x[1] + x[2] * x[3];
        let (m, _) = archive.acquire(&net, 4, &mut rng, f, Mode::Learned, 98304);
        let m = m.unwrap();
        for _ in 0..32 {
            let x = draw(&mut rng, 4);
            assert_eq!(m.predict(&net, &x), Some(f(&x)));
            assert_eq!(m.challenge(&archive, &net, &x, f(&x) + 1., f), Some(false));
        }
    }
}

// Lower the validated scalar circuit to the same ordered DAG on the neural tape.
impl Acquired {
    pub(crate) fn arity(&self) -> usize {
        self.graph.width.saturating_sub(2)
    }
    pub(crate) fn plan(&self) -> (usize, Vec<(usize, usize, usize)>, usize, f64) {
        (
            self.graph.width,
            self.graph
                .nodes
                .iter()
                .map(|&Node(k, l, r)| (k, l, r))
                .collect(),
            self.graph.root.unwrap_or(usize::MAX),
            self.reference,
        )
    }
}

// UCB: the original acquisition front end needs two independently variable
// ports. Use its unchanged bounded synthesis and learned subgraphs directly
// on a single continuous port. No label is available when executing a graph.
impl Archive {
    pub(crate) fn scalar_proposal(&self,net:&Reader,history:&[[f64;2]],saved:&[Acquired],limit:usize)->(Option<Acquired>,Meter){
        let mut log=Meter::default();
        let mut fuel=Fuel{log:&mut log,left:limit};
        let g=(||{
            let rows=history.get(..D)?;
            let base=rows.iter().find(|r|r[0]==0.).unwrap_or(&rows[0])[1];
            let mut compact=Graph{width:3,..Default::default()};
            let mut ports=vec![0,1,2];
            let mut inputs:Vec<Signal>=vec![std::array::from_fn(|i|rows[i][0]),[1.;D],[base;D]];
            let target=std::array::from_fn(|i|rows[i][1]);
            for graph in saved.iter().map(|v|&v.graph).chain(self.methods.iter().flat_map(|m|m.gaps.iter())){
                if graph.width!=3 {continue}
                fuel.use_n(D*graph.nodes.len())?;
                let sig=std::array::from_fn(|i|graph.predict(net,&[rows[i][0],1.,base]).unwrap_or(f64::NAN));
                if sig.iter().all(|v|v.is_finite())&&!inputs.contains(&sig){
                    ports.push(splice(&mut compact,graph,&[0,1,2])?);
                    inputs.push(sig);
                }
            }
            let built=synthesize(net,&inputs,target,&mut fuel)?;
            let root=splice(&mut compact,&built,&ports)?;
            let mut graph=Graph{width:3,..Default::default()};
            graph.root=Some(copy(&mut graph,&compact,root));
            Some(Acquired{graph,reference:base,method:None,groups:vec![],shared:vec![],overlapping:false})
        })();
        (g,log)
    }
    pub(crate) fn stored_nodes(&self)->usize{
        self.methods.iter().flat_map(|m|&m.gaps).map(|g|g.nodes.len()).sum()
    }
}

// Two input ports. Retain the original Reader, graph operations and fuel meter.
impl Archive {
    pub(crate) fn pair_proposal(&self,net:&Reader,rows:&[[f64;3]],saved:&[&Acquired],limit:usize)->(Option<Acquired>,Meter,Vec<usize>){
        let mut log=Meter::default();
        let mut fuel=Fuel{log:&mut log,left:limit};
        let mut used=vec![];
        let g=(||{
            let rows=rows.get(..D)?;
            let base=rows.iter().find(|r|r[0]==0. && r[1]==0.).unwrap_or(&rows[0])[2];
            let mut compact=Graph{width:4,..Default::default()};
            let mut ports=vec![0,1,2,3];
            let mut inputs:Vec<Signal>=vec![std::array::from_fn(|i|rows[i][0]),std::array::from_fn(|i|rows[i][1]),[1.;D],[base;D]];
            let target=std::array::from_fn(|i|rows[i][2]);
            let mut origins=vec![];
            for (id,graph) in saved.iter().map(|v|&v.graph).chain(self.methods.iter().flat_map(|m|m.gaps.iter())).enumerate(){
                let args:&[&[usize]]=match graph.width {3=>&[&[0,2,3],&[1,2,3]],4=>&[&[0,1,2,3],&[1,0,2,3]],_=>continue};
                for &p in args {
                    fuel.use_n(D*graph.nodes.len())?;
                    let sig=std::array::from_fn(|i|graph.predict(net,&p.iter().map(|&k|inputs[k][i]).collect::<Vec<_>>()).unwrap_or(f64::NAN));
                    if sig.iter().all(|v|v.is_finite())&&!inputs.contains(&sig){
                        ports.push(splice(&mut compact,graph,p)?);
                        inputs.push(sig);
                        origins.push(id);
                    }
                }
            }
            let built=synthesize(net,&inputs,target,&mut fuel)?;
            let mut stack=vec![built.root?];
            let mut seen=std::collections::BTreeSet::new();
            while let Some(i)=stack.pop(){
                if !seen.insert(i){continue}
                if i>=built.width {let Node(_,a,b)=built.nodes[i-built.width];stack.extend([a,b]);}
                else if i>=4 {used.push(origins[i-4]);}
            }
            let root=splice(&mut compact,&built,&ports)?;
            let mut graph=Graph{width:4,..Default::default()};
            graph.root=Some(copy(&mut graph,&compact,root));
            Some(Acquired{graph,reference:base,method:None,groups:vec![],shared:vec![],overlapping:false})
        })();
        (g,log,used)
    }
}
impl Acquired{
 pub(crate) fn supplied(plan:&[[usize;3]])->Self{
 let nodes=plan.iter().map(|&[k,x,z]|Node(k,x,z)).collect();
 Self{graph:Graph{width:4,nodes,root:Some(3+plan.len())},reference:0.,method:None,groups:vec![],shared:vec![],overlapping:false}
 }
}
