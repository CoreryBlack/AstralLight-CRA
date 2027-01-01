//! Directional reads of ternary relations. All scalar outputs come from
//! the shared Adaptive event model. No numeric operations on symbol IDs.
use crate::{
    Error, Result,
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm, TokenBatch,
        working::{EventBatch, WorkingForward, WorkingMode},
    },
};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Unit {
    ties: Vec<(String, usize, usize)>,
    pub channels: [u32; 2],
    pub cue: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct Example {
    pub kind: usize,
    pub ports: [u32; 3],
}
fn best(x: &[f64]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}
fn logprob(x: &[f64], k: usize) -> f64 {
    let peak = x[best(x)];
    x[k] - peak - x.iter().map(|a| (a - peak).exp()).sum::<f64>().ln()
}
impl Unit {
    /// Tie disjoint nearest neighbours within each original weight tensor.
    /// Store role parameters in the released coordinates of the same checkpoint.
    /// The topology contains indices only, never previous values.
    pub fn allocate(m: &GeneralCraLm, channels: [u32; 2], cue: u32) -> Result<Self> {
        let ties = Self::reserve(m, &[], 2 * m.config().width + 26);
        let unit = Self {
            channels,
            cue,
            ties,
        };
        unit.check(m)?;
        Ok(unit)
    }
    pub(crate) fn reserve(
        m: &GeneralCraLm,
        occupied: &[(String, usize, usize)],
        count: usize,
    ) -> Vec<(String, usize, usize)> {
        let mut candidates = vec![];
        for (k, t) in m.weights().iter().filter(|(k, _)| k.ends_with(".weight")) {
            let mut ids: Vec<_> = (0..t.numel()).collect();
            ids.sort_by(|&i, &j| t.data()[i].total_cmp(&t.data()[j]));
            for pair in ids.windows(2) {
                let (i, j) = (pair[0], pair[1]);
                candidates.push(((t.data()[j] - t.data()[i]).abs(), k, i, j));
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut used = std::collections::BTreeSet::new();
        for (k, i, j) in occupied {
            used.insert((k, *i));
            used.insert((k, *j));
        }
        let mut ties = vec![];
        for (_, k, i, j) in candidates {
            if used.contains(&(k, i)) || used.contains(&(k, j)) {
                continue;
            }
            used.insert((k, i));
            used.insert((k, j));
            ties.push((k.clone(), i, j));
            if ties.len() == count {
                break;
            }
        }
        ties
    }
    pub fn shared(&self, m: &GeneralCraLm) -> Result<GeneralCraLm> {
        self.check(m)?;
        let mut base = m.clone();
        for (k, i, j) in &self.ties {
            let row = base.weights_mut().tensor_mut(k).unwrap().data_mut();
            row[*j] = row[*i];
        }
        Ok(base)
    }
    fn bank(&self, m: &GeneralCraLm) -> Vec<f64> {
        self.ties
            .iter()
            .map(|(k, _, j)| m.weights().tensor(k).unwrap().data()[*j])
            .collect()
    }
    fn commit(&self, m: &mut GeneralCraLm, v: &[f64]) -> Result<()> {
        if v.len() != self.ties.len() || v.iter().any(|x| !x.is_finite()) {
            return Err(Error::Shape("invalid relation weights".into()));
        }
        for ((k, _, j), x) in self.ties.iter().zip(v) {
            m.weights_mut().tensor_mut(k).unwrap().data_mut()[*j] = *x;
        }
        Ok(())
    }
    fn check(&self, m: &GeneralCraLm) -> Result<usize> {
        let c = m.config();
        if c.vocab_size < 4
            || c.width < 26
            || self.channels[0] == self.channels[1]
            || self.channels.contains(&self.cue)
            || self
                .channels
                .iter()
                .chain([&self.cue])
                .any(|v| *v as usize >= c.vocab_size)
        {
            return Err(Error::Value("invalid relation basis".into()));
        }
        if self.ties.len() != 2 * c.width + 26
            || self.ties.iter().any(|(k, i, j)| {
                m.weights()
                    .tensor(k)
                    .is_none_or(|v| *i >= v.numel() || *j >= v.numel())
            })
        {
            return Err(Error::Shape("invalid tied model".into()));
        }
        Ok(c.width)
    }
    pub fn initialize(&self, m: &mut GeneralCraLm) -> Result<()> {
        let w = self.check(m)?;
        self.commit(m, &vec![0.; 2 * w + 26])
    }
    fn scan(&self, m: &GeneralCraLm, rows: &[[u32; 3]]) -> Result<WorkingForward> {
        self.check(m)?;
        let n = m.config().vocab_size;
        let mut steps: Vec<Vec<u32>> = (0..3)
            .map(|i| rows.iter().map(|r| r[i]).collect())
            .collect();
        steps.push(vec![self.cue; rows.len()]);
        self.shared(m)?.forward_events(
            &EventBatch {
                events: TokenBatch::from_i64(vec![n, 1], (0..n as i64).collect(), None)?,
                steps,
            },
            ReadMode::Full,
            WorkingMode::Adaptive,
        )
    }
    pub fn routes(&self, m: &GeneralCraLm) -> Result<[usize; 6]> {
        let w = self.check(m)?;
        let v = self.bank(m);
        Ok(std::array::from_fn(|i| {
            best(&v[2 * w + i * 4..2 * w + i * 4 + 4])
        }))
    }
    fn prompt(&self, mut x: [u32; 2], r: usize) -> [u32; 3] {
        if r % 2 == 1 {
            x.swap(0, 1);
        }
        [x[0], self.channels[r / 2], x[1]]
    }
    fn samples(&self, m: &GeneralCraLm, data: &[Example]) -> Result<Vec<(usize, [u32; 2], usize)>> {
        let mut out = vec![];
        let mut observed = std::collections::BTreeMap::new();
        for e in data {
            if e.kind >= 2
                || e.ports.iter().any(|x| {
                    *x as usize >= m.config().vocab_size
                        || self.channels.contains(x)
                        || self.cue == *x
                })
            {
                return Err(Error::Value("invalid relation".into()));
            }
            for j in 0..3 {
                let id = 3 * e.kind + j;
                let x = others(e.ports, j);
                let y = e.ports[j] as usize;
                if observed.insert((id, x), y).is_some_and(|old| old != y) {
                    return Err(Error::Value("ambiguous relation port".into()));
                }
                out.push((id, x, y));
            }
        }
        if (0..6).any(|id| !out.iter().any(|r| r.0 == id)) {
            return Err(Error::Value("missing port".into()));
        }
        Ok(out)
    }
    /// Full-batch categorical routing: update existing coefficients by
    /// conditional log-likelihood with a uniform prior. No answer lookup.
    fn bind(&self, m: &mut GeneralCraLm, data: &[Example]) -> Result<()> {
        let w = self.check(m)?;
        let samples = self.samples(m, data)?;
        let mut scores = [0.; 24];
        for chunk in samples.chunks(32) {
            let rows: Vec<_> = chunk
                .iter()
                .flat_map(|&(_, x, _)| (0..4).map(move |r| self.prompt(x, r)))
                .collect();
            let f = self.scan(m, &rows)?;
            for (i, row) in f
                .logits()
                .data()
                .chunks_exact(m.config().vocab_size)
                .enumerate()
            {
                let (id, _, y) = chunk[i / 4];
                scores[4 * id + i % 4] += logprob(row, y) / samples.len() as f64;
            }
        }
        let mut v = vec![0.; 2 * w + 26];
        v[2 * w..2 * w + 24].copy_from_slice(&scores);
        self.commit(m, &v)?;
        Ok(())
    }
    /// Fit against a temporary copy. Reject inconsistent bindings without
    /// damaging a previously working unit.
    pub fn fit(
        &self,
        m: &mut GeneralCraLm,
        data: &[Example],
        epochs: usize,
        lr: f64,
    ) -> Result<Vec<usize>> {
        let mut next = m.clone();
        let history = self.fit_inner(&mut next, data, epochs, lr)?;
        *m = next;
        Ok(history)
    }
    fn fit_inner(
        &self,
        m: &mut GeneralCraLm,
        data: &[Example],
        epochs: usize,
        lr: f64,
    ) -> Result<Vec<usize>> {
        let w = self.check(m)?;
        if !lr.is_finite() || lr <= 0. {
            return Err(Error::Value("bad learning rate".into()));
        }
        let samples = self.samples(m, data)?;
        self.bind(m, data)?;
        let routes = self.routes(m)?;
        let mut train = std::collections::BTreeMap::new();
        for (id, x, y) in samples {
            let key = self.prompt(x, routes[id]);
            if train.insert(key, y).is_some_and(|a| a != y) {
                return Err(Error::Value("conflicting routes".into()));
            }
        }
        let rows: Vec<_> = train.keys().copied().collect();
        let labels: Vec<_> = train.values().copied().collect();
        let f = self.scan(m, &rows)?;
        let n = m.config().vocab_size;
        let features: Vec<_> = (0..rows.len()).map(|i| hidden(&f, i, w)).collect();
        let logits: Vec<_> = f
            .logits()
            .data()
            .chunks_exact(n)
            .map(|x| x.to_vec())
            .collect();
        let mut errors = vec![0; n];
        for (z, &y) in logits.iter().zip(&labels) {
            if best(z) != y {
                errors[y] += 1;
            }
        }
        let mut addresses: Vec<_> = (0..n).collect();
        addresses.sort_by_key(|&i| std::cmp::Reverse(errors[i]));
        let ids = [addresses[0], addresses[1]];
        let mut history = vec![errors.iter().sum()];
        let mut weights = vec![0.; 2 * w];
        for _ in 0..epochs {
            let mut bad = 0;
            for ((x, z), &y) in features.iter().zip(&logits).zip(&labels) {
                let mut values = z.clone();
                adjust(&mut values, x, &weights, ids);
                bad += usize::from(best(&values) != y);
                let j = (0..n)
                    .filter(|i| *i != y)
                    .max_by(|&a, &b| values[a].total_cmp(&values[b]))
                    .unwrap();
                let gap = values[j] - values[y] + 0.5;
                if gap <= 0. {
                    continue;
                }
                let count = ids.iter().filter(|&&i| i == j || i == y).count();
                for (v, &id) in ids.iter().enumerate() {
                    if id != y && id != j {
                        continue;
                    }
                    let scale = lr * gap / (count as f64) * (if id == y { 1. } else { -1. });
                    for k in 0..w {
                        weights[v * w + k] += scale * x[k];
                    }
                }
            }
            history.push(bad);
            if bad == 0 {
                break;
            }
        }
        let mut state = self.bank(m);
        for i in 0..2 {
            state[2 * w + 24 + i] = ids[i] as f64;
        }
        state[..2 * w].copy_from_slice(&weights);
        self.commit(m, &state)?;
        let out = self.predict(m, &rows)?;
        history.push(
            out.iter()
                .zip(labels)
                .filter(|(x, y)| **x as usize != *y)
                .count(),
        );
        Ok(history)
    }
    pub fn remove_residual(&self, m: &mut GeneralCraLm) -> Result<()> {
        let w = self.check(m)?;
        let mut v = self.bank(m);
        v[..2 * w].fill(0.);
        self.commit(m, &v)
    }
    fn predict(&self, m: &GeneralCraLm, rows: &[[u32; 3]]) -> Result<Vec<u32>> {
        let f = self.scan(m, rows)?;
        let w = m.config().width;
        let n = m.config().vocab_size;
        let state = self.bank(m);
        let ids = [0, 1].map(|i| state[2 * w + 24 + i].round() as usize);
        if ids.iter().any(|&x| x >= n) {
            return Err(Error::Value("unbound readout".into()));
        }
        let weights = &state[..2 * w];
        Ok(f.logits()
            .data()
            .chunks_exact(n)
            .enumerate()
            .map(|(i, z)| {
                let mut v = z.to_vec();
                adjust(&mut v, &hidden(&f, i, w), &weights, ids);
                best(&v) as u32
            })
            .collect())
    }
}
fn hidden(f: &WorkingForward, i: usize, w: usize) -> Vec<f64> {
    let row = |t| &f.state(t).unwrap().data()[i * w..(i + 1) * w];
    let mut x: Vec<_> = (0..w).map(|k| row(0)[k] * row(2)[k] + row(3)[k]).collect();
    let norm = x.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-12);
    for a in &mut x {
        *a /= norm;
    }
    x
}
fn adjust(z: &mut [f64], x: &[f64], w: &[f64], ids: [usize; 2]) {
    for (j, &id) in ids.iter().enumerate() {
        z[id] += x
            .iter()
            .zip(&w[j * x.len()..])
            .map(|(a, b)| a * b)
            .sum::<f64>();
    }
}
fn others<T: Copy>(v: [T; 3], j: usize) -> [T; 2] {
    match j {
        0 => [v[1], v[2]],
        1 => [v[0], v[2]],
        _ => [v[0], v[1]],
    }
}

/// A relation connects three object identities. Equal values need not denote
/// the same object. The caller supplies connectivity, not an execution order.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub kind: usize,
    pub nodes: [usize; 3],
}
#[derive(Debug, PartialEq, serde::Serialize)]
pub enum Outcome {
    Complete,
    Underdetermined,
    Conflict,
}
#[derive(Debug, serde::Serialize)]
pub struct Solve {
    /// Forward consistency and the stronger all-port audit are separate.
    pub status: Outcome,
    pub cross_consistent: bool,
    pub values: Vec<Option<u32>>,
    pub reads: Vec<(usize, usize, u32)>,
}
impl Unit {
    pub fn solve(&self, m: &GeneralCraLm, edges: &[Edge], known: &[Option<u32>]) -> Result<Solve> {
        let routes = self.routes(m)?;
        let valid = |x: u32| {
            (x as usize) < m.config().vocab_size && !self.channels.contains(&x) && x != self.cue
        };
        if edges.is_empty()
            || edges
                .iter()
                .any(|e| e.kind >= 2 || e.nodes.iter().any(|&i| i >= known.len()))
            || known.iter().flatten().any(|&x| !valid(x))
        {
            return Err(Error::Value("invalid relation graph".into()));
        }
        let mut result = Solve {
            status: Outcome::Conflict,
            cross_consistent: false,
            values: known.to_vec(),
            reads: vec![],
        };
        loop {
            let mut jobs = vec![];
            for (i, e) in edges.iter().enumerate() {
                let values = e.nodes.map(|node| result.values[node]);
                for j in 0..3 {
                    if let (None, [Some(a), Some(b)]) = (values[j], others(values, j)) {
                        jobs.push((i, j, self.prompt([a, b], routes[3 * e.kind + j])));
                    }
                }
            }
            if jobs.is_empty() {
                break;
            }
            let rows: Vec<_> = jobs.iter().map(|x| x.2).collect();
            let predictions = self.predict(m, &rows)?;
            for ((i, j, _), y) in jobs.into_iter().zip(predictions) {
                result.reads.push((i, j, y));
                let dst = &mut result.values[edges[i].nodes[j]];
                if !valid(y) || dst.is_some_and(|old| old != y) {
                    return Ok(result);
                }
                *dst = Some(y);
            }
        }
        // Execute every completed edge forward even when inversion was needed.
        let mut rows = vec![];
        let mut expected = vec![];
        for e in edges {
            if let [Some(x), Some(y), Some(z)] = e.nodes.map(|node| result.values[node]) {
                let ports = [x, y, z];
                for j in 0..3 {
                    rows.push(self.prompt(others(ports, j), routes[3 * e.kind + j]));
                    expected.push(ports[j]);
                }
            }
        }
        if !rows.is_empty() {
            let predictions = self.predict(m, &rows)?;
            let matches: Vec<_> = predictions
                .into_iter()
                .zip(expected)
                .map(|(z, y)| z == y)
                .collect();
            if matches.iter().skip(2).step_by(3).any(|&ok| !ok) {
                return Ok(result);
            }
            result.cross_consistent =
                matches.iter().all(|ok| *ok) && !result.values.contains(&None);
        }
        result.status = if result.values.contains(&None) {
            Outcome::Underdetermined
        } else {
            Outcome::Complete
        };
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn setup() -> Result<(GeneralCraLm, Unit)> {
        let mut m = GeneralCraLm::fresh(30, 32, 8, 99)?;
        let u = Unit::allocate(&m, [10, 11], 14)?;
        u.initialize(&mut m)?;
        Ok((m, u))
    }
    #[test]
    fn released_weights_never_change_materialized_backbone() -> Result<()> {
        let (mut m, u) = setup()?;
        assert_eq!(u.ties.len(), 90);
        let before = u.shared(&m)?;
        let v: Vec<_> = (0..90).map(|i| i as f64).collect();
        u.commit(&mut m, &v)?;
        assert_eq!(u.bank(&m), v);
        let after = u.shared(&m)?;
        for (k, t) in before.weights().iter() {
            assert_eq!(t.data(), after.weights().tensor(k).unwrap().data());
        }
        Ok(())
    }
    #[test]
    fn refuses_ambiguous_examples_and_invalid_graphs() -> Result<()> {
        let (mut m, u) = setup()?;
        let data = [
            Example {
                kind: 0,
                ports: [1, 2, 3],
            },
            Example {
                kind: 0,
                ports: [1, 4, 3],
            },
            Example {
                kind: 1,
                ports: [2, 1, 1],
            },
        ];
        assert!(u.fit(&mut m, &data, 1, 1.).is_err());
        let e = Edge {
            kind: 0,
            nodes: [0, 1, 2],
        };
        assert!(u.solve(&m, &[e], &[None, None]).is_err());
        assert_eq!(
            u.solve(&m, &[e], &[None, Some(2), None])?.status,
            Outcome::Underdetermined
        );
        Ok(())
    }
    #[test]
    fn equal_values_are_not_shared_addresses() -> Result<()> {
        let (m, u) = setup()?;
        let e = Edge {
            kind: 0,
            nodes: [0, 1, 2],
        };
        let solved = u.solve(&m, &[e], &[Some(2), Some(2), None])?;
        assert_eq!(solved.reads.len(), 1);
        assert_eq!(solved.reads[0].1, 2);
        assert_eq!(solved.values[..2], [Some(2), Some(2)]);
        Ok(())
    }
}

/// Content addresses compiled from the same recurrent states as relation reads.
/// The caller supplies arbitrary record payloads at runtime.
pub struct Addresses(Vec<Vec<f64>>);
impl Unit {
    pub fn addresses(&self, m: &GeneralCraLm, keys: &[[u32; 3]]) -> Result<Addresses> {
        let f = self.scan(m, keys)?;
        Ok(Addresses(
            (0..keys.len())
                .map(|i| hidden(&f, i, m.config().width))
                .collect(),
        ))
    }
}
impl Addresses {
    pub fn retrieve<T: Copy>(&self, query: usize, records: &[T]) -> Option<T> {
        if records.len() != self.0.len() {
            return None;
        }
        let q = self.0.get(query)?;
        let mut score = f64::NEG_INFINITY;
        let mut answer = None;
        for (k, v) in self.0.iter().zip(records) {
            let s = q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>();
            if !s.is_finite() {
                return None;
            }
            if s > score {
                score = s;
                answer = Some(*v)
            } else if s == score {
                answer = None
            }
        }
        answer
    }
}
pub mod dispute;

pub mod fold;
