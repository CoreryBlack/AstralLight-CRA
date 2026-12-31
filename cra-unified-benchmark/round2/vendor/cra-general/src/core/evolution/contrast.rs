//! A local distinction must have an observed witness on both sides.
//! The partition is a disposable index. Its only authority is the sequence
//! of real outcomes and forecasts sealed before those outcomes.
use super::{
    ReadMode, Transfer,
    transfer::{Evidence, Layout, Orders, Stamp},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Two roles in the original method, independent of their current positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Relation(pub usize, pub usize);

impl Relation {
    fn read(self, p: &Layout) -> bool {
        p.0[self.0] < p.0[self.1]
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Distinction {
    pub relation: Relation,
    pub before: bool,
    /// Events which gave opposite answers on the same material.
    pub witnesses: [u64; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContextReport {
    pub conditions: Vec<Distinction>,
    pub observations: usize,
    pub forecast: Option<bool>,
    pub validated: bool,
    /// Event which independently tested this particular context.
    pub checked_at: Option<u64>,
}

impl ContextReport {
    pub(super) fn seal(&self) -> Option<Stamp> {
        Some(seal(&self.conditions, self.forecast?))
    }
}

// A check for a lost or replaced distinction must not validate its successor.
fn seal(path: &[Distinction], outcome: bool) -> Stamp {
    let mut h = Sha256::new();
    h.update([u8::from(outcome)]);
    for d in path {
        h.update([d.relation.0 as u8, d.relation.1 as u8, u8::from(d.before)]);
        for t in d.witnesses {
            h.update(t.to_le_bytes());
        }
    }
    h.finalize().into()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Representation {
    /// (unit, port, role in the original method)
    pub roots: Vec<(u64, usize, usize)>,
    pub contexts: Vec<ContextReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Witness {
    /// Hash of every sensory address in canonical role order, without the target.
    pub material: Stamp,
    pub started: u64,
    pub completed: u64,
    pub forecast: Option<Stamp>,
}

#[derive(Default, Debug, Clone)]
pub(super) struct Partition(Vec<Cell>);

#[derive(Default, Debug, Clone)]
struct Cell {
    path: Vec<Distinction>,
    // Indices into the owning case. Never persist this cache.
    members: Vec<usize>,
    forecast: Option<bool>,
    checked_at: Option<u64>,
}

fn evidence(x: &Evidence) -> &Witness {
    x.witness.as_ref().expect("resolved witness")
}

impl Layout {
    fn distance(&self, other: &Self) -> usize {
        self.reversals()
            .iter()
            .zip(other.reversals())
            .map(|(a, b)| (a ^ b).count_ones() as usize)
            .sum()
    }

    /// The only changed relation, or no defensible attribution.
    fn isolated(&self, other: &Self) -> Option<Relation> {
        let mut axis = None;
        for (i, (a, b)) in self.reversals().iter().zip(other.reversals()).enumerate() {
            let d = a ^ b;
            if d == 0 {
                continue;
            }
            if axis.is_some() || d.count_ones() != 1 {
                return None;
            }
            axis = Some(Relation(i, d.trailing_zeros() as usize));
        }
        axis
    }

    /// A path of single observable changes. Common relations never change.
    fn between(&self, other: &Self) -> Vec<Self> {
        let mut p = self.clone();
        let mut out = vec![];
        for rank in 0..self.0.len() {
            let i = other.0.iter().position(|&r| r == rank).unwrap();
            while p.0[i] > rank {
                let j = p.0.iter().position(|&r| r + 1 == p.0[i]).unwrap();
                p.0.swap(i, j);
                if &p != other {
                    out.push(p.clone());
                }
            }
        }
        out
    }
}

impl Cell {
    fn contains(&self, layout: &Layout) -> bool {
        self.path
            .iter()
            .all(|d| d.relation.read(layout) == d.before)
    }

    fn contrasts<'a>(
        &'a self,
        orders: &'a Orders,
    ) -> impl Iterator<Item = (&'a Evidence, &'a Evidence)> {
        self.members.iter().enumerate().flat_map(move |(k, &i)| {
            let a = &orders.0[i];
            self.members[..k].iter().filter_map(move |&j| {
                let b = &orders.0[j];
                (a.blocked != b.blocked && evidence(a).material == evidence(b).material)
                    .then_some((a, b))
            })
        })
    }

    // Replay in receipt order. Each observed single difference refines only
    // the still-indistinguishable histories. There is no catalogue of
    // compositions or table of outcomes for unobserved conditions.
    fn refine(mut self, orders: &Orders, cells: &mut Vec<Cell>) {
        let split = self.contrasts(orders).find_map(|(a, b)| {
            let relation = a.layout.isolated(&b.layout)?;
            Some((relation, [evidence(b).completed, evidence(a).completed]))
        });
        if let Some((relation, witnesses)) = split {
            for before in [false, true] {
                let mut path = self.path.clone();
                path.push(Distinction {
                    relation,
                    before,
                    witnesses,
                });
                let members = self
                    .members
                    .iter()
                    .copied()
                    .filter(|&i| relation.read(&orders.0[i].layout) == before)
                    .collect();
                Self {
                    path,
                    members,
                    ..Self::default()
                }
                .refine(orders, cells);
            }
            return;
        }
        if !self.path.is_empty()
            && !orders
                .0
                .iter()
                .any(|x| x.disputed && self.contains(&x.layout))
        {
            let first = &orders.0[self.members[0]];
            let sign = !first.blocked;
            if self.members.iter().all(|&i| orders.0[i].blocked != sign) {
                self.forecast = Some(sign);
                let born = self.path.iter().map(|d| d.witnesses[1]).max().unwrap();
                // Distinct layout, forecast *before* the first consequence
                // on it, and after the whole path was already established.
                let prediction = seal(&self.path, sign);
                self.checked_at = self.members.iter().skip(1).find_map(|&i| {
                    let w = evidence(&orders.0[i]);
                    (w.started > born
                        && w.forecast == Some(prediction)
                        && w.started > evidence(first).completed)
                        .then_some(w.completed)
                });
            }
        }
        cells.push(self);
    }

    fn report(&self) -> ContextReport {
        ContextReport {
            conditions: self.path.clone(),
            observations: self.members.len(),
            forecast: self.forecast,
            validated: self.checked_at.is_some(),
            checked_at: self.checked_at,
        }
    }

    // Produce an unfamiliar context retaining exactly the distinctions
    // that led here. No outcome enters the construction.
    fn variation(&self, orders: &Orders) -> Option<Layout> {
        for &i in &self.members {
            let source = &orders.0[i].layout;
            let n = source.0.len();
            let mut pos = vec![n; n];
            for k in 0..n {
                let next = (0..n)
                    .filter(|&r| {
                        pos[r] == n
                            && self.path.iter().all(|d| {
                                let Relation(a, b) = d.relation;
                                let (u, v) = if d.before { (a, b) } else { (b, a) };
                                r != v || pos[u] < n
                            })
                    })
                    .max_by_key(|&r| source.0[r])?;
                pos[next] = k;
            }
            let p = Layout(pos);
            if orders.novel(&p) {
                return Some(p);
            }
            if let Some(p) = source
                .between(&p)
                .into_iter()
                .rev()
                .find(|p| orders.novel(p))
            {
                return Some(p);
            }
        }
        None
    }
}

impl Orders {
    fn novel(&self, p: &Layout) -> bool {
        p.valid(p.0.len()) && !self.0.iter().any(|x| x.layout == *p)
    }
}

impl Partition {
    pub fn build(orders: &Orders) -> Self {
        let mut members: Vec<_> = orders
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, x)| x.witness.as_ref().filter(|w| w.completed > 0).map(|_| i))
            .collect();
        members.sort_by_key(|&i| evidence(&orders.0[i]).completed);
        let mut cells = vec![];
        if !members.is_empty() {
            Cell {
                members,
                ..Cell::default()
            }
            .refine(orders, &mut cells);
        }
        Self(cells)
    }

    pub fn reports(&self) -> Vec<ContextReport> {
        self.0.iter().map(Cell::report).collect()
    }

    pub fn inspect(&self, p: &Layout) -> Option<ContextReport> {
        self.0
            .iter()
            .find(|c| !c.path.is_empty() && c.contains(p))
            .map(Cell::report)
    }

    pub fn gate(&self, p: &Layout, mode: ReadMode, prior: Transfer) -> Transfer {
        if !matches!(
            prior,
            Transfer::Inferred | Transfer::Open | Transfer::Conflict
        ) || matches!(mode, ReadMode::ObservedOnly | ReadMode::Pairwise)
        {
            return prior;
        }
        let Some(cell) = self.0.iter().find(|c| !c.path.is_empty() && c.contains(p)) else {
            return prior;
        };
        if let ReadMode::WithoutRelation(r) = mode {
            if cell.path.iter().any(|d| d.relation == r) {
                return prior;
            }
        }
        if cell.checked_at.is_none() {
            return prior;
        }
        if cell.forecast == Some(true) {
            Transfer::Local
        } else {
            Transfer::Excluded
        }
    }

    pub fn probe(&self, orders: &Orders) -> Option<(Layout, Option<Stamp>)> {
        // A shorter disagreement has fewer unresolved coordinates. Bisect it
        // with a real experiment. Neither endpoint is itself a new question.
        // An existing counterproposal that already isolates a single
        // difference needs no intermediate experiments.
        if let Some(first) = orders.0.first() {
            if let Some(p) = orders.challenge(first.layout.0.len()) {
                if let Some(m) = orders.0.iter().find_map(|x| {
                    let w = x.witness.as_ref()?;
                    (x.blocked && p.isolated(&x.layout).is_some()).then_some(w.material)
                }) {
                    return Some((p, Some(m)));
                }
            }
        }
        let mut closest = None;
        for c in &self.0 {
            for (a, b) in c.contrasts(orders) {
                let d = a.layout.distance(&b.layout);
                if closest.as_ref().is_some_and(|(best, _, _)| d >= *best) {
                    continue;
                }
                let p = a
                    .layout
                    .between(&b.layout)
                    .into_iter()
                    .filter(|p| orders.novel(p))
                    .min_by_key(|p| p.distance(&a.layout).abs_diff(p.distance(&b.layout)));
                if let Some(p) = p {
                    closest = Some((d, p, evidence(a).material));
                }
            }
        }
        if let Some((_, p, material)) = closest {
            return Some((p, Some(material)));
        }
        self.0
            .iter()
            .filter(|c| c.forecast.is_some() && c.checked_at.is_none())
            .find_map(|c| c.variation(orders))
            .map(|p| (p, None))
    }
}

impl super::Evolution {
    /// Case-local support, port provenance and positive/negative predictions.
    pub fn representations(&self) -> Vec<Representation> {
        self.population
            .inquiry
            .cases
            .iter()
            .filter(|c| c.active())
            .map(|c| Representation {
                roots: c.scope.roots.iter().copied().collect(),
                contexts: c.partition.reports(),
            })
            .collect()
    }
}
