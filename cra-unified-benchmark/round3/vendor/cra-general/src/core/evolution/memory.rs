//! Persistent populations of sensory and consequence activations.
//! Topology changes only at a receipt boundary. There are no token IDs,
//! operation names, labels, expression trees or task-specific candidates.
use super::{
    Change, Edge, Report, UnitInfo,
    contact::{Budget, Reaction, Synapse},
    geometry::{Read, distance, dot},
};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub(super) type Coverage = u32;
pub(super) const MAX_ROLES: usize = Coverage::BITS as usize;
pub(super) const MAX_UNITS: usize = 32;
pub(super) const WINDOW: usize = 24;
pub(super) const MAX_EVENTS: u64 = 1 << 53;
pub(super) const MAX_VALUES: usize = 2_000_000;
// Keep conditional statistics from evicting the very units they depend on.
pub(super) const MAX_CONTACT_VALUES: usize = 262_144;
pub(super) const MAX_RECALL_VALUES: usize = 131_072;

/// The first part of effect is its subsequent address. The second part
/// is the activity in residual space associated with the observed outcome.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trace {
    pub when: u64,
    pub width: usize,
    pub keys: Vec<f64>,
    pub pair: Vec<f64>,
    pub effect: Vec<f64>,
}
impl Trace {
    pub fn arity(&self) -> usize {
        self.keys.len() / self.width
    }
    pub fn part(&self, i: usize) -> &[f64] {
        &self.keys[i * self.width..(i + 1) * self.width]
    }
    pub fn select(&self, roles: &[usize]) -> Vec<f64> {
        roles
            .iter()
            .flat_map(|&i| self.part(i).iter().copied())
            .collect()
    }
}

#[derive(Clone, Debug)]
pub(super) struct Unit {
    pub id: u64,
    pub rows: Vec<Trace>,
    pub read: Read,
}
impl Unit {
    pub fn new(id: u64, rows: Vec<Trace>) -> Self {
        let read = Read::from_traces(&rows);
        Self { id, rows, read }
    }
    /// Spend finite capacity on distinct sensory evidence. Compress the
    /// closest pair, keeping its more recent outcome. For an unchanged
    /// input this favors actual new evidence; irrelevant recency alone
    /// no longer displaces an otherwise unrepresented region.
    fn compact(&mut self) {
        while self.rows.len() > WINDOW {
            let mut closest = f64::INFINITY;
            let mut remove = 0;
            for (i, a) in self.rows.iter().enumerate() {
                for b in &self.rows[i + 1..] {
                    let d = distance(&a.keys, &b.keys);
                    if d < closest {
                        closest = d;
                        remove = i;
                    }
                }
            }
            self.rows.remove(remove);
        }
        self.read = Read::from_traces(&self.rows);
    }
    pub fn info(&self) -> UnitInfo {
        UnitInfo {
            id: self.id,
            witnesses: self.rows.len(),
            arity: self.rows[0].arity(),
            roles: self.read.roles.clone(),
            rank: self.read.rank,
            uses_pair: self.read.uses_pair,
            surprise: self.read.surprise,
        }
    }
    pub(super) fn live_roles(&self) -> Vec<usize> {
        self.read
            .roles
            .iter()
            .copied()
            .zip(&self.read.ports)
            .filter_map(|(r, p)| (p.rank() > 0).then_some(r))
            .collect()
    }
    pub fn strength(&self) -> f64 {
        // Unwitnessed interpolation carries little weight. Redundant evidence
        // increases precision. Inconsistent co-activations lower it.
        let n = self.rows.len() as f64;
        let surplus = (n - self.read.rank as f64).max(1.);
        surplus / (1. / n + n * self.read.surprise)
    }
    fn mismatch(&self, t: &Trace) -> f64 {
        self.read
            .ports
            .iter()
            .zip(&self.read.roles)
            .map(|(p, &i)| p.mismatch(t.part(i)))
            .sum::<f64>()
            / self.read.roles.len() as f64
    }

    // A split must be usable *before* seeing a consequence. For example,
    // dividing a noisy line into halves can reduce local error although
    // both halves fire for every input. Charge the error of the actual
    // competition between the two receptive fields on a common scale.
    fn competition_cost(&self, other: &Self) -> f64 {
        let mut rss = 0.;
        let mut total = 0.;
        for t in self.rows.iter().chain(&other.rows) {
            let matches = |u: &Self| {
                let r = &u.read;
                let port_gain = r
                    .roles
                    .iter()
                    .zip(&r.ports)
                    .map(|(&i, span)| affinity(span.mismatch(t.part(i))))
                    .product::<f64>();
                let strength =
                    port_gain * affinity(r.joint.mismatch(&t.select(&r.roles))) * u.strength();
                (if strength > 0. { r.roles.len() } else { 0 }, strength)
            };
            let a = matches(self);
            let b = matches(other);
            let choice = if a > b || (a == b && self.id < other.id) {
                self
            } else {
                other
            };
            let mut v = vec![0.; t.effect.len()];
            if a.0.max(b.0) > 0 {
                let read = &choice.read;
                let key = read.query(t);
                for ((coeff, &bias), w) in read
                    .contrast
                    .chunks_exact(key.len())
                    .zip(&read.bias)
                    .zip(&choice.rows)
                {
                    let scale = dot(coeff, &key) + bias;
                    for (x, y) in v.iter_mut().zip(&w.effect) {
                        *x += scale * y;
                    }
                }
            }
            rss += distance(&v, &t.effect);
            total += dot(&t.effect, &t.effect);
        }
        self.read.complexity()
            + other.read.complexity()
            + (self.rows.len() + other.rows.len()) as f64 * rss / total.max(f64::MIN_POSITIVE)
    }
    /// Each observed source axis can induce a local partition. Two
    /// separated activity patterns alone do not warrant a split. It must
    /// also explain more of the independently observed consequences.
    fn partition(&self, new_id: u64) -> Option<(Self, Self)> {
        if self.rows.len() < 4 || (!self.read.uses_pair && self.read.surprise < 1e-10) {
            return None;
        }
        let mut best = self.read.cost();
        let mut result = None;
        let mut tested = BTreeSet::new();
        for port in 0..self.rows[0].arity() {
            let mut diameter = 0.;
            let mut ends = None;
            for (i, a) in self.rows.iter().enumerate() {
                for b in &self.rows[..i] {
                    let d = distance(a.part(port), b.part(port));
                    if d > diameter {
                        diameter = d;
                        ends = Some((a.part(port), b.part(port)));
                    }
                }
            }
            let Some((a, b)) = ends else { continue };
            let split = self
                .rows
                .iter()
                .map(|x| distance(x.part(port), a) < distance(x.part(port), b))
                .collect::<Vec<_>>();
            let count = split.iter().filter(|&&s| s).count();
            if count < 2 || count + 2 > self.rows.len() || !tested.insert(split.clone()) {
                continue;
            }
            let (mut l, mut r) = (vec![], vec![]);
            for (x, side) in self.rows.iter().zip(split) {
                if side {
                    l.push(x.clone())
                } else {
                    r.push(x.clone())
                }
            }
            // The older branch keeps its identity.
            if l[0].when > r[0].when {
                std::mem::swap(&mut l, &mut r);
            }
            let left = Self::new(self.id, l);
            let right = Self::new(new_id, r);
            let cost = left.competition_cost(&right);
            if cost + 1e-9 < best {
                best = cost;
                result = Some((left, right));
            }
        }
        result
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct Population {
    pub clock: u64,
    pub next_id: u64,
    pub units: Vec<Unit>,
    pub links: BTreeMap<Edge, Synapse>,
    pub inquiry: super::discovery::Inquiry,
    // Immutable derived cache, shared by forks until the first sensory edit.
    pub index: std::sync::Arc<std::sync::OnceLock<super::hnsw::Index>>,
}

/// Finite receptive field around the observed subspace. No scalar is an
/// equation-specific cutoff. The same metric is used for new input and
/// for the emergence of lateral links.
pub(super) fn affinity(mismatch: f64) -> f64 {
    (1. - 32. * mismatch).max(0.)
}

pub(super) struct Forecast<'a> {
    pub edges: &'a BTreeSet<Edge>,
    pub activity: Option<BTreeMap<Edge, Reaction<'a>>>,
    pub predicted: &'a [f64],
    pub complete: bool,
}

pub(super) struct Assessment {
    pub scores: Vec<f64>,
    pub finding: Option<super::Finding>,
    local: bool,
}

impl Population {
    pub fn reconnect(&mut self) {
        let mut fresh = BTreeMap::new();
        for from in &self.units {
            for to in &self.units {
                for (port, span) in to.read.ports.iter().enumerate() {
                    if from
                        .rows
                        .iter()
                        .any(|r| affinity(span.mismatch(&r.effect[..r.width])) > 0.)
                    {
                        let edge = Edge {
                            from: from.id,
                            to: to.id,
                            role: to.read.roles[port],
                        };
                        fresh.insert(edge, self.links.remove(&edge).unwrap_or_default());
                    }
                }
            }
        }
        self.links = fresh;
    }

    fn try_merge(&mut self, index: usize) -> Option<Change> {
        let anchor = &self.units[index];
        let mut best = 1e-9;
        let mut merge = None;
        for (j, other) in self.units.iter().enumerate() {
            if j == index || anchor.rows[0].arity() != other.rows[0].arity() {
                continue;
            }
            let mut all = anchor.rows.clone();
            all.extend_from_slice(&other.rows);
            all.sort_by_key(|x| x.when);
            // Account for all witnesses before enforcing the storage window.
            let joint = Unit::new(anchor.id.min(other.id), all);
            let benefit = anchor.competition_cost(other) - joint.read.cost();
            if benefit > best {
                best = benefit;
                merge = Some((j, joint));
            }
        }
        let (j, mut joint) = merge?;
        let change = Change::Merged {
            retained: joint.id,
            absorbed: anchor.id.max(self.units[j].id),
        };
        if joint.rows.len() > WINDOW {
            joint.compact();
        }
        self.inquiry.forget(self.units[j].id);
        self.units[index.min(j)] = joint;
        self.units.remove(index.max(j));
        Some(change)
    }

    fn assimilate(&mut self, t: Trace, owner: Option<usize>, changes: &mut Vec<Change>) {
        let closest = owner.or_else(|| {
            self.units
                .iter()
                .enumerate()
                .filter(|(_, u)| u.rows[0].arity() == t.arity())
                .min_by(|(_, a), (_, b)| a.mismatch(&t).total_cmp(&b.mismatch(&t)))
                .map(|(i, _)| i)
        });
        let Some(i) = closest else {
            self.next_id += 1;
            self.units.push(Unit::new(self.next_id, vec![t]));
            changes.push(Change::Born(self.next_id));
            return;
        };
        self.inquiry.forget(self.units[i].id);
        let unit = &mut self.units[i];
        unit.rows.push(t);
        unit.compact();
        if let Some((old, new)) = unit.partition(self.next_id + 1) {
            self.next_id += 1;
            changes.push(Change::Split {
                parent: old.id,
                child: new.id,
            });
            self.units[i] = old;
            self.units.push(new);
        } else if let Some(event) = self.try_merge(i) {
            changes.push(event);
        }
    }

    fn constrain(&mut self, changes: &mut Vec<Change>) {
        while self.units.len() > MAX_UNITS || self.stored_values() > MAX_VALUES {
            let index = self
                .units
                .iter()
                .enumerate()
                .min_by_key(|(_, u)| u.rows.last().map(|x| x.when))
                .map(|(i, _)| i)
                .unwrap();
            let id = self.units.remove(index).id;
            self.inquiry.forget(id);
            changes.push(Change::Expired(id));
        }
    }
    pub fn context_values(&self) -> usize {
        self.links.values().map(Synapse::scalars).sum()
    }
    pub fn recall_values(&self) -> usize {
        self.links.values().map(|s| s.recall.scalars()).sum()
    }
    pub fn stored_values(&self) -> usize {
        self.units
            .iter()
            .flat_map(|u| &u.rows)
            .map(|x| x.keys.len() + x.pair.len() + x.effect.len())
            .sum()
    }

    /// Contrast already emitted predictions conditioned on the same
    /// observations. An unchosen prediction is never stored as an event.
    /// Links shared by all paths receive only absolute agreement: there
    /// is no evidence here for which shared link caused the outcome.
    pub(super) fn assess(
        &mut self,
        forecasts: &[Forecast<'_>],
        actual: &[f64],
        width: usize,
        trial: Option<&super::discovery::Trial>,
    ) -> Result<Assessment> {
        // An applicability test compares two complete methods. It cannot
        // assign blame to a shared computation inside either one.
        let local = self.inquiry.policy != super::Discovery::Pairwise
            && trial.is_some_and(|t| t.analogy.is_some());
        let mut scores = vec![];
        let mut affected = BTreeSet::new();
        for f in forecasts {
            let norm = dot(actual, actual) + dot(f.predicted, f.predicted);
            let error = distance(actual, f.predicted) / norm.max(f64::MIN_POSITIVE);
            if !error.is_finite() {
                return Err(Error::NonFinite("native feedback".into()));
            }
            scores.push((1. - error / 2.).clamp(0., 1.));
            if f.complete && !local {
                affected.extend(f.edges.iter().copied());
            }
        }
        let mut available = Budget {
            moments: MAX_CONTACT_VALUES - self.context_values(),
            episodes: MAX_RECALL_VALUES - self.recall_values(),
        };
        for edge in affected {
            let mut source = None;
            let (mut present, mut absent): (f64, Option<f64>) = (0., None);
            for (f, &score) in forecasts.iter().zip(&scores) {
                if !f.complete {
                    continue;
                }
                if f.edges.contains(&edge) {
                    if source.is_none() || score > present {
                        source = Some(f);
                        present = score;
                    }
                } else {
                    absent = Some(absent.unwrap_or_default().max(score));
                }
            }
            if let Some(link) = self.links.get_mut(&edge) {
                link.observations += 1;
                if let (Some(activity), Some(other)) =
                    (source.and_then(|f| f.activity.as_ref()), absent)
                {
                    if present != other {
                        link.contrast(
                            width,
                            activity.get(&edge).copied(),
                            present - other,
                            self.clock + 1,
                            &mut available,
                        )?;
                    }
                }
                link.agreement += absent.map_or(present, |other| 0.5 + 0.5 * (present - other));
            }
        }
        self.clock += 1;
        let finding = trial.and_then(|t| {
            self.inquiry.resolve(
                t,
                forecasts[usize::from(t.applied)].predicted,
                actual,
                self.clock,
            )
        });
        Ok(Assessment {
            scores,
            finding,
            local,
        })
    }

    pub fn receive(
        &mut self,
        t: Trace,
        forecasts: &[Forecast<'_>],
        trial: Option<&super::discovery::Trial>,
    ) -> Result<Report> {
        if self.clock >= MAX_EVENTS || t.when != self.clock + 1 {
            return Err(Error::Overflow("native observation count".into()));
        }
        let mut changes = vec![];
        let observed_inputs = t.arity();
        let prior: BTreeSet<_> = self.links.keys().copied().collect();
        let Assessment {
            scores,
            finding,
            local,
        } = self.assess(forecasts, &t.effect[t.width..], t.width, trial)?;
        // Avoid storing an entire composite example if an existing path
        // already accounts for it up to floating point roundoff.
        let explained = forecasts
            .iter()
            .zip(&scores)
            .any(|(f, &s)| f.complete && !f.edges.is_empty() && 1. - s <= 64. * f64::EPSILON);
        // Correct composition is evidence for its links, not a reason to
        // starve an existing direct representation of new observations.
        // Only refresh an exact sensory witness. Never create a new direct
        // shortcut on a successful composition or label its intermediate steps.
        let owner = if explained {
            self.units
                .iter()
                .enumerate()
                .filter_map(|(i, unit)| {
                    unit.rows
                        .iter()
                        .rev()
                        .find(|w| w.keys == t.keys)
                        .map(|w| (w.when, i))
                })
                .max()
                .map(|(_, i)| i)
        } else {
            None
        };
        // While an alternative is being checked, do not let a direct
        // whole-input shortcut erase the disagreement we need to test.
        let investigating = finding.is_some_and(|f| f != super::Finding::Rejected);
        if !investigating && (!explained || owner.is_some()) {
            self.index = Default::default();
            self.assimilate(t, owner, &mut changes);
            self.constrain(&mut changes);
            if self.units.iter().any(|x| {
                !x.read.surprise.is_finite() || x.read.contrast.iter().any(|v| !v.is_finite())
            }) {
                return Err(Error::NonFinite("native activity".into()));
            }
            // An ID can survive while the population it represents changes.
            // Old link preference cannot silently transfer to a new partition.
            for change in &changes {
                let id = match *change {
                    Change::Split { parent, .. } => parent,
                    Change::Merged { retained, .. } => retained,
                    _ => continue,
                };
                self.links.retain(|e, _| e.from != id && e.to != id);
            }
            self.reconnect();
        }
        let now: BTreeSet<_> = self.links.keys().copied().collect();
        Ok(Report {
            event: self.clock,
            observed_inputs,
            changes,
            formed: now.difference(&prior).copied().collect(),
            lost: prior.difference(&now).copied().collect(),
            credited: forecasts
                .first()
                .filter(|f| f.complete && !local)
                .map(|f| f.edges.iter().copied().collect())
                .unwrap_or_default(),
            finding,
            refreshed_direct: !investigating && owner.is_some(),
            compared: forecasts.len(),
            agreement: scores.first().copied(),
        })
    }
}
