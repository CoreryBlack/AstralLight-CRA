//! A failed consensus is evidence against the available representation,
//! not relative credit for any one of its paths. Keep the initial failure
//! separate from proposal selection and from later prospective checks.
use super::{
    Edge, Source,
    geometry::{distance, dot},
    memory::{MAX_ROLES, Population},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

const CASES: usize = 16;
const MAX_ANCHORS: usize = 131_072;
pub(super) const MAX_WAVE: usize = 32;
const CHECKS: usize = 3; // one selection, then two different prospective predictions
pub(super) const MAX_ERROR: f64 = 0.005;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DiscoveryStats {
    pub cases: usize,
    pub collisions: usize,
    pub retained: usize,
    pub scalars: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Discovery {
    #[default]
    Hnsw,
    /// Historical HNSW + order-only transfer and questions.
    Pairwise,
    Exact,
    Random(u64),
    /// Same retrieval, no propagation beyond retrieved units.
    SeedsOnly,
    /// Original direct assimilation on failed agreement.
    Disabled,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Finding {
    Opened,
    /// Two observations with the same old prediction disagree. No route yet.
    Unresolved,
    Proposed,
    Confirmed,
    Retained,
    Rejected,
    Repeated,
    /// Both methods explain the observation. No new permission to act.
    Ambiguous,
    Tentative,
    Transferred,
    Restricted,
    /// No available evidence slot. Preserve previously verified constraints.
    Capacity,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Survey {
    pub indexed: usize,
    pub distances: usize,
    pub retrieved: usize,
    pub seeds: usize,
    pub candidates: usize,
    /// Number that also reproduced the original, independently observed case.
    pub revisited: usize,
    pub checks: usize,
    pub applied: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transfer: Option<super::Transfer>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<super::ContextReport>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Scope {
    pub arity: usize,
    pub edges: BTreeSet<Edge>,
    /// (unit, role, unpadded sensory position), across the agreeing paths.
    pub roots: BTreeSet<(u64, usize, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Step {
    pub unit: u64,
    /// In the order of non-constant ports. Input indices are suffix-relative.
    pub sources: Vec<Source>,
}
pub(super) type Route = Vec<Step>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Counterexample {
    pub stimulus: Vec<f64>,
    pub answer: Vec<f64>,
    stamp: [u8; 32],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Case {
    pub counterexample: Option<Counterexample>,
    pub scope: Scope,
    pub when: u64,
    #[serde(default, skip_serializing_if = "super::transfer::Orders::empty")]
    pub orders: super::transfer::Orders,
    #[serde(skip)]
    pub partition: super::contrast::Partition,
    pub stimulus: Vec<f64>,
    pub anchor: Vec<f64>,
    pub answer: Vec<f64>,
    seen: Vec<[u8; 32]>,
    pub route: Route,
    pub collision: bool,
}
impl Case {
    pub fn checks(&self) -> usize {
        self.seen.len() - 1
    }
    pub fn active(&self) -> bool {
        self.checks() >= CHECKS
    }
    fn references(&self, id: u64) -> bool {
        self.scope.edges.iter().any(|e| e.from == id || e.to == id)
            || self.scope.roots.iter().any(|x| x.0 == id)
            || self.route.iter().any(|s| s.unit == id)
    }
}

#[derive(Clone, Debug)]
pub(super) struct Trial {
    pub analogy: Option<super::transfer::Analogy>,
    pub scope: Scope,
    pub stamp: [u8; 32],
    pub ticket: Option<u64>,
    pub stimulus: Vec<f64>,
    pub proposals: Vec<(Route, Vec<f64>, f64)>,
    pub applied: bool,
}

pub(super) fn relative(a: &[f64], b: &[f64]) -> f64 {
    distance(a, b) / (dot(a, a) + dot(b, b)).max(f64::MIN_POSITIVE)
}
pub(super) fn agrees(a: &[f64], b: &[f64]) -> bool {
    relative(a, b) <= 64. * f64::EPSILON
}

#[derive(Default, Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Inquiry {
    pub policy: Discovery,
    pub(super) cases: Vec<Case>,
}

impl Inquiry {
    pub fn is_default(&self) -> bool {
        self.policy == Discovery::Hnsw && self.cases.is_empty()
    }
    pub fn stats(&self) -> DiscoveryStats {
        DiscoveryStats {
            cases: self.cases.len(),
            collisions: self.cases.iter().filter(|c| c.collision).count(),
            retained: self.cases.iter().filter(|c| c.active()).count(),
            scalars: self.capacity(),
        }
    }
    pub fn forget(&mut self, unit: u64) {
        self.cases.retain(|c| !c.references(unit))
    }
    pub fn lookup(&self, s: &Scope) -> Option<&Case> {
        self.cases.iter().find(|c| c.scope == *s)
    }
    pub fn ticket(&self, s: &Scope) -> Option<u64> {
        self.lookup(s)
            .or_else(|| self.donor(s, super::ReadMode::Full).map(|x| x.0))
            .map(|c| c.when)
    }
    /// No shadow is evaluated with a target in scope. Selection is allowed
    /// to inspect an outcome. Confirmation must use the already chosen route.
    pub fn resolve(
        &mut self,
        t: &Trial,
        base: &[f64],
        actual: &[f64],
        now: u64,
    ) -> Option<Finding> {
        if let Some(outcome) = self.resolve_transfer(t, base, actual, now) {
            return Some(outcome);
        }
        let Some(i) = self.cases.iter().position(|c| c.scope == t.scope) else {
            let cost = t.stimulus.len() + 2 * base.len();
            if agrees(base, actual)
                || cost > MAX_ANCHORS
                || t.stimulus.is_empty()
                || t.stimulus.iter().chain(base).any(|x| x.abs() > 1e60)
            {
                return None;
            }
            while self.cases.len() == CASES || self.capacity() + cost > MAX_ANCHORS {
                let k = self
                    .cases
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, c)| (c.active(), c.when))?
                    .0;
                self.cases.remove(k);
            }
            self.cases.push(Case {
                counterexample: None,
                orders: Default::default(),
                partition: Default::default(),
                scope: t.scope.clone(),
                when: now,
                stimulus: t.stimulus.clone(),
                anchor: base.to_vec(),
                answer: actual.to_vec(),
                seen: vec![t.stamp],
                route: vec![],
                collision: false,
            });
            return Some(Finding::Opened);
        };
        let available = MAX_ANCHORS - self.capacity();
        let case = &mut self.cases[i];
        let different = !agrees(&case.answer, actual);
        let collision = agrees(&case.anchor, base) && different;
        // Re-observing the same input cannot independently confirm a method.
        // Inconsistent consequences for the exact trigger are not a new axis.
        if case.seen[0] == t.stamp && !different && !case.active() {
            return Some(Finding::Repeated);
        }
        if let Some(prior) = case.counterexample.as_ref().filter(|c| c.stamp == t.stamp) {
            if !agrees(&prior.answer, actual) {
                self.cases.remove(i);
                return Some(Finding::Rejected);
            }
            if !case.active() {
                return Some(Finding::Repeated);
            }
        }
        let old = relative(base, actual);
        let best = t
            .proposals
            .iter()
            .map(|(route, y, prior)| (route, relative(y, actual), prior))
            .filter(|(_, e, _)| *e <= MAX_ERROR && (*e < old || *e <= 64. * f64::EPSILON))
            .min_by(|a, b| (a.1 + a.2).total_cmp(&(b.1 + b.2)));
        let Some((method, _, _)) = best.filter(|_| !(case.seen[0] == t.stamp && different)) else {
            // Keep the pair through intervening unrelated experiences.
            // On the next distinct probe both observations must be explained.
            if collision
                && !agrees(base, actual)
                && case.route.is_empty()
                && case.counterexample.is_none()
                && case.seen[0] != t.stamp
                && !t.stimulus.is_empty()
                && t.stimulus.len() + actual.len() <= available
            {
                case.counterexample = Some(Counterexample {
                    stimulus: t.stimulus.clone(),
                    answer: actual.to_vec(),
                    stamp: t.stamp,
                });
                case.collision = true;
                case.when = now;
                return Some(Finding::Unresolved);
            }
            self.cases.remove(i);
            return Some(Finding::Rejected);
        };
        if case.active() {
            return Some(Finding::Retained);
        }
        if case.seen.contains(&t.stamp) || agrees(base, actual) {
            return Some(Finding::Repeated);
        }
        case.collision |= collision;
        case.seen.push(t.stamp);
        case.when = now;
        if case.route.is_empty() {
            case.route = method.clone();
            return Some(Finding::Proposed);
        }
        Some(if case.active() {
            Finding::Retained
        } else {
            Finding::Confirmed
        })
    }

    fn capacity(&self) -> usize {
        self.cases
            .iter()
            .map(|c| {
                c.stimulus.len()
                    + c.anchor.len()
                    + c.answer.len()
                    + c.counterexample
                        .as_ref()
                        .map_or(0, |e| e.stimulus.len() + e.answer.len())
            })
            .sum()
    }
    pub fn valid(&self, p: &Population, d: usize, width: usize, max_tokens: usize) -> bool {
        if self.cases.len() > CASES
            || self.capacity() > MAX_ANCHORS
            || (self.policy == Discovery::Disabled && !self.cases.is_empty())
        {
            return false;
        }
        let unit = |id| p.units.iter().find(|u| u.id == id);
        for (i, c) in self.cases.iter().enumerate() {
            let s = &c.scope;
            if !(2..=MAX_ROLES.min(max_tokens)).contains(&s.arity)
                || s.edges.is_empty()
                || s.edges.iter().any(|e| !p.links.contains_key(e))
                || s.roots.iter().any(|&(id, r, x)| {
                    x >= s.arity || !unit(id).is_some_and(|u| u.read.roles.contains(&r))
                })
                || (0..s.arity).any(|x| !s.roots.iter().any(|v| v.2 == x))
                || self.cases[..i].iter().any(|o| o.scope == *s)
                || c.when > p.clock
                || c.when < c.seen.len() as u64
                || !(1..=CHECKS + 1).contains(&c.seen.len())
                || c.seen.iter().collect::<BTreeSet<_>>().len() != c.seen.len()
                || c.stimulus.len() != s.arity * width
                || c.stimulus.iter().any(|x| x.abs() > 1e60)
                || c.anchor.len() != d
                || c.answer.len() != d
                || agrees(&c.anchor, &c.answer)
                || c.answer.iter().any(|x| x.abs() > 1e60)
                || c.anchor.iter().any(|x| x.abs() > 1e60)
                || (c.route.is_empty() != (c.seen.len() == 1))
                || c.route.len() > MAX_WAVE
                || !c.orders.valid(c)
                || (c.route.is_empty() && c.collision != c.counterexample.is_some())
                || c.counterexample.as_ref().is_some_and(|b| {
                    !c.collision
                        || b.stimulus.len() != c.stimulus.len()
                        || b.answer.len() != d
                        || b.stimulus.iter().chain(&b.answer).any(|v| v.abs() > 1e60)
                        || c.seen.contains(&b.stamp)
                        || agrees(&b.answer, &c.answer)
                        || agrees(&b.answer, &c.anchor)
                })
                || (self.policy == Discovery::SeedsOnly && c.route.len() > 1)
            {
                return false;
            }
            let mut used = BTreeSet::new();
            for (n, step) in c.route.iter().enumerate() {
                let Some(u) = unit(step.unit) else {
                    return false;
                };
                let roles = u.live_roles();
                if !(1..=2).contains(&roles.len()) || roles.len() != step.sources.len() {
                    return false;
                }
                for (role, source) in roles.into_iter().zip(&step.sources) {
                    match *source {
                        Source::Input(x) if step.sources.len() == 1 && x < s.arity => (),
                        Source::Internal(k)
                            if k < n
                                && p.links.contains_key(&Edge {
                                    from: c.route[k].unit,
                                    to: step.unit,
                                    role,
                                }) =>
                        {
                            used.insert(k);
                        }
                        _ => return false,
                    }
                }
            }
            if used.len() != c.route.len().saturating_sub(1) {
                return false;
            }
        }
        true
    }
}
