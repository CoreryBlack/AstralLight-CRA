//! A change of presentation can leave all port bindings intact. Treat
//! reuse as a prediction to test, never as a consequence of matching alone.
use super::{
    Finding, ReadMode, Source,
    discovery::{Case, Inquiry, MAX_ERROR, Route, Scope, Trial, relative},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

const MAX_LAYOUTS: usize = 24;
const WITNESSES: usize = 2;
pub(super) type Stamp = [u8; 32];

/// Position in the new presentation of each old sensory object.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Layout(pub Vec<usize>);

impl Scope {
    fn roles(&self) -> Vec<Vec<(u64, usize)>> {
        let mut signatures = vec![vec![]; self.arity];
        for &(unit, port, index) in &self.roots {
            signatures[index].push((unit, port));
        }
        signatures
    }

    // An ambiguous correspondence is not repaired by comparing numerical values.
    // The same value can occur at two distinct input positions.
    fn alignment(&self, target: &Scope) -> Option<Layout> {
        if self.arity != target.arity || self.edges != target.edges || self == target {
            return None;
        }
        let target_roles = target.roles();
        let mut used = BTreeSet::new();
        let mut positions = vec![];
        for role in self.roles() {
            let mut matches = target_roles.iter().enumerate().filter(|(_, r)| **r == role);
            let (index, _) = matches.next()?;
            if role.is_empty() || matches.next().is_some() || !used.insert(index) {
                return None;
            }
            positions.push(index);
        }
        Some(Layout(positions))
    }
}

impl Layout {
    pub fn rebind(&self, route: &Route) -> Route {
        let mut next = route.clone();
        for step in &mut next {
            for source in &mut step.sources {
                if let Source::Input(i) = source {
                    *i = self.0[*i]
                }
            }
        }
        next
    }
    pub(super) fn valid(&self, n: usize) -> bool {
        self.0.len() == n
            && self.0.iter().copied().ne(0..n)
            && self
                .0
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .eq(0..n)
    }

    // Bit j in row i denotes that roles i and j were observed in reverse order.
    pub(super) fn reversals(&self) -> Vec<u32> {
        let mut rows = vec![0; self.0.len()];
        for (i, &x) in self.0.iter().enumerate() {
            for (j, &y) in self.0.iter().enumerate().skip(i + 1) {
                if y < x {
                    rows[i] |= 1 << j;
                }
            }
        }
        rows
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Transfer {
    /// An order change still needs independent consequences.
    Open,
    /// Supported in this exact binding.
    Observed,
    /// All its reversed pairs have support elsewhere.
    Inferred,
    /// Real feedback ruled out this application.
    Blocked,
    /// A rejected combination fits the inferred order. Stop extrapolating.
    Conflict,
    /// An independently checked local context licenses a new presentation.
    Local,
    /// An independently checked local context rules out this transfer.
    Excluded,
    /// Diagnostic intervention only.
    Forced,
}
impl Transfer {
    pub(super) fn writes(self) -> bool {
        matches!(
            self,
            Self::Observed | Self::Inferred | Self::Local | Self::Forced
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Evidence {
    pub layout: Layout,
    confirmed: Vec<Stamp>,
    pub blocked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub witness: Option<super::contrast::Witness>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disputed: bool,
}
impl Evidence {
    fn verified(&self) -> bool {
        self.confirmed.len() == WITNESSES && !self.blocked
    }
    fn open(&self) -> bool {
        !self.blocked && !self.verified()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Orders(pub Vec<Evidence>);

impl Orders {
    pub fn empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn valid(&self, case: &Case) -> bool {
        let mut times = BTreeSet::new();
        self.0.len() <= MAX_LAYOUTS
            && (self.empty()
                || (case.active()
                    && case
                        .scope
                        .roles()
                        .into_iter()
                        .collect::<BTreeSet<_>>()
                        .len()
                        == case.scope.arity))
            && self.0.iter().enumerate().all(|(i, x)| {
                x.layout.valid(case.scope.arity)
                    && x.witness.as_ref().is_none_or(|w| {
                        !x.disputed
                            && w.started > 0
                            && times.insert(w.started)
                            && w.started <= case.when
                            && if x.open() {
                                w.completed == 0 && x.confirmed.len() == 1
                            } else {
                                w.completed <= case.when
                                    && if x.blocked {
                                        w.completed == w.started
                                    } else {
                                        w.completed > w.started && times.insert(w.completed)
                                    }
                            }
                    })
                    && !self.0[..i].iter().any(|y| y.layout == x.layout)
                    && x.confirmed.len() <= WITNESSES
                    && !(x.blocked && x.confirmed.len() == WITNESSES)
                    && x.confirmed.iter().collect::<BTreeSet<_>>().len() == x.confirmed.len()
            })
    }
    fn status(&self, layout: &Layout, mode: ReadMode) -> Transfer {
        if mode == ReadMode::ForceTransfer {
            return Transfer::Forced;
        }
        if let Some(local) = self.0.iter().find(|x| &x.layout == layout) {
            if local.blocked {
                return Transfer::Blocked;
            }
            if local.verified() {
                return Transfer::Observed;
            }
        }
        if mode == ReadMode::ObservedOnly {
            return Transfer::Open;
        }
        let varied = self.variations(layout.0.len());
        let covered = |p: &Layout| p.reversals().iter().zip(&varied).all(|(r, v)| r & !v == 0);
        if !covered(layout) {
            return Transfer::Open;
        }
        // A higher-order exception refutes the conjunction of pairwise
        // constraints. Keep direct observations and retract extrapolations.
        if self.0.iter().any(|x| x.blocked && covered(&x.layout)) {
            Transfer::Conflict
        } else {
            Transfer::Inferred
        }
    }
    fn variations(&self, n: usize) -> Vec<u32> {
        // Learn a partial order. Keep every precedence relation which
        // has never been reversed in independently confirmed presentations.
        let mut varied = vec![0; n];
        for x in self.0.iter().filter(|x| x.verified()) {
            for (v, b) in varied.iter_mut().zip(x.layout.reversals()) {
                *v |= b
            }
        }
        varied
    }

    /// Give a past failure priority when breaking ties in a topological sort.
    /// This constructs a new input the current partial order predicts is safe,
    /// while retaining as much of the rejected presentation as the sort allows.
    pub(super) fn challenge(&self, n: usize) -> Option<Layout> {
        if self.0.len() == MAX_LAYOUTS || !self.0.iter().any(|e| e.verified()) {
            return None;
        }
        let varied = self.variations(n);
        self.0.iter().filter(|x| x.blocked).find_map(|x| {
            let mut pos = vec![n; n];
            for next in 0..n {
                let i = (0..n)
                    .filter(|&i| {
                        pos[i] == n && (0..i).all(|j| pos[j] < n || varied[j] & (1 << i) != 0)
                    })
                    .min_by_key(|&i| x.layout.0[i])?;
                pos[i] = next;
            }
            let p = Layout(pos);
            (p.valid(n) && self.status(&p, ReadMode::Full) == Transfer::Inferred).then_some(p)
        })
    }

    fn record(
        &mut self,
        test: &Analogy,
        verdict: Option<bool>,
        event: Option<u64>,
    ) -> Option<Finding> {
        let i = if let Some(i) = self.0.iter().position(|x| x.layout == test.layout) {
            i
        } else {
            if self.0.len() == MAX_LAYOUTS {
                // Forget an open question before dropping a constraint.
                let i = self.0.iter().position(Evidence::open).or_else(|| {
                    if verdict == Some(false) {
                        self.0.iter().position(Evidence::verified)
                    } else {
                        None
                    }
                })?;
                self.0.remove(i);
            }
            self.0.push(Evidence {
                layout: test.layout.clone(),
                confirmed: vec![],
                blocked: false,
                witness: None,
                disputed: false,
            });
            self.0.len() - 1
        };
        let x = &mut self.0[i];
        // A changed outcome for a fixed presentation is not evidence
        // about order. Do not use it to establish another distinction.
        let start = |completed| {
            event.map(|now| super::contrast::Witness {
                material: test.material,
                forecast: test.forecast,
                started: now,
                completed,
            })
        };
        match verdict {
            None => Some(Finding::Ambiguous),
            Some(false) => {
                if !x.confirmed.is_empty() {
                    x.disputed = true;
                    x.witness = None;
                } else if !x.blocked && !x.disputed {
                    x.witness = start(event.unwrap_or_default());
                }
                x.blocked = true;
                x.confirmed.clear();
                Some(Finding::Restricted)
            }
            Some(true) => {
                if x.verified() {
                    return Some(Finding::Transferred);
                }
                if x.confirmed.contains(&test.object) {
                    return Some(Finding::Repeated);
                }
                if x.blocked {
                    x.disputed = true;
                    x.witness = None;
                } else if x.confirmed.is_empty() && !x.disputed {
                    x.witness = start(0);
                }
                x.confirmed.push(test.object);
                if x.confirmed.len() == WITNESSES {
                    x.blocked = false;
                    if let Some(w) = &mut x.witness {
                        w.completed = event?;
                    }
                    Some(Finding::Transferred)
                } else {
                    Some(Finding::Tentative)
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Analogy {
    pub layout: Layout,
    // Digest only the actual inputs of the transferred method, not cue positions.
    pub object: Stamp,
    pub material: Stamp,
    pub forecast: Option<Stamp>,
    pub status: Transfer,
    pub gap: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TransferStats {
    pub open: usize,
    pub verified: usize,
    pub blocked: usize,
}

impl Inquiry {
    pub fn transfer_stats(&self) -> TransferStats {
        let mut stats = TransferStats::default();
        for x in self.cases.iter().flat_map(|c| &c.orders.0) {
            stats.verified += usize::from(x.verified());
            stats.open += usize::from(x.open());
            stats.blocked += usize::from(x.blocked);
        }
        stats
    }
    pub fn donor(&self, s: &Scope, mode: ReadMode) -> Option<(&Case, Layout, Transfer)> {
        if mode == ReadMode::ExactScope || self.lookup(s).is_some() {
            return None;
        }
        let mut sources = self
            .cases
            .iter()
            .filter(|c| c.active())
            .filter_map(|c| Some((c, c.scope.alignment(s)?)));
        let (case, layout) = sources.next()?;
        if sources.next().is_some() {
            return None;
        }
        let status = case.orders.status(&layout, mode);
        let status = case.partition.gate(&layout, mode, status);
        Some((case, layout, status))
    }
    pub fn resolve_transfer(
        &mut self,
        t: &Trial,
        base: &[f64],
        actual: &[f64],
        now: u64,
    ) -> Option<Finding> {
        let a = t.analogy.as_ref()?;
        let y = &t.proposals.first()?.1;
        let original = relative(base, actual) <= MAX_ERROR;
        let candidate = relative(y, actual) <= MAX_ERROR;
        let verdict = match (original, candidate) {
            (false, false) => return None, // let ordinary discovery handle a third explanation
            (true, true) => None,
            (_, ok) => Some(ok),
        };
        let donor = self.cases.iter_mut().find(|c| {
            Some(c.when) == t.ticket && c.scope.alignment(&t.scope).as_ref() == Some(&a.layout)
        })?;
        let event = (self.policy != super::Discovery::Pairwise).then_some(now);
        let outcome = donor
            .orders
            .record(a, verdict, event)
            .unwrap_or(Finding::Capacity);
        if event.is_some() {
            donor.partition = super::contrast::Partition::build(&donor.orders);
        }
        donor.when = now;
        Some(outcome)
    }
}

/// The caller supplies materials in their familiar form, not the questions
/// or their answers. The model recombines them and freezes both forecasts.
#[derive(Debug)]
pub struct Challenge<B> {
    pub input: B,
    pub pending: super::Pending,
    pub gap: f64,
    pub probes: usize,
}

impl super::Evolution {
    pub(crate) fn challenge<B>(
        &self,
        materials: &[B],
        budget: usize,
        mut assemble: impl FnMut(&B, &[usize]) -> crate::Result<Option<B>>,
        mut predict: impl FnMut(&B) -> crate::Result<Option<super::Pending>>,
    ) -> crate::Result<Option<Challenge<B>>> {
        let mut best: Option<Challenge<B>> = None;
        let mut probes = 0;
        let cases = &self.population.inquiry.cases;
        if budget == 0 || materials.is_empty() {
            return Ok(None);
        }
        // A successful extrapolation still needs independent checks.
        // Revisit unresolved evidence before generating new presentations.
        let mut questions = vec![];
        for case in cases {
            for v in case.orders.0.iter().filter(|v| v.open()) {
                questions.push((case, v.layout.clone(), v.confirmed.as_slice(), None));
            }
        }
        if questions.is_empty() {
            for case in cases {
                if case.orders.0.len() == MAX_LAYOUTS {
                    continue;
                }
                if let Some((layout, stamp)) = case.partition.probe(&case.orders) {
                    questions.push((case, layout, &[], stamp));
                } else if let Some(layout) = case.orders.challenge(case.scope.arity) {
                    questions.push((case, layout, &[], None));
                }
            }
        }
        if questions.is_empty() {
            return Ok(None);
        }
        'materials: for material in materials {
            for (case, layout, confirmed, stamp) in &questions {
                if probes == budget {
                    break 'materials;
                }
                // Invert the source-to-destination correspondence. No fixed
                // slot is treated as a number, variable, operator or label.
                let mut order = vec![0; layout.0.len()];
                for (src, &dst) in layout.0.iter().enumerate() {
                    order[dst] = src;
                }
                let Some(input) = assemble(material, &order)? else {
                    continue;
                };
                probes += 1;
                let Some(pending) = predict(&input)? else {
                    continue;
                };
                let Some(t) = pending.transfer_trial() else {
                    continue;
                };
                let Some(a) = &t.analogy else { continue };
                if t.ticket != Some(case.when)
                    || &a.layout != layout
                    || stamp.is_some_and(|s| a.material != s)
                    || !matches!(
                        a.status,
                        Transfer::Open
                            | Transfer::Conflict
                            | Transfer::Inferred
                            | Transfer::Local
                            | Transfer::Excluded
                    )
                    || confirmed.contains(&a.object)
                    || a.gap <= MAX_ERROR
                    || best.as_ref().is_some_and(|b| b.gap >= a.gap)
                {
                    continue;
                }
                let gap = a.gap;
                best = Some(Challenge {
                    input,
                    pending,
                    gap,
                    probes,
                });
            }
        }
        if let Some(chosen) = &mut best {
            chosen.probes = probes
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_identical_port_signatures_do_not_identify_two_distinct_objects() {
        let scope = |a, b, c| Scope {
            arity: 3,
            edges: BTreeSet::from([crate::core::evolution::Edge {
                from: 1,
                to: 2,
                role: 0,
            }]),
            roots: BTreeSet::from([(1, a, 0), (1, b, 1), (1, c, 2)]),
        };
        assert_eq!(scope(0, 0, 1).alignment(&scope(1, 0, 0)), None);
        assert_eq!(
            scope(0, 1, 2).alignment(&scope(2, 0, 1)),
            Some(Layout(vec![1, 2, 0]))
        );
    }
}
