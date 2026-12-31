//! A reversible change of alphabet for a previously useful role pattern.
//! Learn unordered inventories of symbols observed only as predecessors,
//! on both sides, or only as successors. Neither the pairing of symbols
//! nor the answer to an episode is retained.
use super::*;
use transfer::{Set, contains, insert};
const LEFT: usize = 0;
const BOTH: usize = 1;
const RIGHT: usize = 2;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Alphabet {
    roles: [Set; 3],
    units: usize,
    shared: usize,
    observations: u64,
    inconsistent: bool,
}

// No query is supplied. This classifies occurrences, not paths. In
// particular it cannot tell which endpoint is reached from any symbol.
fn inventory(row: &[u8], step: usize, at: usize) -> Option<([Set; 3], usize)> {
    let (mut before, mut after) = ([0; 4], [0; 4]);
    for unit in row.chunks_exact(step) {
        if !insert(&mut before, unit[at]) {
            return None;
        }
        insert(&mut after, unit[at + 1]);
    }
    let mut roles = [[0; 4]; 3];
    for i in 0..4 {
        roles[LEFT][i] = before[i] & !after[i];
        roles[BOTH][i] = before[i] & after[i];
        roles[RIGHT][i] = !before[i] & after[i];
    }
    let shared = size(&roles[BOTH]);
    if size(&roles[LEFT]) == 0 || size(&roles[RIGHT]) == 0 {
        return None;
    }
    Some((roles, shared))
}
fn size(set: &Set) -> usize {
    set.iter().map(|w| w.count_ones() as usize).sum()
}
fn members(s: &Set) -> impl Iterator<Item = u8> + '_ {
    (0..=255).filter(|&v| contains(s, v))
}

impl Alphabet {
    pub(super) fn observe(&mut self, row: &[u8], step: usize, at: usize) {
        self.observations = self.observations.saturating_add(1);
        let Some((roles, shared)) = inventory(row, step, at) else {
            self.inconsistent = true;
            return;
        };
        if self.observations == 1 {
            self.units = row.len() / step;
            self.shared = shared;
        }
        self.inconsistent |= shared != self.shared || self.units != row.len() / step;
        for (a, b) in self.roles.iter_mut().zip(roles) {
            for (w, n) in a.iter_mut().zip(b) {
                *w |= n;
            }
        }
    }
    pub(super) fn valid(&self, width: usize) -> bool {
        self.observations > 0
            && self.units <= width / 2
            && self.shared <= self.units
            && (self.inconsistent
                || self.units > 0
                    && self.shared < self.units
                    && size(&self.roles[LEFT]) > 0
                    && size(&self.roles[RIGHT]) > 0
                    && (self.shared == 0) == (size(&self.roles[BOTH]) == 0))
    }
    fn reliable(&self) -> bool {
        !self.inconsistent
            && self.observations >= HISTORY
            && (0..4).all(|i| {
                let [a, b, c] = self.roles.map(|s| s[i]);
                a & b | b & c | c & a == 0
            })
    }
}

pub(in crate::multimodal) struct Permutation(Box<[u8; 256]>);
impl Permutation {
    fn align(actual: &[Set; 3], reference: &[Set; 3]) -> Option<Self> {
        let mut perm = Box::new(std::array::from_fn(|i| i as u8));
        // The two alphabets are disjoint. Pair by sorted symbol ID inside
        // each role, independently of order, edges or the queried position.
        for (from, to) in actual.iter().zip(reference) {
            if size(from) > size(to) {
                return None;
            }
            for (x, y) in members(from).zip(members(to)) {
                perm.swap(usize::from(x), usize::from(y));
            }
        }
        Some(Self(perm))
    }
    pub(in crate::multimodal) fn encode(&self, id: u8) -> u8 {
        self.0[usize::from(id)]
    }
    pub(in crate::multimodal) fn decode(&self, scores: &[f64]) -> Vec<f64> {
        self.0.iter().map(|&id| scores[usize::from(id)]).collect()
    }
}

pub(super) struct Plan {
    pub(super) step: usize,
    pub(super) at: usize,
    pub(super) prototype: usize,
    pub(super) parts: Vec<(Vec<u8>, Set, Permutation)>,
}

impl Profile {
    pub(in crate::multimodal) fn renaming(&self) -> bool {
        self.renaming
    }
    pub(super) fn disable_renaming(&mut self) {
        self.renaming = false;
        self.anonymous_chains = false;
        self.background.clear();
        self.relative_log_p.clear();
        self.familiar = [0; 4];
        for l in self.layouts.values_mut() {
            l.alphabet = None;
        }
    }
    pub(super) fn observe_background(&mut self, text: &[u8]) {
        for &id in text {
            let n = self.background.entry(id).or_default();
            *n = n.saturating_add(1);
        }
        self.compile_background();
    }
    fn compile_background(&mut self) {
        let n = self.background.values().map(|&n| u64::from(n)).sum::<u64>();
        self.relative_log_p.clear();
        if n >= 4096 {
            self.relative_log_p
                .resize(256, (256. / (n as f64 + 256.)).ln());
            for (&id, &count) in &self.background {
                self.relative_log_p[id as usize] += (f64::from(count) + 1.).ln();
            }
        }
    }
    // Prefer the ordinary main path when a smoothed unigram model of
    // dense training inputs predicts this prefix better than uniform.
    fn ordinary(&self, prefix: &[u8]) -> bool {
        !self.relative_log_p.is_empty()
            && prefix
                .iter()
                .map(|&c| self.relative_log_p[c as usize])
                .sum::<f64>()
                > 0.
    }
    pub(super) fn compile_familiar(&mut self) {
        self.compile_background();
        self.familiar = [0; 4];
        if !self.renaming {
            return;
        }
        for l in self.layouts.values() {
            if let Some(a) = &l.alphabet {
                for s in &a.roles {
                    for (w, v) in self.familiar.iter_mut().zip(s) {
                        *w |= *v;
                    }
                }
            }
        }
    }
    pub(super) fn unfamiliar(&self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&v| !contains(&self.familiar, v))
    }
    // No query, ordered example or answer is used for alignment. If
    // two learned prototypes fit, abstain from that interpretation.
    pub(super) fn rename(&self, prefix: &[u8]) -> Option<Plan> {
        if !self.renaming || !self.unfamiliar(prefix) || self.ordinary(prefix) {
            return None;
        }
        let mut plans = self.layouts.iter().filter_map(|(&prototype, l)| {
            let a = l.alphabet.as_ref()?;
            if !a.reliable() || l.mean_gain <= 0.15 {
                return None;
            }
            let (step, at) = l.period()?;
            if at + 1 >= step || prefix.len() % step != 0 || prototype / step != a.units {
                return None;
            }
            let (roles, shared) = inventory(prefix, step, at)?;
            let units = prefix.len() / step;
            if units - shared < 3 {
                return None;
            }
            let mut parts = vec![];
            if self.anonymous_chains && shared > 0 {
                if a.shared != 0 {
                    return None;
                }
                for bytes in layers(prefix, step, at, self.limit)? {
                    let (sub, overlap) = inventory(&bytes, step, at)?;
                    if overlap != 0 || size(&sub[LEFT]) < 3 {
                        return None;
                    }
                    let mapping = Permutation::align(&sub, &a.roles)?;
                    parts.push((bytes, sub[LEFT], mapping));
                }
            } else {
                if shared * a.units != a.shared * units {
                    return None;
                }
                parts.push((
                    prefix.to_vec(),
                    roles[LEFT],
                    Permutation::align(&roles, &a.roles)?,
                ));
            }
            Some(Plan {
                step,
                at,
                prototype,
                parts,
            })
        });
        let plan = plans.next()?;
        plans.next().is_none().then_some(plan)
    }
}

// Partition the whole evidence by topological level before receiving a
// query. No edge is selected for an answer. Require complete parallel
// levels with disjoint sources, no cycle and no dangling intermediate.
fn layers(prefix: &[u8], step: usize, at: usize, limit: usize) -> Option<Vec<Vec<u8>>> {
    let mut rest = prefix.chunks_exact(step).collect::<Vec<_>>();
    let mut levels = vec![];
    let mut previous = None;
    while !rest.is_empty() {
        if levels.len() == limit {
            return None;
        }
        let mut incoming = [0; 4];
        for u in &rest {
            insert(&mut incoming, u[at + 1]);
        }
        let mut current = Vec::new();
        let (mut keys, mut next) = ([0; 4], [0; 4]);
        rest.retain(|u| {
            if contains(&incoming, u[at]) {
                return true;
            }
            insert(&mut keys, u[at]);
            insert(&mut next, u[at + 1]);
            current.extend_from_slice(u);
            false
        });
        if current.is_empty()
            || previous.is_some_and(|want| want != keys)
            || (!rest.is_empty() && size(&next) != size(&keys))
        {
            return None;
        }
        previous = Some(next);
        levels.push(current);
    }
    Some(levels)
}

impl Decoder {
    /// Learn aggregate role alphabets during text probes, then allow a
    /// complete, unfamiliar alphabet to reuse a compatible read. Removing
    /// the option also discards those inventories.
    pub fn with_role_renaming(mut self, on: bool) -> Result<Self> {
        if on && !self.role_prior() {
            return Err(Error::Config(
                "role renaming requires a learned role prior".into(),
            ));
        }
        if let Some(p) = &mut self.spans {
            if on {
                p.renaming = true;
            } else {
                p.disable_renaming();
            }
        }
        Ok(self)
    }
    /// Reuse the same single-step learned relation on complete levels
    /// of a novel alphabet, decoding all intermediate addresses via the
    /// full vocabulary before applying the next independent permutation.
    pub fn with_anonymous_chains(mut self, on: bool) -> Result<Self> {
        if on && !self.role_renaming() {
            return Err(Error::Config(
                "anonymous chains require role renaming".into(),
            ));
        }
        if let Some(p) = &mut self.spans {
            p.anonymous_chains = on;
        }
        Ok(self)
    }
    pub fn anonymous_chains(&self) -> bool {
        self.spans.as_ref().is_some_and(|p| p.anonymous_chains)
    }
    pub fn role_renaming(&self) -> bool {
        self.spans.as_ref().is_some_and(Profile::renaming)
    }
}
