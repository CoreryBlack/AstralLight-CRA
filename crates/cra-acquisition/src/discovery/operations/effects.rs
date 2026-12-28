//! A sensor observes how predictions change across one real question.
//! It never receives the answer, task name, target program or private cells.
use super::{Trace, cover, public};
use crate::{
    discovery::space::Front,
    language::{ORDERS, digits},
};
use serde::{Deserialize, Serialize};
use std::{
    array,
    collections::{BTreeMap, BTreeSet},
    sync::OnceLock,
};

pub(super) type Masks = [u64; 3];
pub(super) type Keys = [u8; 3];
pub(super) const NODES: usize = 1024;
pub(super) fn bits(mut mask: u64) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros() as u8;
        mask &= mask - 1;
        Some(i)
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(super) struct State {
    cells: [[u64; 8]; 3],
    pub ready: bool,
}

impl State {
    pub fn sense(front: &[Front<'_>; 3], ready: bool) -> Self {
        let mut cells = [[0; 8]; 3];
        for (axis, f) in front.iter().enumerate() {
            for x in (0..64).filter(|&x| public(x)) {
                let mut labels = 0u8;
                let mut missing = f.top == 0;
                for fit in &f.fits[..f.top] {
                    if let Some(y) = fit.predict(x) {
                        labels |= 1 << y
                    } else {
                        missing = true
                    }
                }
                let wider = f.fits[f.top..]
                    .iter()
                    .any(|a| a.predict(x).is_none_or(|y| labels & (1 << y) == 0));
                let code = usize::from(missing)
                    | (usize::from(labels.count_ones() > 1) << 1)
                    | (usize::from(wider) << 2);
                cells[axis][code] |= 1u64 << x;
            }
        }
        Self { cells, ready }
    }
    pub fn select(&self, predicate: u8) -> Masks {
        self.cells
            .map(|classes| bits(predicate as u64).fold(0, |m, i| m | classes[i as usize]))
    }
    // Anonymous patterns of simultaneous cell states. Neither coordinate
    // names, input values, nor answer labels are available for repairs.
    pub fn patterns(&self) -> BTreeSet<u16> {
        (0..64)
            .filter(|&x| public(x))
            .map(|x| {
                let mut codes = self
                    .cells
                    .map(|row| row.iter().position(|m| m & (1u64 << x) != 0).unwrap() as u16);
                codes.sort();
                codes[0] * 64 + codes[1] * 8 + codes[2]
            })
            .collect()
    }
    fn alphabet(&self) -> u8 {
        self.cells.iter().fold(0, |a, row| {
            row.iter()
                .enumerate()
                .fold(a, |m, (i, &v)| m | ((v != 0) as u8) << i)
        })
    }
}

/// Learn which combinations of observed cell states track outstanding work.
/// A pair votes only if it concerns the same eventually certified operation.
/// No universal direction is assigned to the individual sensor bits.
#[derive(Default, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Criterion {
    pub predicate: u8,
    pub alternatives: usize,
    pub concordant: usize,
    pub discordant: usize,
    pub tied: usize,
    pub certificates: usize,
}
pub(super) fn criterion(traces: &[Trace]) -> Option<Criterion> {
    assess(traces, None)
}
pub(super) fn assess(traces: &[Trace], fixed: Option<u8>) -> Option<Criterion> {
    let mut sequences = vec![];
    let mut seen = 0;
    let mut terminal = 0;
    for t in traces {
        for op in &t.verified {
            let sequence: Vec<_> = t
                .steps
                .iter()
                .filter(|s| s.op == *op)
                .map(|s| &s.before)
                .collect();
            if let Some(last) = sequence.last() {
                terminal |= last.alphabet();
                for x in &sequence {
                    seen |= x.alphabet()
                }
                sequences.push(sequence);
            }
        }
    }
    let domain = seen & !terminal;
    let mut best = None;
    let mut alternatives = 0;
    for predicate in 1..=u8::MAX {
        if fixed.map_or(predicate & !domain != 0, |p| p != predicate) {
            continue;
        }
        alternatives += 1;
        let mut c = Criterion {
            predicate,
            certificates: sequences.len(),
            ..Default::default()
        };
        for seq in &sequences {
            let work: Vec<u32> = seq
                .iter()
                .map(|s| s.select(predicate).iter().map(|m| m.count_ones()).sum())
                .collect();
            for (i, n) in work.iter().enumerate() {
                for later in &work[i + 1..] {
                    use std::cmp::Ordering::*;
                    match n.cmp(later) {
                        Greater => c.concordant += 1,
                        Less => c.discordant += 1,
                        Equal => c.tied += 1,
                    }
                }
            }
        }
        let key = (
            c.concordant as i64 - c.discordant as i64,
            std::cmp::Reverse(predicate.count_ones()),
        );
        if fixed.is_some()
            || (c.certificates >= 2 && key.0 > 0 && best.as_ref().is_none_or(|(k, _)| key > *k))
        {
            best = Some((key, c))
        }
    }
    best.map(|(_, mut c)| {
        c.alternatives = alternatives;
        c
    })
}

// A key is the set of input positions constant across the observed effect.
// Zero encodes an unused role. Complete three-coordinate keys would describe
// singletons and cannot imply anything about a different question.
pub(super) fn group(key: u8, x: u8) -> u64 {
    static INDEX: OnceLock<[[u64; 64]; 8]> = OnceLock::new();
    INDEX.get_or_init(|| {
        array::from_fn(|key| {
            array::from_fn(|x| {
                if key == 0 {
                    return 0;
                }
                (0..64)
                    .filter(|&y| {
                        public(y)
                            && (0..3)
                                .all(|i| key & (1 << i) == 0 || digits(x as u8)[i] == digits(y)[i])
                    })
                    .fold(0, |m, y| m | 1u64 << y)
            })
        })
    })[key as usize][x as usize]
}
fn infer(delta: u64, x: u8) -> Option<u8> {
    if delta & (1u64 << x) == 0 {
        return None;
    }
    let key = (0..3)
        .filter(|&i| bits(delta).all(|y| digits(y)[i] == digits(x)[i]))
        .fold(0, |m, i| m | 1 << i);
    (key != 0 && key != 7 && group(key, x) == delta).then_some(key)
}

pub(super) fn apply(before: Masks, keys: Keys, x: u8) -> Masks {
    array::from_fn(|i| before[i] & !group(keys[i], x))
}

fn remap(keys: Keys, inputs: [u8; 3], outputs: [u8; 3]) -> Keys {
    outputs.map(|out| {
        let k = keys[out as usize];
        inputs
            .iter()
            .enumerate()
            .fold(0, |m, (i, &j)| m | (((k >> i) & 1) << j))
    })
}

pub(super) fn bindings(keys: Keys) -> BTreeSet<Keys> {
    ORDERS
        .iter()
        .flat_map(|&a| ORDERS.iter().map(move |&b| remap(keys, a, b)))
        .collect()
}

pub(super) fn canonical(keys: Keys) -> Keys {
    *bindings(keys).first().expect("nonempty orbit")
}

fn compatible(keys: Keys, masks: Masks) -> bool {
    (0..3).all(|i| {
        let k = keys[i];
        let m = masks[i];
        if k == 0 {
            return m == 0;
        }
        m != 0 && bits(m).all(|x| group(k, x) & !m == 0)
    })
}

pub(super) struct Graph {
    pub offers: Vec<(u8, u64)>,
    pub goal: u64,
}
impl Graph {
    /// Compile the discovered effect on this particular state. No label is
    /// assumed. Every unresolved class must have a live permitted witness.
    pub fn bind(keys: Keys, masks: Masks, eligible: u64) -> Option<Self> {
        if !compatible(keys, masks) {
            return None;
        }
        let mut ids = BTreeMap::new();
        for i in 0..3 {
            for x in bits(masks[i]) {
                let n = ids.len();
                ids.entry((i, group(keys[i], x))).or_insert(n);
            }
        }
        if ids.is_empty() || ids.len() > 48 {
            return None;
        }
        let goal = (1u64 << ids.len()) - 1;
        let mut offers = vec![];
        for x in bits(eligible) {
            let mut mask = 0;
            for (i, k) in keys.into_iter().enumerate() {
                if let Some(&id) = ids.get(&(i, group(k, x))) {
                    mask |= 1 << id
                }
            }
            if mask != 0 {
                offers.push((x, mask));
            }
        }
        (offers.iter().fold(0, |m, o| m | o.1) == goal).then_some(Self { offers, goal })
    }
}

#[derive(Default, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub keys: Keys,
    pub sources: usize,
    pub historical_questions: usize,
    pub planned_questions: usize,
    pub prediction_errors: usize,
    pub matched_steps: usize,
    pub require: BTreeSet<u16>,
    pub exclude: BTreeSet<u16>,
    pub unexplained: usize,
}

/// Walk backward from successful attempts. A new operator is a shared
/// transition inferred from a suffix of actual actions, not a preset list
/// of support patterns. An observed reversal ends the explanation.
pub(super) fn mine(traces: &[Trace], criterion: &Criterion) -> Vec<Recipe> {
    let mut recipes: BTreeMap<Keys, Recipe> = BTreeMap::new();
    for t in traces {
        let mut used = BTreeSet::new();
        for &op in &t.verified {
            let mut keys = [0; 3];
            let mut n = 0;
            let mut goal = [0; 3];
            let mut first = None;
            for s in t.steps.iter().rev().filter(|s| s.op == op) {
                if s.before.ready {
                    if n > 0 { break } else { continue }
                }
                let before = s.before.select(criterion.predicate);
                let after = s.after.select(criterion.predicate);
                if after != goal || before == after {
                    break;
                }
                let mut next = keys;
                let mut consistent = true;
                for i in 0..3 {
                    if before[i] == after[i] {
                        continue;
                    }
                    if let Some(k) = infer(before[i] & !after[i], s.x) {
                        if next[i] != 0 && next[i] != k {
                            consistent = false;
                        }
                        next[i] = k;
                    } else {
                        consistent = false;
                    }
                }
                if !consistent || apply(before, next, s.x) != after || !compatible(next, before) {
                    break;
                }
                n += 1;
                keys = next;
                goal = before;
                first = Some(s);
            }
            let Some(s) = first else { continue };
            let Some(g) = Graph::bind(keys, goal, s.eligible) else {
                continue;
            };
            let Some(plan) = cover::plan(&g.offers, g.goal, NODES) else {
                continue;
            };
            if plan.questions.len() >= n {
                continue;
            }
            let shape = canonical(keys);
            if !used.insert(shape) {
                continue;
            }
            let r = recipes.entry(shape).or_insert(Recipe {
                keys: shape,
                ..Default::default()
            });
            r.sources += 1;
            r.historical_questions += n;
            r.planned_questions += plan.questions.len();
        }
    }
    recipes.into_values().filter(|r| r.sources >= 2).collect()
}
