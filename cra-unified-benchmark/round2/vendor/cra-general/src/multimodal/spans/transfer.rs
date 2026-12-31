//! Regroup evidence using only the roles and co-occurrence sets acquired
//! on earlier training probes. The grouping operation cannot return a value.
//! Actual values are read by the differentiable slot bank in stream/roles.rs.
use super::*;

pub(super) type Set = [u64; 4];

pub(super) fn insert(set: &mut Set, id: u8) -> bool {
    let word = &mut set[usize::from(id / 64)];
    let bit = 1 << (id % 64);
    let new = *word & bit == 0;
    *word |= bit;
    new
}

pub(super) fn contains(set: &Set, id: u8) -> bool {
    set[usize::from(id / 64)] & (1 << (id % 64)) != 0
}

pub(super) type Catalog = BTreeMap<(usize, usize), Vec<Signature>>;
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Signature {
    prototype: usize,
    set: Set,
    size: u32,
}

// If two equally specific learned sets disagree, do not break the tie by
// numerical symbol order. A repeated, identical set prefers the closer width.
fn best(sets: &[Signature], len: usize, covers: impl Fn(&Set) -> bool) -> Option<&Signature> {
    let chosen = sets
        .iter()
        .filter(|s| covers(&s.set))
        .min_by_key(|s| (s.size, s.prototype.abs_diff(len)))?;
    if sets
        .iter()
        .any(|s| s.size == chosen.size && s.set != chosen.set && covers(&s.set))
    {
        return None;
    }
    Some(chosen)
}

struct Group {
    bytes: Vec<u8>,
    prototype: usize,
    signature: Set,
    keys: Set,
}

pub(in crate::multimodal) struct Partition {
    step: usize,
    at: usize,
    groups: Vec<Group>,
    conflict: Set,
    pub(in crate::multimodal) permutations: Vec<Permutation>,
}

impl Profile {
    // Only complete learned alphabets. Never enumerate subsets of a larger
    // alphabet, and never inspect any values or a runtime prompt here.
    pub(in crate::multimodal) fn complete_keys(
        &self,
    ) -> impl Iterator<Item = (usize, Vec<u8>)> + '_ {
        self.catalog.iter().flat_map(|(&(step, _), sets)| {
            sets.iter().filter_map(move |s| {
                (s.size as usize * step == s.prototype && s.size <= 64).then(|| {
                    let members = (u8::MIN..=u8::MAX)
                        .filter(|&id| contains(&s.set, id))
                        .collect();
                    (s.prototype, members)
                })
            })
        })
    }

    pub(super) fn configure_transfer(&mut self, enable: bool) {
        self.flexible = enable;
        self.prior &= enable;
        self.supported_only &= enable;
        self.record_pairs &= enable;
        if !enable {
            self.disable_renaming();
        }
        self.compile();
    }
    pub(super) fn compile(&mut self) {
        self.catalog.clear();
        self.compile_familiar();
        if !self.flexible {
            return;
        }
        let available = &mut self.catalog;
        for (&prototype, l) in &self.layouts {
            if l.observations < HISTORY || l.mean_gain <= 0.15 {
                continue;
            }
            let Some((step, at)) = l.period() else {
                continue;
            };
            if at + 1 >= step {
                continue;
            }
            // A singleton probe's incomplete co-occurrences are not enough
            // to define a class. Require agreement from two different queries.
            let mut support = BTreeMap::<Set, usize>::new();
            for (&q, &set) in &l.peers {
                if contains(&set, q) {
                    *support.entry(set).or_default() += 1;
                }
            }
            for (set, count) in support {
                if count >= 2 {
                    let size = set.iter().map(|word| word.count_ones()).sum();
                    available.entry((step, at)).or_default().push(Signature {
                        prototype,
                        set,
                        size,
                    });
                }
            }
        }
    }

    /// A viable role can disappear but cannot reappear later in this
    /// same anchored prefix. This necessary test ignores value bytes.
    /// The full partition and conflict checks still run on an actual read.
    pub(in crate::multimodal) fn advance(&self, mask: u32, prev: &[u8], bytes: &[u8]) -> u32 {
        const { assert!(MAX_LAYOUTS <= u16::BITS as usize) };
        let start = prev.len();
        if mask == 0 || start.saturating_add(bytes.len()) > self.capacity() {
            return 0;
        }
        let novel = 1u32 << MAX_LAYOUTS;
        let mut alive = if self.renaming && mask & novel != 0 && self.unfamiliar(bytes) {
            novel
        } else {
            0
        };
        let records = novel << 1;
        if self.record_pairs && mask & records != 0 && records::possible(prev, bytes) {
            alive |= records;
        }
        for (i, (&(step, at), sets)) in self.catalog.iter().enumerate() {
            let bit = 1u32 << i;
            if mask & bit == 0 {
                continue;
            }
            let offset = (at + step - start % step) % step;
            if bytes
                .iter()
                .skip(offset)
                .step_by(step)
                .all(|&k| sets.iter().any(|s| contains(&s.set, k)))
            {
                alive |= bit;
            }
        }
        alive
    }

    pub(in crate::multimodal) fn transfer(&self, prefix: &[u8]) -> Option<Partition> {
        self.partition(prefix, self.record_pairs)
    }

    fn partition(&self, prefix: &[u8], allow_records: bool) -> Option<Partition> {
        if !self.flexible || prefix.is_empty() || prefix.len() > self.capacity() {
            return None;
        }
        let mut plans = self
            .catalog
            .iter()
            .filter(|((step, _), _)| prefix.len() % *step == 0)
            .filter_map(|(&(step, at), sets)| Partition::build(prefix, step, at, sets, self.limit));
        let Some(plan) = plans.next() else {
            let Some(plan) = self.rename(prefix) else {
                if !allow_records || !self.catalog.contains_key(&(2, 0)) {
                    return None;
                }
                let fields = records::pairs(prefix)?;
                let projected = self.partition(&fields, false)?;
                return (projected.step == 2 && projected.at == 0).then_some(projected);
            };
            let mut groups = Vec::new();
            let mut permutations = Vec::new();
            for (bytes, keys, permutation) in plan.parts {
                groups.push(Group {
                    bytes: bytes.iter().map(|&id| permutation.encode(id)).collect(),
                    prototype: plan.prototype,
                    signature: keys,
                    keys,
                });
                permutations.push(permutation);
            }
            return Some(Partition {
                step: plan.step,
                at: plan.at,
                groups,
                conflict: [0; 4],
                permutations,
            });
        };
        // Different periodic interpretations are not safely interchangeable.
        plans.next().is_none().then_some(plan)
    }

    // A training shortcut cannot change the arrangement or size of
    // examples. Require the exact trained role and one unique address.
    pub(in crate::multimodal) fn direct_depth(
        &self,
        decoder: &Decoder,
        batch: &Batch,
    ) -> Option<usize> {
        if !self.prior || batch.patches.is_some() || batch.positions.len() != 1 {
            return None;
        }
        let n = batch.positions[0];
        if self.layouts.get(&n)?.observations < HISTORY * 3
            || decoder.covered(n)
            || batch.text.len() / batch.size != n + 1
        {
            return None;
        }
        let cost = decoder.route_cost?;
        for row in batch.text.chunks_exact(n + 1) {
            let plan = self.partition(&row[..n], false)?;
            if !plan.permutations.is_empty()
                || plan.stages() != 1
                || plan.groups[0].prototype != n
                || self.prior_gain(&plan, Some(row[n]))? <= cost
            {
                return None;
            }
            plan.select(row[n], 0)?;
        }
        Some(decoder.depth(n, false))
    }

    // On very short prefixes require a matching query too. A single
    // coincidental role in ordinary text is insufficient to open the bank.
    pub(in crate::multimodal) fn prior_gain(
        &self,
        plan: &Partition,
        query: Option<u8>,
    ) -> Option<f64> {
        if !self.prior
            || plan
                .groups
                .iter()
                .map(|g| g.bytes.len() / plan.step)
                .sum::<usize>()
                < 3
                && !query.is_some_and(|k| plan.groups.iter().any(|g| contains(&g.keys, k)))
        {
            return None;
        }
        plan.groups
            .iter()
            .map(|g| self.layouts[&g.prototype].mean_gain)
            .reduce(f64::min)
    }
}

impl Partition {
    fn build(
        prefix: &[u8],
        step: usize,
        at: usize,
        sets: &[Signature],
        limit: usize,
    ) -> Option<Self> {
        let mut keys = [0; 4];
        let mut conflict = [0; 4];
        // Check only equality of repeated links. Keep a conflict bit, never
        // a lookup table of values. Repeated consistent links still vote.
        let mut previous = [0u8; 256];
        for unit in prefix.chunks_exact(step) {
            if !sets.iter().any(|s| contains(&s.set, unit[at])) {
                return None;
            }
            let k = unit[at];
            if !insert(&mut keys, k) && previous[usize::from(k)] != unit[at + 1] {
                insert(&mut conflict, k);
            }
            previous[usize::from(k)] = unit[at + 1];
        }
        // A familiar joint role (e.g. a directly learned multi-step skill)
        // takes precedence over splitting the evidence into narrower sets.
        let whole = best(sets, prefix.len(), |s| {
            keys.iter().zip(s).all(|(k, w)| k & w == *k)
        });
        let mut groups: Vec<Group> = vec![];
        for unit in prefix.chunks_exact(step) {
            let k = unit[at];
            let sig = whole.or_else(|| best(sets, prefix.len(), |s| contains(s, k)))?;
            let i = match groups.iter().position(|g| g.signature == sig.set) {
                Some(i) => i,
                None if groups.len() < limit => {
                    groups.push(Group {
                        bytes: vec![],
                        prototype: sig.prototype,
                        signature: sig.set,
                        keys: [0; 4],
                    });
                    groups.len() - 1
                }
                None => return None,
            };
            insert(&mut groups[i].keys, k);
            groups[i].bytes.extend_from_slice(unit);
        }
        Some(Self {
            step,
            at,
            groups,
            conflict,
            permutations: vec![],
        })
    }

    pub(in crate::multimodal) fn stages(&self) -> usize {
        self.groups.len()
    }

    pub(in crate::multimodal) fn reordered(&self, original: &[u8]) -> bool {
        if self.permutations.is_empty() {
            !self.groups.iter().flat_map(|g| &g.bytes).eq(original)
        } else {
            self.groups.len() > 1
        }
    }

    pub(in crate::multimodal) fn select(
        &self,
        address: u8,
        used: u16,
    ) -> Option<(usize, &[u8], Roles, usize)> {
        if contains(&self.conflict, address) {
            return None;
        }
        let (i, group) = self
            .groups
            .iter()
            .enumerate()
            .find(|(i, g)| used & (1 << i) == 0 && contains(&g.keys, address))?;
        Some((
            i,
            &group.bytes,
            Roles {
                step: self.step,
                at: self.at,
                len: group.bytes.len(),
            },
            group.prototype,
        ))
    }
}
