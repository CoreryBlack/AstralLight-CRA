//! Three ordered experience slots. No slot has an operation-specific meaning.
//! The search can only read the archive and request a task-level bill.
use super::*;
const PROBES: usize = 96;
const TOTAL: usize = actor::SLOTS;
const ELITE: usize = 10;
pub const ARMS: usize = 6;
pub const FULL: usize = 4;
pub const NAMES: [&str; ARMS] = [
    "whole",
    "uniform_refill",
    "static_cue",
    "restart",
    "conditional",
    "no_elite",
];
// 0 is a vacant slot. The other integers are 1-based episode references.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Plan(pub [u16; 3]);
pub fn compose(left: Map, right: Map) -> Map {
    left.map(|x| right[x as usize])
}
impl Plan {
    pub fn ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.0
            .iter()
            .filter_map(|&v| v.checked_sub(1).map(usize::from))
    }
    fn slot(&self, m: &Memory, i: usize) -> Map {
        self.0[i]
            .checked_sub(1)
            .map_or(ID, |j| m.items[j as usize].effect)
    }
    pub fn effect(&self, m: &Memory) -> Map {
        self.ids().fold(ID, |f, i| compose(f, m.items[i].effect))
    }
    pub fn route(&self, m: &Memory) -> Route {
        self.ids()
            .flat_map(|i| m.items[i].path.iter().copied())
            .collect()
    }
    fn len(&self, m: &Memory) -> usize {
        self.ids().map(|i| m.items[i].path.len()).sum()
    }
    fn one(i: usize, slot: usize) -> Self {
        let mut plan = Plan::default();
        plan.0[slot] = u16::try_from(i + 1).unwrap();
        plan
    }
}
// Inner product pullback. The slot being filled is left out, and each row
// of q is transported through the currently active prefix and suffix.
fn conditional(q: &Cue, p: Plan, j: usize, m: &Memory) -> Cue {
    let left = (0..j).fold(ID, |x, k| compose(x, p.slot(m, k)));
    let right = (j + 1..3).fold(ID, |x, k| compose(x, p.slot(m, k)));
    let mut out = Cue::default();
    for i in 0..8 {
        for v in 0..8 {
            out.0[left[i] as usize][v] = q.0[i][right[v] as usize];
        }
    }
    out
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Bid {
    pub plan: Plan,
    pub bill: u16,
    pub at: usize,
    // Signed, one-based proposal number that supplied this slot. Positive
    // means an index lookup. Negative means a probe or a random draw.
    pub source: [i16; 3],
}
#[derive(Serialize, Deserialize)]
pub struct ResultSet {
    pub winners: [Bid; ARMS],
    pub calls: [usize; ARMS],
    pub distances: [usize; ARMS],
    // All evaluations of the continuing individual, including rejected proposals.
    pub trials: Vec<Plan>,
}
fn offer(elite: &mut Vec<Bid>, b: Bid) {
    let j = elite.partition_point(|v| v.bill <= b.bill);
    if j < ELITE {
        elite.insert(j, b);
        elite.truncate(ELITE);
    }
}
fn random_fitting(r: &mut SplitMix64, m: &Memory, limit: usize) -> u16 {
    for _ in 0..16 {
        let k = pick(r, m.items.len());
        if m.items[k].path.len() <= limit {
            return (k + 1) as u16;
        }
    }
    0
}
fn neighbor(r: &mut SplitMix64, m: &Memory, ranked: &[usize], limit: usize) -> u16 {
    // Noise in the donor index, never in an executable unit or its weights.
    let range = [1, 4, 16, K][pick(r, 4)].min(ranked.len());
    let offset = if range > 0 { pick(r, range) } else { 0 };
    for &k in ranked[offset..].iter().chain(&ranked[..offset]) {
        if m.items[k].path.len() <= limit {
            return (k + 1) as u16;
        }
    }
    0
}
fn diffuse(
    r: &mut SplitMix64,
    m: &mut Memory,
    elite: &[Bid],
    arm: usize,
    q: &Cue,
    static_list: &[usize],
    at: usize,
) -> (Plan, [i16; 3]) {
    let parent = elite[pick(r, elite.len())];
    let mut p = parent.plan;
    let mut source = parent.source;
    let step = (at + 1) as i16;
    let mut slots = [0, 1, 2];
    shuffle(&mut slots, r);
    let n = if arm == 3 { 3 } else { 1 + pick(r, 3) };
    for &j in &slots[..n] {
        p.0[j] = 0;
        source[j] = 0;
    }
    for &j in &slots[..n] {
        let left = actor::WIDTH - p.len(m);
        if left == 0 || pick(r, 8) == 0 {
            continue;
        }
        let noise = arm == 1 || pick(r, 5) == 0;
        p.0[j] = if noise {
            random_fitting(r, m, left)
        } else if arm == 2 {
            neighbor(r, m, static_list, left)
        } else {
            let query = conditional(q, p, j, m);
            let nn = m.index.search(&query);
            neighbor(r, m, &nn, left)
        };
        if p.0[j] != 0 {
            source[j] = if noise { -step } else { step };
        }
    }
    if p.0 == [0; 3] {
        (Plan::one(pick(r, m.items.len()), 0), [-step, 0, 0])
    } else {
        (p, source)
    }
}
pub fn trial(m: &mut Memory, key: u64, feedback: impl Fn(Map) -> u16) -> ResultSet {
    assert!(!m.items.is_empty() && m.items.len() < u16::MAX as usize);
    let mut rng = SplitMix64::new(key);
    let mut trials = Vec::with_capacity(TOTAL);
    let mut base = vec![];
    let mut all = vec![];
    let mut evidence = vec![];
    let mut cost = 0;
    for at in 0..PROBES {
        let p = Plan::one(pick(&mut rng, m.items.len()), pick(&mut rng, 3));
        let y = p.effect(m);
        let bill = feedback(y);
        let source = p.0.map(|x| if x == 0 { 0 } else { -((at + 1) as i16) });
        let b = Bid {
            plan: p,
            bill,
            at,
            source,
        };
        offer(&mut base, b);
        all.push(b);
        evidence.push((y, bill));
        trials.push(p);
        cost += p.len(m);
    }
    let q = cue(&evidence);
    let before = m.index.work;
    let roots = m.index.search(&q);
    let root_work = m.index.work - before;
    let mut calls = [cost; ARMS];
    let mut distances = [0; ARMS];
    let winners = std::array::from_fn(|arm| {
        let mut pool = base.clone();
        let mut r = SplitMix64::new(key ^ 0x83a6bc);
        let begin = m.index.work;
        // Every arm uses the same 96 old trials and exactly 160 new bids.
        for at in PROBES..TOTAL {
            let (p, source) = if arm == 0 {
                let j = at - PROBES;
                let id = if j < roots.len() {
                    roots[j]
                } else {
                    pick(&mut r, m.items.len())
                };
                let step = (at + 1) as i16;
                (
                    Plan::one(id, 0),
                    [if j < roots.len() { step } else { -step }, 0, 0],
                )
            } else {
                let parents = if arm == 5 { &all } else { &pool };
                diffuse(&mut r, m, parents, arm, &q, &roots, at)
            };
            let n = p.len(m);
            assert!((1..=actor::WIDTH).contains(&n));
            calls[arm] += n;
            let bill = feedback(p.effect(m));
            let b = Bid {
                plan: p,
                bill,
                at,
                source,
            };
            offer(&mut pool, b);
            if arm == 5 {
                all.push(b);
            }
            if arm == FULL {
                trials.push(p);
            }
        }
        distances[arm] = m.index.work - begin + if arm == 0 || arm == 2 { root_work } else { 0 };
        pool[0]
    });
    ResultSet {
        winners,
        calls,
        distances,
        trials,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn memory() -> Memory {
        let mut m = Memory::new(4);
        for j in 0..18 {
            let mut effect = ID;
            shuffle(&mut effect, &mut SplitMix64::new(j + 95));
            m.push(j as usize, 0, &[j as usize], effect);
        }
        m
    }
    fn dot(q: &Cue, x: Map) -> i64 {
        x.iter().enumerate().map(|(i, &s)| q.0[i][s as usize]).sum()
    }
    #[test]
    fn pullback_equals_the_full_plan_score() {
        let m = memory();
        let q = cue(&[(ID, 7), (m.items[8].effect, 0), (m.items[6].effect, 3)]);
        for slot in 0..3 {
            let mut p = Plan([4, 5, 6]);
            p.0[slot] = 0;
            let pulled = conditional(&q, p, slot, &m);
            for (i, event) in m.items.iter().enumerate() {
                p.0[slot] = (i + 1) as u16;
                assert_eq!(dot(&pulled, event.effect), dot(&q, p.effect(&m)));
            }
        }
    }
    #[test]
    fn composition_order_and_flattening_match() {
        let m = memory();
        let lib: Vec<_> = m.items.iter().map(|x| x.effect).collect();
        let p = Plan([5, 7, 12]);
        assert_eq!(execute(&lib, &p.route(&m)), p.effect(&m));
        assert_ne!(p.effect(&m), Plan([12, 7, 5]).effect(&m));
    }
    #[test]
    fn matched_trials_can_only_use_existing_rows() {
        let mut m = memory();
        let n = m.items.len();
        let count = std::cell::Cell::new(0);
        let r = trial(&mut m, 32, |_| {
            count.set(count.get() + 1);
            8
        });
        assert_eq!(count.get(), PROBES + (TOTAL - PROBES) * ARMS);
        assert_eq!(m.items.len(), n);
        assert_eq!(r.trials.len(), TOTAL);
        assert!(
            r.trials
                .iter()
                .all(|p| p.ids().all(|i| i < n) && p.len(&m) <= actor::WIDTH)
        );
        assert!(r.winners.iter().all(|x| x.at == 0));
    }
    #[test]
    fn different_trials_do_not_change_the_index() {
        let mut m = memory();
        let market = Market::new(ID, 9);
        let a = trial(&mut m, 67, |x| market.bill(x));
        let b = trial(&mut m, 67, |x| market.bill(x));
        assert_eq!(a.winners, b.winners);
        assert_eq!(a.trials, b.trials);
        assert_eq!(a.distances, b.distances);
    }
}
