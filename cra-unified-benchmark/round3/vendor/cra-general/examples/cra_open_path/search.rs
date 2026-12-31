//! A bid is a parent pointer and an episode. There is no plan array.
//! The external meter can interrupt search, but never tests path length.
use super::{Cue, ID, Map, Memory, SplitMix64, compose, pick};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashSet},
};

pub const METER: usize = 256;
const PROBES: usize = 96;
const SCALE: i64 = 1024;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Open,
    Continue,
    Three,
    Downhill,
    Static,
    Capped,
    Hide,
    Random,
    Placebo,
}
pub const CONTROLS: [Mode; 7] = [
    Mode::Downhill,
    Mode::Static,
    Mode::Capped,
    Mode::Hide,
    Mode::Random,
    Mode::Placebo,
    Mode::Three,
];
#[derive(Default)]
pub struct History {
    pub hidden: HashSet<usize>,
    pub pool: Vec<usize>,
    pub gain: usize,
    pub trials: usize,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Stop {
    Floor,
    Opportunity,
    Exhausted,
    Meter,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Meter {
    pub used: usize,
    pub distances: usize,
    pub proposals: usize,
    pub ports: usize,
    pub edges: usize,
    pub probes: usize,
    pub reason: Stop,
    pub gain: usize,
    pub possible: i64,
    pub samples: usize,
}
#[derive(Clone, Copy)]
struct Node {
    state: Map,
    fee: u16,
    depth: usize,
    len: usize,
}
/// One-based parent (0 means root), one-based archive row, received bill.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step(pub usize, pub usize, pub u16);
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    pub route: Vec<usize>,
    pub fee: u16,
    pub when: usize,
    pub work: Meter,
}
#[derive(Serialize, Deserialize)]
pub struct Trial {
    pub live: Choice,
    pub log: Vec<Step>,
    pub controls: Vec<Choice>,
    pub shadow: Choice,
    pub extension: Vec<Step>,
}
pub fn path(log: &[Step], mut id: usize) -> Vec<usize> {
    let mut route = vec![];
    while id > 0 {
        let Step(parent, row, _) = log[id - 1];
        assert!(parent < id);
        route.push(row);
        id = parent;
    }
    route.reverse();
    route
}
// A positive q is evidence of lower bills. Unobserved coordinates contribute
// no evidence. Only bills of probes and their own activations enter this cue.
struct Signal {
    q: Cue,
    avg: i64,
}
impl Signal {
    fn new(probes: &[Node]) -> Self {
        let mut q = Cue::default();
        let mut n = [[0i64; 8]; 8];
        let avg =
            probes.iter().map(|v| i64::from(v.fee) * SCALE).sum::<i64>() / probes.len() as i64;
        for v in probes {
            q.add(v.state, avg - i64::from(v.fee) * SCALE);
            for (i, k) in v.state.iter().enumerate() {
                n[i][*k as usize] += 1;
            }
        }
        for (r, count) in q.0.iter_mut().zip(n) {
            for (x, c) in r.iter_mut().zip(count) {
                *x /= c.max(1);
            }
        }
        Self { q, avg }
    }
    fn pull(&self, f: Map) -> Cue {
        let mut out = Cue::default();
        for (i, j) in f.iter().enumerate() {
            out.0[*j as usize] = self.q.0[i];
        }
        out
    }
    fn predicted(&self, f: Map) -> i64 {
        self.avg
            - f.iter()
                .enumerate()
                .map(|(i, &v)| self.q.0[i][v as usize])
                .sum::<i64>()
    }
    fn after(&self, parent: Option<&Node>, child: Map) -> i64 {
        let base = self.predicted(child);
        let Some(p) = parent else { return base };
        let overlap = p.state.iter().zip(child).filter(|(a, b)| **a == *b).count() as i64;
        base + (i64::from(p.fee) * SCALE - self.predicted(p.state)) * overlap / 8
    }
}
type Edge = Reverse<(i64, usize, usize, Map)>;
struct Queue<'a> {
    m: &'a mut Memory,
    mode: Mode,
    excluded: HashSet<usize>,
    rng: SplitMix64,
    seen: HashSet<Map>,
    active: BinaryHeap<Edge>,
    log: Vec<Step>,
    nodes: Vec<Node>,
    edges: usize,
    ports: usize,
    proposals: usize,
    initial: usize,
}
impl Queue<'_> {
    fn observe(&mut self, p: usize, row: usize, y: Map, fee: u16) -> usize {
        let (dep, len) = if p == 0 {
            (0, 0)
        } else {
            let a = self.nodes[p - 1];
            (a.depth, a.len)
        };
        let len = len + self.m.items[row].path.len();
        self.ports += len;
        self.nodes.push(Node {
            state: y,
            fee,
            depth: dep + 1,
            len,
        });
        self.log.push(Step(p, row + 1, fee));
        self.seen.insert(y);
        self.nodes.len()
    }
    fn emit(&mut self, id: usize, s: &Signal) {
        let parent = id.checked_sub(1).map(|k| &self.nodes[k]);
        if matches!(self.mode, Mode::Capped | Mode::Three) && parent.is_some_and(|p| p.depth >= 3)
            || self.mode == Mode::Capped && parent.is_some_and(|p| p.len >= 12)
        {
            return;
        }
        let x = parent.map_or(ID, |p| p.state);
        let refs = if self.mode == Mode::Random {
            // Equal-size uniform reference set without replacement.
            let n = self.m.items.len();
            if n <= super::K {
                (0..n).collect()
            } else {
                let mut rows = Vec::with_capacity(super::K);
                for end in n - super::K..n {
                    let r = pick(&mut self.rng, end + 1);
                    rows.push(if rows.contains(&r) { end } else { r });
                }
                rows
            }
        } else {
            let q = if self.mode == Mode::Static {
                s.pull(ID)
            } else {
                s.pull(x)
            };
            self.m.index.search(&q)
        };
        for row in refs {
            self.proposals += 1;
            if self.excluded.contains(&row) {
                continue;
            }
            let e = &self.m.items[row];
            if self.mode == Mode::Capped && parent.map_or(0, |p| p.len) + e.path.len() > 12 {
                continue;
            }
            let next = compose(x, e.effect);
            if self.seen.contains(&next) {
                continue;
            }
            self.edges += 1;
            self.active
                .push(Reverse((s.after(parent, next), id, row, next)));
        }
    }
    fn choice(
        &self,
        best: usize,
        reason: Stop,
        probes: usize,
        start: u16,
        possible: i64,
        samples: usize,
    ) -> Choice {
        let fee = self.nodes[best - 1].fee;
        Choice {
            route: path(&self.log, best),
            fee,
            when: best,
            work: Meter {
                used: self.log.len(),
                distances: self.m.index.work - self.initial,
                ports: self.ports,
                edges: self.edges,
                proposals: self.proposals,
                probes,
                reason,
                gain: usize::from(start - fee),
                possible,
                samples,
            },
        }
    }
}
fn opportunity(errors: &[i64], pred: i64, best: u16) -> i64 {
    let high = i64::from(best) * SCALE;
    errors
        .iter()
        .map(|e| (high - pred - e).clamp(0, high))
        .sum()
}
pub fn run(
    m: &mut Memory,
    key: u64,
    h: &History,
    mode: Mode,
    limit: usize,
    feedback: &impl Fn(Map) -> u16,
) -> (Choice, Vec<Step>) {
    let initial = m.index.work;
    let excluded = match mode {
        Mode::Hide => h.hidden.clone(),
        Mode::Placebo => {
            let mut pool = h.pool.clone();
            super::shuffle(&mut pool, &mut SplitMix64::new(key ^ 0x7863));
            pool.into_iter().take(h.hidden.len()).collect()
        }
        Mode::Capped => m
            .items
            .iter()
            .enumerate()
            .filter_map(|(id, e)| (e.path.len() > 12).then_some(id))
            .collect(),
        _ => HashSet::new(),
    };
    let mut q = Queue {
        m,
        mode,
        excluded,
        rng: SplitMix64::new(key ^ 0x123456),
        seen: HashSet::new(),
        active: BinaryHeap::new(),
        log: vec![],
        nodes: vec![],
        edges: 0,
        ports: 0,
        proposals: 0,
        initial,
    };
    let mut rng = SplitMix64::new(key);
    let size = q.m.items.len();
    let mut sample: Vec<_> = vec![];
    if size <= PROBES {
        sample.extend(0..size);
    } else {
        for _ in 0..PROBES {
            sample.push(pick(&mut rng, size));
            let _ = rng.next_u64(); // align the legacy random stream, no slot semantics
        }
    }
    assert!(limit > 0 && !sample.is_empty());
    sample.truncate(limit);
    let mut best = 0;
    for mut j in sample {
        if q.excluded.contains(&j) {
            j = (0..size)
                .map(|d| (j + d) % size)
                .find(|r| !q.excluded.contains(r))
                .unwrap();
        }
        let y = q.m.items[j].effect;
        let fee = feedback(y);
        let id = q.observe(0, j, y, fee);
        if best == 0 || fee < q.nodes[best - 1].fee {
            best = id;
        }
    }
    let probes = q.log.len();
    let start = q.nodes[best - 1].fee;
    let s = Signal::new(&q.nodes);
    let mut errors: Vec<_> = q
        .nodes
        .iter()
        .map(|n| i64::from(n.fee) * SCALE - s.predicted(n.state))
        .collect();
    let mut distinct = HashSet::new();
    if start != 0 && probes < limit {
        q.emit(0, &s);
        for k in 0..probes {
            if distinct.insert(q.nodes[k].state) {
                q.emit(k + 1, &s);
            }
        }
    }

    let end = loop {
        let bill = q.nodes[best - 1].fee;
        if bill == 0 {
            break Stop::Floor;
        }
        if q.log.len() >= limit {
            break Stop::Meter;
        }
        let Some(Reverse((pred, p, j, y))) = q.active.pop() else {
            break Stop::Exhausted;
        };
        if q.seen.contains(&y) {
            continue;
        }
        if mode == Mode::Open {
            let value = opportunity(&errors, pred, bill);
            if value * h.trials.max(1) as i64 <= h.gain as i64 * SCALE * errors.len() as i64 {
                return (
                    q.choice(best, Stop::Opportunity, probes, start, value, errors.len()),
                    q.log,
                );
            }
        }
        let fee = feedback(y);
        let id = q.observe(p, j, y, fee);
        errors.push(i64::from(fee) * SCALE - pred);
        if fee < bill {
            best = id;
        }
        if fee > 0 && id < limit && !(mode == Mode::Downhill && p > 0 && fee > q.nodes[p - 1].fee) {
            q.emit(id, &s);
        }
    };
    (q.choice(best, end, probes, start, 0, 0), q.log)
}
pub fn counterfactuals(
    m: &mut Memory,
    key: u64,
    h: &History,
    feedback: impl Fn(Map) -> u16,
    live: Choice,
    log: Vec<Step>,
) -> Trial {
    let (shadow, mut full) = run(m, key, h, Mode::Continue, METER, &feedback);
    let extension = full.split_off(log.len());
    assert_eq!(
        full, log,
        "the live prefix changed during the independent continuation"
    );
    if live.work.reason != Stop::Opportunity {
        assert_eq!(live, shadow);
    }
    let controls = CONTROLS
        .iter()
        .map(|&mode| {
            if matches!(mode, Mode::Hide | Mode::Placebo) && h.hidden.is_empty() {
                return shadow.clone();
            }
            run(m, key, h, mode, METER, &feedback).0
        })
        .collect();
    Trial {
        live,
        log,
        controls,
        shadow,
        extension,
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn cycle() -> Map {
        [1, 2, 3, 4, 5, 6, 7, 0]
    }
    fn memory() -> Memory {
        let mut m = Memory::new(71);
        m.push(0, 0, &[0, 1, 2, 3], cycle());
        m
    }

    #[test]
    fn arbitrary_prefix_query_equals_whole_score() {
        let s = Signal::new(&[
            Node {
                state: cycle(),
                fee: 2,
                len: 0,
                depth: 0,
            },
            Node {
                state: ID,
                fee: 9,
                len: 0,
                depth: 0,
            },
        ]);
        let mut f = ID;
        let g = [2, 3, 4, 5, 6, 7, 1, 0];
        for _ in 0..25 {
            let q = s.pull(f);
            let dot: i64 = g.iter().enumerate().map(|(i, &v)| q.0[i][v as usize]).sum();
            assert_eq!(s.avg - dot, s.predicted(compose(f, g)));
            f = compose(f, cycle());
        }
    }
    #[test]
    fn costly_prefix_is_reused_and_chain_is_not_bounded_by_three_or_twelve() {
        let mut m = memory();
        let h = History::default();
        let bills = [8, 5, 4, 7, 3, 2, 0, 5];
        let feedback = |v: Map| bills[v[0] as usize];
        let (b, log) = run(&mut m, 71, &h, Mode::Continue, METER, &feedback);
        assert_eq!(b.fee, 0);
        assert_eq!(b.route, vec![1; 6]);
        assert_eq!(
            log.iter().map(|x| x.2).collect::<Vec<_>>(),
            [5, 4, 7, 3, 2, 0]
        );
        for mode in [Mode::Downhill, Mode::Capped, Mode::Three] {
            let (v, _) = run(&mut m, 71, &h, mode, METER, &feedback);
            assert_ne!(v.fee, 0);
        }
    }
    #[test]
    fn voluntary_stop_does_not_read_the_continuation() {
        use std::cell::Cell;
        let mut m = memory();
        let h = History::default();
        let count = Cell::new(0);
        let (v, log) = run(&mut m, 71, &h, Mode::Open, METER, &|_| {
            count.set(count.get() + 1);
            5
        });
        assert_eq!(v.work.reason, Stop::Opportunity);
        assert_eq!(count.get(), log.len());
        assert_eq!(count.get(), 1);
        let cf = counterfactuals(&mut m, 71, &h, |f| if f[0] == 2 { 0 } else { 5 }, v, log);
        assert_eq!(cf.live.fee, 5);
        assert_eq!(cf.shadow.fee, 0);
        assert_eq!(m.items.len(), 1);
    }
    #[test]
    fn revisiting_same_state_cannot_spin_forever() {
        let mut m = memory();
        let (v, log) = run(
            &mut m,
            71,
            &History::default(),
            Mode::Continue,
            METER,
            &|_| 5,
        );
        assert_eq!(v.work.reason, Stop::Exhausted);
        assert_eq!(log.len(), 8);
    }
    #[test]
    fn external_meter_is_separate_from_voluntary_stop() {
        let mut m = memory();
        let (v, _) = run(&mut m, 71, &History::default(), Mode::Continue, 4, &|_| 5);
        assert_eq!(v.work.reason, Stop::Meter);
        assert_eq!(v.work.used, 4);
    }
}
