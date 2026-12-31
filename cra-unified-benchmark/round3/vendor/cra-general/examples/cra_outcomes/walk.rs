//! Candidate expansion via the existing index; control is delegated to the
//! current individual's earlier records. No transition installs a new port.
use super::*;
use experience::{Act, Event, View};
use std::{cmp::Reverse, collections::BinaryHeap};
pub const BUDGET: usize = 256;
const PROBES: usize = 96;

pub struct World {
    pub market: Market,
    pub stress: bool,
    expired: Vec<Map4>,
}
type Map4 = [u8; 4];
impl World {
    pub fn new(key: u64) -> Self {
        let mut r = SplitMix64::new(key ^ 0x1ab83e12);
        let stress = pick(&mut r, 2) == 1;
        let mut mask = [0u8; 4];
        let mut expired = vec![mask];
        for _ in 0..BUDGET {
            if stress {
                for group in &mut mask {
                    for k in 0..8 {
                        if pick(&mut r, 32) == 0 {
                            *group |= 1 << k;
                        }
                    }
                }
            }
            expired.push(mask);
        }
        Self {
            market: contract(key, 0),
            stress,
            expired,
        }
    }
    // A missed dispatch must be outsourced even when the proposed route
    // would have met the original terms. No additional reward is assigned.
    pub fn invoice(&self, f: Map, t: usize) -> u16 {
        let mut at = self.market.clone();
        for (checks, expired) in at.masks.iter_mut().zip(self.expired[t]) {
            for (i, v) in checks.iter_mut().enumerate() {
                if expired & (1 << i) != 0 {
                    *v = 0;
                }
            }
        }
        at.bill(f)
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Step {
    pub parent: usize,
    pub row: usize,
    pub fee: u16,
    pub state: Map,
    pub fresh: bool,
    pub frontier: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunLog {
    pub stress: bool,
    pub steps: Vec<Step>,
    pub events: Vec<Event>,
    pub best: Map,
    pub best_fee: u16,
    pub invoice: u16,
    pub probes: usize,
    pub distinct: usize,
    pub offered: usize,
    pub work: usize,
    pub retrieved: usize,
}
impl RunLog {
    pub fn stopped(&self) -> bool {
        self.events.last().is_some_and(|e| e.action == Act::Submit)
    }
}
#[derive(Clone, Copy, Debug, PartialOrd, Ord, PartialEq, Eq)]
struct Edge {
    order: i64,
    parent: usize,
    row: usize,
    y: Map,
    fresh: bool,
    frontier: bool,
}
#[derive(Clone)]
pub struct Walk {
    seed: u64,
    q: Cue,
    seen: HashSet<Map>,
    addressed: HashSet<Map>,
    offered: HashSet<Map>,
    queue: BinaryHeap<Reverse<Edge>>,
    focus: Vec<Edge>,
    pub steps: Vec<Step>,
    best: usize,
    probes: usize,
    pub additions: usize,
    pub openings: usize,
    distances: usize,
    retrieved: usize,
}
fn component(q: &Cue, y: Map) -> i64 {
    y.iter().enumerate().map(|(j, &d)| q.0[j][d as usize]).sum()
}
impl Walk {
    // Changing the prefix permutes rows of the factual activity cue only.
    fn emit(&mut self, m: &mut Memory, parent: usize) {
        let x = if parent == 0 {
            ID
        } else {
            self.steps[parent - 1].state
        };
        let mut slot = Cue::default();
        for (i, &j) in x.iter().enumerate() {
            slot.0[j as usize] = self.q.0[i];
        }
        let before = m.index.work;
        let rows = m.index.search(&slot);
        self.distances += m.index.work - before;
        self.retrieved += rows.len();
        let old_a = self.addressed.len();
        let old_y = self.offered.len();
        for &j in &rows {
            let f = m.items[j].effect;
            let y = compose(x, f);
            if !self.seen.contains(&y) {
                self.focus.push(Edge {
                    order: -component(&self.q, y),
                    parent,
                    row: j + 1,
                    y,
                    fresh: !self.addressed.contains(&f),
                    frontier: !self.offered.contains(&y),
                });
            }
        }
        // Compare the entire group to its pre-event snapshot. Aliases of
        // the same behavior cannot inflate the number of new activations.
        for j in rows {
            self.addressed.insert(m.items[j].effect);
        }
        for e in &self.focus {
            self.offered.insert(e.y);
        }
        self.additions = self.addressed.len() - old_a;
        self.openings = self.offered.len() - old_y;
    }
    fn park(&mut self) {
        self.queue.extend(self.focus.drain(..).map(Reverse));
    }
    fn add(&mut self, m: &mut Memory, w: &World, e: Edge) {
        self.park();
        assert!(self.seen.insert(e.y));
        self.steps.push(Step {
            parent: e.parent,
            row: e.row,
            fee: w.market.bill(e.y),
            state: e.y,
            fresh: e.fresh,
            frontier: e.frontier,
        });
        if self.steps.last().unwrap().fee < self.steps[self.best].fee {
            self.best = self.steps.len() - 1;
        }
        if self.steps.len() < BUDGET {
            self.emit(m, self.steps.len());
        }
    }
    pub fn last(&self) -> Step {
        *self.steps.last().unwrap()
    }
    pub fn uphill(&self) -> bool {
        let p = self.last();
        p.parent != 0 && p.fee > self.steps[p.parent - 1].fee
    }
    fn next(&mut self) -> [Option<Edge>; 2] {
        while self
            .queue
            .peek()
            .is_some_and(|e| self.seen.contains(&e.0.y))
        {
            self.queue.pop();
        }
        [
            self.focus.iter().min().copied(),
            self.queue.peek().map(|e| e.0),
        ]
    }
    pub fn moves(&mut self) -> [bool; 2] {
        self.next().map(|e| e.is_some())
    }
    // Post-seal, fixed-exposure audit. Never called by the live process.
    // Replay a policy for the exact live number of extra attempts. If it
    // wants to submit early, restrict its choice to the two available moves.
    pub fn matched(
        &mut self,
        m: &mut Memory,
        w: &World,
        h: &Bank,
        p: Policy,
        n: usize,
    ) -> Option<u16> {
        for t in 0..n {
            let next = self.next();
            let mut valid = [next[0].is_some(), next[1].is_some(), true];
            if !valid[0] && !valid[1] {
                return None;
            }
            let view = self.view(w, t);
            let key = self.seed.wrapping_add(t as u64);
            let mut a = h.decide(view, valid, w.stress, p, key).action;
            if a == Act::Submit {
                valid[2] = false;
                a = h.decide(view, valid, w.stress, p, key).action;
            }
            self.add(m, w, next[a as usize].unwrap());
        }
        Some(w.invoice(self.current(), n))
    }
    pub fn available(&mut self) -> bool {
        self.next().iter().all(Option::is_some)
    }
    pub fn novel_links(&self) -> usize {
        self.focus.iter().filter(|e| e.fresh).count()
    }
    pub fn mask(&mut self, placebo: bool) {
        let n = self.novel_links();
        if placebo {
            super::shuffle(&mut self.focus, &mut SplitMix64::new(self.seed ^ 0x11da));
            self.focus.truncate(self.focus.len() - n);
        } else {
            self.focus.retain(|e| !e.fresh);
        }
        self.additions = self
            .focus
            .iter()
            .filter(|e| e.fresh)
            .map(|e| e.y)
            .collect::<HashSet<_>>()
            .len();

        self.openings = self
            .focus
            .iter()
            .filter(|e| e.frontier)
            .map(|e| e.y)
            .collect::<HashSet<_>>()
            .len();
        // The query took place, only these links are silenced for this step.
    }
    pub(super) fn candidates(&self) -> impl Iterator<Item = Map> + '_ {
        self.focus.iter().map(|e| e.y)
    }
    pub(super) fn activation(&self, y: Map) -> i64 {
        component(&self.q, y)
    }
    pub fn current(&self) -> Map {
        self.steps[self.best].state
    }
    fn view(&self, w: &World, t: usize) -> View {
        let last = self.last();
        let x = self.current();
        let parent = last
            .parent
            .checked_sub(1)
            .map_or(last.fee, |i| self.steps[i].fee);
        View([
            self.steps[self.best].fee,
            last.fee,
            parent,
            w.invoice(x, t),
            w.expired[t].iter().map(|x| x.count_ones() as u16).sum(),
            t as u16,
            self.additions as u16,
            self.openings as u16,
            self.focus.len() as u16,
            self.focus.iter().filter(|e| e.frontier && e.fresh).count() as u16,
        ])
    }
    pub fn run(
        &mut self,
        m: &mut Memory,
        w: &World,
        h: &Bank,
        policy: Policy,
        force: Option<Act>,
    ) -> RunLog {
        let mut events = vec![];
        while self.steps.len() > self.probes && self.steps.len() < BUDGET {
            let t = self.steps.len().saturating_sub(self.probes + 1);
            let view = self.view(w, t);
            let next = self.next();
            let valid = [next[0].is_some(), next[1].is_some(), true];
            let mut event = h.decide(
                view,
                valid,
                w.stress,
                policy,
                self.seed.wrapping_add(t as u64),
            );
            if events.is_empty()
                && let Some(a) = force
            {
                assert!(valid[a as usize]);
                event.action = a;
            }
            let action = event.action;
            events.push(event);
            if action == Act::Submit {
                break;
            }
            let e = next[action as usize].unwrap();
            self.add(m, w, e);
        }
        let best = self.current();
        let invoice = w.invoice(best, self.steps.len().saturating_sub(self.probes + 1));
        RunLog {
            steps: self.steps[self.probes..].to_vec(),
            events,
            best,
            best_fee: self.steps[self.best].fee,
            invoice,
            stress: w.stress,
            probes: self.probes,
            distinct: self.addressed.len(),
            offered: self.offered.len(),
            work: self.distances,
            retrieved: self.retrieved,
        }
    }
}
pub fn begin(m: &mut Memory, key: u64, w: &World) -> Walk {
    let mut r = SplitMix64::new(key ^ 0x7abc612);
    let probes = m.items.len().min(PROBES);
    let mut steps = vec![];
    let mut evidence = vec![];
    for i in 0..probes {
        let row = if m.items.len() <= PROBES {
            i
        } else {
            pick(&mut r, m.items.len())
        };
        let y = m.items[row].effect;
        let fee = w.market.bill(y);
        steps.push(Step {
            parent: 0,
            row: row + 1,
            fee,
            state: y,
            fresh: false,
            frontier: false,
        });
        evidence.push((y, fee));
    }
    let best = (0..probes).min_by_key(|&i| steps[i].fee).unwrap();
    let mut q = cue(&evidence);
    let mut counts = [[0i64; 8]; 8];
    for (x, _) in evidence {
        for (i, v) in x.iter().enumerate() {
            counts[i][*v as usize] += 1;
        }
    }
    for (row, n) in q.0.iter_mut().zip(counts) {
        for (e, f) in row.iter_mut().zip(n) {
            *e = *e * 1024 / f.max(1);
        }
    }
    let seen: HashSet<_> = steps.iter().map(|s| s.state).collect();
    let mut start = Walk {
        seed: r.next_u64(),
        q,
        seen: seen.clone(),
        addressed: seen.clone(),
        offered: seen,
        queue: BinaryHeap::new(),
        focus: vec![],
        steps,
        best,
        probes,
        additions: 0,
        openings: 0,
        distances: 0,
        retrieved: 0,
    };
    start.emit(m, 0);
    start.park();
    // A common paid first expansion presents a genuine decision point.
    // No case is selected by whether this first action helped.
    start.emit(m, best + 1);
    let [a, b] = start.next();
    let mut edge = a.or(b);
    if edge.is_none() {
        let mut others: Vec<_> = (0..probes).filter(|&i| i != best).collect();
        others.sort_by_key(|&i| start.steps[i].fee);
        for i in others {
            start.emit(m, i + 1);
            if let Some(e) = start.next()[0] {
                edge = Some(e);
                break;
            }
        }
    }
    let Some(chosen) = edge else { return start };
    start.add(m, w, chosen);
    start
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Memory {
        let mut mem = Memory::new(34);
        for i in 0..46 {
            let mut y = ID;
            shuffle(&mut y, &mut SplitMix64::new(9 + i));
            mem.push(0, 0, &[0], y);
        }
        mem
    }
    #[test]
    fn settlement_never_changes_a_quoted_route() {
        let mut flags = [false; 2];
        for key in 0..25 {
            let w = World::new(key);
            flags[usize::from(w.stress)] = true;
            assert_eq!(w.invoice(ID, 0), w.market.bill(ID));
            for i in 1..=BUDGET {
                assert!(w.invoice(ID, i) >= w.invoice(ID, i - 1));
                if !w.stress {
                    assert_eq!(w.invoice(ID, i), w.market.bill(ID));
                }
            }
        }
        assert_eq!(flags, [true, true]);
    }
    #[test]
    fn seeing_all_experiences_can_still_open_new_successors() {
        let mut m = sample();
        let w = World::new(13);
        let v = begin(&mut m, 13, &w);
        assert_eq!(v.additions, 0);
        assert!(v.openings > 0);
        assert_eq!(v.novel_links(), 0);
    }
    #[test]
    fn first_choice_does_not_read_future_dispatches() {
        let mut m = sample();
        let mut w = World::new(19);
        let mut v = begin(&mut m, 19, &w);
        let mut other = v.clone();
        let a = v.run(&mut m, &w, &Bank::default(), Policy::Recall, None);
        w.expired[1..].fill([u8::MAX; 4]);
        let b = other.run(&mut m, &w, &Bank::default(), Policy::Recall, None);
        assert_eq!(a.events.first(), b.events.first());
    }
}
