//! Run only after sealing. Retrospective necessity, future contracts, exact
//! equality and counterfactual decisions never enter the search process.
use super::*;
use search::{Choice, METER, Step, Stop, Trial};
use std::collections::VecDeque;

#[derive(Serialize, Deserialize)]
pub struct Rise {
    pub step: usize,
    pub id: usize,
    pub next: usize,
    pub drop_fee: u16,
    pub drop_exact: bool,
    pub new_state: bool,
}
#[derive(Serialize, Deserialize)]
pub struct Case {
    pub target: Map,
    pub actual: Map,
    pub shortest: Option<usize>,
    pub unseen: bool,
    pub exact: [bool; 9],
    pub accepted: [bool; 9],
    pub fees: [u16; 3],
    pub depth: usize,
    pub ports: usize,
    pub chain: Vec<usize>,
    pub costs: Vec<u16>,
    pub states: Vec<Map>,
    pub rises: Vec<Rise>,
    pub past: Vec<(usize, usize, usize, u16, bool)>,
    pub expanded_rises: usize,
    pub waited: usize,
    pub old_count: usize,
    pub saved_at_start: usize,
    pub exposure: (usize, usize),
    pub extra: usize,
    pub early_gain: u16,
    pub first_exact: Option<usize>,
    pub heldout: [u16; 8],
}
// First rule out all one- and two-episode solutions; on the remainder
// plain BFS over reachable behaviors. No horizon, repetition is legal.
fn shortest(m: &Memory, goal: Map) -> Option<usize> {
    let set: HashSet<_> = m.items.iter().map(|e| e.effect).collect();
    if set.contains(&goal) {
        return Some(1);
    }
    for &a in &set {
        let mut rem = ID;
        for (v, y) in a.iter().zip(goal) {
            rem[*v as usize] = y;
        }
        if set.contains(&rem) {
            return Some(2);
        }
    }
    let mut seen = set.clone();
    let mut front: VecDeque<_> = set.iter().map(|&x| (x, 1)).collect();
    while let Some((x, d)) = front.pop_front() {
        for &y in &set {
            let z = compose(x, y);
            if z == goal {
                return Some(d + 1);
            }
            if seen.insert(z) {
                front.push_back((z, d + 1));
            }
        }
    }
    None
}
pub fn arms(r: &Trial) -> [&Choice; 9] {
    let a = &r.controls;
    assert_eq!(a.len(), 7);
    [
        &r.live, &r.shadow, &a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &a[6],
    ]
}
fn without(s: &Start, ids: &[usize], at: usize) -> Map {
    let mut ids = ids.to_vec();
    ids.remove(at);
    execute(&s.lib, &panel::flatten(&s.mem, &ids))
}
fn check(s: &mut Start, h: &search::History, key: u64, r: &Trial) -> Case {
    let markets: [Market; 3] = std::array::from_fn(|k| contract(key, k as u64));
    let market = &markets[0];
    let goal = target(key);
    let unseen = !s.seen.contains(&goal);
    let minimum = shortest(&s.mem, goal);
    let mut accepted = [false; 9];
    let mut exact = [false; 9];
    for (k, bid) in arms(r).iter().enumerate() {
        assert!(bid.when <= bid.work.used && bid.work.used <= METER);
        assert!(
            !bid.route.is_empty()
                && bid
                    .route
                    .iter()
                    .all(|&id| id > 0 && id <= s.mem.items.len())
        );
        let path = panel::flatten(&s.mem, &bid.route);
        let x = execute(&s.lib, &path);
        if k == 8 {
            assert!(bid.route.len() <= 3);
        }
        if k == 4 {
            assert!(bid.route.len() <= 3 && path.len() <= 12);
        }
        if k == 5 {
            assert!(bid.route.iter().all(|j| !h.hidden.contains(&(j - 1))));
        }
        assert_eq!(market.bill(x), bid.fee);
        exact[k] = x == goal;
        if exact[k] {
            assert!(minimum.is_some_and(|n| n <= bid.route.len()));
        }
        accepted[k] = markets.iter().all(|p| p.bill(x) <= PRICE);
    }
    let live = &r.live;
    let log = &r.log;
    assert_eq!(log.len(), live.work.used);
    assert_eq!(log.len() + r.extension.len(), r.shadow.work.used);
    assert_eq!(live.route, search::path(log, live.when));
    let combined: Vec<_> = log.iter().chain(&r.extension).copied().collect();
    assert_eq!(r.shadow.route, search::path(&combined, r.shadow.when));
    match live.work.reason {
        Stop::Floor => assert_eq!(live.fee, 0),
        Stop::Meter => assert_eq!(log.len(), METER),
        Stop::Exhausted => assert!(log.len() < METER),
        Stop::Opportunity => {
            let w = live.work;
            assert!(w.possible * h.trials.max(1) as i64 <= h.gain as i64 * 1024 * w.samples as i64);
            assert!(!r.extension.is_empty());
        }
    }
    let mut best = (u16::MAX, 0);
    let mut results = vec![ID];
    let mut active = HashSet::new();
    let mut is_new = vec![false];
    let mut expanded = HashSet::new();
    let mut waited = HashSet::new();
    let mut first_exact = None;
    let mut calls = 0;
    let mut lengths = vec![0];
    for (k, &Step(p, j, bill)) in combined.iter().enumerate() {
        assert!(p <= k && j > 0 && j <= s.mem.items.len());
        let e = &s.mem.items[j - 1];
        let mut y = results[p];
        let len = lengths[p] + e.path.len();
        lengths.push(len);
        for (pos, &port) in e.path.iter().enumerate() {
            y = y.map(|x| s.lib[port][x as usize]);
            if k < log.len() && pos + 1 < e.path.len() {
                s.seen.insert(y);
            }
        }
        assert_eq!(y, compose(results[p], e.effect));
        assert_eq!(bill, market.bill(y));
        if k >= live.work.probes {
            assert!(!active.contains(&y));
        }
        active.insert(y);
        if y == goal && first_exact.is_none() {
            first_exact = Some(k + 1);
        }
        best = best.min((bill, k + 1));
        calls += len;
        if k < log.len() {
            is_new.push(s.seen.insert(y));
            if p != 0 && log[p - 1].0 != 0 && log[p - 1].2 > log[log[p - 1].0 - 1].2 {
                expanded.insert(p);
                if k + 1 > p + 1 {
                    waited.insert(p);
                }
            }
        }
        results.push(y);
        if k + 1 == log.len() {
            assert_eq!(best, (live.fee, live.when));
            assert_eq!(calls, live.work.ports);
        }
    }
    assert_eq!(calls, r.shadow.work.ports);
    assert_eq!(best, (r.shadow.fee, r.shadow.when));
    let mut at = live.when;
    let mut chain = vec![];
    while at != 0 {
        chain.push(at);
        at = log[at - 1].0;
    }
    chain.reverse();
    let states: Vec<_> = chain.iter().map(|&id| results[id]).collect();
    let costs: Vec<_> = chain.iter().map(|&id| log[id - 1].2).collect();
    let mut rises = vec![];
    let mut past = vec![];
    for (k, &id) in chain.iter().enumerate() {
        let idx = log[id - 1].1 - 1;
        if h.hidden.contains(&idx) {
            let e = &s.mem.items[idx];
            let drop = without(s, &live.route, k);
            past.push((
                idx + 1,
                e.round - 100,
                e.job,
                market.bill(drop),
                drop == goal,
            ));
        }
        if k > 0 && k + 1 < chain.len() && costs[k] > costs[k - 1] {
            let drop = without(s, &live.route, k);
            rises.push(Rise {
                step: k + 1,
                id,
                next: chain[k + 1],
                drop_fee: market.bill(drop),
                drop_exact: drop == goal,
                new_state: is_new[id],
            });
        }
    }
    let actual = results[live.when];
    let fees = markets.each_ref().map(|m| m.bill(actual));
    let heldout = std::array::from_fn(|i| contract(key, 100 + i as u64).bill(actual));
    Case {
        target: goal,
        actual,
        shortest: minimum,
        unseen,
        exact,
        accepted,
        fees,
        depth: chain.len(),
        ports: lengths[live.when],
        chain,
        costs,
        states,
        rises,
        past,
        expanded_rises: expanded.len(),
        waited: waited.len(),
        old_count: s.mem.items.len(),
        saved_at_start: h.hidden.len(),
        exposure: (h.gain, h.trials),
        extra: r.extension.len(),
        early_gain: live.fee - r.shadow.fee,
        first_exact,
        heldout,
    }
}
pub fn score(dir: &Path, panel: Panel, m: usize) {
    let logs: Vec<Vec<Trial>> = read(dir, &format!("plans-{}-{m}.json", panel.name()));
    let branches = panel::lives(panel, m);
    assert_eq!(branches.len(), logs.len());
    let mut out = vec![];
    for ((mut s, keys), rows) in branches.into_iter().zip(logs) {
        let mut h = search::History::default();
        assert_eq!(keys.len(), rows.len());
        let mut checks = vec![];
        for (t, (key, r)) in keys.into_iter().zip(rows).enumerate() {
            let a = check(&mut s, &h, key, &r);
            panel::advance(&mut s, &mut h, t, &r.live, &r.log);
            checks.push(a);
        }
        out.push(checks);
    }
    let file = format!("audit-{}-{m}.json", panel.name());
    save(dir, &file, &out);
    eprintln!("checked {file}");
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn minimum_counts_repeats_and_distinguishes_unreachable() {
        let mut m = Memory::new(55);
        m.push(0, 0, &[1], [1, 2, 3, 4, 5, 6, 7, 0]);
        assert_eq!(shortest(&m, ID), Some(8));
        assert_eq!(shortest(&m, [2, 3, 4, 5, 6, 7, 0, 1]), Some(2));
        assert_eq!(shortest(&m, [1, 0, 2, 3, 4, 5, 6, 7]), None);
    }
}
