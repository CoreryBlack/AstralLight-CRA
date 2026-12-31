//! Old test keys are read verbatim. The narrow-access continuation starts at
//! the end of the last sealed depth stream, then draws independent targets.
use super::*;
use search::{Choice, History as Flow, Step};
#[derive(Deserialize)]
struct OldLife {
    entries: usize,
    results: Vec<OldTrial>,
}
#[derive(Deserialize)]
struct OldTrial {
    trials: Vec<Vec<usize>>,
    winners: Vec<OldChoice>,
}
#[derive(Deserialize)]
struct OldChoice {
    plan: Vec<usize>,
    bill: u16,
    at: usize,
}

pub fn lives(panel: Panel, m: usize) -> Vec<(Start, Vec<u64>)> {
    let d = Path::new(ROOT).join(if panel == Panel::Random {
        "paired-v3"
    } else {
        "depth-v1"
    });
    let tasks: Vec<Vec<u64>> = read(&d, &format!("keys-{m}.json"));
    let original = inputs(m);
    assert_eq!(tasks.len(), original.len());
    if panel != Panel::Narrow {
        return original.into_iter().zip(tasks).collect();
    }
    let old: Vec<OldLife> = read(&d, &format!("plans-{m}.json"));
    assert_eq!(old.len(), tasks.len());
    original
        .into_iter()
        .zip(tasks)
        .zip(old)
        .enumerate()
        .map(|(i, ((mut s, keys), past))| {
            assert_eq!(
                (past.entries, past.results.len()),
                (s.mem.items.len(), keys.len())
            );
            for (t, (r, key)) in past.results.into_iter().zip(keys).enumerate() {
                let world = contract(key, 0);
                let winner = &r.winners[4];
                let mut best = (u16::MAX, 0);
                let mut chosen = None;
                for (k, ids) in r.trials.into_iter().enumerate() {
                    let path = flatten(&s.mem, &ids);
                    let x = observe(&s.lib, &path, &mut s.seen);
                    best = best.min((world.bill(x), k));
                    if k == winner.at {
                        assert_eq!(ids, winner.plan);
                        chosen = Some((path, x));
                    }
                }
                assert_eq!(best, (winner.bill, winner.at));
                let (path, x) = chosen.unwrap();
                s.mem.push(ROUNDS + t, 0, &path, x);
            }
            // The external access restriction depends on neither target nor
            // outcome. No operation is erased or rewritten in the old archive.
            let mut r = SplitMix64::new(seed(m, i, 0) ^ 0xe1823);
            let mut memory = Memory::new(r.next_u64());
            for row in &s.mem.items {
                if pick(&mut r, 256) == 0 {
                    memory.push(row.round, row.job, &row.path, row.effect);
                }
            }
            assert!(!memory.items.is_empty());
            s.mem = memory;
            let mut r = SplitMix64::new(seed(m, i, 0) ^ 0x175ea09f);
            (s, (0..TASKS).map(|_| r.next_u64()).collect())
        })
        .collect()
}
pub fn flatten(m: &Memory, ids: &[usize]) -> Route {
    ids.iter()
        .filter(|&&k| k > 0)
        .flat_map(|&k| m.items[k - 1].path.iter().copied())
        .collect()
}
/// Record the route actually submitted, with each internal activation as
/// a separately addressable prefix. The hidden mask is for ablation only.
pub fn advance(s: &mut Start, h: &mut Flow, t: usize, live: &Choice, log: &[Step]) {
    let mut at = live.when;
    let mut ids = vec![];
    while at != 0 {
        ids.push(at);
        let p = log[at - 1].0;
        assert!(p < at);
        at = p;
    }
    let mut path = vec![];
    for id in ids.into_iter().rev() {
        let search::Step(parent, j, bill) = log[id - 1];
        path.extend(&s.mem.items[j - 1].path);
        let x = execute(&s.lib, &path);
        if id != live.when {
            h.pool.push(s.mem.items.len());
        }
        if parent > 0 && id != live.when && bill > log[parent - 1].2 {
            h.hidden.insert(s.mem.items.len());
        }
        s.mem.push(100 + t, id, &path, x);
    }
    h.gain += live.work.gain;
    h.trials += live.work.used - live.work.probes;
}
pub fn record(dir: &Path, panel: Panel, m: usize) {
    let mut lives_out = vec![];
    for (mut s, keys) in lives(panel, m) {
        let mut h = Flow::default();
        let mut rows = vec![];
        for (t, key) in keys.into_iter().enumerate() {
            let market = contract(key, 0);
            let (choice, log) = search::run(
                &mut s.mem,
                key ^ 0x3c0048,
                &h,
                search::Mode::Open,
                search::METER,
                &|y| market.bill(y),
            );
            advance(&mut s, &mut h, t, &choice, &log);
            rows.push((choice, log));
        }
        lives_out.push(rows);
    }
    save(dir, &format!("live-{}-{m}.json", panel.name()), &lives_out);
}
pub fn compare(dir: &Path, panel: Panel, m: usize) {
    let old: Vec<Vec<(Choice, Vec<Step>)>> = read(dir, &format!("live-{}-{m}.json", panel.name()));
    let mut trials = vec![];
    assert_eq!(old.len(), ORDERS);
    for ((mut s, keys), prior) in lives(panel, m).into_iter().zip(old) {
        let mut h = Flow::default();
        let mut rows = vec![];
        assert_eq!(keys.len(), prior.len());
        for (t, (key, (choice, log))) in keys.into_iter().zip(prior).enumerate() {
            let market = contract(key, 0);
            let r = search::counterfactuals(
                &mut s.mem,
                key ^ 0x3c0048,
                &h,
                |y| market.bill(y),
                choice,
                log,
            );
            advance(&mut s, &mut h, t, &r.live, &r.log);
            rows.push(r);
        }
        trials.push(rows);
    }
    save(dir, &format!("plans-{}-{m}.json", panel.name()), &trials);
}
