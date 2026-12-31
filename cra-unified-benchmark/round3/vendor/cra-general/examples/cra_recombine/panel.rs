//! Preselect the stress panel on the initial snapshot only. Never use
//! proposals, later feedback, or the scoring code to choose questions.
use super::*;

pub(super) fn load(dir: &Path, m: usize) -> Vec<Vec<u64>> {
    let keys: Vec<Vec<u64>> = read(dir, &format!("keys-{m}.json"));
    assert_eq!(keys.len(), ORDERS);
    keys
}

fn exclude_short(s: &Start) -> HashSet<Map> {
    let mut excluded = s.seen.clone();
    for a in &s.mem.items {
        for b in &s.mem.items {
            if a.path.len() + b.path.len() <= actor::WIDTH {
                excluded.insert(a.effect.map(|v| b.effect[v as usize]));
            }
        }
        if excluded.len() == 40320 {
            break;
        }
    }
    excluded
}

pub(super) fn prepare(dir: &Path, depth: bool) {
    for m in PEOPLE {
        let mut tasks: Vec<Vec<u64>> = (0..ORDERS)
            .map(|i| (0..TASKS).map(|t| seed(m, i, t)).collect())
            .collect();
        if depth {
            for (i, s) in inputs(m).into_iter().enumerate() {
                let mut excluded = exclude_short(&s);
                excluded.extend(tasks[i].iter().copied().map(target));
                let mut r = SplitMix64::new(seed(m, i, 0) ^ 0x3f99531d);
                tasks[i].clear();
                for _ in 0..400_000 {
                    if tasks[i].len() == 32 || excluded.len() == 40320 {
                        break;
                    }
                    let key = r.next_u64();
                    if excluded.insert(target(key)) {
                        tasks[i].push(key);
                    }
                }
            }
        }
        save(dir, &format!("keys-{m}.json"), &tasks);
    }
}
