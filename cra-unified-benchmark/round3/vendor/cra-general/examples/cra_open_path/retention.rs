//! Counterfactual equal-access masks for earlier uphill prefixes.
//! Every activity count is frozen before seeing the next contract.
//! No score, mask, or alternative submission is carried into the next round.
use super::*;
use search::{Choice, History as Flow, METER, Mode, Trial};
use std::collections::HashMap;

#[derive(Serialize, Deserialize)]
pub struct Exposure {
    pub branch: usize,
    pub task: usize,
    pub pool: Vec<(usize, usize)>,
    pub masked: usize,
    pub baseline: bool,
    pub exact: [bool; 3],
    pub decisions: [Choice; 3],
}
fn masks(pool: &[(usize, usize)]) -> [HashSet<usize>; 3] {
    let k = pool.len() / 2;
    let mut sorted = pool.to_vec();
    sorted.sort_by_key(|&(_, count)| count);
    // Tie order follows the shared independent shuffle.
    let low = sorted.iter().take(k).map(|x| x.0).collect();
    sorted.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    let high = sorted.iter().take(k).map(|x| x.0).collect();
    let random = pool.iter().take(k).map(|x| x.0).collect();
    [low, random, high]
}
pub fn measure(dir: &Path, m: usize) {
    let panel = Panel::Narrow;
    let logs: Vec<Vec<Trial>> = read(dir, &format!("plans-narrow-{m}.json"));
    let mut out = vec![];
    for (branch, ((mut s, keys), rows)) in panel::lives(panel, m).into_iter().zip(logs).enumerate()
    {
        let mut h = Flow::default();
        let mut frequency = HashMap::<(usize, usize), usize>::new();
        for (task, (key, r)) in keys.into_iter().zip(rows).enumerate() {
            let mut pool: Vec<_> = h
                .hidden
                .iter()
                .map(|&j| {
                    let e = &s.mem.items[j];
                    let birth = e.round - 100;
                    assert!(birth < task);
                    (j, frequency[&(birth, e.job)])
                })
                .collect();
            if pool.len() >= 2 {
                pool.sort_unstable();
                shuffle(&mut pool, &mut SplitMix64::new(key ^ 0x75412));
                let market = contract(key, 0);
                let decisions = masks(&pool).map(|hidden| {
                    let reduced = Flow {
                        hidden,
                        ..Flow::default()
                    };
                    search::run(
                        &mut s.mem,
                        key ^ 0x3c0048,
                        &reduced,
                        Mode::Hide,
                        METER,
                        &|y| market.bill(y),
                    )
                    .0
                });
                let exact = decisions.each_ref().map(|b| {
                    let y = execute(&s.lib, &panel::flatten(&s.mem, &b.route));
                    assert_eq!(b.fee, market.bill(y));
                    y == target(key)
                });
                let baseline =
                    execute(&s.lib, &panel::flatten(&s.mem, &r.shadow.route)) == target(key);
                out.push(Exposure {
                    branch,
                    task,
                    masked: pool.len() / 2,
                    pool,
                    exact,
                    decisions,
                    baseline,
                });
            }
            for &search::Step(parent, _, _) in &r.log {
                *frequency.entry((task, parent)).or_default() += 1;
            }
            panel::advance(&mut s, &mut h, task, &r.live, &r.log);
        }
    }
    save(dir, &format!("retention-{m}.json"), &out);
}
pub fn summarize(dir: &Path) {
    let mut all = vec![];
    let print = |label: &str, v: &[Exposure]| {
        let hit = |k: usize| v.iter().filter(|x| x.exact[k]).count();
        let mixed = v
            .iter()
            .filter(|x| x.pool.iter().any(|&(_, n)| n != x.pool[0].1))
            .count();
        println!(
            "retention-{label} n={} varied={} all={} keep_high={} random={} keep_low={} high_only={} random_only={}",
            v.len(),
            mixed,
            v.iter().filter(|x| x.baseline).count(),
            hit(0),
            hit(1),
            hit(2),
            v.iter().filter(|x| x.exact[0] && !x.exact[1]).count(),
            v.iter().filter(|x| !x.exact[0] && x.exact[1]).count()
        );
    };
    for m in PEOPLE {
        let v: Vec<Exposure> = read(dir, &format!("retention-{m}.json"));
        print(&m.to_string(), &v);
        all.extend(v);
    }
    print("pooled", &all);
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equal_exposure_and_common_tie_breaks() {
        let [low, random, high] = masks(&[(1, 9), (3, 1), (4, 2), (9, 3), (7, 1)]);
        assert_eq!(low, HashSet::from([3, 7]));
        assert_eq!(random, HashSet::from([1, 3]));
        assert_eq!(high, HashSet::from([1, 9]));
        let [a, b, c] = masks(&[(1, 1), (3, 1), (7, 1)]);
        assert_eq!(a, b);
        assert_eq!(b, c);
    }
}
