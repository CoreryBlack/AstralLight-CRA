//! All diagnostics are computed after sealing live decisions. No forced
//! continuation or test-world invoice is admitted to episodic memory.
use super::*;
use experience::{ACTS, Act};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
struct Cost {
    action: Act,
    invoice: u16,
    exact: bool,
    spent: usize,
    distances: usize,
    reach: usize,
}
fn cost(r: &RunLog, goal: Map) -> Cost {
    Cost {
        action: r.events.first().map_or(Act::Submit, |e| e.action),
        invoice: r.invoice,
        exact: r.best == goal,
        spent: r.steps.len() + r.probes,
        distances: r.work,
        reach: r.offered,
    }
}
#[derive(Serialize, Deserialize)]
struct Check {
    t: usize,
    stress: bool,
    up: bool,
    all_actions: bool,
    initial: u16,
    activated: usize,
    new_states: usize,
    fresh_links: usize,
    contacts: usize,
    via_new: bool,
    paid_result: bool,
    first_via: bool,
    stop: bool,
    arms: [Cost; 6],
    fork: Option<[Cost; 3]>,
    mask: Option<[Cost; 2]>,
    long: Option<[Cost; 2]>,
    prefix: usize,
    matched: [Option<u16>; 3],
    extend: [Option<Cost>; 2],
    parent: Option<walk::Step>,
    outside: usize,
    proof: Option<Witness>,
}
fn verify(r: &RunLog, start: &walk::Walk, m: &Memory, w: &World, t: usize) {
    let mut steps = start.steps[..r.probes].to_vec();
    for &step in &r.steps {
        let x = if step.parent == 0 {
            ID
        } else {
            steps[step.parent - 1].state
        };
        let y = compose(x, m.items[step.row - 1].effect);
        assert_eq!(step.state, y);
        assert_eq!(step.fee, w.market.bill(y));
        steps.push(step);
    }
    let best = steps.iter().min_by_key(|s| s.fee).unwrap();
    assert_eq!((r.best, r.best_fee), (best.state, best.fee));
    assert_eq!(
        r.invoice,
        w.invoice(r.best, r.steps.len().saturating_sub(1))
    );
    for event in &r.events {
        assert!(event.cases.iter().all(|&k| k <= t));
    }
    assert!(steps.len() <= walk::BUDGET);
}
// The first expansion has id probes+1. Check whether it led to a newly
// addressed behavior and an unprecedented successor on the winning chain.
fn via(r: &RunLog, first_only: bool) -> bool {
    let mut id = r
        .steps
        .iter()
        .position(|s| s.state == r.best)
        .map_or(0, |i| i + 1 + r.probes);
    while id > r.probes + 1 {
        let edge = r.steps[id - r.probes - 1];
        if edge.parent > r.probes && edge.fresh && edge.frontier {
            let i = edge.parent - r.probes - 1;
            if (!first_only || i == 0) && r.events[i].view.0[1] > r.events[i].view.0[2] {
                return true;
            }
        }
        id = edge.parent;
    }
    false
}
// Independent, stronger-than-observed reachability check. Even granting
// every earlier probe and the identity access to the entire library, could
// any of them have emitted this successor in one step?
fn outside(maps: &HashSet<Map>, prior: &[Map], y: Map) -> bool {
    prior.iter().all(|f| {
        let mut need = ID;
        for (k, v) in f.iter().zip(y) {
            need[*k as usize] = v;
        }
        !maps.contains(&need)
    })
}
#[derive(Serialize, Deserialize)]
struct Witness {
    row: usize,
    output: Map,
    outside: bool,
    best_prior_rank: usize,
    worst_new_rank: usize,
}
fn witness(
    s: &walk::Walk,
    m: &Memory,
    maps: &HashSet<Map>,
    prior: &[Map],
    r: &RunLog,
) -> Option<Witness> {
    if !via(r, true) {
        return None;
    }
    let mut id = r.steps.iter().position(|x| x.state == r.best).unwrap() + r.probes + 1;
    let edge = loop {
        let e = r.steps[id - r.probes - 1];
        if e.parent == r.probes + 1 {
            break e;
        }
        id = e.parent;
    };
    assert!(edge.frontier && edge.fresh);
    let g = m.items[edge.row - 1].effect;
    let best_prior_rank = prior
        .iter()
        .map(|&f| {
            let v = s.activation(compose(f, g));
            1 + maps
                .iter()
                .filter(|&&h| s.activation(compose(f, h)) > v)
                .count()
        })
        .min()
        .unwrap();
    let v = s.activation(edge.state);
    let worst_new_rank = maps
        .iter()
        .filter(|&&h| s.activation(compose(s.last().state, h)) >= v)
        .count();
    Some(Witness {
        row: edge.row,
        output: edge.state,
        outside: outside(maps, prior, edge.state),
        best_prior_rank,
        worst_new_rank,
    })
}
pub fn audit(dir: &Path, panel: Panel, m: usize) {
    let old: Vec<Vec<RunLog>> = read(dir, &format!("live-{}-{m}.json", panel.name()));
    let lives = resume(panel, m);
    assert_eq!(lives.len(), old.len());
    let mut out = vec![];
    for (i, (mut mem, rows)) in lives.into_iter().zip(old).enumerate() {
        let maps: HashSet<_> = mem.items.iter().map(|e| e.effect).collect();
        let mut bank = Bank::default();
        let mut early = Bank::default();
        let mut batch = vec![];
        assert_eq!(rows.len(), JOBS);
        for (t, actual) in rows.into_iter().enumerate() {
            let key = job(m, i, t);
            let w = World::new(key);
            let goal = target(key);
            let mut start = walk::begin(&mut mem, key, &w);
            verify(&actual, &start, &mem, &w, t);
            let all_actions = start.available();
            let up = start.uphill();
            let maskable = up && start.novel_links() > 0;
            let fresh_links = start.novel_links();
            let run = |mem: &mut Memory, h: &Bank, policy, force| {
                start.clone().run(mem, &w, h, policy, force)
            };
            let mut end = start.clone();
            assert_eq!(end.run(&mut mem, &w, &bank, Policy::Recall, None), actual);
            let parent = start.last().parent.checked_sub(1).map(|i| start.steps[i]);
            let options = end.moves();
            let extend = std::array::from_fn(|i| {
                (actual.stopped() && options[i]).then(|| {
                    cost(
                        &end.clone()
                            .run(&mut mem, &w, &bank, Policy::Recall, Some(ACTS[i])),
                        goal,
                    )
                })
            });
            let steps = actual.steps.len().saturating_sub(1);
            let matched = [Policy::Blind, Policy::Shuffle, Policy::Random]
                .map(|p| start.clone().matched(&mut mem, &w, &bank, p, steps));
            let real = cost(&actual, goal);
            let mut arms = [real; 6];
            for (j, p) in [
                Policy::Blind,
                Policy::Shuffle,
                Policy::Random,
                Policy::Submit,
                Policy::Recall,
            ]
            .into_iter()
            .enumerate()
            {
                let past = if j == 4 { &early } else { &bank };
                arms[j + 1] = cost(&run(&mut mem, past, p, None), goal);
            }
            let fork = all_actions.then(|| {
                ACTS.map(|a| {
                    if a == real.action {
                        real
                    } else {
                        cost(&run(&mut mem, &bank, Policy::Recall, Some(a)), goal)
                    }
                })
            });
            let mask = maskable.then(|| {
                [false, true].map(|placebo| {
                    let mut v = start.clone();
                    v.mask(placebo);
                    cost(&v.run(&mut mem, &w, &bank, Policy::Recall, None), goal)
                })
            });
            let long = (t % 16 == 15).then(|| {
                [Policy::Follow, Policy::Switch].map(|p| cost(&run(&mut mem, &bank, p, None), goal))
            });
            let initial = w.market.bill(start.current());
            let contacts = actual
                .steps
                .iter()
                .filter(|s| {
                    s.parent > actual.probes && s.fresh && s.frontier && {
                        let view = actual.events[s.parent - 1 - actual.probes].view.0;
                        view[1] > view[2]
                    }
                })
                .count();
            let prior: Vec<_> = std::iter::once(ID)
                .chain(start.steps[..actual.probes].iter().map(|e| e.state))
                .collect();
            let outside_count = if up {
                start
                    .candidates()
                    .filter(|&y| outside(&maps, &prior, y))
                    .collect::<HashSet<_>>()
                    .len()
            } else {
                0
            };
            let proof = witness(&start, &mem, &maps, &prior, &actual);
            if proof.as_ref().is_some_and(|p| p.outside) {
                assert!(outside_count > 0);
            }
            batch.push(Check {
                outside: outside_count,
                proof,
                t,
                stress: w.stress,
                up,
                all_actions,
                initial,
                activated: start.additions,
                new_states: start.openings,
                fresh_links,
                contacts,
                via_new: via(&actual, false),
                paid_result: actual.invoice < initial,
                first_via: via(&actual, true),
                stop: actual.stopped(),
                arms,
                fork,
                mask,
                long,
                prefix: actual.probes + 1,
                matched,
                extend,
                parent,
            });
            if t < 16 {
                early.remember(&actual);
            }
            bank.remember(&actual);
        }
        out.push(batch);
    }
    save(dir, &format!("audit-{}-{m}.json", panel.name()), &out);
}
fn describe(tag: &str, rows: &[Check]) {
    let count = |f: fn(&Check) -> bool| rows.iter().filter(|x| f(x)).count();
    let slopes: Vec<_> = rows.iter().filter(|x| x.up).collect();
    let reused: Vec<_> = rows.iter().filter(|x| x.first_via).collect();
    let masks: Vec<_> = rows.iter().filter(|x| x.mask.is_some()).collect();
    let strict = |p: &Witness| p.best_prior_rank > K && p.worst_new_rank <= K;
    println!(
        "\n[{tag}] n={} up={} retrieved={} new_next={} exhaustive_new={} used_on_best={} lower={} exact={} outside_used={} outside_exact={} rank_jump={} both={} both_exact={}",
        rows.len(),
        slopes.len(),
        count(|x| x.up && x.activated > 0),
        count(|x| x.up && x.new_states > 0),
        count(|x| x.up && x.outside > 0),
        reused.len(),
        count(|x| x.first_via && x.paid_result),
        count(|x| x.first_via && x.arms[0].exact),
        count(|x| x.proof.as_ref().is_some_and(|p| p.outside)),
        count(|x| x.arms[0].exact && x.proof.as_ref().is_some_and(|p| p.outside)),
        reused
            .iter()
            .filter(|x| strict(x.proof.as_ref().unwrap()))
            .count(),
        reused
            .iter()
            .filter(|x| x.proof.as_ref().is_some_and(|p| p.outside && strict(p)))
            .count(),
        reused
            .iter()
            .filter(|x| x.arms[0].exact && x.proof.as_ref().is_some_and(|p| p.outside && strict(p)))
            .count()
    );
    for k in 0..2 {
        let delta: Vec<_> = masks
            .iter()
            .map(|x| i64::from(x.mask.unwrap()[k].invoice) - i64::from(x.arms[0].invoice))
            .collect();
        println!(
            "mask={} n={} worse={} better={} invoice_delta={} on_path_worse={}",
            ["new", "random"][k],
            delta.len(),
            delta.iter().filter(|&&g| g > 0).count(),
            delta.iter().filter(|&&g| g < 0).count(),
            delta.iter().sum::<i64>(),
            reused
                .iter()
                .filter(|x| x.mask.unwrap()[k].invoice > x.arms[0].invoice)
                .count()
        );
    }
    let mut directions = [0; 2];
    let mut matrix = [[0; 3]; 3];
    let mut fork_n = 0;
    for x in &slopes {
        let Some(f) = x.fork else {
            continue;
        };
        fork_n += 1;
        let a = x.arms[0].action as usize;
        let values = f.map(|v| v.invoice);
        let low = *values.iter().min().unwrap();
        assert_eq!(values[a], x.arms[0].invoice);
        if values[0] != values[1] && a < 2 {
            directions[usize::from(values[a] < values[1 - a])] += 1;
        }
        if values.iter().filter(|&&v| v == low).count() == 1 {
            let correct = values.iter().position(|&v| v == low).unwrap();
            matrix[correct][a] += 1;
        }
    }
    println!(
        "3way_up={fork_n} unique_best_rows_selected_columns={matrix:?} non_submit_different_invoices[wrong,right]={directions:?}"
    );
    for stress in [false, true] {
        let tasks: Vec<_> = rows.iter().filter(|x| x.stress == stress).collect();
        let label = if stress { "expiring" } else { "stable" };
        for (block, a, b) in [("early", 0, 24), ("late", 72, 96), ("all", 0, 96)] {
            let selected: Vec<_> = tasks
                .iter()
                .copied()
                .filter(|x| (a..b).contains(&x.t))
                .collect();
            let n = selected.len();
            let averages = std::array::from_fn::<_, 6, _>(|j| {
                selected
                    .iter()
                    .map(|x| x.arms[j].invoice as usize)
                    .sum::<usize>() as f64
                    / n as f64
            });
            let first = ACTS.map(|a| selected.iter().filter(|x| x.arms[0].action == a).count());
            println!(
                "{label} {block} n={n} initial_actions={first:?} invoice_means={averages:.4?}"
            );
        }
        let mut close = [0usize; 5];
        let mut matched = [0i64; 3];
        let mut paired = [0; 3];
        for x in &tasks {
            if x.stop {
                close[0] += 1;
            }
            if x.extend.iter().any(Option::is_some) {
                close[1] += 1;
            }
            if x.extend
                .iter()
                .flatten()
                .any(|v| v.invoice < x.arms[0].invoice)
            {
                close[2] += 1;
            }
            if !x.arms[0].exact && x.extend.iter().flatten().any(|v| v.exact) {
                close[3] += 1;
            }
            if x.extend.iter().any(Option::is_some)
                && x.extend
                    .iter()
                    .flatten()
                    .all(|v| v.invoice > x.arms[0].invoice)
            {
                close[4] += 1;
            }
            for (i, v) in x.matched.iter().enumerate() {
                if let Some(b) = v {
                    matched[i] += i64::from(*b) - i64::from(x.arms[0].invoice);
                    paired[i] += 1;
                }
            }
        }
        println!(
            "{label} stop[submitted,can_extend,cheaper_after,missed_exact,strict_stop]={close:?} matched_n={paired:?} matched_extra_invoices={matched:?}"
        );
        for (k, name) in ["live", "blind", "shuffle", "random", "submit", "freeze16"]
            .into_iter()
            .enumerate()
        {
            let sum = |op: fn(Cost) -> usize| tasks.iter().map(|x| op(x.arms[k])).sum::<usize>();
            println!(
                "{label} {name} invoices={} exact={} paid_trials={} hnsw_distances={} offered_sum={} wins_vs_live={} losses_vs_live={}",
                sum(|x| x.invoice as usize),
                sum(|x| x.exact as usize),
                sum(|x| x.spent),
                sum(|x| x.distances),
                sum(|x| x.reach),
                tasks
                    .iter()
                    .filter(|x| x.arms[k].invoice < x.arms[0].invoice)
                    .count(),
                tasks
                    .iter()
                    .filter(|x| x.arms[k].invoice > x.arms[0].invoice)
                    .count()
            );
        }
        let long: Vec<_> = tasks.iter().filter(|x| x.long.is_some()).collect();
        let costs = std::array::from_fn::<_, 3, _>(|k| {
            long.iter().map(|x|if k==0{x.arms[0]}else{x.long.unwrap()[k-1]}.invoice as usize).sum::<usize>()
        });
        println!(
            "{label} every16th n={} invoice_sums[live,follow,switch]={costs:?}",
            long.len()
        );
    }
}
pub fn report(dir: &Path) {
    println!(
        "arm order = live, blind to activation counts, shuffled invoices, random, immediate submission, frozen first 16 tasks"
    );
    for p in [Panel::Random, Panel::Narrow] {
        let mut all = vec![];
        for m in PEOPLE {
            let rows: Vec<Vec<Check>> = read(dir, &format!("audit-{}-{m}.json", p.name()));
            assert_eq!(rows.len(), ORDERS);
            assert!(rows.iter().all(|b| b.len() == JOBS));
            let x = rows.into_iter().flatten().collect::<Vec<_>>();
            describe(&format!("{}-{m}", p.name()), &x);
            all.extend(x);
        }
        describe(p.name(), &all);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reach_audit_matches_direct_enumeration() {
        let mut rng = SplitMix64::new(971);
        let mut draw = || {
            let mut f = ID;
            shuffle(&mut f, &mut rng);
            f
        };
        let prior: Vec<_> = (0..15).map(|_| draw()).collect();
        let maps: HashSet<_> = (0..55).map(|_| draw()).collect();
        let mut reachable = HashSet::new();
        for &p in &prior {
            for &q in &maps {
                reachable.insert(compose(p, q));
            }
        }
        for &x in &reachable {
            assert!(!outside(&maps, &prior, x));
        }
        for _ in 0..200 {
            let x = draw();
            assert_eq!(outside(&maps, &prior, x), !reachable.contains(&x));
        }
    }
}
