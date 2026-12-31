//! Post-seal only. The finite reachability certificate, identities, behavioral
//! labels and counterfactuals in this module are never fed to the actor.
use super::*;
use actor::{Choice, Route, WIDTH};
use std::collections::{HashMap, HashSet, VecDeque, hash_map::Entry};
type Closure = HashMap<Map, (Map, usize, usize)>;
// Nonempty programs, just like the actor. The identity can be reached by
// composition, even when it isn't an available one-step action.
fn enumerate(lib: &[Map]) -> Closure {
    let mut paths = HashMap::with_capacity(40320);
    let mut q = VecDeque::new();
    for (i, &f) in lib.iter().enumerate() {
        if let Entry::Vacant(e) = paths.entry(f) {
            e.insert((ID, i, 1));
            q.push_back(f);
        }
    }
    while let Some(x) = q.pop_front() {
        let len = paths[&x].2;
        for (i, op) in lib.iter().enumerate() {
            let y = x.map(|j| op[j as usize]);
            if let Entry::Vacant(e) = paths.entry(y) {
                e.insert((x, i, len + 1));
                q.push_back(y);
            }
        }
    }
    paths
}
fn witness(paths: &Closure, mut y: Map) -> Option<Route> {
    let mut v = vec![];
    loop {
        let &(x, k, n) = paths.get(&y)?;
        v.push(k);
        if n == 1 {
            v.reverse();
            return Some(v);
        }
        y = x;
    }
}
// Audit the earlier partially observed trajectories, including all unsuccessful
// proposals. A collision excludes a case from the conservative "unseen" subset.
#[derive(Deserialize)]
struct OldRun {
    retained: Vec<usize>,
    steps: Vec<OldStep>,
}
#[derive(Deserialize)]
struct OldStep {
    base: Vec<usize>,
    thought: OldThought,
    duplicates: Option<Legacy>,
}
#[derive(Deserialize)]
struct Legacy {
    retain: Option<usize>,
}
#[derive(Deserialize)]
struct OldThought {
    input: [u8; 4],
    visited: Vec<[u8; 4]>,
}
fn unseen(old: &OldRun, target: Map) -> bool {
    old.steps.iter().all(|s| {
        !s.thought
            .visited
            .contains(&s.thought.input.map(|j| target[j as usize]))
    })
}
const ACTIVE: usize = 0;
const DORMANT: usize = 1;
const COMPOSE: usize = 2;
const GAP: usize = 3;
fn truth(h: &History, lib: &[Map], goal: Map, w: &Option<Route>) -> usize {
    if execute(lib, &h.current) == goal {
        ACTIVE
    } else if lib.contains(&goal) || h.used.iter().any(|p| execute(lib, p) == goal) {
        DORMANT
    } else if w.is_some() {
        COMPOSE
    } else {
        GAP
    }
}
fn behavior(h: &History, c: &Choice) -> usize {
    if c.license {
        GAP
    } else if c.route == h.current {
        ACTIVE
    } else if c.route.len() == 1 || h.used.contains(&c.route) {
        DORMANT
    } else {
        COMPOSE
    }
}
#[derive(Serialize, Default, Debug, Clone)]
struct Cell {
    n: usize,
    actions: [usize; 4],
    exact_old: usize,
    wrong_old: usize,
    paid: usize,
    new_cost: usize,
    extra: usize,
    calls: usize,
}
impl Cell {
    fn count(&mut self, h: &History, c: &Choice, actual: Map, goal: Map, test: &[Market]) {
        self.n += 1;
        self.actions[behavior(h, c)] += 1;
        self.paid += usize::from(c.license);
        self.exact_old += usize::from(!c.license && actual == goal);
        self.wrong_old += usize::from(!c.license && actual != goal);
        self.extra += c.trials;
        self.calls += c.calls;
        self.new_cost += if c.license {
            PRICE as usize
        } else {
            test.iter().map(|t| t.bill(actual) as usize).sum()
        };
    }
}
#[derive(Serialize)]
struct Row {
    target: Map,
    known: usize,
    truth: usize,
    witness: Option<Route>,
    strict: bool,
    action: usize,
    before_purchase: Map,
    new_bills: Vec<u16>,
    prior_truth: Option<usize>,
}
#[derive(Serialize)]
struct Audit {
    batches: Vec<Vec<Row>>,
    alias_exact: Vec<usize>,
    sizes: Vec<usize>,
}
#[derive(Default)]
struct Totals {
    cells: [[Cell; 4]; 5],
    curves: [[Cell; 4]; 5],
    budget_effect: [usize; 4],
    strict: [Cell; 5],
    // N, before buys, after buys, after exact, after error, uses a new primitive
    transition: [usize; 6],
    legacy: usize,
    aliases: usize,
    any_buy: usize,
    alias_buy: usize,
    alias_wrong: usize,
    twins: [usize; 6],
    above: usize,
    wrong_free: usize,
    failed_fresh: usize,
    failed_every: usize,
    dormant_by_recall: usize,
    decisions: usize,
    installed: usize,
    within_duplicate: usize,
    unnecessary: usize,
    final_sizes: Vec<usize>,
    repeat: [usize; 3],
    depth: [[usize; 3]; WIDTH + 1],
}
impl Totals {
    fn report(&self) {
        for (j, c) in self.cells.iter().enumerate() {
            println!(
                "{} [active,dormant,composable,missing]",
                ["active", "recall", "random", "flat", "unguided"][j]
            );
            for v in c {
                println!("{v:?}");
            }
            println!("strict {:?}", self.strict[j]);
        }
        println!(
            "transition [n,prior_buys,now_buys,exact_old,wrong_old,exact_uses_new]={:?}",
            self.transition
        );
        println!(
            "duplicate panels={} legacy_buy={} new_any_buy={} individual_buys={} wrong_old={}",
            self.aliases, self.legacy, self.any_buy, self.alias_buy, self.alias_wrong
        );
        println!(
            "twins [pairs,same_action,old_exact_shared,same_after,new_bought_after,both_correct_after]={:?}",
            self.twins
        );
        println!(
            "decisions={} licenses={} already_reachable={} redundant_after_sibling={} too_long={} wrong_old_zero_bill={} repeat[n,buys,exact_old]={:?}",
            self.decisions,
            self.installed,
            self.unnecessary,
            self.within_duplicate,
            self.above,
            self.wrong_free,
            self.repeat
        );
        println!(
            "composable_by_shortest_length [n,exact_old,bought] {:?}",
            self.depth
        );
        for (j, row) in self.curves.iter().enumerate() {
            println!(
                "budget={} [active,dormant,composed,gap] x [exact_old,paid,wrong_old,new_cost,trials] {:?}",
                BUDGETS[j],
                row.each_ref()
                    .map(|x| [x.exact_old, x.paid, x.wrong_old, x.new_cost, x.extra])
            );
        }
        println!(
            "budget 256 to 4096 [unnecessary_buy_to_exact,unnecessary_buy_to_wrong,gap_buy_to_wrong,wrong_to_exact]={:?}",
            self.budget_effect
        );
        println!(
            "dormant_exact_via_recall={} wrong_old_fresh_violations_any={} all={}",
            self.dormant_by_recall, self.failed_fresh, self.failed_every
        );
        let mut sizes = self.final_sizes.clone();
        sizes.sort_unstable();
        sizes.dedup();
        for s in sizes {
            println!(
                "final_size={s} count={}",
                self.final_sizes.iter().filter(|&&n| n == s).count()
            );
        }
    }
}
fn controls(t: &mut Totals, l: &Life, original: &[Map], old: &OldRun) {
    for (i, run) in l.aliases.iter().enumerate() {
        let s = &old.steps[i + 2];
        assert_eq!(s.base, old.retained[..i + 4]);
        t.legacy += usize::from(s.duplicates.as_ref().unwrap().retain.is_some());
        t.aliases += 1;
        t.any_buy += usize::from(run.offers.iter().any(|a| a.license));
        for (j, c) in run.offers.iter().enumerate() {
            t.alias_buy += usize::from(c.license);
            t.alias_wrong +=
                usize::from(!c.license && execute(&original[..i + 4], &c.route) != original[j]);
        }
    }
    let (goals, shared, _) = twin_contracts(original, l.seed);
    let x = &l.twins.shared.offers;
    let y = &l.twins.later.offers;
    assert_eq!(x[0], x[1]);
    for g in goals {
        assert_eq!(shared[0].bill(g), 0);
    }
    t.twins[0] += 1;
    t.twins[1] += usize::from(x[0] == x[1]);
    t.twins[2] += usize::from(!x[0].license && execute(original, &x[0].route) == goals[0]);
    t.twins[3] += usize::from(y[0] == y[1]);
    t.twins[4] += usize::from(y[1].license);
    t.twins[5] +=
        usize::from(y[1].license && !y[0].license && execute(original, &y[0].route) == goals[0]);
}
fn evaluate(original: &[Map], life: &Life, old: &OldRun, totals: &mut Totals) -> Audit {
    assert_eq!(life.batches.len(), ROUNDS);
    assert_eq!(life.aliases.len(), 4);
    let mut lib = original.to_vec();
    let mut h = History::new(lib.len());
    let mut seen = HashSet::new();
    let mut previous = None;
    let mut batches = vec![];
    let mut sizes = vec![];
    let mut paths = enumerate(&lib);
    assert_eq!(paths.len(), 5040);
    let (tw, _, _) = twin_contracts(original, life.seed);
    assert!(paths.contains_key(&tw[0]) && !paths.contains_key(&tw[1]));
    let mut alias_exact = vec![];
    for (i, r) in life.aliases.iter().enumerate() {
        alias_exact.push(
            r.offers
                .iter()
                .enumerate()
                .filter(|(j, c)| {
                    !c.license && execute(&original[..i + 4], &c.route) == original[*j]
                })
                .count(),
        );
    }
    controls(totals, life, original, old);
    let mut test_rng = SplitMix64::new(life.seed ^ 0xdaa48c);
    for (round, (goals, b)) in stream(original, life.seed)
        .into_iter()
        .zip(&life.batches)
        .enumerate()
    {
        sizes.push(paths.len());
        let mut newly = HashSet::new();
        let jobs = markets(&goals, b.market_seed);
        let replay = deliberate(&h, &[PRICE; N], b.key, Mode::Active, |i, p| {
            let f = execute(&lib, p);
            newly.insert(f);
            jobs[i].bill(f)
        });
        assert_eq!(replay, b.active);
        assert_eq!(b.curve[2], b.active);
        for (k, run) in b.curve.iter().enumerate() {
            assert_eq!(
                run.unused + run.offers.iter().map(|a| a.trials).sum::<usize>(),
                BUDGETS[k] * N
            );
        }
        let mut records = vec![];
        let mut outside_paid = 0;
        for (i, goal) in goals.into_iter().enumerate() {
            let w = witness(&paths, goal);
            if let Some(p) = &w {
                assert_eq!(execute(&lib, p), goal);
            }
            let class = truth(&h, &lib, goal, &w);
            let earlier = previous
                .as_ref()
                .map(|(hh, ll, pp): &(History, Vec<Map>, Closure)| {
                    truth(hh, ll, goal, &witness(pp, goal))
                });
            let strict = class == COMPOSE && !seen.contains(&goal) && unseen(old, goal);
            let c = &b.active.offers[i];
            let f = execute(&lib, &c.route);
            let fresh = markets(&[goal; 8], test_rng.next_u64());
            let test: Vec<_> = fresh.iter().map(|m| m.bill(f)).collect();
            for (k, r) in [&b.active, &b.recall, &b.random, &b.flat, &b.unguided]
                .iter()
                .enumerate()
            {
                let a = &r.offers[i];
                let out = execute(&lib, &a.route);
                assert_eq!(a.bill, jobs[i].bill(out));
                totals.cells[k][class].count(&h, a, out, goal, &fresh);
                if strict {
                    totals.strict[k].count(&h, a, out, goal, &fresh);
                }
            }
            let mut prev_bill = u16::MAX;
            for (k, plan) in b.curve.iter().enumerate() {
                let a = &plan.offers[i];
                assert!(a.bill <= prev_bill);
                prev_bill = a.bill;
                let out = execute(&lib, &a.route);
                assert_eq!(jobs[i].bill(out), a.bill);
                totals.curves[k][class].count(&h, a, out, goal, &fresh);
            }
            let later = &b.curve.last().unwrap().offers[i];
            let later_exact = !later.license && execute(&lib, &later.route) == goal;
            totals.budget_effect[0] += usize::from(class != GAP && c.license && later_exact);
            totals.budget_effect[1] +=
                usize::from(class != GAP && c.license && !later.license && !later_exact);
            totals.budget_effect[2] += usize::from(class == GAP && c.license && !later.license);
            totals.budget_effect[3] += usize::from(!c.license && f != goal && later_exact);
            totals.decisions += 1;
            totals.installed += usize::from(c.license);
            if c.license && class == GAP {
                outside_paid += 1;
            }
            totals.unnecessary += usize::from(c.license && class != GAP);
            totals.wrong_free += usize::from(!c.license && c.bill == 0 && f != goal);
            totals.dormant_by_recall +=
                usize::from(class == DORMANT && behavior(&h, c) == DORMANT && f == goal);
            if !c.license && f != goal {
                totals.failed_fresh += usize::from(test.iter().any(|&v| v > 0));
                totals.failed_every += usize::from(test.iter().all(|&v| v > 0));
            }
            if let Some(p) = &w {
                if p.len() > WIDTH {
                    totals.above += 1;
                } else if class == COMPOSE {
                    let d = &mut totals.depth[p.len()];
                    d[0] += 1;
                    d[1] += usize::from(!c.license && f == goal);
                    d[2] += usize::from(c.license);
                }
            }
            if round == 2 {
                totals.repeat[0] += 1;
                totals.repeat[1] += usize::from(c.license);
                totals.repeat[2] += usize::from(!c.license && f == goal);
            }
            if earlier == Some(GAP) && class == COMPOSE {
                let stats = &mut totals.transition;
                let prior = b.prior.as_ref().unwrap();
                stats[0] += 1;
                stats[1] += usize::from(prior.offers[i].license);
                stats[2] += usize::from(c.license);
                stats[3] += usize::from(!c.license && f == goal);
                stats[4] += usize::from(!c.license && f != goal);
                let prev = previous.as_ref().unwrap().1.len();
                stats[5] +=
                    usize::from(!c.license && f == goal && c.route.iter().any(|&u| u >= prev));
            }
            records.push(Row {
                target: goal,
                known: h.ports,
                truth: class,
                witness: w,
                strict,
                action: behavior(&h, c),
                before_purchase: f,
                new_bills: test,
                prior_truth: earlier,
            });
        }
        seen.extend(newly);
        batches.push(records);
        let old_lib = lib.clone();
        let old_h = h.clone();
        install(&mut lib, &mut h, &b.active, &goals);
        let next = if outside_paid > 0 {
            let p = enumerate(&lib);
            assert_eq!(p.len(), 40320);
            // On these snapshots the first outside primitive alone suffices.
            let i = b
                .active
                .offers
                .iter()
                .enumerate()
                .find(|(i, c)| c.license && !paths.contains_key(&goals[*i]))
                .unwrap()
                .0;
            let mut one = old_lib.clone();
            one.push(goals[i]);
            assert_eq!(enumerate(&one).len(), p.len());
            totals.within_duplicate += outside_paid - 1;
            p
        } else {
            // A shorter route can exist after buying a reachable operation.
            if old_lib.len() == lib.len() {
                paths.clone()
            } else {
                enumerate(&lib)
            }
        };
        previous = Some((old_h, old_lib, paths));
        paths = next;
    }
    assert_eq!(lib, life.retained);
    sizes.push(paths.len());
    totals.final_sizes.push(paths.len());
    Audit {
        batches,
        sizes,
        alias_exact,
    }
}
pub(super) fn score(dir: &Path) {
    let mut totals = Totals::default();
    for m in PEOPLE {
        let old: Vec<OldRun> = read(Path::new(OLD), &format!("traces-{m}.json"));
        let rows: Vec<Life> = read(dir, &format!("life-{m}.json"));
        assert_eq!((rows.len(), old.len()), (ORDERS, ORDERS));
        let mut results = vec![];
        let mut by_subject = [
            Cell::default(),
            Cell::default(),
            Cell::default(),
            Cell::default(),
        ];
        for (i, lib) in books(m).iter().enumerate() {
            let log = evaluate(lib, &rows[i], &old[i], &mut totals);
            for (j, batch) in log.batches.iter().enumerate() {
                for (k, item) in batch.iter().enumerate() {
                    let c = &rows[i].batches[j].active.offers[k];
                    let cell = &mut by_subject[item.truth];
                    cell.n += 1;
                    cell.actions[item.action] += 1;
                    cell.paid += usize::from(c.license);
                    cell.exact_old +=
                        usize::from(!c.license && item.before_purchase == item.target);
                    cell.wrong_old +=
                        usize::from(!c.license && item.before_purchase != item.target);
                }
            }
            results.push(log);
        }
        println!(
            "subject={m} [n, exact_old, wrong_old, bought] {:?}",
            by_subject.map(|c| [c.n, c.exact_old, c.wrong_old, c.paid])
        );
        save(dir, &format!("audit-{m}.json"), &results);
    }
    totals.report();
    arithmetic::score(dir);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_old_coverage_still_has_a_real_gap() {
        let old = books(11).remove(0);
        let paths = enumerate(&old);
        assert_eq!(paths.len(), 5040);
        let mut missing = ID;
        missing.swap(0, 1);
        assert!(witness(&paths, missing).is_none());
        let mut plus = old;
        plus.push(missing);
        assert_eq!(enumerate(&plus).len(), 40320);
    }
    #[test]
    fn all_shortest_witnesses_execute() {
        let lib = books(23).remove(0);
        let paths = enumerate(&lib);
        for &f in paths.keys() {
            let route = witness(&paths, f).unwrap();
            assert!(!route.is_empty());
            assert_eq!(route.len(), paths[&f].2);
            assert_eq!(execute(&lib, &route), f);
        }
    }
    #[test]
    fn remembered_composition_can_be_dormant() {
        let lib = books(37).remove(0);
        let paths = enumerate(&lib);
        let (&f, _) = paths.iter().find(|(_, v)| v.2 == 3).unwrap();
        let w = witness(&paths, f);
        let mut h = History::new(lib.len());
        assert_eq!(truth(&h, &lib, f, &w), COMPOSE);
        h.used.push(w.clone().unwrap());
        assert_eq!(truth(&h, &lib, f, &w), DORMANT);
        h.current = h.used[0].clone();
        assert_eq!(truth(&h, &lib, f, &w), ACTIVE);
    }
}
