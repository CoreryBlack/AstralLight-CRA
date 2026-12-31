//! No reachability label, target response, future receipt or veto is returned to search.
use super::*;
use search::{ARMS, Bid, FULL, NAMES};
use std::collections::HashMap;

// Post-hoc certificate for the *entire* current archive. The search has no
// access to this function's inputs or output. Each occurrence may be reused.
// With a length cap, a shortest row for a behavior dominates longer aliases.
fn shortest_witness(m: &Memory, goal: Map) -> Vec<usize> {
    let mut best: HashMap<Map, usize> = HashMap::new();
    for (i, e) in m.items.iter().enumerate() {
        assert!(e.path.len() <= actor::WIDTH);
        let mut perm = e.effect;
        perm.sort_unstable();
        assert_eq!(perm, ID);
        let k = best.entry(e.effect).or_insert(i);
        if e.path.len() < m.items[*k].path.len() {
            *k = i;
        }
    }
    if let Some(&i) = best.get(&goal) {
        return vec![i + 1];
    }
    let mut rows: Vec<_> = best.values().copied().collect();
    rows.sort_unstable();
    let len = |i: usize| m.items[i].path.len();
    // Solve right(left(x)) = target(x) by reindexing target with left.
    let residual = |i: usize, target: Map| {
        let mut r = ID;
        for (x, y) in m.items[i].effect.iter().zip(target) {
            r[*x as usize] = y;
        }
        r
    };
    let pair = |target: Map, limit: usize| {
        rows.iter().find_map(|&i| {
            if len(i) >= limit {
                return None;
            }
            let &j = best.get(&residual(i, target))?;
            (len(i) + len(j) <= limit).then_some([i + 1, j + 1])
        })
    };
    if let Some(ids) = pair(goal, actor::WIDTH) {
        return ids.to_vec();
    }
    for &i in &rows {
        if let Some([j, k]) = pair(residual(i, goal), actor::WIDTH - len(i)) {
            return vec![i + 1, j, k];
        }
    }
    vec![]
}
#[derive(Serialize, Deserialize, Debug, PartialEq, Eq)]
struct Receipt {
    fees: [u16; 3],
    accepted: bool,
}
fn verify_one(key: u64, out: Map, original: u16) -> Receipt {
    let fees = std::array::from_fn(|k| contract(key, k as u64).bill(out));
    assert_eq!(fees[0], original);
    Receipt {
        fees,
        accepted: fees.iter().all(|&c| c <= PRICE),
    }
}
type Receipts = Vec<Vec<[Receipt; ARMS]>>;
// This phase never chooses another path. Re-run the sealed route on two
// independent contracts, even when the first bill would already disqualify it.
pub(super) fn verify(dir: &Path) {
    for m in PEOPLE {
        let tasks = panel::load(dir, m);
        let logs: Vec<Log> = read(dir, &format!("plans-{m}.json"));
        let mut all = vec![];
        for (i, mut s) in inputs(m).into_iter().enumerate() {
            let mut history = vec![];
            for (t, row) in logs[i].results.iter().enumerate() {
                let key = tasks[i][t];
                let receipts = row.winners.map(|b| {
                    let path = b.plan.route(&s.mem);
                    let out = execute(&s.lib, &path);
                    verify_one(key, out, b.bill)
                });
                history.push(receipts);
                let path = row.winners[FULL].plan.route(&s.mem);
                s.mem.push(ROUNDS + t, 0, &path, execute(&s.lib, &path));
            }
            all.push(history);
        }
        save(dir, &format!("feedback-{m}.json"), &all);
    }
}
#[derive(Deserialize)]
struct Past {
    steps: Vec<Step>,
}
#[derive(Deserialize)]
struct Step {
    thought: Thought,
}
#[derive(Deserialize)]
struct Thought {
    input: [u8; 4],
    visited: Vec<[u8; 4]>,
}
impl Past {
    fn unseen(&self, g: Map) -> bool {
        self.steps.iter().all(|s| {
            !s.thought
                .visited
                .contains(&s.thought.input.map(|i| g[i as usize]))
        })
    }
}
#[derive(Default, Serialize, Debug)]
struct Count {
    exact: usize,
    accepted: [usize; 3],
    false_accept: [usize; 3],
    zero_but_wrong: usize,
    heldout_cost: usize,
    novel: usize,
    multi: usize,
    needed: usize,
    across: usize,
    calls: usize,
    distances: usize,
}
#[derive(Default, Serialize, Debug)]
struct Stats {
    n: usize,
    unseen: usize,
    old_clear: usize,
    activated: usize,
    arms: [Count; ARMS],
    paired: [[usize; 4]; ARMS],
    first: usize,
    prior_clear: usize,
    segments: usize,
    from_graph: usize,
    iterated: usize,
    strong: usize,
    three: usize,
    earlier_batches: usize,
    single_survives: usize,
    initially_correct_lost: usize,
    validation_loss: usize,
    order_essential: usize,
    order_strong: usize,
    repeat_false: usize,
    resampled: [usize; 3],
    novel_within: [usize; ARMS],
    strong_three: usize,
    minimum: [usize; 4],
    hits_by_minimum: [usize; 4],
    proposed_by_minimum: [usize; 4],
    needed_by_minimum: [usize; 4],
    ordered_by_minimum: [usize; 4],
    strong_by_minimum: [usize; 4],
}
#[derive(Serialize)]
struct Evidence {
    matrix: Map,
    whole: Route,
    stages: Vec<Map>,
    sources: Vec<Episode>,
    source_bills: Vec<u16>,
    without: Vec<u16>,
    alternatives: Vec<(Vec<usize>, u16)>,
    extracted: Vec<(usize, search::Plan, u16)>,
    unseen: bool,
    clear: bool,
    first: bool,
    needed: bool,
    across: bool,
    long: bool,
    two_indexed: bool,
    inherited: bool,
    strong: bool,
    exact: bool,
    heldout: [u16; 8],
}
fn proper(sources: &[Episode], market: &Market) -> Vec<u16> {
    let mask = (1 << sources.len()) - 1;
    (1..mask)
        .map(|bits| {
            let mut x = ID;
            for (j, s) in sources.iter().enumerate() {
                if bits & (1 << j) != 0 {
                    x = search::compose(x, s.effect);
                }
            }
            market.bill(x)
        })
        .collect()
}
// Enumerate all nonempty ordered selections without replacement, except
// the complete selected order. This additional stress test is never used in search.
fn alternatives(parts: &[Episode], market: &Market) -> Vec<(Vec<usize>, u16)> {
    fn expand(
        v: &mut Vec<(Vec<usize>, u16)>,
        order: &mut Vec<usize>,
        parts: &[Episode],
        m: &Market,
        x: Map,
    ) {
        for i in 0..parts.len() {
            if order.contains(&i) {
                continue;
            }
            order.push(i);
            let y = search::compose(x, parts[i].effect);
            if !order.iter().copied().eq(0..parts.len()) {
                v.push((order.clone(), m.bill(y)));
            }
            expand(v, order, parts, m, y);
            order.pop();
        }
    }
    let mut out = vec![];
    expand(&mut out, &mut vec![], parts, market, ID);
    out
}
fn examine(
    b: Bid,
    s: &Start,
    market: &Market,
    goal: Map,
    unseen: bool,
    clear: bool,
    first: bool,
    test: &[Market; 8],
) -> Evidence {
    let whole = b.plan.route(&s.mem);
    let matrix = execute(&s.lib, &whole);
    assert_eq!(matrix, b.plan.effect(&s.mem));
    assert_eq!(b.bill, market.bill(matrix));
    assert!((1..=actor::WIDTH).contains(&whole.len()));
    let sources: Vec<_> = b.plan.ids().map(|i| s.mem.items[i].clone()).collect();
    let mut stages = vec![ID];
    let mut seen = HashSet::new();
    let mut rounds = HashSet::new();
    for x in &sources {
        assert_eq!(x.effect, execute(&s.lib, &x.path));
        seen.insert((x.round, x.job));
        rounds.insert(x.round);
        stages.push(search::compose(*stages.last().unwrap(), x.effect));
    }
    let source_bills = sources.iter().map(|x| market.bill(x.effect)).collect();
    let without = proper(&sources, market);
    let alternatives = alternatives(&sources, market);
    let exact = matrix == goal;
    let needed = exact
        && unseen
        && sources.len() >= 2
        && seen.len() == sources.len()
        && without.iter().all(|&c| c > PRICE);
    let across = needed && rounds.len() == sources.len();
    let long = sources.iter().all(|x| x.path.len() >= 2);
    let two_indexed = b.source.iter().filter(|&&x| x > 0).count() >= 2;
    let inherited = b
        .source
        .iter()
        .any(|x| *x != 0 && (x.unsigned_abs() as usize) <= b.at);
    let strong = across && clear && first && long && two_indexed && inherited;
    let heldout = test.each_ref().map(|j| j.bill(matrix));
    Evidence {
        matrix,
        whole,
        stages,
        sources,
        source_bills,
        without,
        alternatives,
        extracted: vec![],
        unseen,
        clear,
        first,
        needed,
        across,
        long,
        two_indexed,
        inherited,
        strong,
        exact,
        heldout,
    }
}
fn account(c: &mut Count, e: &Evidence, r: &Receipt, calls: usize, distances: usize) {
    c.calls += calls;
    c.distances += distances;
    for j in 0..3 {
        let accepted = r.fees[..=j].iter().all(|&v| v <= PRICE);
        c.accepted[j] += usize::from(accepted);
        c.false_accept[j] += usize::from(accepted && !e.exact);
    }
    c.zero_but_wrong += usize::from(!e.exact && r.fees[0] == 0);
    if r.accepted {
        c.heldout_cost += e.heldout.iter().map(|&v| v as usize).sum::<usize>();
    }
    c.exact += usize::from(e.exact);
    c.novel += usize::from(e.unseen && e.exact);
    c.multi += usize::from(e.sources.len() > 1 && e.exact);
    c.needed += usize::from(e.needed);
    c.across += usize::from(e.across);
}
fn replay(s: &Start, log: &search::ResultSet, market: &Market) -> (HashSet<Map>, bool) {
    let win = log.winners[FULL];
    assert_eq!(log.trials.len(), actor::SLOTS);
    assert_eq!(win.plan, log.trials[win.at]);
    for (slot, &birth) in win.source.iter().enumerate() {
        assert_eq!(birth == 0, win.plan.0[slot] == 0);
        if birth != 0 {
            let step = birth.unsigned_abs() as usize - 1;
            assert!(step <= win.at);
            assert_eq!(log.trials[step].0[slot], win.plan.0[slot]);
        }
    }
    let mut attempted = HashSet::new();
    let mut best = (u16::MAX, usize::MAX);
    let mut first = false;
    for (k, p) in log.trials.iter().enumerate() {
        if k == win.at {
            first = !attempted.contains(&win.plan.effect(&s.mem));
        }
        let f = observe(&s.lib, &p.route(&s.mem), &mut attempted);
        best = best.min((market.bill(f), k));
    }
    assert_eq!(best, (win.bill, win.at));
    (attempted, first)
}
#[derive(Serialize)]
struct Check {
    target: Map,
    minimum_witness: Vec<usize>,
    first_exact_proposal: Option<usize>,
    accurate: [bool; ARMS],
    primary: Evidence,
}
fn audit_life(
    tasks: &[u64],
    mut s: Start,
    l: &Log,
    rs: &[[Receipt; ARMS]],
    past: &Past,
    stats: &mut Stats,
) -> Vec<Check> {
    assert_eq!(
        (s.mem.items.len(), s.seen.len()),
        (l.entries, l.prior_effects)
    );
    assert_eq!((rs.len(), l.results.len()), (tasks.len(), tasks.len()));
    let mut checks = vec![];
    for (t, row) in l.results.iter().enumerate() {
        let key = tasks[t];
        let goal = target(key);
        let market = contract(key, 0);
        let unseen = !s.seen.contains(&goal);
        let clear = unseen && past.unseen(goal);
        let test = std::array::from_fn(|j| contract(key, 100 + j as u64));
        let (attempted, first) = replay(&s, row, &market);
        let mut observations: [Evidence; ARMS] = std::array::from_fn(|k| {
            let b = row.winners[k];
            let e = examine(
                b,
                &s,
                &market,
                goal,
                unseen,
                clear,
                first && k == FULL,
                &test,
            );
            let receipt = &rs[t][k];
            assert_eq!(verify_one(key, e.matrix, b.bill), *receipt);
            account(
                &mut stats.arms[k],
                &e,
                receipt,
                row.calls[k],
                row.distances[k],
            );
            e
        });
        let accurate = observations.each_ref().map(|e| e.exact);
        for j in 0..ARMS {
            let index = 2 * usize::from(!accurate[FULL]) + usize::from(!accurate[j]);
            stats.paired[j][index] += 1;
        }
        for (k, e) in observations.iter().enumerate() {
            stats.novel_within[k] += usize::from(clear && e.exact);
        }
        let win = row.winners[FULL];
        for &birth in &win.source {
            if birth != 0 {
                let step = birth.unsigned_abs() as usize;
                let origin = row.trials[step - 1];
                observations[FULL].extracted.push((
                    step,
                    origin,
                    market.bill(origin.effect(&s.mem)),
                ));
            }
        }
        let v = &observations[FULL];
        let unique = v.needed && v.alternatives.iter().all(|(_, bill)| *bill > PRICE);
        let minimum_witness = shortest_witness(&s.mem, goal);
        let n = minimum_witness.len();
        if n > 0 {
            let path: Route = minimum_witness
                .iter()
                .flat_map(|&i| s.mem.items[i - 1].path.iter().copied())
                .collect();
            assert!(path.len() <= actor::WIDTH);
            assert_eq!(execute(&s.lib, &path), goal);
        }
        let first_exact_proposal = row
            .trials
            .iter()
            .position(|p| p.effect(&s.mem) == goal)
            .map(|k| k + 1);
        assert!(n > 0 || (!accurate.contains(&true) && first_exact_proposal.is_none()));
        assert!(!v.exact || (n <= v.sources.len() && first_exact_proposal == Some(win.at + 1)));
        stats.minimum[n] += 1;
        stats.hits_by_minimum[n] += usize::from(v.exact);
        stats.proposed_by_minimum[n] += usize::from(first_exact_proposal.is_some());
        stats.needed_by_minimum[n] += usize::from(v.needed);
        stats.ordered_by_minimum[n] += usize::from(unique);
        stats.strong_by_minimum[n] += usize::from(v.strong);
        stats.order_essential += usize::from(unique);
        stats.order_strong += usize::from(unique && v.strong);
        stats.strong_three += usize::from(v.strong && v.sources.len() == 3);
        if !v.exact && win.bill <= PRICE {
            stats.repeat_false +=
                usize::from((0..2).all(|_| contract(key, 0).bill(v.matrix) <= PRICE));
            // Post-hoc sensitivity: vary only the independent check panels.
            // No replanning or label feedback. Denominator is wrong bids x 1024.
            for k in 0..1024 {
                let a = contract(key, 1000 + k * 2).bill(v.matrix);
                let b = contract(key, 1001 + k * 2).bill(v.matrix);
                stats.resampled[0] += 1;
                stats.resampled[1] += usize::from(a <= PRICE);
                stats.resampled[2] += usize::from(a <= PRICE && b <= PRICE);
            }
        }
        stats.n += 1;
        stats.unseen += usize::from(unseen);
        stats.old_clear += usize::from(clear);
        stats.activated += usize::from(v.exact && v.unseen && v.sources.len() >= 2);
        stats.first += usize::from(v.needed && v.first);
        stats.prior_clear += usize::from(v.needed && v.first && v.clear);
        stats.segments += usize::from(v.needed && v.long);
        stats.from_graph += usize::from(v.needed && v.two_indexed);
        stats.iterated += usize::from(v.needed && v.inherited);
        stats.strong += usize::from(v.strong);
        stats.three += usize::from(v.needed && v.sources.len() == 3);
        stats.earlier_batches +=
            usize::from(v.needed && v.sources.iter().all(|x| x.round < ROUNDS));
        stats.single_survives +=
            usize::from(v.needed && v.source_bills.iter().any(|&x| x <= PRICE));
        stats.initially_correct_lost += usize::from(accurate[0] && !v.exact);
        stats.validation_loss += usize::from(v.exact && !rs[t][FULL].accepted);
        // Only actual history enters the next decision. Control arms are discarded.
        s.seen.extend(attempted);
        s.mem.push(ROUNDS + t, 0, &v.whole, v.matrix);
        let primary = observations.into_iter().nth(FULL).unwrap();
        checks.push(Check {
            target: goal,
            minimum_witness,
            first_exact_proposal,
            accurate,
            primary,
        });
    }
    checks
}
pub(super) fn score(dir: &Path) {
    let mut stats = Stats::default();
    for m in PEOPLE {
        let tasks = panel::load(dir, m);
        let logs: Vec<Log> = read(dir, &format!("plans-{m}.json"));
        let receipts: Receipts = read(dir, &format!("feedback-{m}.json"));
        let old: Vec<Past> = read(
            &Path::new(ARCHIVE).join("../../cra-d-reach/paired-v1"),
            &format!("traces-{m}.json"),
        );
        assert_eq!(
            (logs.len(), receipts.len(), old.len()),
            (ORDERS, ORDERS, ORDERS)
        );
        let mut results = vec![];
        for (i, s) in inputs(m).into_iter().enumerate() {
            results.push(audit_life(
                &tasks[i],
                s,
                &logs[i],
                &receipts[i],
                &old[i],
                &mut stats,
            ));
        }
        let valid: Vec<_> = results.iter().flatten().collect();
        println!(
            "subject={} exact={:?} necessary={} strong={}",
            m,
            std::array::from_fn::<_, ARMS, _>(|k| valid.iter().filter(|x| x.accurate[k]).count()),
            valid.iter().filter(|x| x.primary.needed).count(),
            valid.iter().filter(|x| x.primary.strong).count()
        );
        save(dir, &format!("audit-{m}.json"), &results);
    }
    for k in 0..ARMS {
        println!(
            "{} {:?} paired[both,full_only,other_only,neither]={:?}",
            NAMES[k], stats.arms[k], stats.paired[k]
        );
    }
    println!(
        "total={} unseen={} old_clear={} multi_novel={} first={} prior_clear={} long={} two_indexed={} inherited={} strong={} three={} all_prior={} singles_survive={} whole_only={} loss_to_validation={}",
        stats.n,
        stats.unseen,
        stats.old_clear,
        stats.activated,
        stats.first,
        stats.prior_clear,
        stats.segments,
        stats.from_graph,
        stats.iterated,
        stats.strong,
        stats.three,
        stats.earlier_batches,
        stats.single_survives,
        stats.initially_correct_lost,
        stats.validation_loss
    );
    println!(
        "order_essential={} strong_order_essential={} strong_three={} older_trace_clear_exact={:?} repeated_same_false={} extra_check_sensitivity[wrong_pairs,one_pass,two_pass]={:?}",
        stats.order_essential,
        stats.order_strong,
        stats.strong_three,
        stats.novel_within,
        stats.repeat_false,
        stats.resampled
    );
    println!(
        "minimum[unavailable,one,two,three]={:?} proposed={:?} hits={:?} needed={:?} ordered={:?} strong={:?}",
        stats.minimum,
        stats.proposed_by_minimum,
        stats.hits_by_minimum,
        stats.needed_by_minimum,
        stats.ordered_by_minimum,
        stats.strong_by_minimum
    );
    save(dir, "totals.json", &stats);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn minimum_uses_shortest_alias_and_respects_total_length() {
        let mut m = Memory::new(77);
        let mut a = ID;
        a.swap(0, 1);
        let mut b = ID;
        b.swap(1, 2);
        let mut c = ID;
        c.swap(2, 3);
        m.push(0, 0, &[0; 10], a);
        m.push(1, 0, &[1; 4], b);
        m.push(2, 0, &[2; 4], c);
        let ab = search::compose(a, b);
        let abc = search::compose(ab, c);
        assert_eq!(shortest_witness(&m, a), [1]);
        assert!(shortest_witness(&m, ab).is_empty());
        assert!(shortest_witness(&m, abc).is_empty());
        m.push(3, 0, &[3; 4], a);
        assert_eq!(shortest_witness(&m, ab), [4, 2]);
        assert_eq!(shortest_witness(&m, abc), [4, 2, 3]);
        assert_eq!(shortest_witness(&m, ID), [2, 2]);
    }
    #[test]
    fn all_subsets_and_alternative_orders_are_audited() {
        let m = Market::new(ID, 3);
        let p: Vec<_> = (0..3)
            .map(|i| Episode {
                round: i,
                job: 0,
                path: vec![0],
                effect: ID,
            })
            .collect();
        assert_eq!(proper(&p, &m), [0; 6]);
        let alternatives = alternatives(&p, &m);
        assert_eq!(alternatives.len(), 14);
        assert!(alternatives.iter().all(|(v, c)| v != &[0, 1, 2] && *c == 0));
    }
    #[test]
    fn new_feedback_can_veto_an_apparent_success() {
        let mut found = false;
        for k in 0..500 {
            let mut x = target(k);
            x.swap(0, 1);
            let bill = contract(k, 0).bill(x);
            if bill <= PRICE && !verify_one(k, x, bill).accepted {
                found = true;
                break;
            }
        }
        assert!(found);
    }
    #[test]
    fn correct_routes_survive_unseen_panels() {
        for k in 1..50 {
            let r = verify_one(k, target(k), 0);
            assert!(r.accepted);
            assert_eq!(r.fees, [0; 3]);
        }
    }
    #[test]
    fn partial_collisions_excluded() {
        let past = Past {
            steps: vec![Step {
                thought: Thought {
                    input: [1, 2, 3, 4],
                    visited: vec![[1, 2, 3, 4]],
                },
            }],
        };
        let mut g = ID;
        g.swap(6, 7);
        assert!(!past.unseen(g));
        g.swap(1, 2);
        assert!(past.unseen(g));
    }
}
