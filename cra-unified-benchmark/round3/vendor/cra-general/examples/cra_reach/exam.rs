//! This module is called by the score process only, after sealing the libraries.
use super::*;
use std::collections::{HashMap, VecDeque};
const BUDGET: usize = 6;
type Words = [u8; 3];
fn respond(f: Behaviour, x: Words) -> Words {
    let mut out = [0; 3];
    for i in 0..6 {
        let s = ((x[0] >> i) & 1) | (((x[1] >> i) & 1) << 1) | (((x[2] >> i) & 1) << 2);
        let v = f[s as usize];
        for (j, y) in out.iter_mut().enumerate() {
            *y |= ((v >> j) & 1) << i;
        }
    }
    out
}
// Exhaustive independent exam: all permutations on the seven nonzero bit columns.
fn questions() -> Vec<Behaviour> {
    fn perm(mut a: Behaviour, k: usize, out: &mut Vec<Behaviour>) {
        if k == 8 {
            out.push(a);
            return;
        }
        for j in k..8 {
            a.swap(k, j);
            perm(a, k + 1, out);
            a.swap(k, j);
        }
    }
    let mut deck = vec![];
    perm(ID, 1, &mut deck);
    deck
}

// Two input/output examples expose all bit columns. Search has no access to
// the archive, held-out inputs, ideal goal tables, chosen offers or thoughts.
const DEMOS: [Words; 2] = [[21, 38, 56], [7, 25, 41]];
type Examples = [Words; 2];
fn synthesize(book: &[Unit]) -> HashMap<Examples, Vec<usize>> {
    use std::collections::hash_map::Entry;
    let mut solutions = HashMap::from([(DEMOS, vec![])]);
    let mut q = VecDeque::from([DEMOS]);
    while let Some(x) = q.pop_front() {
        let path = solutions[&x].clone();
        for (j, u) in book.iter().enumerate() {
            let y = x.map(|v| u.run(v));
            if let Entry::Vacant(e) = solutions.entry(y) {
                let mut route = path.clone();
                route.push(j);
                e.insert(route);
                q.push_back(y);
            }
        }
    }
    solutions
}

#[derive(Debug, Default, Clone, Copy, Serialize, PartialEq, Eq)]
struct Count {
    exact: usize,
    short: usize,
}
impl Count {
    fn add(&mut self, d: usize) {
        self.exact += 1;
        self.short += usize::from(d <= BUDGET);
    }
    fn gain(self, b: Self) -> Self {
        Self {
            exact: self.exact - b.exact,
            short: self.short - b.short,
        }
    }
}
// A separate exhaustive BFS audits the counterfactual consequences of each
// consolidation. It never orders the actor's hypotheses or selects exams.
struct Oracle {
    next: Vec<Vec<usize>>,
    memo: BTreeMap<Vec<usize>, Count>,
}
impl Oracle {
    fn new(catalog: &[Unit], deck: &[Behaviour]) -> Self {
        assert_eq!(deck[0], ID);
        let rank: HashMap<_, _> = deck.iter().enumerate().map(|(i, &f)| (f, i)).collect();
        let next = catalog
            .iter()
            .map(|u| {
                let map = u.map();
                deck.iter()
                    .map(|f| rank[&f.map(|v| map[v as usize])])
                    .collect()
            })
            .collect();
        Self {
            next,
            memo: BTreeMap::new(),
        }
    }
    fn count(&mut self, base: &[usize]) -> Count {
        let mut key = base.to_vec();
        key.sort_unstable();
        if let Some(c) = self.memo.get(&key) {
            return *c;
        }
        let mut d = vec![usize::MAX; self.next[0].len()];
        d[0] = 0;
        let mut q = VecDeque::from([0]);
        let mut c = Count::default();
        while let Some(z) = q.pop_front() {
            c.add(d[z]);
            for &u in base {
                let y = self.next[u][z];
                if d[y] == usize::MAX {
                    d[y] = d[z] + 1;
                    q.push_back(y);
                }
            }
        }
        self.memo.insert(key, c);
        c
    }
    fn gains(&mut self, base: &[usize], panel: Panel) -> [Count; OFFERS] {
        let c = self.count(base);
        panel.map(|i| {
            let mut b = base.to_vec();
            b.push(i);
            self.count(&b).gain(c)
        })
    }
}
#[derive(Debug, Serialize)]
struct Audit {
    before: Count,
    gains: [Count; OFFERS],
    earlier: [Count; OFFERS],
    random_after: Count,
}
#[derive(Default, Debug, Serialize)]
struct Exam {
    all: Count,
    unseen: Count,
    unseen_total: usize,
    new_unit_used: usize,
    tested_words: usize,
}
#[derive(Debug, Serialize)]
struct Example {
    order: usize,
    goal: Behaviour,
    demos: Examples,
    path: Vec<usize>,
    input: Words,
    output: Words,
}
fn grade(
    book: &[Unit],
    deck: &[Behaviour],
    unseen: &[bool],
    r: &mut SplitMix64,
    order: usize,
) -> (Exam, Option<Example>) {
    let solutions = synthesize(book);
    let mut totals = Exam::default();
    let mut example = None;
    let mut cases = vec![];
    while cases.len() < 8 {
        let x = std::array::from_fn(|_| pick(r, 64) as u8);
        if !DEMOS.contains(&x) && !cases.contains(&x) {
            cases.push(x)
        }
    }
    for (&goal, &fresh) in deck.iter().zip(unseen) {
        totals.unseen_total += usize::from(fresh);
        let demos = DEMOS.map(|x| respond(goal, x));
        let Some(path) = solutions.get(&demos) else {
            continue;
        };
        for &input in &cases {
            let output = path.iter().fold(input, |x, &j| book[j].run(x));
            assert_eq!(output, respond(goal, input));
            totals.tested_words += 1;
        }
        totals.all.add(path.len());
        if fresh {
            totals.unseen.add(path.len());
        }
        if path.iter().any(|&i| i >= START) {
            totals.new_unit_used += 1;
            if fresh && example.is_none() && (3..=BUDGET).contains(&path.len()) {
                example = Some(Example {
                    order,
                    goal,
                    demos,
                    path: path.clone(),
                    input: cases[0],
                    output: respond(goal, cases[0]),
                });
            }
        }
    }
    assert_eq!(solutions.len(), totals.all.exact);
    (totals, example)
}
fn never_seen(l: &Life, goal: Behaviour) -> bool {
    l.steps.iter().all(|s| {
        let tr = &s.thought;
        !tr.visited.contains(&tr.input.map(|v| goal[v as usize]))
    })
}
#[derive(Serialize)]
struct ResultRow {
    order: usize,
    audits: Vec<Audit>,
    exams: [Exam; 3],
    example: Option<Example>,
}

#[derive(Default)]
struct Stats {
    n: usize,
    duplicate_trials: usize,
    duplicate_saves: usize,
    saved: usize,
    paid: usize,
    hit: usize,
    missed: usize,
    futile: usize,
    short_only: usize,
    null: usize,
    saturated: usize,
    sat_save: usize,
    mixed: usize,
    mixed_saves: usize,
    mix_win: usize,
    mix_rng: f64,
    mix_work: [usize; 2],
    mix_arms: [usize; 2],
    usable: [f64; 8],
    gains: [f64; 8],
    cheap: [f64; 8],
    joint: usize,
    joint_gain: [f64; 2],
    revisit: usize,
    revise: [usize; 2],
    revisit_work: [usize; 4],
    stay: [usize; 2],
    budgets: usize,
    expansion: usize,
    free_shot: usize,
}
fn avg(x: [f64; OFFERS]) -> f64 {
    x.iter().sum::<f64>() / OFFERS as f64
}
fn weighted(x: [f64; OFFERS], w: Panel) -> f64 {
    let total = w.iter().sum::<usize>();
    if total == 0 {
        return avg(x);
    }
    x.iter().zip(w).map(|(&v, k)| v * k as f64).sum::<f64>() / total as f64
}
impl Stats {
    fn push(&mut self, s: &Step, a: &Audit) {
        self.n += 1;
        assert_eq!(s.thought.decision.first, s.uniform.first);
        assert_eq!(
            s.uniform.extra,
            [s.thought.decision.extra.iter().sum::<usize>() / OFFERS; OFFERS]
        );
        if let Some(d) = &s.duplicates {
            self.duplicate_trials += 1;
            self.duplicate_saves += usize::from(d.retain.is_some());
        }
        let d = &s.thought.decision;
        let useful = a.gains.map(|x| x.exact > 0);
        let n = useful.iter().filter(|&&b| b).count();
        let choice = d.retain;
        let paid = choice.is_some();
        let captured = choice.is_some_and(|j| useful[j]);
        self.paid += d.extra.iter().sum::<usize>();
        self.saved += usize::from(paid);
        self.hit += usize::from(captured);
        self.expansion += usize::from(n > 0);
        self.missed += usize::from(n > 0 && !paid);
        self.futile += usize::from(n == 0);
        self.null += usize::from(n == 0 && paid);
        self.short_only += usize::from(choice.is_some_and(|j| !useful[j] && a.gains[j].short > 0));
        if a.before.exact == 5040 {
            self.saturated += 1;
            self.sat_save += usize::from(paid);
        }
        if n > 0 && n < OFFERS {
            self.mixed += 1;
            self.mixed_saves += usize::from(paid);
            self.mix_win += usize::from(captured);
            self.mix_rng += f64::from(paid) * n as f64 / OFFERS as f64;
            for (j, &can) in useful.iter().enumerate() {
                self.mix_work[can as usize] += d.extra[j];
                self.mix_arms[can as usize] += 1;
            }
        }
        if paid {
            // Matched controls spend the same one-slot budget. A tied direct
            // control samples uniformly; an abstaining control samples all.
            let indices = [
                choice,
                None,
                None,
                s.free.retain,
                s.previous.retain,
                None,
                None,
                None,
            ];
            for (k, index) in indices.into_iter().enumerate() {
                let value = |v: [f64; OFFERS]| {
                    if k == 2 {
                        weighted(v, s.direct)
                    } else if k == 5 {
                        weighted(v, d.first)
                    } else if k == 6 {
                        weighted(v, d.live)
                    } else if k == 7 {
                        weighted(v, s.uniform.live)
                    } else {
                        index.map_or_else(|| avg(v), |j| v[j])
                    }
                };
                self.usable[k] += value(useful.map(f64::from));
                self.gains[k] += value(a.gains.map(|c| c.exact as f64));
                self.cheap[k] += value(a.gains.map(|c| c.short as f64));
            }
            if n == OFFERS && a.gains.iter().any(|c| c.exact != a.gains[0].exact) {
                self.joint += 1;
                self.joint_gain[0] += a.gains[choice.unwrap()].exact as f64;
                self.joint_gain[1] += avg(a.gains.map(|c| c.exact as f64));
            }
        }
        // Compare the same offered operations, probe input and random stream
        // immediately before and after the preceding commitment. None was
        // itself just committed. No answer is supplied at either instant.
        let lost: [bool; OFFERS] = std::array::from_fn(|j| a.earlier[j].exact > 0 && !useful[j]);
        if lost.contains(&true) && n > 0 {
            self.revisit += 1;
            for (t, plan) in [&s.previous, d].iter().enumerate() {
                self.revise[t] += usize::from(plan.retain.is_some_and(|j| lost[j]));
                self.stay[t] += usize::from(plan.retain.is_some_and(|j| useful[j]));
                for j in 0..OFFERS {
                    if lost[j] {
                        self.revisit_work[t] += plan.extra[j];
                    }
                    if useful[j] {
                        self.revisit_work[2 + t] += plan.extra[j];
                    }
                }
            }
        }
        self.budgets += WALKS * WALK + OFFERS * FIRST + d.extra.iter().sum::<usize>();
        self.free_shot += usize::from(s.free.retain.is_some());
    }
    fn report(&self) {
        println!(
            "duplicate_trials={} duplicate_saves={}",
            self.duplicate_trials, self.duplicate_saves
        );
        println!(
            "decisions={} save={} exact_gain_positive={} short_only={} simulation_calls={} extra_calls={} no_inhibition_saves={}",
            self.n, self.saved, self.hit, self.short_only, self.budgets, self.paid, self.free_shot
        );
        println!(
            "available={} abstain_when_available={} none_expand={} saved_anyway={} saturated={} saved_at_saturation={}",
            self.expansion, self.missed, self.futile, self.null, self.saturated, self.sat_save
        );
        println!(
            "mixed={} paid={} positive={} expected_random={:.2} arms[redundant,expand]={:?} extra={:?}",
            self.mixed, self.mixed_saves, self.mix_win, self.mix_rng, self.mix_arms, self.mix_work
        );
        println!(
            "matched saves [actor,uniform,direct,without_inhibition,previous_basis,initial_only,active_expectation,equal_budget_expectation] positive={:.2?} sum_exact_gains={:.2?} sum_short_gains={:.2?}",
            self.usable, self.gains, self.cheap
        );
        println!(
            "all_candidates_expand_different_sizes={} sum_gain[actor,uniform]={:.2?}",
            self.joint, self.joint_gain
        );
        println!(
            "same_panel_lost_and_still_useful={} select_lost[before,after]={:?} select_still={:?} extra[lost0,lost1,still0,still1]={:?}",
            self.revisit, self.revise, self.stay, self.revisit_work
        );
    }
}
pub(super) fn score(dir: &Path) {
    arithmetic::report(dir);
    let deck = questions();
    assert_eq!(deck.len(), 5040);
    let mut st = Stats::default();
    let mut totals = [[0; 5]; 3];
    let mut strict = 0;
    let mut pairs = [[0; 3]; 3];
    let mut evolution = [[[0; 2]; 2]; STEPS];
    for m in SUBJECTS {
        let catalog = archive(m);
        let lives: Vec<Life> = read(&dir.join(format!("traces-{m}.json")));
        let books: Vec<[Vec<Unit>; 3]> = read(&dir.join(format!("books-{m}.json")));
        assert_eq!(lives.len(), ORDERS);
        assert_eq!(books.len(), ORDERS);
        let mut oracle = Oracle::new(&catalog, &deck);
        let mut rows = vec![];
        let mut subject = Stats::default();
        for (order, (life, book)) in lives.iter().zip(&books).enumerate() {
            let mut audits = vec![];
            let mut prev = &life.initial;
            let mut now = life.initial.clone();
            let mut random = now.clone();
            for (t, s) in life.steps.iter().enumerate() {
                assert_eq!((&s.base, &s.random_base), (&now, &random));
                let gains = oracle.gains(&s.base, s.offer);
                let earlier = oracle.gains(prev, s.offer);
                if let Some(j) = s.thought.decision.retain {
                    now.push(s.offer[j]);
                }
                if let Some(j) = s.random_pick {
                    random.push(s.random_offer[j]);
                }
                assert_eq!(now.len(), random.len());
                let audit = Audit {
                    before: oracle.count(&s.base),
                    gains,
                    earlier,
                    random_after: oracle.count(&random),
                };
                for (side, c) in [oracle.count(&now), audit.random_after]
                    .into_iter()
                    .enumerate()
                {
                    evolution[t][side][0] += c.exact;
                    evolution[t][side][1] += c.short;
                }
                st.push(s, &audit);
                subject.push(s, &audit);
                prev = &s.base;
                audits.push(audit);
            }
            let unseen: Vec<_> = deck.iter().map(|&g| never_seen(life, g)).collect();
            strict += unseen.iter().filter(|v| **v).count();
            let mut example = None;
            let libraries = [&life.initial, &now, &random];
            let exams: [Exam; 3] = std::array::from_fn(|i| {
                assert_eq!(
                    book[i],
                    libraries[i]
                        .iter()
                        .map(|&j| catalog[j].clone())
                        .collect::<Vec<_>>()
                );
                let mut rng = SplitMix64::new(0xA12E + (1000 * m + order) as u64);
                let (e, eg) = grade(&book[i], &deck, &unseen, &mut rng, order);
                assert_eq!(e.all, oracle.count(libraries[i]));
                if i == 1 {
                    example = eg;
                }
                let metrics = [
                    e.all.exact,
                    e.all.short,
                    e.unseen.exact,
                    e.unseen.short,
                    e.new_unit_used,
                ];
                for (k, x) in metrics.into_iter().enumerate() {
                    totals[i][k] += x;
                }
                e
            });
            for (k, (x, y)) in [
                (exams[1].all.exact, exams[2].all.exact),
                (exams[1].all.short, exams[2].all.short),
                (exams[1].unseen.exact, exams[2].unseen.exact),
            ]
            .into_iter()
            .enumerate()
            {
                pairs[k][if x > y {
                    0
                } else if x == y {
                    1
                } else {
                    2
                }] += 1;
            }
            if order == 0 {
                println!(
                    "subject={m} canonical initial={:?} retained={:?} random={:?}",
                    life.initial, life.retained, life.random_retained
                );
                println!(
                    "canonical actor counts before={:?} end={:?} random_end={:?} strict_end={:?}/{}",
                    audits.iter().map(|a| a.before).collect::<Vec<_>>(),
                    exams[1].all,
                    exams[2].all,
                    exams[1].unseen,
                    exams[1].unseen_total
                );
            }
            rows.push(ResultRow {
                order,
                audits,
                exams,
                example,
            });
        }
        subject.report();
        save(&dir.join(format!("audit-{m}.json")), &rows);
    }
    println!(
        "ALL {} subjects x {} exposure orders. Within-subject replays, not independent people.",
        SUBJECTS.len(),
        ORDERS
    );
    st.report();
    println!("after each offer [[actor exact,short],[random exact,short]]={evolution:?}");
    println!(
        "tasks={} unseen={} bound={BUDGET}",
        SUBJECTS.len() * ORDERS * deck.len(),
        strict
    );
    println!(
        "[initial,actor,sequential_random] x [all,short,unseen,unseen_short,used_any_new]={totals:?}"
    );
    println!("[all,short,unseen] x [wins,ties,losses]={pairs:?}");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn demo_pairs_are_complete_and_distinct() {
        let deck = questions();
        let sig: BTreeSet<_> = deck.iter().map(|&f| DEMOS.map(|x| respond(f, x))).collect();
        assert_eq!(sig.len(), 5040);
        assert_eq!(synthesize(&[]).len(), 1);
    }
    #[test]
    fn exact_redundancy_and_budget_are_separate() {
        let catalog = archive(11);
        let mut oracle = Oracle::new(&catalog, &questions());
        let c = oracle.count(&[0, 1, 2, 3]);
        assert_eq!(c, oracle.count(&[0, 1, 2, 3, 0]));
        let all: Vec<usize> = (0..catalog.len()).collect();
        assert_eq!(oracle.count(&all).exact, 5040);
        assert_eq!(oracle.count(&all).exact, synthesize(&catalog).len());
        assert!(oracle.count(&all).short >= c.short);
    }
    #[test]
    fn partial_collision_excludes_a_whole_exam_question() {
        let u = archive(37);
        let l = grow(&u, 104);
        assert!(!never_seen(&l, ID));
        let mut alt = ID;
        let tr = &l.steps[0].thought;
        let hidden: Vec<_> = (1..8).filter(|i| !tr.input.contains(i)).collect();
        alt.swap(hidden[0] as usize, hidden[1] as usize);
        assert_ne!(alt, ID);
        assert!(!never_seen(&l, alt));
    }
}
