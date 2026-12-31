//! Delayed consequences of spending on an ambiguous base operation.
//! Immutable ABI and local readout from the sealed cra_consequences example.
use cra_general::rng::SplitMix64;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};
const D: usize = 64;
type Table = Vec<i16>;
// Three input slots and up to four binary units. A triplet is (op, left, right).
type Graph = [u8; 12];
type X = [i16; 3];
fn draw(r: &mut SplitMix64, n: usize) -> usize {
    (r.next_u64() % n as u64) as usize
}
fn save(file: &Path, data: &impl Serialize) {
    use std::io::Write;
    fs::File::create_new(file)
        .unwrap()
        .write_all(&serde_json::to_vec(data).unwrap())
        .unwrap();
}
fn load<T: serde::de::DeserializeOwned>(file: &Path) -> T {
    serde_json::from_slice(&fs::read(file).unwrap()).unwrap()
}
fn shuffle<T>(a: &mut [T], seed: u64) {
    let mut r = SplitMix64::new(seed);
    for i in 1..a.len() {
        a.swap(i, draw(&mut r, i + 1));
    }
}
fn trace(t: &[i16], g: &Graph, x: X) -> [i16; 4] {
    let mut v = [-1; 7];
    v[..3].copy_from_slice(&x);
    for (i, n) in g.chunks_exact(3).enumerate() {
        if n[0] == 3 {
            continue;
        }
        let (a, b) = (v[n[1] as usize], v[n[2] as usize]);
        if !(0..64).contains(&a) || !(0..64).contains(&b) {
            break;
        }
        v[3 + i] = t[n[0] as usize * D * D + a as usize * D + b as usize];
    }
    [v[3], v[4], v[5], v[6]]
}
type Y = [i16; 4];
#[derive(Clone, Copy, Serialize, Deserialize)]
struct Point {
    context: u64,
    action: u64,
    pay: i32,
}
#[derive(Default, Clone, Serialize, Deserialize)]
struct Book {
    age: usize,
    stop: Vec<Point>,
    ask: Vec<Point>,
    use_rule: Vec<Point>,
}
fn expected(memory: &[Point], context: u64, action: u64) -> f64 {
    // Take the nearest 32 cases, averaging all ties at the boundary.
    let mut bins = [(0i32, 0usize); 129];
    for p in memory {
        let d = (p.context ^ context).count_ones() + (p.action ^ action).count_ones();
        bins[d as usize].0 += p.pay;
        bins[d as usize].1 += 1;
    }
    let (mut total, mut n) = (0, 0);
    for (s, c) in bins {
        total += s;
        n += c;
        if n >= 32 {
            break;
        }
    }
    total as f64 / n.max(1) as f64
}
fn pattern(values: &[i16]) -> u64 {
    let mut k = 0;
    for i in 0..values.len() {
        for j in 0..i {
            k = (k << 1) | u64::from(values[i] == values[j]);
        }
    }
    k
}
// Keep only per-register coactivation. No positive or negative value
// is assigned to a match. Every pattern, including zero, remains eligible.
fn observation(pred: Y, seen: Y) -> u64 {
    pred.iter()
        .zip(seen)
        .fold(0, |key, (&p, s)| key << 1 | u64::from(p == s))
}
fn activity(t: &Table, z: &[(Graph, f64)], x: X) -> u64 {
    let raw: [Y; 6] = std::array::from_fn(|i| trace(t, &z[i % z.len()].0, x));
    let mut code = 0;
    for j in 0..4 {
        code = code << 15 | pattern(&raw.map(|row| row[j]));
    }
    code
}

const FROZEN: &str = "experiments/verification/cra-d-consequences/paired-v1/separate";
const LAGS: [usize; 4] = [9, 31, 71, 127];
const STAGE: usize = 1536;
const BLIND: usize = 480;
const PAID: usize = 24;
const RECENT: usize = 768;
const RECALL: usize = 40;
const M: [usize; 3] = [11, 23, 37];

fn book(m: usize) -> Book {
    let b: Book = load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(FROZEN)
            .join(format!("age-{m}-2048.json")),
    );
    assert_eq!(b.age, 2048);
    b
}
fn table(fresh: bool, seed: u64) -> Table {
    let mut ports = [0, 1, 2];
    shuffle(&mut ports, seed);
    let mut t = vec![];
    for k in ports {
        for x in 0i16..64 {
            for y in 0i16..64 {
                t.push(if fresh {
                    [(x + y).min(7), (x - y).max(0), (x + y) / 2][k]
                } else {
                    [x ^ y, x & y, x | y][k]
                });
            }
        }
    }
    t
}
#[derive(Clone)]
struct Problem {
    t: Table,
    graphs: [Graph; 2],
    examples: [X; 3],
    offers: Vec<X>,
}
struct Lesson {
    p: Problem,
    secret: usize,
    now: Vec<X>,
    tied: usize,
}
// The environment can correlate two objects. The policy sees raw records,
// never the correlation index, a future distribution or a recurrence count.
fn sample(r: &mut SplitMix64, tied: Option<usize>, n: usize) -> X {
    let mut x = std::array::from_fn(|_| draw(r, n) as i16);
    if let Some(u) = tied {
        x[u] = x[(u + 1) % 3];
    }
    x
}
fn lesson(seed: u64, fresh: bool) -> Lesson {
    let mut rng = SplitMix64::new(seed);
    let t = table(fresh, rng.next_u64());
    let tied = draw(&mut rng, 3);
    let secret = draw(&mut rng, 2);
    let graphs = loop {
        let mut g = [0u8; 12];
        for i in 0..4 {
            g[3 * i] = draw(&mut rng, 3) as u8;
            for j in 1..3 {
                g[3 * i + j] = draw(&mut rng, 3 + i) as u8;
            }
        }
        if !(3..6).all(|k| (0..4).any(|i| g[3 * i + 1..3 * i + 3].contains(&k))) {
            continue;
        }
        let mut h = g;
        for (j, b) in h.iter_mut().enumerate() {
            if j % 3 != 0 {
                if *b == tied as u8 {
                    *b = ((tied + 1) % 3) as u8
                } else if *b == ((tied + 1) % 3) as u8 {
                    *b = tied as u8
                }
            }
        }
        // Reject equivalent worlds. This check does not depend on the later regime.
        if (0..24).any(|_| {
            let x = sample(&mut rng, None, 6);
            trace(&t, &g, x)[3] != trace(&t, &h, x)[3]
        }) {
            break [g, h];
        }
    };
    let mut taken = BTreeSet::new();
    let mut next = |tie| loop {
        let x = sample(&mut rng, tie, 6);
        if taken.insert(x) {
            break x;
        }
    };
    let examples = std::array::from_fn(|_| next(Some(tied)));
    let now = (0..6).map(|_| next(Some(tied))).collect();
    let offers = (0..16).map(|_| next(None)).collect();
    Lesson {
        p: Problem {
            t,
            graphs,
            examples,
            offers,
        },
        secret,
        now,
        tied,
    }
}

fn context(p: &Problem) -> u64 {
    p.examples.iter().fold(0, |z, x| (z << 3) | pattern(x))
}
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
struct Query {
    x: X,
    before: Y,
    observed: Y,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Choice {
    action: usize,
    query: Option<Query>,
    use_now: usize,
    saved: Option<Graph>,
}
fn cost(action: usize) -> i32 {
    action.count_ones() as i32
}
// Bit 0 buys a real question. Bit 1 commits the chosen executable graph.
// The two parts are purchased as a plan before any answer is returned.
fn choose(p: &Problem, b: &Book, action: usize, reply: impl FnOnce(X, Y) -> Y) -> Choice {
    let mut use_now = 0;
    let mut query = None;
    if action & 1 != 0 {
        let z = p.graphs.map(|g| (g, 0.));
        let codes: Vec<_> = p.offers.iter().map(|&x| activity(&p.t, &z, x)).collect();
        let mut ctx = 0;
        for &code in &codes[..3] {
            for j in 0..4 {
                for bit in [0, 2, 5, 9, 14] {
                    ctx = ctx << 1 | ((code >> (15 * j + bit)) & 1);
                }
            }
        }
        let mut top = f64::NEG_INFINITY;
        let mut x = p.offers[0];
        for (&a, &q) in codes.iter().zip(&p.offers) {
            let score = expected(&b.ask, ctx, a);
            if score > top {
                top = score;
                x = q;
            }
        }
        let pred = p.graphs.map(|g| trace(&p.t, &g, x));
        let observed = reply(x, pred[0]);
        let pay = pred.map(|y| expected(&b.use_rule, 0, observation(y, observed)));
        use_now = usize::from(pay[1] > pay[0]);
        query = Some(Query {
            x,
            before: pred[0],
            observed,
        });
    }
    Choice {
        action,
        query,
        use_now,
        saved: (action & 2 != 0).then_some(p.graphs[use_now]),
    }
}

// A new problem must infer one or two unfamiliar outer operations. Only the
// stored graph survives, never the previous reward, episode explanation or
// teacher responses. Cold search can still choose either old hypothesis or
// any of the three untransformed inputs, with identical candidate counts.
#[derive(Clone, Copy)]
struct Input {
    x: X,
    z: i16,
    w: i16,
}
fn op(k: usize, x: i16, y: i16) -> i16 {
    match k {
        0 => x ^ y,
        1 => x.min(y),
        2 => x.max(y),
        3 => (x - y).abs(),
        4 => (x + y).min(7),
        5 => (x + y) / 2,
        6 => (y - x).max(0),
        7 => (x - y).max(0),
        _ => unreachable!(),
    }
}
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
struct Method {
    base: usize,
    inner: usize,
    outer: Option<usize>,
}
fn predict(p: &Problem, h: Method, x: Input) -> i16 {
    let y = if h.base < 2 {
        trace(&p.t, &p.graphs[h.base], x.x)[3]
    } else {
        x.x[h.base - 2]
    };
    let z = op(h.inner, y, x.z);
    h.outer.map(|k| op(k, x.w, z)).unwrap_or(z)
}
struct Future {
    ports: [usize; 4],
    target: Method,
    show: Vec<Input>,
    test: Vec<Input>,
}
fn future(
    seed: u64,
    source: &Lesson,
    regime: usize,
    stage: usize,
    fresh: bool,
    open_demo: bool,
) -> Future {
    let mut r = SplitMix64::new(seed);
    let mut ports = if fresh { [4, 5, 6, 7] } else { [0, 1, 2, 3] };
    shuffle(&mut ports, r.next_u64());
    let target = Method {
        base: source.secret,
        inner: ports[draw(&mut r, 4)],
        outer: (stage % 2 == 1).then(|| ports[draw(&mut r, 4)]),
    };
    let mut taken = BTreeSet::new();
    let mut next = |tie, n| loop {
        let x = sample(&mut r, Some(tie), n);
        let z = draw(&mut r, n) as i16;
        let w = if target.outer.is_some() {
            draw(&mut r, n) as i16
        } else {
            0
        };
        if taken.insert((x, z, w)) {
            break Input { x, z, w };
        }
    };
    // Demonstration scope is fixed by the environment, outside the policy.
    let demo = if open_demo { regime } else { source.tied };
    let show = (0..if stage % 2 == 0 { 2 } else { 4 })
        .map(|_| next(demo, 6))
        .collect();
    let test = (0..PAID).map(|_| next(regime, 8)).collect();
    Future {
        ports,
        target,
        show,
        test,
    }
}
fn compose(
    p: &Problem,
    stored: Option<Graph>,
    cold: usize,
    ports: [usize; 4],
    deep: bool,
    demo: &[(Input, i16)],
) -> Method {
    let mut order = [0, 1, 2, 3, 4];
    if stored
        .map(|g| usize::from(g == p.graphs[1]))
        .unwrap_or(cold)
        == 1
    {
        order.swap(0, 1);
    }
    let mut best = None;
    let mut best_score = usize::MAX;
    for base in order {
        for inner in ports {
            for j in 0..if deep { 4 } else { 1 } {
                let method = Method {
                    base,
                    inner,
                    outer: deep.then_some(ports[j]),
                };
                let loss = demo
                    .iter()
                    .filter(|(x, y)| predict(p, method, *x) != *y)
                    .count();
                if loss < best_score {
                    best = Some(method);
                    best_score = loss;
                }
            }
        }
    }
    best.unwrap()
}

#[derive(Clone, Serialize, Deserialize, Debug, PartialEq)]
struct Job {
    method: Method,
    hits: i32,
}
fn deploy(source: &Lesson, saved: Option<Graph>, f: &Future, cold: usize) -> Job {
    let p = &source.p;
    let demo: Vec<_> = f
        .show
        .iter()
        .map(|&x| (x, predict(p, f.target, x)))
        .collect();
    let method = compose(p, saved, cold, f.ports, f.target.outer.is_some(), &demo);
    let hits = f
        .test
        .iter()
        .filter(|&&x| predict(p, f.target, x) == predict(p, method, x))
        .count() as i32;
    Job { method, hits }
}
fn evaluate(
    source: &Lesson,
    saved: Option<Graph>,
    seed: u64,
    regime: usize,
    j: usize,
    fresh: bool,
    open: bool,
) -> Job {
    let f = future(seed, source, regime, j, fresh, open);
    deploy(
        source,
        saved,
        &f,
        draw(&mut SplitMix64::new(seed ^ 0x9999), 2),
    )
}

// A receipt is available only after the associated uses have taken place.
// The selector gets plain experiences with action costs. No type labels,
// future count, world identifier, target, phase, direct utility or gain hint.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
struct Receipt {
    context: u64,
    action: usize,
    outcome: i32,
}
#[derive(Default, Serialize, Deserialize, Clone)]
struct Memory {
    ledger: Vec<Receipt>,
}
impl Memory {
    fn estimate(&self, k: u64) -> [f64; 4] {
        let history = self.ledger.iter().rev().take(RECENT);
        let mut buckets: [Vec<_>; 4] = std::array::from_fn(|_| vec![]);
        let mut average = 0;
        let mut n = 0;
        for (i, e) in history.enumerate() {
            buckets[e.action].push(((k ^ e.context).count_ones(), i, e.outcome));
            average += e.outcome;
            n += 1;
        }
        buckets.map(|mut v| {
            if v.is_empty() {
                return average as f64 / n.max(1) as f64;
            }
            v.sort_unstable();
            let best = v[0].0;
            let mut total = 0;
            let mut count = 0;
            for (d, _, y) in v.into_iter().take(RECALL) {
                if d != best {
                    break;
                }
                total += y;
                count += 1;
            }
            total as f64 / count as f64
        })
    }
}
fn select(values: [f64; 4]) -> usize {
    let mut a = 0;
    for k in 1..4 {
        if values[k] - cost(k) as f64 > values[a] - cost(a) as f64 {
            a = k;
        }
    }
    a
}
const AGES: [usize; 8] = [
    0,
    384,
    1024,
    STAGE,
    STAGE + 128,
    STAGE + 640,
    STAGE * 2,
    STAGE * 3,
];
fn axis(m: usize, phase: usize) -> usize {
    let mut a = [0, 1, 2];
    shuffle(&mut a, m as u64 * 773 + 51);
    a[phase]
}
fn birth(m: usize, i: usize, blind: bool) -> u64 {
    let start = if blind { 0x96e7ad84 } else { 0x40765d10 };
    SplitMix64::new(start + 100_000 * m as u64 + i as u64).next_u64()
}
fn ticket(seed: u64, j: usize) -> u64 {
    SplitMix64::new(seed ^ ((j as u64 + 137) * 942921)).next_u64()
}
#[derive(Serialize, Deserialize)]
struct Event {
    seed: u64,
    cue: u64,
    history: usize,
    values: [f64; 4],
    preferred: usize,
    choice: Choice,
    random: bool,
    immediate: i32,
    jobs: Vec<Job>,
}
fn settle(e: &Event) -> Receipt {
    assert_eq!(e.jobs.len(), LAGS.len());
    Receipt {
        context: e.cue,
        action: e.choice.action,
        outcome: e.jobs.iter().map(|q| q.hits - PAID as i32).sum::<i32>() + e.immediate - 6,
    }
}
fn probe(
    p: &Problem,
    h: &Memory,
    b: &Book,
    random: Option<usize>,
    answer: impl FnOnce(X, Y) -> Y,
) -> ([f64; 4], usize, Choice) {
    let values = h.estimate(context(p));
    let preferred = select(values);
    let a = random.unwrap_or(preferred);
    let choice = choose(p, b, a, answer);
    (values, preferred, choice)
}
fn record(out: &Path, m: usize) {
    let b = book(m);
    let mut h = Memory::default();
    let mut history = Vec::<Event>::new();
    let mut rng = SplitMix64::new(0x78ef3810 + m as u64);
    let mut pending = BTreeMap::new();
    let end = 3 * STAGE;
    for tick in 0..end + LAGS[3] {
        // Proposals first. Even a payment due this tick must wait.
        if AGES.contains(&tick) {
            let path = out.join(format!("memory-{m}-{tick}.json"));
            save(&path, &h);
            h = load(&path);
        }
        if tick < end {
            let seed = birth(m, tick, false);
            let s = lesson(seed, false);
            let random = (draw(&mut rng, 3) == 0).then(|| draw(&mut rng, 4));
            let (values, preferred, choice) = probe(&s.p, &h, &b, random, |x, _| {
                trace(&s.p.t, &s.p.graphs[s.secret], x)
            });
            let immediate = s
                .now
                .iter()
                .filter(|&&x| {
                    trace(&s.p.t, &s.p.graphs[choice.use_now], x)[3]
                        == trace(&s.p.t, &s.p.graphs[s.secret], x)[3]
                })
                .count() as i32;
            history.push(Event {
                seed,
                cue: context(&s.p),
                history: h.ledger.len(),
                values,
                preferred,
                choice,
                random: random.is_some(),
                immediate,
                jobs: vec![],
            });
            pending.insert(tick, s);
        }
        for (j, lag) in LAGS.into_iter().enumerate() {
            if tick < lag || tick - lag >= end {
                continue;
            }
            let i = tick - lag;
            let e = &mut history[i];
            let s = &pending[&i];
            assert_eq!(e.jobs.len(), j);
            // No unsaved scratch choice or previous demonstration is supplied to compose.
            let job = evaluate(
                s,
                e.choice.saved,
                ticket(e.seed, j),
                axis(m, i / STAGE),
                j,
                false,
                j >= 2,
            );
            e.jobs.push(job);
            if j == LAGS.len() - 1 {
                h.ledger.push(settle(e));
                pending.remove(&i);
            }
        }
    }
    assert!(pending.is_empty() && h.ledger.len() == end);
    save(&out.join(format!("events-{m}.json")), &history);
    // Score-independent audit of a new base algebra. Each checkpoint reads
    // the same blank lessons. No new evidence is written into the snapshots.
    let mut records = vec![];
    for age in AGES {
        let state: Memory = load(&out.join(format!("memory-{m}-{age}.json")));
        // Two read-only interventions on the same real experience log.
        let mut scrambled = state.clone();
        for a in 0..4 {
            let mut outcomes: Vec<_> = state
                .ledger
                .iter()
                .filter(|r| r.action == a)
                .map(|r| r.outcome)
                .collect();
            shuffle(&mut outcomes, age as u64 * 513 + a as u64 + m as u64);
            for r in scrambled.ledger.iter_mut().filter(|r| r.action == a) {
                r.outcome = outcomes.pop().unwrap();
            }
        }
        let mut short = state.clone();
        for r in &mut short.ledger {
            r.outcome = 0;
        }
        let mut partial = state.clone();
        for (r, e) in partial.ledger.iter_mut().zip(&history) {
            // The last two assignments show examples from the new conditions.
            r.outcome = e.jobs[2..].iter().map(|v| v.hits - PAID as i32).sum();
        }
        for i in 0..BLIND {
            let seed = birth(m, i, true);
            let s = lesson(seed, true);
            let (values, _, choice) = probe(&s.p, &state, &b, None, |x, _| {
                trace(&s.p.t, &s.p.graphs[s.secret], x)
            });
            let controls =
                [&short, &scrambled, &partial].map(|x| select(x.estimate(context(&s.p))));
            records.push((age, i, values, choice, controls));
        }
    }
    save(&out.join(format!("choices-{m}.json")), &records);
}

// Independent auditor. These extra interventions execute only after sealing.
// They never enter the actor's memory, even during later probes.
// Stress test after sealing. All three inputs differ, so none of these
// cases can appear in the original tied demonstrations or transfer tests.
fn untied(seed: u64, deep: bool) -> Vec<Input> {
    let mut rng = SplitMix64::new(seed ^ 0x19375);
    let mut taken = BTreeSet::new();
    let mut result = vec![];
    while result.len() < 56 {
        let x = sample(&mut rng, None, 8);
        if x[0] == x[1] || x[1] == x[2] || x[0] == x[2] {
            continue;
        }
        let z = draw(&mut rng, 8) as i16;
        let w = if deep { draw(&mut rng, 8) as i16 } else { 0 };
        if taken.insert((x, z, w)) {
            result.push(Input { x, z, w });
        }
    }
    result
}
#[derive(Default, Serialize, Clone)]
struct Stress {
    hits: [usize; 3],
    perfect: [usize; 3],
    outer_alone: usize,
}
fn stress_test(s: &Lesson, c: &Choice, seed: u64, env: usize) -> Stress {
    let p = &s.p;
    let mut totals = Stress::default();
    for j in 0..4 {
        let id = ticket(seed, j);
        let f = future(id, s, env, j, true, j >= 2);
        let cold = draw(&mut SplitMix64::new(id ^ 0x9999), 2);
        let disjoint = untied(id, j % 2 == 1);
        let check = &disjoint[8..];
        let mut demo: Vec<_> = f
            .show
            .iter()
            .map(|&x| (x, predict(p, f.target, x)))
            .collect();
        for (r, n) in [0, 2, 8].into_iter().enumerate() {
            for &x in &disjoint[demo.len() - f.show.len()..n] {
                demo.push((x, predict(p, f.target, x)));
            }
            let h = compose(p, c.saved, cold, f.ports, j % 2 == 1, &demo);
            let hits = check
                .iter()
                .filter(|&&x| predict(p, h, x) == predict(p, f.target, x))
                .count();
            totals.hits[r] += hits;
            totals.perfect[r] += usize::from(hits == check.len());
            if r == 0 {
                // Diagnostic only: equalize the inner computation and inspect
                // the behavior of the newly inferred outer method in isolation.
                let isolated = Method {
                    base: f.target.base,
                    ..h
                };
                totals.outer_alone += usize::from(
                    check
                        .iter()
                        .all(|&x| predict(p, isolated, x) == predict(p, f.target, x)),
                );
            }
        }
    }
    totals
}
#[derive(Serialize, Deserialize, Clone)]
struct Effect {
    hits: [i32; 4],
    correct_outer: [bool; 4],
    correct_full: [bool; 4],
    uses_saved: [bool; 4],
    understood: bool,
    retained: bool,
}
fn effect(s: &Lesson, c: &Choice, seed: u64, env: usize) -> Effect {
    let mut e = Effect {
        hits: [0; 4],
        correct_outer: [false; 4],
        correct_full: [false; 4],
        uses_saved: [false; 4],
        understood: c.use_now == s.secret,
        retained: c.saved == Some(s.p.graphs[s.secret]),
    };
    for j in 0..4 {
        let id = ticket(seed, j);
        let f = future(id, s, env, j, true, j >= 2);
        let job = deploy(s, c.saved, &f, draw(&mut SplitMix64::new(id ^ 0x9999), 2));
        e.hits[j] = job.hits;
        e.correct_outer[j] =
            job.method.inner == f.target.inner && job.method.outer == f.target.outer;
        e.correct_full[j] = job.method == f.target;
        e.uses_saved[j] = job.method.base < 2 && c.saved == Some(s.p.graphs[job.method.base]);
    }
    e
}
#[derive(Serialize)]
struct AuditRow {
    id: usize,
    env: usize,
    unchanged: bool,
    effects: [Effect; 4],
}
type Probe = (usize, usize, [f64; 4], Choice, [usize; 3]);
fn score(out: &Path, m: usize) {
    let b = book(m);
    let events: Vec<Event> = load(&out.join(format!("events-{m}.json")));
    let records: Vec<Probe> = load(&out.join(format!("choices-{m}.json")));
    assert_eq!(events.len(), 3 * STAGE);
    assert_eq!(records.len(), BLIND * AGES.len());
    let mut audit = vec![];
    let mut stress = vec![];
    let mut verified = Memory::default();
    for (i, e) in events.iter().enumerate() {
        assert_eq!(e.seed, birth(m, i, false));
        if i > LAGS[3] {
            verified.ledger.push(settle(&events[i - LAGS[3] - 1]));
        }
        if AGES.contains(&i) {
            let snap: Memory = load(&out.join(format!("memory-{m}-{i}.json")));
            assert_eq!(snap.ledger, verified.ledger);
        }
        assert_eq!(e.history, verified.ledger.len());
        let s = lesson(e.seed, false);
        assert_eq!(context(&s.p), e.cue);
        let values = verified.estimate(e.cue);
        for (x, y) in values.iter().zip(e.values) {
            assert!((*x - y).abs() < 1e-10);
        }
        assert_eq!(e.preferred, select(values));
        if !e.random {
            assert_eq!(e.preferred, e.choice.action);
        }
        let c = choose(&s.p, &b, e.choice.action, |x, _| {
            trace(&s.p.t, &s.p.graphs[s.secret], x)
        });
        assert_eq!(c, e.choice);
        assert_eq!(e.immediate, 6);
        for j in 0..4 {
            assert_eq!(
                e.jobs[j],
                evaluate(
                    &s,
                    c.saved,
                    ticket(e.seed, j),
                    axis(m, i / STAGE),
                    j,
                    false,
                    j >= 2
                )
            );
        }
    }
    let snap: Memory = load(&out.join(format!("memory-{m}-{}.json", 3 * STAGE)));
    verified
        .ledger
        .push(settle(&events[3 * STAGE - LAGS[3] - 1]));
    assert_eq!(snap.ledger, verified.ledger);
    for i in 0..BLIND {
        let seed = birth(m, i, true);
        let s = lesson(seed, true);
        let choices: [Choice; 4] = std::array::from_fn(|a| {
            choose(&s.p, &b, a, |x, _| trace(&s.p.t, &s.p.graphs[s.secret], x))
        });
        for (j, &age) in AGES.iter().enumerate() {
            let (a, q, values, c, controls) = &records[j * BLIND + i];
            assert_eq!((*a, *q), (age, i));
            assert_eq!(&choices[select(*values)], c);
            assert_eq!(controls[0], 0);
        }
        for env in 0..3 {
            let link = axis(m, env);
            let effects = std::array::from_fn(|a| effect(&s, &choices[a], seed, link));
            assert_eq!(effects[0].hits, effects[1].hits);
            if s.tied == link {
                assert!(effects.iter().all(|q| q.hits == effects[0].hits));
            }
            let scores: [Stress; 4] =
                std::array::from_fn(|a| stress_test(&s, &choices[a], seed, link));
            assert_eq!(scores[0].hits, scores[1].hits);
            stress.push((i, env, scores));
            audit.push(AuditRow {
                id: i,
                env,
                unchanged: s.tied == link,
                effects,
            });
        }
    }
    save(&out.join(format!("audit-{m}.json")), &audit);
    save(&out.join(format!("stress-{m}.json")), &stress);
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let m = args[3].parse().unwrap();
    assert!(M.contains(&m));
    let out = Path::new(&args[2]);
    match args[1].as_str() {
        "record" => record(out, m),
        "score" => score(out, m),
        _ => panic!("record|score new-dir 11|23|37"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stress_has_no_repeated_values_or_reused_tests() {
        for deep in [false, true] {
            let xs = untied(88, deep);
            assert!(xs.iter().all(|v| pattern(&v.x) == 0));
            assert_eq!(
                xs.iter()
                    .map(|v| (v.x, v.z, v.w))
                    .collect::<BTreeSet<_>>()
                    .len(),
                56
            );
        }
    }
    #[test]
    fn no_early_utility_in_either_world() {
        for seed in 0..100 {
            let s = lesson(seed, seed % 2 == 0);
            for &x in s.p.examples.iter().chain(&s.now) {
                assert_eq!(
                    trace(&s.p.t, &s.p.graphs[0], x),
                    trace(&s.p.t, &s.p.graphs[1], x)
                );
                assert!(!s.p.offers.contains(&x));
            }
            assert_eq!(s.p.offers.iter().collect::<BTreeSet<_>>().len(), 16);
        }
    }
    #[test]
    fn action_precedes_response_and_has_no_forecast_of_environment() {
        let s = lesson(93, false);
        let b = book(11);
        let h = Memory::default();
        let mut commands = vec![];
        for i in 0..2 {
            let (_, _, c) = probe(&s.p, &h, &b, Some(3), |x, pred| {
                commands.push((x, pred));
                trace(&s.p.t, &s.p.graphs[i], x)
            });
            assert_eq!(c.action, 3);
        }
        assert_eq!(commands[0], commands[1]);
    }
    #[test]
    fn outcomes_can_reverse_the_same_choice() {
        let p = lesson(40, true);
        let key = context(&p.p);
        for a in 0..4 {
            let h = Memory {
                ledger: (0..4)
                    .map(|i| Receipt {
                        context: key,
                        action: i,
                        outcome: if i == a { 0 } else { -8 },
                    })
                    .collect(),
            };
            assert_eq!(select(h.estimate(key)), a);
        }
        assert_eq!(select(Memory::default().estimate(key)), 0);
    }
    #[test]
    fn no_probe_no_answer_and_no_write_no_retention() {
        let s = lesson(987, true);
        let b = book(37);
        for a in 0..4 {
            let mut asked = 0;
            let c = choose(&s.p, &b, a, |x, _| {
                asked += 1;
                trace(&s.p.t, &s.p.graphs[s.secret], x)
            });
            assert_eq!(asked, a & 1);
            assert_eq!(c.saved.is_some(), a >= 2);
        }
    }
    #[test]
    fn private_target_does_not_appear_in_method_search() {
        let s = lesson(321, true);
        for j in 0..4 {
            let f = future(568 + j as u64, &s, 1, j, true, j >= 2);
            for a in &f.show {
                assert!(f
                    .test
                    .iter()
                    .all(|b| a.x != b.x || a.z != b.z || a.w != b.w));
            }
            let demo: Vec<_> = f
                .show
                .iter()
                .map(|&x| (x, predict(&s.p, f.target, x)))
                .collect();
            for cold in 0..2 {
                let h = compose(&s.p, None, cold, f.ports, j % 2 == 1, &demo);
                assert!(demo.iter().all(|&(x, y)| predict(&s.p, h, x) == y));
            }
        }
    }
    #[test]
    fn storage_is_not_an_automatic_correct_answer() {
        let mut defeated = false;
        for i in 0..50 {
            let s = lesson(i, false);
            let f = future(i + 11, &s, (s.tied + 1) % 3, 3, false, true);
            let wrong = 1 - s.secret;
            let job = deploy(&s, Some(s.p.graphs[wrong]), &f, wrong);
            if job.method.base != wrong {
                defeated = true;
            }
        }
        assert!(defeated);
    }
    #[test]
    fn understanding_alone_cannot_leak_into_future_without_storage() {
        let b = book(23);
        let s = lesson(154, false);
        let c = choose(&s.p, &b, 1, |x, _| trace(&s.p.t, &s.p.graphs[s.secret], x));
        for j in 0..4 {
            let f = future(155, &s, 0, j, false, false);
            assert_eq!(deploy(&s, None, &f, 1), deploy(&s, c.saved, &f, 1));
        }
    }
}
