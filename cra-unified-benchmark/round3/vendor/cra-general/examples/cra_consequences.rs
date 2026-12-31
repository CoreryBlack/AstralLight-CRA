//! CRA-D: decisions from logged consequences. No weight update, no repairs.
//! Prior trace ABI, passive candidate generator and historical lookup copied from frozen cra_alternatives.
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
const SOURCE: &str = "experiments/verification/cra-d-relation/paired-v1/stress";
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
fn native(m: usize) -> Table {
    load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(SOURCE)
            .join(format!("{m}.json")),
    )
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
const LIMIT: usize = 4096;
const K: usize = 16;
type Y = [i16; 4];
type Obs = (X, Y);
type End = (X, i16);
// All explanations factor by line once the three complete traces are known.
// Only *observed* rows can be used in this factorization. Every candidate must
// subsequently run, without teacher values, to pass terminal-only evidence.
fn alternatives(
    t: &Table,
    obs: &[Obs],
    depth: usize,
    seed: u64,
    old: Option<Graph>,
) -> (usize, Vec<Graph>) {
    let mut lanes: Vec<Vec<[u8; 3]>> = vec![];
    for i in 4 - depth..4 {
        let mut lane = vec![];
        let args: Vec<_> = (0..3).chain((7 - depth)..3 + i).collect();
        for op in 0..3 {
            for &l in &args {
                for &r in &args {
                    if obs.iter().all(|(x, y)| {
                        let value = |k: usize| if k < 3 { x[k] } else { y[k - 3] };
                        let (a, b) = (value(l), value(r));
                        (0..64).contains(&a)
                            && (0..64).contains(&b)
                            && t[op * D * D + a as usize * D + b as usize] == y[i]
                    }) {
                        lane.push([op as u8, l as u8, r as u8]);
                    }
                }
            }
        }
        lanes.push(lane);
    }
    let count = lanes.iter().map(Vec::len).product::<usize>();
    let mut rng = SplitMix64::new(seed);
    let mut ids = BTreeSet::new();
    // Floyd sample, without replacement, to cap large products.
    for i in count.saturating_sub(LIMIT)..count {
        let id = draw(&mut rng, i + 1);
        if !ids.insert(id) {
            ids.insert(i);
        }
    }
    let mut all = vec![];
    for mut id in ids {
        let mut g = [3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0];
        for (j, lane) in lanes.iter().enumerate() {
            let i = 3 * (4 - depth + j);
            g[i..i + 3].copy_from_slice(&lane[id % lane.len()]);
            id /= lane.len();
        }
        all.push(g);
    }
    shuffle(&mut all, rng.next_u64());
    if let Some(g) = old {
        assert!(obs.iter().all(|&(x, y)| trace(t, &g, x) == y));
        if let Some(i) = all.iter().position(|&h| h == g) {
            all.swap(0, i)
        } else {
            assert!(count > LIMIT);
            all[0] = g;
        }
    }
    (count, all)
}
fn retain_end(t: &Table, v: &mut Vec<Graph>, (x, y): End) {
    v.retain(|g| trace(t, g, x)[3] == y)
}
#[derive(Clone, Serialize, Deserialize)]
struct Receipt {
    single: [u64; 2],
    key: [u64; 2],
    before: [usize; 2],
    after: [usize; 2],
    age: usize,
}
impl Receipt {
    fn gain(&self) -> f64 {
        let rate = |[n, d]: [usize; 2]| n as f64 / d.max(1) as f64;
        rate(self.after) - rate(self.before)
    }
}
// No confidence, entropy, input-change, disagreement or oracle fields.
// Use the equality pattern of an anonymous stream: 3 input values followed
// by the last two register values of each of six sampled continuations.
fn key(t: &Table, v: &[Graph], x: X) -> [u64; 2] {
    let mut raw = [0i16; 15];
    raw[..3].copy_from_slice(&x);
    for i in 0..6 {
        let y = trace(t, &v[i * v.len() / 6], x);
        raw[3 + 2 * i..5 + 2 * i].copy_from_slice(&y[2..]);
    }
    let mut bits = 0u128;
    for i in 0..raw.len() {
        for j in 0..i {
            bits = (bits << 1) | u128::from(raw[i] == raw[j]);
        }
    }
    [bits as u64, (bits >> 64) as u64]
}
fn recall(mem: &[Receipt], q: [u64; 2]) -> f64 {
    let mut candidates: Vec<_> = mem
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let dist = (a.key[0] ^ q[0]).count_ones() + (a.key[1] ^ q[1]).count_ones();
            (dist, i)
        })
        .collect();
    candidates.sort_unstable();
    let n = K.min(candidates.len());
    candidates[..n]
        .iter()
        .map(|&(_, i)| mem[i].gain())
        .sum::<f64>()
        / n.max(1) as f64
}

const COST: i32 = 1;
const PROBES: usize = 16;
const FUTURE: usize = 12;
const LIMIT_Q: usize = 3;
const AGES: [usize; 5] = [0, 64, 256, 1024, 2048];
const MODES: [&str; 12] = [
    "none",
    "prior",
    "64",
    "256",
    "1024",
    "live",
    "shuffled",
    "no-credit",
    "shuffle-policy",
    "matched",
    "random3",
    "force3",
];
const ARCHIVE: &str = "experiments/verification/cra-d-alternatives/paired-v1";
fn prior(m: usize) -> Vec<Receipt> {
    load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ARCHIVE)
            .join(format!("memory-{m}.json")),
    )
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
enum Domain {
    Set,
    Order,
    New,
    Math,
}
use Domain::*;
#[derive(Clone)]
struct Visible {
    t: Table,
    graphs: Vec<Graph>,
    offers: Vec<X>,
}
struct World {
    view: Visible,
    domain: Domain,
    count: usize,
    paid: Vec<X>,
    before: Vec<X>,
    held: Vec<X>,
    oracle: Table,
    rule: Graph,
}
impl World {
    fn outcome(&self, x: X) -> Y {
        trace(&self.oracle, &self.rule, x)
    }
    fn first_use(&self) -> i32 {
        self.view
            .graphs
            .first()
            .map(|g| {
                self.before
                    .iter()
                    .filter(|&&x| trace(&self.view.t, g, x)[3] == self.outcome(x)[3])
                    .count() as i32
            })
            .unwrap_or(0)
    }
    fn play(&self, g: Option<Graph>) -> i32 {
        g.map(|g| {
            self.paid
                .iter()
                .filter(|&&x| trace(&self.view.t, &g, x)[3] == self.outcome(x)[3])
                .count() as i32
        })
        .unwrap_or(0)
    }
}
// Private generator. Only the initial observation class and action interface
// are public. Neither the target graph nor the tie between inputs is exposed.
fn world(seed: u64, kind: Domain, correlated: bool, side: usize, native: &Table) -> World {
    let mut rng = SplitMix64::new(seed);
    let mut ports = [0, 1, 2];
    shuffle(&mut ports, rng.next_u64());
    let mut t = vec![];
    let mut oracle = vec![];
    for k in ports {
        for x in 0i16..64 {
            for y in 0i16..64 {
                let v = match kind {
                    Set => [x & y, x | y, x ^ y][k],
                    Order => [x.min(y), x.max(y), (x - y).abs()][k],
                    New => [(x + y).min(7), (x - y).max(0), (x + y) / 2][k],
                    Math => [x + y, x - y, x * y][k],
                };
                oracle.push(v);
                t.push(if kind == Math {
                    native[k * D * D + x as usize * D + y as usize]
                } else {
                    v
                });
            }
        }
    }
    let mut axes = [0, 1, 2];
    shuffle(&mut axes, rng.next_u64());
    let [u, v, _] = axes;
    let (n, high) = if kind == Math { (4, 5) } else { (6, 8) };
    let mut open = vec![];
    let mut held = vec![];
    for a in 0..high {
        for b in 0..high {
            for c in 0..high {
                let x = [a, b, c];
                if a < n && b < n && c < n {
                    open.push(x)
                } else {
                    held.push(x)
                }
            }
        }
    }
    shuffle(&mut open, rng.next_u64());
    let known: Vec<_> = open
        .iter()
        .copied()
        .filter(|x| !correlated || x[u] == x[v])
        .take(11)
        .collect();
    open.retain(|x| !known.contains(x));
    let offers = open[..PROBES].to_vec();
    let paid = open[PROBES..PROBES + FUTURE].to_vec();
    let (a, b) = loop {
        let mut a = [0u8; 12];
        for i in 0..4 {
            a[3 * i] = draw(&mut rng, 3) as u8;
            for k in 1..3 {
                a[3 * i + k] = draw(&mut rng, 3 + i) as u8;
            }
        }
        if !(3..6).all(|k| (0..4).any(|i| a[3 * i + 1..3 * i + 3].contains(&k))) {
            continue;
        }
        let mut b = a;
        for (j, w) in b.iter_mut().enumerate() {
            if j % 3 != 0 {
                if *w == u as u8 {
                    *w = v as u8
                } else if *w == v as u8 {
                    *w = u as u8
                }
            }
        }
        if kind == Math
            && known
                .iter()
                .chain(&open)
                .chain(&held)
                .any(|&x| trace(&oracle, &a, x).iter().any(|y| !(0..64).contains(y)))
        {
            continue;
        }
        if correlated
            && !held
                .iter()
                .any(|&x| trace(&oracle, &a, x)[3] != trace(&oracle, &b, x)[3])
        {
            continue;
        }
        break (a, b);
    };
    let rule = if side == 0 {
        a
    } else {
        assert!(correlated);
        b
    };
    if correlated {
        assert!(known
            .iter()
            .all(|&x| trace(&oracle, &a, x) == trace(&oracle, &b, x)));
    }
    let obs: Vec<_> = known[..3]
        .iter()
        .map(|&x| (x, trace(&oracle, &rule, x)))
        .collect();
    let (count, mut graphs) = alternatives(&t, &obs, 4, seed ^ 0x5e38, None);
    for &x in &known[3..] {
        retain_end(&t, &mut graphs, (x, trace(&oracle, &rule, x)[3]));
    }
    World {
        view: Visible { t, graphs, offers },
        domain: kind,
        count,
        paid,
        before: open[PROBES + FUTURE..PROBES + 2 * FUTURE].to_vec(),
        held,
        oracle,
        rule,
    }
}

// Raw episodic traces. No hidden labels, unchosen returns, reliability flags,
// acceptance thresholds or count of removable hypotheses in the policy.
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
fn scramble(book: &Book, seed: u64) -> Book {
    let mut other = book.clone();
    for (i, v) in [&mut other.ask, &mut other.stop, &mut other.use_rule]
        .into_iter()
        .enumerate()
    {
        let mut pays: Vec<_> = v.iter().map(|e| e.pay).collect();
        shuffle(&mut pays, seed + i as u64);
        for (e, y) in v.iter_mut().zip(pays) {
            e.pay = y;
        }
    }
    other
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
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Visit {
    context: u64,
    action: u64,
    x: X,
    guess: Y,
    seen: Y,
    stop: f64,
    go: f64,
    explore: bool,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Run {
    graph: Option<Graph>,
    steps: Vec<Visit>,
    last: u64,
    start_stop: f64,
    start_go: f64,
    ties: usize,
}
struct Reader<'a> {
    book: &'a Book,
    cache: BTreeMap<u64, f64>,
}
impl<'a> Reader<'a> {
    fn new(book: &'a Book) -> Self {
        Self {
            book,
            cache: BTreeMap::new(),
        }
    }
    fn preference(&mut self, t: &Table, g: &Graph, steps: &[Visit]) -> f64 {
        steps
            .iter()
            .map(|q| {
                let k = observation(trace(t, g, q.x), q.seen);
                *self
                    .cache
                    .entry(k)
                    .or_insert_with(|| expected(&self.book.use_rule, 0, k))
            })
            .sum()
    }
}
fn ranking(v: &Visible, steps: &[Visit], r: &mut Reader) -> Vec<(Graph, f64)> {
    let mut z: Vec<_> = v
        .graphs
        .iter()
        .map(|g| (*g, r.preference(&v.t, g, steps)))
        .collect();
    // Do not discard a graph, even after a mismatch. Original order breaks ties.
    if !steps.is_empty() {
        z.sort_by(|a, b| b.1.total_cmp(&a.1));
    }
    z
}
fn activity(t: &Table, z: &[(Graph, f64)], x: X) -> u64 {
    let raw: [Y; 6] = std::array::from_fn(|i| trace(t, &z[i % z.len()].0, x));
    let mut code = 0;
    for j in 0..4 {
        code = code << 15 | pattern(&raw.map(|row| row[j]));
    }
    code
}
fn old_order(t: &Table, z: &[(Graph, f64)], x: X, old: &[Receipt]) -> f64 {
    let sample: Vec<_> = z.iter().take(6).map(|p| p.0).collect();
    recall(old, key(t, &sample, x))
}
fn act(
    v: &Visible,
    reader: &mut Reader,
    old: &[Receipt],
    mode: &str,
    budget: usize,
    mut behavior: Option<&mut SplitMix64>,
    mut ask: impl FnMut(X, Y) -> Y,
) -> Run {
    let mut run = Run {
        graph: None,
        steps: vec![],
        last: 0,
        start_stop: 0.,
        start_go: 0.,
        ties: 0,
    };
    if v.graphs.is_empty() {
        return run;
    }
    let mut open = v.offers.clone();
    loop {
        let z = ranking(v, &run.steps, reader);
        let codes: Vec<_> = open.iter().map(|&x| activity(&v.t, &z, x)).collect();
        // Three unlabeled situations provide context to both actions.
        let mut context = 0u64;
        for &code in &codes[..3] {
            for j in 0..4 {
                for b in [0, 2, 5, 9, 14] {
                    context = context << 1 | ((code >> (15 * j + b)) & 1);
                }
            }
        }
        run.last = context;
        run.graph = Some(z[0].0);
        run.ties = z.iter().take_while(|p| p.1 == z[0].1).count();
        if run.steps.len() >= budget {
            break;
        }
        let stop = if mode == "prior" || reader.book.ask.is_empty() {
            0.
        } else {
            expected(&reader.book.stop, context, 0)
        };
        let mut choice = 0;
        let mut go = f64::NEG_INFINITY;
        for (i, &x) in open.iter().enumerate() {
            let score = if mode == "prior" || reader.book.ask.is_empty() {
                old_order(&v.t, &z, x, old)
            } else {
                expected(&reader.book.ask, context, codes[i])
            };
            if score > go {
                go = score;
                choice = i;
            }
        }
        if run.steps.is_empty() {
            run.start_go = go;
            run.start_stop = stop;
        }
        let mut take = go > stop;
        let mut explore = false;
        if let Some(rng) = behavior.as_deref_mut() {
            if draw(rng, 4) == 0 {
                explore = true;
                take = draw(rng, 2) == 1;
                choice = draw(rng, open.len());
            }
        }
        match mode {
            "matched" | "random3" => {
                take = true;
                choice = 0;
            }
            "force3" => take = true,
            _ => {}
        }
        if !take {
            break;
        }
        let x = open.remove(choice);
        let guess = trace(&v.t, &z[0].0, x);
        let seen = ask(x, guess);
        run.steps.push(Visit {
            context,
            action: codes[choice],
            x,
            guess,
            seen,
            stop,
            go,
            explore,
        });
    }
    run
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Signal {
    Gross,
    Change,
    Separate,
}
fn log_outcome(book: &mut Book, t: &Table, run: &Run, paid: i32, baseline: i32, signal: Signal) {
    let control = if signal == Signal::Gross {
        paid
    } else {
        paid - baseline
    };
    let rule = if signal == Signal::Change {
        paid - baseline
    } else {
        paid
    };
    book.age += 1;
    let Some(g) = run.graph else { return };
    book.stop.push(Point {
        context: run.last,
        action: 0,
        pay: control,
    });
    for (i, q) in run.steps.iter().enumerate() {
        book.ask.push(Point {
            context: q.context,
            action: q.action,
            pay: control - COST * (run.steps.len() - i) as i32,
        });
        book.use_rule.push(Point {
            context: 0,
            action: observation(trace(t, &g, q.x), q.seen),
            pay: rule,
        });
    }
}

#[derive(Serialize, Deserialize)]
struct LifeEvent {
    seed: u64,
    domain: Domain,
    tied: bool,
    run: Run,
    paid: i32,
    baseline: i32,
    alternate: bool,
}
fn snapshots(out: &Path, m: usize, t: &Table, old: &[Receipt], signal: Signal) -> Vec<Book> {
    let mut book = Book::default();
    let mut stream = SplitMix64::new(0x9f510000 + m as u64);

    let mut events = vec![];
    let mut frozen = vec![];
    for age in AGES {
        while book.age < age {
            let domain = if draw(&mut stream, 2) == 0 {
                Set
            } else {
                Order
            };
            let tied = draw(&mut stream, 2) == 1;
            let seed = stream.next_u64();
            let w = world(seed, domain, tied, 0, t);
            let baseline = w.first_use();
            let mut behavior = SplitMix64::new(seed ^ 0x177a0000);
            let mut run = act(
                &w.view,
                &mut Reader::new(&book),
                old,
                "live",
                LIMIT_Q,
                Some(&mut behavior),
                |x, _| w.outcome(x),
            );
            // Reserve some real deployments for trying other choices.
            let alternate = !run.steps.is_empty() && draw(&mut behavior, 4) == 0;
            if alternate {
                run.graph = Some(w.view.graphs[draw(&mut behavior, w.view.graphs.len())]);
            }
            let paid = w.play(run.graph);
            log_outcome(&mut book, &w.view.t, &run, paid, baseline, signal);
            events.push(LifeEvent {
                seed,
                domain,
                tied,
                run,
                paid,
                baseline,
                alternate,
            });
        }
        let path = out.join(format!("age-{m}-{age}.json"));
        save(&path, &book);
        book = load(&path);
        eprintln!(
            "m={m} age={age} applied={} queried={}",
            book.stop.len(),
            book.ask.len()
        );
        frozen.push(book.clone());
    }
    save(&out.join(format!("life-{m}.json")), &events);
    frozen
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Spec {
    domain: Domain,
    tied: bool,
    id: usize,
    side: usize,
    seed: u64,
}
fn tests(m: usize) -> Vec<Spec> {
    let mut tasks = vec![];
    let mut stream = SplitMix64::new(0x2784e000 + m as u64);
    for (phase, (n, d)) in [(64, Set), (64, New), (64, New), (48, Math)]
        .into_iter()
        .enumerate()
    {
        for id in 0..n {
            let domain = if d == Set && id % 2 == 1 { Order } else { d };
            let tied = if domain == New {
                phase == 2
            } else {
                id % 4 < 2
            };
            let seed = stream.next_u64();
            for side in 0..if phase == 2 { 2 } else { 1 } {
                tasks.push(Spec {
                    domain,
                    tied,
                    id,
                    side,
                    seed,
                });
            }
        }
    }
    tasks
}
#[derive(Serialize, Deserialize)]
struct Decision {
    spec: Spec,
    repetition: usize,
    mode: String,
    run: Run,
}
fn record(out: &Path, m: usize, signal: Signal) {
    let t = native(m);
    let old = prior(m);
    let snapshots = snapshots(out, m, &t, &old, signal);
    let current = &snapshots[4];
    let shuffled = scramble(current, 12300 + m as u64);
    let mut nocredit = current.clone();
    nocredit.use_rule.clear();
    let mut control = shuffled.clone();
    control.use_rule = current.use_rule.clone();
    let mut readers: Vec<_> = MODES
        .iter()
        .map(|&mode| {
            Reader::new(match mode {
                "64" => &snapshots[1],
                "256" => &snapshots[2],
                "1024" => &snapshots[3],
                "shuffled" => &shuffled,
                "no-credit" => &nocredit,
                "shuffle-policy" => &control,
                _ => current,
            })
        })
        .collect();
    let mut decisions = vec![];
    for spec in tests(m) {
        let w = world(spec.seed, spec.domain, spec.tied, spec.side, &t);
        let mut used = 0;
        for (reader, mode) in readers.iter_mut().zip(MODES) {
            let budget = match mode {
                "none" => 0,
                "matched" => used,
                _ => LIMIT_Q,
            };
            let trials = if matches!(mode, "matched" | "random3") {
                8
            } else if mode == "live" {
                4
            } else {
                1
            };
            let mut view = w.view.clone();
            for repetition in 0..trials {
                if repetition != 0 && mode == "live" {
                    shuffle(
                        &mut view.graphs,
                        spec.seed ^ ((repetition as u64 + 41) * 59),
                    );
                }
                if matches!(mode, "matched" | "random3") {
                    shuffle(
                        &mut view.offers,
                        spec.seed ^ ((repetition as u64 + 77) * 97),
                    );
                }
                let run = act(&view, reader, &old, mode, budget, None, |x, _| w.outcome(x));
                if mode == "live" && repetition == 0 {
                    used = run.steps.len();
                }
                decisions.push(Decision {
                    spec: spec.clone(),
                    repetition,
                    mode: mode.to_string(),
                    run,
                });
            }
        }
    }
    save(&out.join(format!("decisions-{m}.json")), &decisions);
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let m: usize = args[3].parse().unwrap();
    let out = Path::new(&args[2]);
    assert!([11, 23, 37].contains(&m));
    let signal = match args[4].as_str() {
        "gross" => Signal::Gross,
        "separate" => Signal::Separate,
        "change" => Signal::Change,
        _ => panic!("use gross, change or separate"),
    };
    match args[1].as_str() {
        "record" => record(out, m, signal),
        "score" => score(out, m, signal),
        _ => panic!("record|score new-directory model-id"),
    }
}

// Independent scorer. No policy call reads these flags or the test grid.
#[derive(Serialize)]
struct Grade<'a> {
    spec: &'a Spec,
    mode: &'a str,
    rep: usize,
    n: usize,
    cap: bool,
    calls: usize,
    income: i32,
    stop_estimate: f64,
    go_estimate: f64,
    possible: bool,
    ready: bool,
    choice_ok: bool,
    final_ok: bool,
    hits: usize,
    total: usize,
    initial_safe: bool,
    initial_ok: bool,
    open_at_start: bool,
    compatible: usize,
    stable: bool,
    violations: usize,
    informative: usize,
    exhausted: bool,
    unresolved: bool,
    still_open: bool,
    steps_left: usize,
    alternate_method: bool,
}
struct Audit<'a> {
    world: &'a World,
    good: Vec<bool>,
    initial_safe: bool,
    initial_ok: bool,
    open_at_start: bool,
}
impl<'a> Audit<'a> {
    fn new(world: &'a World) -> Self {
        let good: Vec<_> = world
            .view
            .graphs
            .iter()
            .map(|g| {
                world
                    .held
                    .iter()
                    .all(|&x| trace(&world.view.t, g, x) == world.outcome(x))
            })
            .collect();
        let initial_safe = !good.is_empty() && good.iter().all(|&x| x);
        let initial_ok = good.first() == Some(&true);
        Self {
            world,
            good,
            initial_safe,
            initial_ok,
            open_at_start: world.view.offers.iter().any(|&x| {
                world.view.graphs.iter().skip(1).any(|g| {
                    trace(&world.view.t, g, x) != trace(&world.view.t, &world.view.graphs[0], x)
                })
            }),
        }
    }
    fn grade<'d>(&self, d: &'d Decision) -> Grade<'d> {
        let w = self.world;
        let t = &w.view.t;
        let v = &w.view.graphs;
        let mut compatible: Vec<_> = (0..v.len()).collect();
        let mut used = BTreeSet::new();
        let mut informative = 0;
        for q in &d.run.steps {
            assert!(used.insert(q.x) && w.view.offers.contains(&q.x));
            assert_eq!(q.seen, w.outcome(q.x));
            let before = compatible.len();
            compatible.retain(|&i| trace(t, &v[i], q.x) == q.seen);
            if !compatible.is_empty() && compatible.len() < before {
                informative += 1;
            }
        }
        let ready = !compatible.is_empty() && compatible.iter().all(|&i| self.good[i]);
        let still_open = w
            .view
            .offers
            .iter()
            .filter(|x| !used.contains(*x))
            .any(|&x| {
                compatible
                    .iter()
                    .skip(1)
                    .any(|&i| trace(t, &v[i], x) != trace(t, &v[compatible[0]], x))
            });
        let graph = d.run.graph;
        assert_eq!(graph.is_none(), v.is_empty());
        let choice_ok =
            graph.is_some_and(|g| w.held.iter().all(|&x| trace(t, &g, x) == w.outcome(x)));
        let hits = graph
            .map(|g| {
                w.held
                    .iter()
                    .filter(|&&x| trace(t, &g, x)[3] == w.outcome(x)[3])
                    .count()
            })
            .unwrap_or(0);
        let alternate_method = graph.is_some_and(|g| {
            w.held
                .iter()
                .all(|&x| trace(&w.oracle, &g, x) == w.outcome(x))
        });
        let violations = graph
            .map(|g| {
                d.run
                    .steps
                    .iter()
                    .filter(|q| trace(t, &g, q.x) != q.seen)
                    .count()
            })
            .unwrap_or(0);
        let calls = used.len();
        Grade {
            spec: &d.spec,
            mode: &d.mode,
            rep: d.repetition,
            n: v.len(),
            cap: w.count > LIMIT,
            calls,
            income: w.play(graph) - COST * calls as i32,
            stop_estimate: d.run.start_stop,
            go_estimate: d.run.start_go,
            possible: self.good.iter().any(|&p| p),
            ready,
            choice_ok,
            final_ok: hits == w.held.len(),
            hits,
            total: w.held.len(),
            initial_safe: self.initial_safe,
            initial_ok: self.initial_ok,
            open_at_start: self.open_at_start,
            compatible: compatible.len(),
            stable: choice_ok && ready && violations == 0,
            violations,
            informative,
            exhausted: compatible.is_empty(),
            unresolved: !ready && !compatible.is_empty(),
            still_open,
            steps_left: LIMIT_Q - calls,
            alternate_method,
        }
    }
}

#[derive(Serialize)]
struct Return {
    age: usize,
    chosen: bool,
    recalled: bool,
    same_rule: bool,
}
fn revisit(out: &Path, m: usize, native: &Table, signal: Signal) {
    let events: Vec<LifeEvent> = load(&out.join(format!("life-{m}.json")));
    let current: Book = load(&out.join(format!("age-{m}-2048.json")));
    let mut reader = Reader::new(&current);
    let mut returns = vec![];
    let mut check = Book::default();
    for (i, e) in events.iter().enumerate() {
        let w = world(e.seed, e.domain, e.tied, 0, native);
        assert_eq!(e.paid, w.play(e.run.graph));
        for q in &e.run.steps {
            assert_eq!(q.seen, w.outcome(q.x));
        }
        assert_eq!(w.first_use(), e.baseline);
        log_outcome(&mut check, &w.view.t, &e.run, e.paid, e.baseline, signal);
        if i < 256 {
            // Revisit old recorded observations after growth. No new questions,
            // no reward and no access to the unseen cases during the new choice.
            let new = ranking(&w.view, &e.run.steps, &mut reader)
                .first()
                .map(|p| p.0);
            let ok = |g: Option<Graph>| {
                g.is_some_and(|g| {
                    w.held
                        .iter()
                        .all(|&x| trace(&w.view.t, &g, x) == w.outcome(x))
                })
            };
            returns.push(Return {
                age: i + 1,
                chosen: ok(e.run.graph),
                recalled: ok(new),
                same_rule: new == e.run.graph,
            });
        }
    }
    assert_eq!(
        serde_json::to_vec(&check).unwrap(),
        serde_json::to_vec(&current).unwrap()
    );
    save(&out.join(format!("return-{m}.json")), &returns);
}
// Post-seal causal diagnostic for the question budget. Use only prefixes
// of the already-recorded forced path. No new calls and no credit updates.
fn stopping(out: &Path, m: usize, t: &Table, decisions: &[Decision]) {
    let book: Book = load(&out.join(format!("age-{m}-2048.json")));
    let mut reader = Reader::new(&book);
    let mut prefixes = vec![];
    let mut seen = decisions
        .iter()
        .filter(|r| r.mode == "live" && r.repetition == 0);
    for d in decisions.iter().filter(|r| r.mode == "force3") {
        let live = seen.next().unwrap();
        assert_eq!(live.spec, d.spec);
        assert!(d.run.steps.starts_with(&live.run.steps));
        let spec = &d.spec;
        let w = world(spec.seed, spec.domain, spec.tied, spec.side, t);
        let audit = Audit::new(&w);
        let mut path = vec![];
        for length in 0..=d.run.steps.len() {
            let mut run = d.run.clone();
            run.steps.truncate(length);
            run.graph = ranking(&w.view, &run.steps, &mut reader)
                .first()
                .map(|p| p.0);
            if length == live.run.steps.len() {
                assert_eq!(run.graph, live.run.graph);
            }
            let stop = Decision {
                spec: spec.clone(),
                mode: "prefix".into(),
                repetition: length,
                run,
            };
            let grade = audit.grade(&stop);
            path.push((grade.income, grade.choice_ok, grade.stable));
        }
        prefixes.push(path);
    }
    assert!(seen.next().is_none());
    save(&out.join(format!("prefixes-{m}.json")), &prefixes);
}
fn score(out: &Path, m: usize, signal: Signal) {
    let native = native(m);
    revisit(out, m, &native, signal);
    let decisions: Vec<Decision> = load(&out.join(format!("decisions-{m}.json")));
    let mut rows = vec![];
    let mut iter = decisions.iter().peekable();
    for spec in tests(m) {
        let w = world(spec.seed, spec.domain, spec.tied, spec.side, &native);
        assert_eq!(w.domain, spec.domain);
        let audit = Audit::new(&w);
        let mut seen = BTreeSet::new();
        while let Some(d) = iter.next_if(|d| d.spec == spec) {
            assert!(seen.insert((&d.mode, d.repetition)));
            rows.push(audit.grade(d));
        }
        assert_eq!(seen.len(), MODES.len() + 17);
    }
    assert!(iter.next().is_none());
    save(&out.join(format!("scores-{m}.json")), &rows);
    stopping(out, m, &native, &decisions);
}

#[cfg(test)]
mod tests_unit {
    use super::*;
    fn demo() -> Visible {
        let mut t = vec![];
        for op in 0..3 {
            for i in 0i16..64 {
                for j in 0i16..64 {
                    t.push([i.max(j), i.min(j), i.abs_diff(j) as i16][op]);
                }
            }
        }
        Visible {
            t,
            graphs: vec![
                [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
                [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
            ],
            offers: (0..16).map(|i| [i, i + 1, 1]).collect(),
        }
    }
    #[test]
    fn disjoint_inputs_and_no_hidden_labels() {
        let n = native(11);
        for d in [Set, Order, New, Math] {
            let mut w = world(234, d, true, 0, &n);
            let mut seen = BTreeSet::new();
            for &x in w
                .view
                .offers
                .iter()
                .chain(&w.paid)
                .chain(&w.before)
                .chain(&w.held)
            {
                assert!(seen.insert(x));
            }
            let book = Book::default();
            let replay = |w: &World| {
                act(
                    &w.view,
                    &mut Reader::new(&book),
                    &[],
                    "force3",
                    LIMIT_Q,
                    None,
                    |x, _| w.outcome(x),
                )
            };
            let a = replay(&w);
            w.paid.clear();
            w.before.clear();
            w.held.clear();
            assert_eq!(a, replay(&w));
        }
    }
    #[test]
    fn twin_observations_are_identical() {
        let n = native(23);
        for seed in 1..16 {
            let a = world(seed, New, true, 0, &n);
            let b = world(seed, New, true, 1, &n);
            assert_eq!(a.view.graphs, b.view.graphs);
            assert_eq!(a.view.offers, b.view.offers);
            assert!(a.held.iter().any(|&x| a.outcome(x)[3] != b.outcome(x)[3]));
        }
    }
    #[test]
    fn even_a_mismatching_explanation_can_win() {
        let v = demo();
        let mut b = Book::default();
        let y = [1; 4];
        let goal = observation([0; 4], y);
        for _ in 0..40 {
            b.use_rule.push(Point {
                context: 0,
                action: goal,
                pay: 12,
            });
            b.use_rule.push(Point {
                context: 0,
                action: observation(y, y),
                pay: 1,
            });
        }
        let run = act(&v, &mut Reader::new(&b), &[], "random3", 1, None, |_, _| y);
        assert_eq!(run.graph, Some(v.graphs[1]));
        assert_ne!(trace(&v.t, &run.graph.unwrap(), v.offers[0]), y);
    }
    #[test]
    fn no_split_gate_on_single_candidate() {
        let mut v = demo();
        v.graphs.truncate(1);
        let mut b = Book::default();
        b.ask.push(Point {
            context: 0,
            action: 0,
            pay: 7,
        });
        let r = act(
            &v,
            &mut Reader::new(&b),
            &[],
            "live",
            LIMIT_Q,
            None,
            |_, g| g,
        );
        assert_eq!(r.steps.len(), LIMIT_Q);
    }
    #[test]
    fn can_stop_with_disagreement() {
        let v = demo();
        let mut b = Book::default();
        b.ask.push(Point {
            context: 0,
            action: 0,
            pay: 3,
        });
        b.stop.push(Point {
            context: 0,
            action: 0,
            pay: 7,
        });
        let r = act(
            &v,
            &mut Reader::new(&b),
            &[],
            "live",
            LIMIT_Q,
            None,
            |_, _| panic!(),
        );
        assert!(r.steps.is_empty());
    }
    #[test]
    fn credits_follow_only_selected_actions() {
        let v = demo();
        let mut b = Book::default();
        let r = act(&v, &mut Reader::new(&b), &[], "random3", 2, None, |_, g| g);
        log_outcome(&mut b, &v.t, &r, 9, 6, Signal::Separate);
        assert_eq!(b.stop[0].pay, 3);
        assert_eq!(b.ask.iter().map(|p| p.pay).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(b.use_rule.iter().map(|p| p.pay).collect::<Vec<_>>(), [9, 9]);
        assert_eq!(b.age, 1);
    }
    #[test]
    fn no_fallback_after_empty_passive_stage() {
        let mut v = demo();
        v.graphs.clear();
        let r = act(
            &v,
            &mut Reader::new(&Book::default()),
            &[],
            "force3",
            3,
            None,
            |_, _| panic!(),
        );
        assert_eq!(None, r.graph);
    }
}
