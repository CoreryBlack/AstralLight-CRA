//! Counterfactuals after complete agreement. No optimizer or repair.
//! Frozen scene generator, trace executor and wire formats from cra_growth.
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
    load(&Path::new(SOURCE).join(format!("{m}.json")))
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

// A scene is an unordered bag of three records. Columns are scrambled per
// lesson. All three columns use the same alphabet. Only the environment knows
// which field is persistent, and which carries the operand.
type Scene = [X; 3];
#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq)]
struct Read {
    by: usize,
    value: usize,
}
fn read(r: Read, mut scene: Scene) -> X {
    if r.by < 3 {
        scene.sort_by_key(|o| o[r.by]);
    } else if r.by == 4 {
        scene.sort_by_key(|o| o[r.value]);
    }
    scene.map(|o| o[r.value])
}
#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq)]
struct Plan {
    read: Read,
    g: Graph,
}
fn invoke(t: &Table, p: Plan, s: Scene) -> [i16; 4] {
    trace(t, &p.g, read(p.read, s))
}
#[derive(Serialize, Deserialize, Clone)]
struct Public {
    examples: Vec<(Scene, i16)>,
    worked: Vec<Scene>,
}
#[derive(Serialize, Deserialize, Clone)]
struct Attempt {
    committed: Option<Plan>,
    step: usize,
    plan: Plan,
    proposed: Vec<i16>,
    extra: Observations,
    revealed: Option<Vec<i16>>,
    disagree: bool,
}
#[derive(Serialize, Deserialize, Clone)]
struct Answer {
    plan: Plan,
    steps: Vec<Attempt>,
    candidates: usize,
    distinct: usize,
}
type Observations = Vec<(Scene, i16)>;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Domain {
    Math,
    Set,
    Order,
}
use Domain::*;
fn truth(domain: Domain, k: usize, [a, b, c]: X, source: bool) -> Vec<i16> {
    if source {
        assert_eq!(domain, Math);
        return match k {
            0 => vec![a + b, (a + b) * c],
            1 => vec![a * b, a * b + c],
            2 => vec![a + b, a + b + c],
            3 => vec![a * a, b * b, a * a + b * b],
            4 => vec![a + b, (a + b) * a],
            5 => vec![a * b, a * c, a * b + a * c],
            6 => vec![a * b, a * b + c, a * b + c + b],
            7 => vec![a * a, a * a + b],
            _ => unreachable!(),
        };
    }
    // Every challenge has four reference steps, even if a shorter route exists.
    match domain {
        Math => match k {
            0 => vec![a * a, c * c, a * a + c * c, a * a + c * c + b],
            1 => vec![a * b, b * c, a * b + b * c, a * b + b * c + b],
            2 => vec![a * a, a * c, a * a + a * c, a * a + a * c + c],
            3 => vec![a + b, a + c, (a + b) * (a + c), (a + b) * (a + c) + b],
            4 => vec![a * b, c * c, a * b + c * c, a * b + c * c + a],
            _ => vec![a + b, (a + b) * c, (a + b) * c + a, (a + b) * c + a + b],
        },
        Set => match k {
            0 => vec![a & b, b ^ c, (a & b) | (b ^ c), ((a & b) | (b ^ c)) ^ a],
            1 => vec![a | b, b & c, (a | b) ^ (b & c), ((a | b) ^ (b & c)) & a],
            2 => vec![a ^ b, a | c, (a ^ b) & (a | c), ((a ^ b) & (a | c)) ^ c],
            3 => vec![
                a ^ b,
                (a ^ b) & c,
                ((a ^ b) & c) | a,
                (((a ^ b) & c) | a) ^ b,
            ],
            4 => vec![
                a | b,
                (a | b) ^ c,
                ((a | b) ^ c) & a,
                (((a | b) ^ c) & a) | b,
            ],
            _ => vec![a & b, a & c, (a & b) | (a & c), ((a & b) | (a & c)) ^ b],
        },
        Order => {
            let gap = |x: i16, y: i16| (x - y).abs();
            let (u, v, w, z) = match k {
                0 => {
                    let u = a.min(b);
                    let v = gap(b, c);
                    let w = u.max(v);
                    (u, v, w, gap(w, a))
                }
                1 => {
                    let u = a.max(b);
                    let v = b.min(c);
                    let w = gap(u, v);
                    (u, v, w, w.min(a))
                }
                2 => {
                    let u = gap(a, b);
                    let v = gap(u, c);
                    let w = v.max(b);
                    (u, v, w, gap(w, a))
                }
                3 => {
                    let u = a.max(b);
                    let v = b.max(c);
                    let w = u.min(v);
                    (u, v, w, gap(w, c))
                }
                4 => {
                    let u = a.min(b);
                    let v = gap(u, c);
                    let w = v.max(a);
                    (u, v, w, w.min(b))
                }
                _ => {
                    let u = gap(a, b);
                    let v = gap(a, c);
                    let w = u.min(v);
                    (u, v, w, gap(w, b))
                }
            };
            vec![u, v, w, z]
        }
    }
}
const DEMO: usize = 8;
const WORK: usize = 3;
const EXTRA: usize = 9;
const CHECK: usize = 4;
struct World {
    t: Table,
    public: Public,
    refs: Vec<Vec<i16>>,
    extra: Observations,
    check: Observations,
    held: Observations,
    fields: Read,
    keys: [i16; 3],
}
impl World {
    fn new(native: &Table, seed: u64, domain: Domain, k: usize, source: bool) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut ops = [0, 1, 2];
        shuffle(&mut ops, rng.next_u64());
        let mut t = vec![];
        for op in ops {
            for x in 0i16..64 {
                for y in 0i16..64 {
                    t.push(match domain {
                        Math => native[op * D * D + x as usize * D + y as usize],
                        Set => [x & y, x | y, x ^ y][op],
                        Order => [x.max(y), x.min(y), (x - y).abs()][op],
                    });
                }
            }
        }
        let alphabet: Vec<i16> = if domain == Math {
            (1..=4).collect()
        } else {
            (0..8).collect()
        };
        let mut keys = alphabet.clone();
        shuffle(&mut keys, rng.next_u64());
        let mut cols = [0, 1, 2];
        shuffle(&mut cols, rng.next_u64());
        let fields = Read {
            by: cols[0],
            value: cols[1],
        };
        let mut grid = vec![];
        for &a in &alphabet {
            for &b in &alphabet {
                for &c in &alphabet {
                    grid.push([a, b, c])
                }
            }
        }
        shuffle(&mut grid, rng.next_u64());
        let mut all = vec![];
        let mut refs = vec![vec![]; truth(domain, k, grid[0], source).len()];
        for (i, &x) in grid.iter().enumerate() {
            let mut s = [[0; 3]; 3];
            for j in 0..3 {
                s[j][cols[0]] = keys[j];
                s[j][cols[1]] = x[j];
                s[j][cols[2]] = alphabet[draw(&mut rng, alphabet.len())];
            }
            shuffle(&mut s, rng.next_u64());
            let y = truth(domain, k, x, source);
            if (DEMO..DEMO + WORK).contains(&i) {
                for (h, z) in refs.iter_mut().zip(&y) {
                    h.push(*z)
                }
            }
            all.push((s, *y.last().unwrap()));
        }
        let a = DEMO + WORK;
        let b = a + EXTRA;
        let c = b + CHECK;
        let public = Public {
            examples: all[..DEMO].to_vec(),
            worked: all[DEMO..a].iter().map(|e| e.0).collect(),
        };
        Self {
            t,
            public,
            refs,
            fields,
            keys: [keys[0], keys[1], keys[2]],
            extra: all[a..b].to_vec(),
            check: all[b..c].to_vec(),
            held: all[c..].to_vec(),
        }
    }
}
fn exact() -> Table {
    (0..3 * D * D)
        .map(|i| {
            let (a, b) = ((i / D % D) as i16, (i % D) as i16);
            let y = [a + b, a - b, a * b][i / (D * D)];
            if (0..100).contains(&y) {
                y
            } else {
                -1
            }
        })
        .collect()
}
#[derive(Serialize, Deserialize)]
struct Event {
    seed: u64,
    k: usize,
    answer: Answer,
    validated: bool,
}
#[derive(Serialize, Deserialize)]
struct Trial {
    domain: Domain,
    id: usize,
    age: usize,
    mode: String,
    answer: Answer,
}

fn probe_seed(m: usize, id: usize, domain: Domain) -> u64 {
    7_000_000_000 + (domain as u64 + 1) * 100_000_000 + m as u64 * 1000 + id as u64
}

const ARCHIVE: &str = "experiments/verification/cra-d-growth/paired-v1";
const LIMIT: usize = 4096;
const K: usize = 16;
const BUDGET: usize = 2;
type Y = [i16; 4];
type Obs = (X, Y);
type End = (X, i16);
fn worked(w: &World, readout: Read) -> Vec<Obs> {
    w.public
        .worked
        .iter()
        .enumerate()
        .map(|(j, &s)| {
            let mut y = [-1; 4];
            for (k, row) in w.refs.iter().enumerate() {
                y[4 - w.refs.len() + k] = row[j];
            }
            (read(readout, s), y)
        })
        .collect()
}
fn ends(obs: &Observations, r: Read) -> Vec<End> {
    obs.iter().map(|&(s, y)| (read(r, s), y)).collect()
}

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
fn performance(t: &Table, v: &[Graph], later: &[End]) -> [usize; 2] {
    let n = v
        .iter()
        .map(|g| {
            later
                .iter()
                .filter(|&&(x, y)| trace(t, g, x)[3] == y)
                .count()
        })
        .sum();
    [n, v.len() * later.len()]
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
// Retrospective indexing, not new model episodes. At each of the original
// eight terminal observations compare the two sets' accuracy on the same four
// archived checks. These checks never enter the candidate set.
fn history(m: usize, t: &Table) -> Vec<Receipt> {
    let events: Vec<Event> = load(&Path::new(ARCHIVE).join(format!("events-{m}.json")));
    assert_eq!(events.len(), 96);
    let mut mem = vec![];
    for (j, e) in events.iter().enumerate() {
        let w = World::new(t, e.seed, Math, e.k, true);
        let r = e.answer.plan.read;
        let obs = worked(&w, r);
        let (_, mut v) = alternatives(&w.t, &obs, w.refs.len(), e.seed, None);
        let check = ends(&w.check, r);
        for pair in ends(&w.public.examples, r) {
            if v.is_empty() {
                break;
            }
            let k = key(&w.t, &v, pair.0);
            let single = key(&w.t, &v[..1], pair.0);
            let before = performance(&w.t, &v, &check);
            retain_end(&w.t, &mut v, pair);
            let after = performance(&w.t, &v, &check);
            mem.push(Receipt {
                key: k,
                single,
                before,
                after,
                age: j + 1,
            });
        }
    }
    mem
}

#[derive(Clone)]
struct Visible {
    t: Table,
    library: Vec<Graph>,
    pool: Vec<X>,
}
struct Task {
    label: String,
    id: usize,
    side: usize,
    view: Visible,
    count: usize,
    strict: usize,
    original: Option<Graph>,
    experience: Vec<Receipt>,
    old_ok: bool,
    proper_read: bool,
    feedback: BTreeMap<X, Y>,
    held: Vec<Obs>,
    ideal: Table,
}
fn vector(v: Vec<i16>) -> Y {
    v.try_into().unwrap()
}
// Construct entire assignments from the local alphabet. A public permission
// mask keeps previously seen and held-out rows unavailable, with no labels.
fn combinations(n: i16, start: i16, open: &BTreeSet<X>, seed: u64) -> Vec<X> {
    let mut pool = vec![];
    for a in start..start + n {
        for b in start..start + n {
            for c in start..start + n {
                if open.contains(&[a, b, c]) {
                    pool.push([a, b, c]);
                }
            }
        }
    }
    shuffle(&mut pool, seed);
    pool
}
fn original_tasks(m: usize, t: &Table) -> Vec<Task> {
    let trials: Vec<Trial> = load(&Path::new(ARCHIVE).join(format!("sealed-{m}.json")));
    let mut out = vec![];
    for r in trials
        .into_iter()
        .filter(|r| r.mode == "line-all" && r.age == 96)
    {
        let seed = probe_seed(m, r.id, r.domain);
        let w = World::new(t, seed, r.domain, r.id % 6, false);
        let z = r.answer.steps[3].committed.unwrap();
        for (i, s) in r.answer.steps.iter().enumerate() {
            assert_eq!(s.revealed.as_ref().unwrap(), &w.refs[i]);
            assert_eq!(
                s.proposed,
                w.public
                    .worked
                    .iter()
                    .map(|&x| invoke(&w.t, s.plan, x)[i])
                    .collect::<Vec<_>>()
            );
        }
        let obs = worked(&w, z.read);
        if !obs.iter().all(|&(x, y)| trace(&w.t, &z.g, x) == y) {
            continue;
        }
        // Wrong readouts have no stable actuator for the numeric variables.
        let proper_read = z.read == w.fields;
        let (count, graphs) = alternatives(&w.t, &obs, 4, seed ^ 332, Some(z.g));
        let known = ends(&w.public.examples, z.read);
        let old_ok = known.iter().all(|&(x, y)| trace(&w.t, &z.g, x)[3] == y);
        let mut experience = vec![];
        // In chronological evaluation index only feedback that was already
        // public. Neither the query outcomes nor blind scores go to history.
        let mut past = graphs.clone();
        for &pair in &known[..4] {
            let single = key(&w.t, &past[..1], pair.0);
            let key = key(&w.t, &past, pair.0);
            let before = performance(&w.t, &past, &known[4..]);
            retain_end(&w.t, &mut past, pair);
            let after = performance(&w.t, &past, &known[4..]);
            experience.push(Receipt {
                single,
                key,
                before,
                after,
                age: 0,
            });
            if past.is_empty() {
                break;
            }
        }
        let mut strict = graphs.clone();
        for pair in known {
            retain_end(&w.t, &mut strict, pair);
        }
        let n = strict.len();
        // No silent backfill: a three-example-only replay is separately labelled.
        let mut order = [0, 1, 2];
        order.sort_by_key(|&i| w.keys[i]);
        let label = |x: X| {
            let mut raw = [0; 3];
            for i in 0..3 {
                raw[order[i]] = x[i];
            }
            vector(truth(r.domain, r.id % 6, raw, false))
        };
        let feedback: BTreeMap<_, _> = w
            .extra
            .iter()
            .chain(&w.check)
            .map(|&(s, y)| {
                let x = read(w.fields, s);
                let tr = label(x);
                assert_eq!(tr[3], y);
                (x, tr)
            })
            .collect();
        let held: Vec<_> = w
            .held
            .iter()
            .map(|&(s, y)| {
                let x = read(w.fields, s);
                let tr = label(x);
                assert_eq!(tr[3], y);
                (x, tr)
            })
            .collect();
        let (size, first) = if r.domain == Math { (4, 1) } else { (8, 0) };
        let pool = combinations(
            size,
            first,
            &feedback.keys().copied().collect(),
            seed ^ 9977,
        );
        let ideal = World::new(&exact(), seed, r.domain, r.id % 6, false).t;
        for (suffix, library) in [("demo", graphs), ("all", strict)] {
            if suffix == "demo" && r.domain != Math {
                continue;
            }
            let label = format!("{:?}-{suffix}", r.domain);
            out.push(Task {
                label,
                id: r.id,
                side: 0,
                view: Visible {
                    t: w.t.clone(),
                    library,
                    pool: pool.clone(),
                },
                count,
                strict: n,
                original: Some(z.g),
                experience: if suffix == "all" {
                    experience.clone()
                } else {
                    vec![]
                },
                old_ok,
                proper_read,
                feedback: feedback.clone(),
                held: held.clone(),
                ideal: ideal.clone(),
            });
        }
    }
    out
}
// New environment only. Each pair has identical public data and action space,
// different hidden dependencies. The actor never receives the swap or target.
fn twins(seed: u64, id: usize) -> [Task; 2] {
    let mut rng = SplitMix64::new(seed);
    let mut ports = [0, 1, 2];
    shuffle(&mut ports, rng.next_u64());
    let mut t = vec![];
    for k in ports {
        for x in 0i16..64 {
            for y in 0i16..64 {
                t.push([(x + y).min(7), (x - y).max(0), (x + y) / 2][k]);
            }
        }
    }
    let mut axes = [0, 1, 2];
    shuffle(&mut axes, rng.next_u64());
    let [u, v, _] = axes;
    let mut grid = vec![];
    for a in 0..8 {
        for b in 0..8 {
            for c in 0..8 {
                grid.push([a, b, c]);
            }
        }
    }
    shuffle(&mut grid, rng.next_u64());
    let known: Vec<X> = grid
        .iter()
        .copied()
        .filter(|x| x[u] == x[v] && x.iter().all(|&z| z < 6))
        .take(11)
        .collect();
    let pool: Vec<X> = grid
        .iter()
        .copied()
        .filter(|x| !known.contains(x) && x.iter().all(|&z| z < 6))
        .collect();
    let held: Vec<X> = grid
        .iter()
        .copied()
        .filter(|x| x.iter().any(|&z| z >= 6))
        .collect();
    let (a, b) = loop {
        let mut a = [0u8; 12];
        for i in 0..4 {
            a[3 * i] = draw(&mut rng, 3) as u8;
            for j in 1..3 {
                a[3 * i + j] = draw(&mut rng, 3 + i) as u8;
            }
        }
        // Exclude unused intermediate nodes and worlds in which a swap
        // cannot ever change the terminal answer on the independent test.
        if !(3..6).all(|k| (0..4).any(|i| a[3 * i + 1..3 * i + 3].contains(&k))) {
            continue;
        }
        let mut b = a;
        for (j, k) in b.iter_mut().enumerate() {
            if j % 3 != 0 {
                if *k == u as u8 {
                    *k = v as u8
                } else if *k == v as u8 {
                    *k = u as u8
                }
            }
        }
        if held
            .iter()
            .any(|&x| trace(&t, &a, x)[3] != trace(&t, &b, x)[3])
        {
            break (a, b);
        }
    };
    assert!(known.iter().all(|&x| trace(&t, &a, x) == trace(&t, &b, x)));
    let worked: Vec<_> = known[..3].iter().map(|&x| (x, trace(&t, &a, x))).collect();
    let (count, mut library) = alternatives(&t, &worked, 4, seed ^ 55, None);
    for &x in &known[3..] {
        retain_end(&t, &mut library, (x, trace(&t, &a, x)[3]))
    }
    let open = combinations(6, 0, &pool.iter().copied().collect(), seed ^ 77);
    [a, b]
        .into_iter()
        .enumerate()
        .map(|(side, g)| Task {
            label: "Twin".into(),
            id,
            side,
            count,
            strict: library.len(),
            original: None,
            old_ok: true,
            proper_read: true,
            experience: vec![],
            view: Visible {
                t: t.clone(),
                library: library.clone(),
                pool: open.clone(),
            },
            feedback: pool.iter().map(|&x| (x, trace(&t, &g, x))).collect(),
            held: held.iter().map(|&x| (x, trace(&t, &g, x))).collect(),
            ideal: t.clone(),
        })
        .collect::<Vec<_>>()
        .try_into()
        .ok()
        .unwrap()
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Submit {
    x: X,
    plan: Graph,
    forecast: Y,
    n: usize,
    value: f64,
}
#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Exchange {
    proposal: Submit,
    observed: Y,
    left: usize,
}
#[derive(Serialize, Deserialize)]
struct Record {
    m: usize,
    label: String,
    id: usize,
    side: usize,
    mode: String,
    old_ok: bool,
    total: usize,
    strict: usize,
    n: usize,
    mem: usize,
    initial: Option<Graph>,
    final_plan: Option<Graph>,
    steps: Vec<Exchange>,
}
const MODES: [&str; 11] = [
    "pass",
    "early",
    "source",
    "recall",
    "shuffle",
    "rank",
    "random",
    "same-cost",
    "split",
    "end-only",
    "single",
];
fn ask(
    view: &Visible,
    mem: &[Receipt],
    mode: &str,
    budget: usize,
    mut reply: impl FnMut(&Submit) -> Y,
) -> (Vec<Exchange>, Option<Graph>) {
    let mut v = view.library.clone();
    let mut pool = view.pool.clone();
    let mut steps = vec![];
    let t = &view.t;
    for _ in 0..budget {
        if v.is_empty() || pool.is_empty() {
            break;
        }
        let mut best = None;
        // A no-op changes no prediction and consumes no feedback. In 'rank',
        // random and the explicit partition control we force the same upper budget.
        let mut high = if matches!(mode, "rank" | "random" | "same-cost" | "split") {
            f64::NEG_INFINITY
        } else {
            0.
        };
        for (i, &x) in pool.iter().enumerate() {
            let score = match mode {
                "random" | "same-cost" => 0.,
                "split" => {
                    let mut counts = BTreeMap::new();
                    for g in &v {
                        *counts.entry(trace(t, g, x)).or_insert(0usize) += 1;
                    }
                    -(counts.values().map(|n| n * n).sum::<usize>() as f64)
                }
                "single" => recall(mem, key(t, &v[..1], x)),
                _ => recall(mem, key(t, &v, x)),
            };
            if score > high {
                best = Some(i);
                high = score;
            }
            if matches!(mode, "random" | "same-cost") {
                break;
            }
        }
        let Some(i) = best else { break };
        let x = pool.remove(i);
        let proposal = Submit {
            x,
            plan: v[0],
            forecast: trace(t, &v[0], x),
            n: v.len(),
            value: high,
        };
        let y = reply(&proposal);
        if mode == "end-only" {
            retain_end(t, &mut v, (x, y[3]))
        } else {
            v.retain(|g| trace(t, g, x) == y);
        }
        steps.push(Exchange {
            proposal,
            observed: y,
            left: v.len(),
        });
    }
    (steps, v.first().copied())
}
fn decks(m: usize) -> (Vec<Receipt>, Vec<Task>) {
    let t = native(m);
    let mem = history(m, &t);
    let mut tasks = original_tasks(m, &t);
    for id in 0..48 {
        tasks.extend(twins(42_019_523 + m as u64 * 10_000 + id as u64, id));
    }
    (mem, tasks)
}
fn record(out: &Path, m: usize) {
    let (source, tasks) = decks(m);
    let mut mem = source.clone();
    let early: Vec<_> = source.iter().filter(|e| e.age <= 12).cloned().collect();
    let mut rows = vec![];
    let mut age = 96;
    for task in tasks {
        assert!(task.proper_read);
        let view = &task.view;
        let mut single = mem.clone();
        for r in &mut single {
            r.key = r.single;
        }
        let mut shuffled = mem.clone();
        let mut keys: Vec<_> = mem.iter().map(|r| r.key).collect();
        shuffle(&mut keys, m as u64 * 8192 + age as u64);
        for (r, key) in shuffled.iter_mut().zip(keys) {
            r.key = key;
        }
        let mut cost = 0;
        for mode in MODES {
            let library = match mode {
                "early" => &early,
                "source" => &source,
                "shuffle" => &shuffled,
                "single" => &single,
                _ => &mem,
            };
            let budget = match mode {
                "pass" => 0,
                "same-cost" => cost,
                _ => BUDGET,
            };
            let (steps, final_plan) = ask(view, library, mode, budget, |s| {
                let mut y = task.feedback[&s.x];
                if mode == "end-only" {
                    y[..3].fill(-1);
                }
                y
            });
            if mode == "recall" {
                cost = steps.len();
            }
            rows.push(Record {
                m,
                label: task.label.clone(),
                id: task.id,
                side: task.side,
                mode: mode.into(),
                old_ok: task.old_ok,
                total: task.count,
                strict: task.strict,
                n: view.library.len(),
                mem: library.len(),
                initial: view.library.first().copied(),
                final_plan,
                steps,
            });
        }
        if !task.experience.is_empty() {
            age += 1;
            for mut e in task.experience {
                e.age = age;
                mem.push(e);
            }
        }
    }
    save(&out.join(format!("memory-{m}.json")), &mem);
    save(&out.join(format!("decisions-{m}.json")), &rows);
    eprintln!(
        "{m}: {} retrospective records, {} after public events, {} decisions",
        source.len(),
        mem.len(),
        rows.len()
    );
}

// Blind auditor only. Functional dependence means that changing that input
// alone changes the specified row somewhere on the held-out grid.
fn dependencies(rows: &[Obs]) -> u16 {
    let mut mask = 0;
    for i in 0..3 {
        let mut first = BTreeMap::new();
        for &(mut x, y) in rows {
            x[i] = -1;
            let other = first.entry(x).or_insert(y);
            for j in 0..4 {
                if other[j] != y[j] {
                    mask |= 1 << (3 * j + i);
                }
            }
        }
    }
    mask
}
#[derive(Serialize)]
struct Grade<'a> {
    label: &'a str,
    m: usize,
    id: usize,
    side: usize,
    mode: &'a str,
    old_ok: bool,
    cap: bool,
    n: usize,
    can_split: bool,
    can_solve: bool,
    asked: usize,
    split: bool,
    refuted: bool,
    terminal_refuted: bool,
    empty: bool,
    dependency: bool,
    all_steps: bool,
    final_ok: bool,
    ideal_final: bool,
    truth_mask: u16,
    mask: Option<u16>,
    hits: usize,
    size: usize,
}
// Exact finite random reference, for auditing after the decisions are sealed.
// A prefix survives two replies iff it belongs to both masks. Original graph
// order never changes, so the least surviving index is the final selection.
struct Null {
    verified: Vec<bool>,
    masks: Vec<Vec<u64>>,
}
impl Null {
    fn new(task: &Task) -> Self {
        let v = &task.view;
        let verified = v
            .library
            .iter()
            .map(|g| task.held.iter().all(|&(x, y)| trace(&v.t, g, x) == y))
            .collect();
        let masks = v
            .pool
            .iter()
            .map(|&x| {
                let mut words = vec![0u64; v.library.len().div_ceil(64)];
                for (i, g) in v.library.iter().enumerate() {
                    if trace(&v.t, g, x) == task.feedback[&x] {
                        words[i / 64] |= 1 << (i % 64);
                    }
                }
                words
            })
            .collect();
        Self { verified, masks }
    }
    fn solves(&self, i: usize, j: usize) -> bool {
        for (k, (&a, &b)) in self.masks[i].iter().zip(&self.masks[j]).enumerate() {
            let z = a & b;
            if z != 0 {
                return self.verified[64 * k + z.trailing_zeros() as usize];
            }
        }
        false
    }
    fn rates(&self, partner: Option<&Self>) -> [f64; 3] {
        let n = self.masks.len();
        let test = |i, j| usize::from(self.solves(i, j) && partner.is_none_or(|p| p.solves(i, j)));
        let baseline = self.verified.first() == Some(&true)
            && partner.is_none_or(|p| p.verified.first() == Some(&true));
        let mut one = 0;
        let mut two = 0;
        for i in 0..n {
            one += test(i, i);
            for j in 0..i {
                two += test(i, j);
            }
        }
        [
            f64::from(baseline),
            one as f64 / n as f64,
            two as f64 / (n * (n - 1) / 2) as f64,
        ]
    }
}
fn null_rates(tasks: &[Task]) -> Vec<([f64; 3], Option<[f64; 3]>)> {
    let mut all = vec![];
    let mut first = None;
    for (i, t) in tasks.iter().enumerate() {
        let current = Null::new(t);
        let paired = if t.side == 1 {
            assert_eq!(tasks[i - 1].view.pool, t.view.pool);
            Some(current.rates(Some(first.as_ref().unwrap())))
        } else {
            None
        };
        all.push((current.rates(None), paired));
        first = Some(current);
    }
    all
}

fn score(out: &Path, m: usize) {
    let records: Vec<Record> = load(&out.join(format!("decisions-{m}.json")));
    let (_, tasks) = decks(m);
    let mut summary = vec![];
    assert_eq!(records.len(), tasks.len() * MODES.len());
    for (task, batch) in tasks.iter().zip(records.chunks_exact(MODES.len())) {
        let t = &task.view.t;
        let lib = &task.view.library;
        let truth_mask = dependencies(&task.held);
        let can_split = lib.iter().skip(1).any(|g| {
            task.view
                .pool
                .iter()
                .any(|&x| trace(t, g, x) != trace(t, &lib[0], x))
        });
        let can_solve = lib
            .iter()
            .any(|g| task.held.iter().all(|&(x, y)| trace(t, g, x) == y));
        for (r, &mode) in batch.iter().zip(&MODES) {
            assert_eq!(
                (r.label.as_str(), r.id, r.side, r.mode.as_str()),
                (task.label.as_str(), task.id, task.side, mode)
            );
            assert_eq!(r.initial, lib.first().copied());
            if r.old_ok && task.original.is_some() {
                assert_eq!(r.initial, task.original);
            }
            let mut v = lib.clone();
            let mut used = BTreeSet::new();
            let (mut split, mut refuted, mut terminal_refuted) = (false, false, false);
            for z in &r.steps {
                let s = &z.proposal;
                let x = s.x;
                assert!(used.insert(x) && task.view.pool.contains(&x));
                assert_eq!(
                    (s.n, s.plan, s.forecast),
                    (v.len(), v[0], trace(t, &v[0], x))
                );
                let y = task.feedback[&x];
                if mode == "end-only" {
                    assert_eq!(z.observed, [-1, -1, -1, y[3]]);
                    retain_end(t, &mut v, (x, y[3]));
                } else {
                    assert_eq!(z.observed, y);
                    v.retain(|g| trace(t, g, x) == y);
                }
                assert_eq!(z.left, v.len());
                split |= !v.is_empty() && v.len() < s.n;
                refuted |= !v.is_empty()
                    && s.forecast != y
                    && (mode != "end-only" || s.forecast[3] != y[3]);
                terminal_refuted |= !v.is_empty() && s.forecast[3] != y[3];
            }
            assert_eq!(r.final_plan, v.first().copied());
            let mut mask = None;
            let mut hits = 0;
            let mut all_steps = false;
            let mut ideal_final = false;
            if let Some(g) = r.final_plan {
                let pred: Vec<_> = task
                    .held
                    .iter()
                    .map(|&(x, _)| (x, trace(t, &g, x)))
                    .collect();
                hits = task
                    .held
                    .iter()
                    .zip(&pred)
                    .filter(|(p, q)| p.1[3] == q.1[3])
                    .count();
                mask = Some(dependencies(&pred));
                all_steps = pred == task.held;
                ideal_final = task
                    .held
                    .iter()
                    .all(|&(x, y)| trace(&task.ideal, &g, x)[3] == y[3]);
            }
            summary.push(Grade {
                label: &r.label,
                m,
                id: r.id,
                side: r.side,
                mode,
                old_ok: r.old_ok,
                cap: r.total > LIMIT,
                n: r.n,
                can_split,
                can_solve,
                asked: r.steps.len(),
                split,
                refuted,
                terminal_refuted,
                empty: r.final_plan.is_none(),
                dependency: mask == Some(truth_mask),
                all_steps,
                final_ok: hits == task.held.len(),
                ideal_final,
                truth_mask,
                mask,
                hits,
                size: task.held.len(),
            });
        }
    }
    save(&out.join(format!("grades-{m}.json")), &summary);
    save(&out.join(format!("random-{m}.json")), &null_rates(&tasks));
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let out = Path::new(&args[2]);
    let m = args[3].parse().unwrap();
    assert!([11, 23, 37].contains(&m));
    match args[1].as_str() {
        "record" => record(out, m),
        "score" => score(out, m),
        _ => panic!("expected record|score <directory> 11|23|37"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn intersection_matches_explicit_two_question_rollouts() {
        let [mut task, _] = twins(913, 0);
        task.view.pool.truncate(6);
        let reference = Null::new(&task);
        for i in 0..6 {
            for j in 0..6 {
                let mut view = task.view.clone();
                view.pool = vec![view.pool[i], view.pool[j]];
                let (_, g) = ask(&view, &[], "random", 2, |s| task.feedback[&s.x]);
                let expected =
                    g.is_some_and(|g| task.held.iter().all(|&(x, y)| trace(&view.t, &g, x) == y));
                assert_eq!(reference.solves(i, j), expected);
            }
        }
    }
    #[test]
    fn branches_reproduce_every_demonstration() {
        let t = exact();
        let g = [0, 0, 1, 2, 3, 2, 0, 4, 0, 0, 5, 1];
        let obs: Vec<_> = [[2, 2, 1], [4, 3, 1], [4, 4, 1]]
            .into_iter()
            .map(|x| (x, trace(&t, &g, x)))
            .collect();
        let (n, v) = alternatives(&t, &obs, 4, 7, Some(g));
        assert!(n > 1);
        assert!(v
            .iter()
            .all(|h| obs.iter().all(|&(x, y)| trace(&t, h, x) == y)));
        assert!(v.iter().any(|h| trace(&t, h, [4, 4, 4])[3] != 40));
    }
    #[test]
    fn no_doubt_rule_on_empty_memory() {
        let [task, _] = twins(511, 0);
        let (q, _) = ask(&task.view, &[], "recall", 2, |_| {
            panic!("empty memory should tie the no-op")
        });
        assert!(q.is_empty());
    }
    #[test]
    fn paired_worlds_share_every_initial_observation() {
        for seed in 0..8 {
            let [a, b] = twins(seed, 0);
            assert_eq!(a.view.t, b.view.t);
            assert_eq!(a.view.library, b.view.library);
            assert_eq!(a.view.pool, b.view.pool);
            assert_eq!(a.feedback.len(), 205);
            assert_eq!(a.held.len(), 296);
            assert!(a.held.iter().all(|(x, _)| !a.feedback.contains_key(x)));
            assert!(a.held.iter().zip(&b.held).any(|(p, q)| p.1[3] != q.1[3]));
            let first = |w: &Task| ask(&w.view, &[], "split", 1, |s| w.feedback[&s.x]).0;
            let qa = first(&a);
            let qb = first(&b);
            assert_eq!(qa.len(), qb.len());
            if !qa.is_empty() {
                assert_eq!(qa[0].proposal, qb[0].proposal);
            }
        }
    }
    #[test]
    fn dependencies_ignore_dead_inputs_and_permuted_rows() {
        let mut rows = vec![];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    rows.push(([a, b, c], [a, a + b, b, c - c]));
                }
            }
        }
        let expected = 1 | (3 << 3) | (2 << 6);
        assert_eq!(dependencies(&rows), expected);
        rows.reverse();
        assert_eq!(dependencies(&rows), expected);
    }
    #[test]
    fn no_matching_observation_never_triggers_fallback() {
        let [a, _] = twins(222, 0);
        let (q, p) = ask(&a.view, &[], "random", 2, |_| [99; 4]);
        assert_eq!(q.len(), 1);
        assert_eq!(p, None);
    }
    #[test]
    fn exact_graph_equivalence_does_not_imply_same_syntax() {
        let t = exact();
        let g = [0, 0, 1, 2, 3, 2, 0, 4, 0, 0, 5, 1];
        let mut h = g;
        h.swap(1, 2);
        assert_ne!(g, h);
        for x in [[2, 3, 1], [3, 3, 4], [2, 1, 3]] {
            assert_eq!(trace(&t, &g, x), trace(&t, &h, x));
        }
    }
}
