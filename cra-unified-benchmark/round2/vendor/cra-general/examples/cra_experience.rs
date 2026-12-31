//! Matched diagnostic, not a change to the frozen solver.
//! Graph representation, activation semantics and diffusion kernel are snapshots
//! of the hash-pinned cra_converge example. A different protocol starts below.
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
type Sample = (X, i16);
fn arity(i: usize) -> u8 {
    if i % 3 == 0 {
        3
    } else {
        3 + (i / 3) as u8
    }
}
// Compact reachable units towards the output. Unused prefix slots get a sentinel
// op=3 (zero is a valid op). Preserve shared references and operand order.
fn compact(g: Graph) -> Graph {
    let mut used = [false; 7];
    used[6] = true;
    for i in (0..4).rev() {
        if used[i + 3] {
            for d in [1, 2] {
                let k = g[3 * i + d] as usize;
                assert!(k < i + 3);
                used[k] = true;
            }
        }
    }
    let mut map = [0, 1, 2, 0, 0, 0, 0];
    let mut j = 7 - used[3..].iter().filter(|&&z| z).count();
    let mut out = [3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0];
    for i in 0..4 {
        if used[i + 3] {
            map[i + 3] = j as u8;
            let k = 3 * (j - 3);
            out[k] = g[3 * i];
            assert!(out[k] < 3);
            for d in [1, 2] {
                out[k + d] = map[g[3 * i + d] as usize];
            }
            j += 1;
        }
    }
    out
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
fn draw(r: &mut SplitMix64, n: usize) -> usize {
    (r.next_u64() % n as u64) as usize
}
fn random(r: &mut SplitMix64) -> Graph {
    std::array::from_fn(|i| draw(r, arity(i) as usize) as u8)
}
fn roots() -> Vec<Graph> {
    (0..27)
        .map(|n| {
            let mut g = [0; 12];
            g[9] = n / 9;
            g[10] = n / 3 % 3;
            g[11] = n % 3;
            compact(g)
        })
        .collect()
}
type Ranked = (usize, usize, usize, Graph);
fn fill(g: Graph, r: &mut SplitMix64) -> Graph {
    let mut z = random(r);
    for i in 0..4 {
        if g[i * 3] != 3 {
            z[i * 3..i * 3 + 3].copy_from_slice(&g[i * 3..i * 3 + 3])
        }
    }
    z
}
// Absorbing-mask diffusion on wiring variables. A smoothed product kernel
// around each retained graph defines an analytic posterior. Reveal in random order.
fn diffuse(elite: &[Ranked], r: &mut SplitMix64, mode: &str) -> Graph {
    let guided = mode != "local";
    let base = elite[draw(r, elite.len())].3;
    let mut g = fill(base, r);
    let mut idx: [usize; 12] = std::array::from_fn(|i| i);
    for j in 0..12 {
        idx.swap(j, j + draw(r, 12 - j))
    }
    let n = 1 + draw(r, 12);
    let mut weights = [1.; 12];
    let update = |w: &mut [f64; 12], i: usize, x: u8| {
        for (k, e) in elite.iter().enumerate() {
            let u = 1. / arity(i) as f64;
            w[k] *= if e.3[3 * (i / 3)] == 3 {
                u
            } else {
                0.35 * u + 0.65 * f64::from(e.3[i] == x)
            };
        }
    };
    if guided {
        for &i in &idx[n..] {
            update(&mut weights, i, g[i]);
        }
    }
    let mut donor = None;
    for &i in &idx[..n] {
        let mut x = draw(r, arity(i) as usize) as u8;
        if guided {
            let mut v = r.unit() * weights[..elite.len()].iter().sum::<f64>();
            let k = donor.unwrap_or_else(|| {
                (0..elite.len())
                    .find(|&j| {
                        v -= weights[j];
                        v <= 0.
                    })
                    .unwrap_or(elite.len() - 1)
            });
            if mode == "mixture" {
                donor = Some(k);
            }
            if elite[k].3[3 * (i / 3)] != 3 && r.unit() < 0.65 {
                x = elite[k].3[i];
            }
            update(&mut weights, i, x);
        }
        g[i] = x;
    }
    compact(g)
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
// Only executed after the candidate has been chosen. Same nonnegative arithmetic,
// but intermediate values no longer index the 64x64 frozen lookup table.
fn extended(g: &Graph, x: X) -> i16 {
    let mut v = [0i64; 7];
    v[..3].copy_from_slice(&x.map(i64::from));
    for (i, node) in g.chunks_exact(3).enumerate() {
        let a = v[node[1] as usize];
        let b = v[node[2] as usize];
        let r = match node[0] {
            0 => a.checked_add(b),
            1 => a.checked_sub(b),
            2 => a.checked_mul(b),
            3 => continue,
            _ => unreachable!(),
        };
        let Some(y) = r.filter(|&y| y >= 0) else {
            return -1;
        };
        v[i + 3] = y;
    }
    if v[6] < 100 {
        v[6] as i16
    } else {
        -1
    }
}

// ----- frozen benchmark / environment -----
const PERM: [[u8; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];
fn size(g: &Graph) -> usize {
    g.chunks_exact(3).filter(|n| n[0] != 3).count()
}
fn shuffle<T>(a: &mut [T], seed: u64) {
    let mut r = SplitMix64::new(seed);
    for i in 1..a.len() {
        a.swap(i, draw(&mut r, i + 1));
    }
}
fn rename(mut g: Graph, p: [u8; 3]) -> Graph {
    for n in g.chunks_exact_mut(3) {
        if n[0] != 3 {
            for j in &mut n[1..] {
                if *j < 3 {
                    *j = p[*j as usize];
                }
            }
        }
    }
    g
}
// Two legal intermediate values from different branches or alternative solutions.
// The search sees at most one column on four inputs, never this function or a target ID.
fn teacher(id: usize, x: X, p: [u8; 3]) -> [i16; 3] {
    let [a, b, c] = p.map(|j| x[j as usize]);
    match id {
        0 => [a * a + c * c + b, a * a, c * c],
        1 => [a * b + a * c, a * b, b + c],
        2 => [a * b + c * c, a * b, c * c],
        3 => [(a + b) * c + a, a + b, a * c],
        4 => [a * a + 2 * b + c, a * a, b + b],
        5 => [a * b + b * c + b, a * b, a + c],
        6 => [a * b + 2 * c + a, a * b, c + c],
        7 => [a * a + a * c + c, a * a, a + c],
        _ => unreachable!(),
    }
}
fn grid(n: i16) -> Vec<X> {
    let mut v = vec![];
    for a in 1..=n {
        for b in 1..=n {
            for c in 1..=n {
                v.push([a, b, c]);
            }
        }
    }
    v
}
fn trials(id: usize, p: [u8; 3], seed: u64, matched: u8) -> Vec<X> {
    let mut inside = grid(4);
    shuffle(&mut inside, seed);
    let mut edge: Vec<_> = grid(5).into_iter().filter(|x| x.contains(&5)).collect();
    shuffle(&mut edge, seed + 1);
    for j in 0..6 {
        std::mem::swap(&mut inside[22 + j], &mut edge[j]);
    }
    inside.extend(edge);
    if matched > 0 {
        assert_eq!(id, 0);
        inside.sort_by_key(|x| x[p[0] as usize] != x[p[2] as usize]);
        for i in 0..12 {
            inside.swap(16 + i, 32 + i);
        }
        if matched == 2 {
            inside.swap(10, 44);
            inside.swap(11, 45);
        }
    }
    inside.extend(grid(6).into_iter().filter(|x| x.contains(&6)));
    inside
}
#[derive(Deserialize)]
struct Old {
    model: usize,
    task: usize,
    choices: BTreeMap<String, (Graph, bool, bool)>,
}
const OLD: &str = "experiments/verification/cra-d-converge/paired/chosen.json";
fn memories(model: usize, seed: u64) -> Vec<Graph> {
    let mut by_task = BTreeMap::<usize, Vec<Graph>>::new();
    let old: Vec<Old> = load(Path::new(OLD));
    for r in old {
        if r.model != model || matches!(r.task, 5 | 6 | 8 | 11) {
            continue;
        }
        let (g, pass, _) = r.choices["wide/extended"];
        if pass {
            by_task.entry(r.task).or_default().push(g);
        }
    }
    let mut r = SplitMix64::new(seed);
    let mut graphs: Vec<_> = by_task.values().map(|v| v[draw(&mut r, v.len())]).collect();
    assert_eq!(graphs.len(), 8);
    shuffle(&mut graphs, seed + 2);
    graphs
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
// No partial credit for matching a different arbitrary node on each example.
fn grade(t: &Table, g: Graph, ex: &[Sample], hint: Option<[i16; 4]>) -> Ranked {
    let (mut miss, mut loss) = (0, 0);
    let mut distance = [0usize; 3];
    for (i, &(x, y)) in ex.iter().enumerate() {
        let v = trace(t, &g, x);
        miss += usize::from(v[3] != y);
        loss += if v[3] < 0 {
            100
        } else {
            v[3].abs_diff(y) as usize
        };
        if let Some(h) = hint {
            if i < 4 {
                for k in 0..3 {
                    distance[k] += usize::from(v[k] != h[i]);
                }
            }
        }
    }
    let penalty = if miss == 0 {
        0
    } else {
        *distance.iter().min().unwrap()
    };
    (miss + penalty, loss, size(&g), g)
}
const METHODS: [&str; 13] = [
    "base", "extra", "peek", "other", "shuffle", "one", "four", "eight", "repeat", "fixed",
    "broken", "combined", "random",
];
fn recall(mode: &str, bank: &[Graph], seed: u64) -> Vec<Graph> {
    let n = match mode {
        "one" => 1,
        "four" => 4,
        "eight" | "repeat" | "fixed" | "broken" | "combined" => 8,
        _ => 0,
    };
    let mut r = SplitMix64::new(seed);
    let mut offered = vec![];
    for j in 0..n {
        let mut g = bank[if mode == "repeat" { 0 } else { j }];
        if mode == "broken" {
            let skip = 4 - size(&g);
            for (i, node) in g.chunks_exact_mut(3).enumerate() {
                if node[0] != 3 {
                    node[1] = ({
                        let v = draw(&mut r, i + 3 - skip);
                        if v < 3 {
                            v
                        } else {
                            v + skip
                        }
                    }) as u8;
                    node[2] = ({
                        let v = draw(&mut r, i + 3 - skip);
                        if v < 3 {
                            v
                        } else {
                            v + skip
                        }
                    }) as u8;
                }
            }
            g = compact(g);
        }
        for p in PERM.iter().take(if mode == "fixed" { 1 } else { 6 }) {
            offered.push(rename(g, *p));
        }
    }
    offered
}
const BUDGET: usize = 384;
fn explore(
    t: &Table,
    ex: &[Sample],
    hint: Option<[i16; 4]>,
    seeds: Vec<Graph>,
    random_only: bool,
    seed: u64,
) -> Vec<Graph> {
    let mut rng = SplitMix64::new(seed);
    let mut seen = BTreeSet::new();
    let mut all = Vec::new();
    let mut lane: Vec<Ranked> = vec![];
    let mut init = roots();
    init.extend(seeds);
    let mut init = init.into_iter();
    while all.len() < BUDGET {
        let g = init.next().unwrap_or_else(|| {
            if random_only {
                compact(random(&mut rng))
            } else {
                diffuse(&lane, &mut rng, "diffusion")
            }
        });
        if !seen.insert(g) {
            continue;
        }
        let x = if all.len() < 128 {
            grade(t, g, &ex[..12], None)
        } else {
            grade(t, g, ex, hint)
        };
        all.push(g);
        if lane.len() < 12 || x < lane[11] {
            lane.push(x);
            lane.sort_unstable();
            lane.truncate(12);
        }
        if all.len() == 128 && (hint.is_some() || ex.len() > 12) {
            lane = all.iter().map(|&g| grade(t, g, ex, hint)).collect();
            lane.sort_unstable();
            lane.truncate(12);
        }
    }
    all
}
#[derive(Serialize, Deserialize)]
struct Decision {
    m: usize,
    id: usize,
    p: [u8; 3],
    seed: u64,
    ideal: bool,
    mode: String,
    matched: u8,
    top: Graph,
    list: Vec<Graph>,
    pick: Option<Graph>,
}
fn choose(
    t: &Table,
    exact: &Table,
    graphs: &[Graph],
    ex: &[Sample],
    verify: &[Sample],
) -> (Graph, Vec<Graph>, Option<Graph>) {
    // Withdraw the intermediate cue before final ranking. Expanded and factored solutions are both valid.
    let mut sorted = graphs
        .iter()
        .map(|&g| grade(t, g, ex, None))
        .collect::<Vec<_>>();
    sorted.sort_unstable();
    let list = sorted[..12].iter().map(|e| e.3).collect::<Vec<_>>();
    let pick = list
        .iter()
        .copied()
        .filter(|g| size(g) > 1 && grade(exact, *g, verify, None).0 == 0)
        .min_by_key(size);
    (list[0], list, pick)
}
fn generate(d: &Path, wave: u64) {
    use std::io::Write;
    let jobs = [11, 23, 37].map(|m| {
        let folder = d.to_path_buf();
        std::thread::spawn(move || {
            let mut file = std::io::BufWriter::new(
                fs::File::create_new(folder.join(format!("{m}.graphs"))).unwrap(),
            );
            let mut records = vec![];
            let ideal_table = exact();
            let native_table = native(m);
            let banks: Vec<_> = (0..12)
                .map(|i| memories(m, 7200000 + wave * 100000 + m as u64 * 100 + i))
                .collect();
            for id in 0..8 {
                for rep in 0..12 {
                    let seed = 7300000 + wave * 100000 + m as u64 * 1000 + id as u64 * 20 + rep;
                    let p = PERM[rep as usize % 6];
                    for matched in [0, 1, 2] {
                        if matched > 0 && id != 0 {
                            continue;
                        }
                        let inputs = trials(id, p, seed, matched);
                        let labels = inputs[..28]
                            .iter()
                            .map(|&x| teacher(id, x, p))
                            .collect::<Vec<_>>();
                        let demos: Vec<_> = inputs
                            .iter()
                            .zip(&labels)
                            .map(|(&x, y)| (x, y[0]))
                            .collect();
                        let verify = demos[..12]
                            .iter()
                            .chain(&demos[16..28])
                            .copied()
                            .collect::<Vec<_>>();
                        for ideal in [false, true] {
                            let t = if ideal { &ideal_table } else { &native_table };
                            for mode in METHODS {
                                if matched > 0 && !matches!(mode, "base" | "peek" | "eight") {
                                    continue;
                                }
                                let n = if mode == "extra" { 16 } else { 12 };
                                let hint = match mode {
                                    "peek" | "combined" => {
                                        Some(std::array::from_fn(|i| labels[i][1]))
                                    }
                                    "other" => Some(std::array::from_fn(|i| labels[i][2])),
                                    "shuffle" => {
                                        Some(std::array::from_fn(|i| labels[(i + 1) % 4][1]))
                                    }
                                    _ => None,
                                };
                                let seeds = recall(mode, &banks[rep as usize], seed + 15);
                                let graphs = explore(
                                    t,
                                    &demos[..n],
                                    hint,
                                    seeds,
                                    mode == "random",
                                    seed + 37,
                                );
                                let (top, list, pick) =
                                    choose(t, &ideal_table, &graphs, &demos[..n], &verify);
                                records.push(Decision {
                                    m,
                                    id,
                                    p,
                                    seed,
                                    ideal,
                                    mode: mode.into(),
                                    matched,
                                    top,
                                    list,
                                    pick,
                                });
                                for g in graphs {
                                    file.write_all(&g).unwrap();
                                }
                            }
                        }
                    }
                }
            }
            file.flush().unwrap();
            save(&folder.join(format!("{m}.json")), &records);
        })
    });
    for j in jobs {
        j.join().unwrap();
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let d = Path::new(&args[2]);
    match args[1].as_str() {
        "score" => score(d),
        "audit" => audit(d, args[3].parse().unwrap()),
        "cross" => cross(d),
        "generate" => generate(d, args[3].parse().unwrap()),
        _ => panic!(),
    }
}
#[derive(Default, Serialize)]
struct Total {
    n: usize,
    ever: usize,
    early: usize,
    listed: usize,
    top: usize,
    accepted: usize,
    full: usize,
    native_full: usize,
    short: usize,
    distinct: usize,
    right: usize,
    wrong: usize,
    won: usize,
    lost: usize,
}
fn score(d: &Path) {
    let mut counts = BTreeMap::<String, Total>::new();
    let mut outcomes = vec![];
    let grid = grid(6);
    for m in [11, 23, 37] {
        let t = native(m);
        let rows: Vec<Decision> = load(&d.join(format!("{m}.json")));
        let graphs = fs::read(d.join(format!("{m}.graphs"))).unwrap();
        assert_eq!(graphs.len(), rows.len() * BUDGET * 12);
        for (r, chunk) in rows.iter().zip(graphs.chunks_exact(BUDGET * 12)) {
            let data = trials(r.id, r.p, r.seed, r.matched);
            let y = data
                .iter()
                .map(|&x| teacher(r.id, x, r.p)[0])
                .collect::<Vec<_>>();
            let ok = |g: &Graph| data.iter().zip(&y).all(|(&x, &a)| extended(g, x) == a);
            let first = chunk
                .chunks_exact(12)
                .position(|g| ok(g.try_into().unwrap()));
            let listed = r.list.iter().any(ok);
            let top = ok(&r.top);
            let full = r.pick.as_ref().is_some_and(ok);
            let native_full = r.pick.is_some_and(|g| {
                data[28..]
                    .iter()
                    .zip(&y[28..])
                    .all(|(&x, &a)| trace(&t, &g, x)[3] == a)
            });
            let distinct = r
                .list
                .iter()
                .map(|g| grid.iter().map(|&x| extended(g, x)).collect::<Vec<_>>())
                .collect::<BTreeSet<_>>()
                .len();
            let family = if r.ideal { "exact" } else { "native" };
            let label = match r.matched {
                0 => "all",
                1 => "tied",
                _ => "contrast",
            };
            let base = format!("{family}/{label}/{}", r.mode);
            for key in [
                base.clone(),
                format!("{base}/id{}", r.id),
                format!("{base}/m{m}"),
            ] {
                let s = counts.entry(key).or_default();
                s.n += 1;
                s.ever += first.is_some() as usize;
                s.early += first.is_some_and(|i| i < 128) as usize;
                s.listed += listed as usize;
                s.top += top as usize;
                s.accepted += r.pick.is_some() as usize;
                s.full += full as usize;
                s.native_full += native_full as usize;
                s.short += usize::from(full && size(&r.pick.unwrap()) == 2);
                s.distinct += distinct;
                if let Some(g) = r.pick {
                    for (&x, &a) in data[28..].iter().zip(&y[28..]) {
                        let right = extended(&g, x) == a;
                        let old = trace(&t, &r.top, x)[3] == a;
                        s.right += right as usize;
                        s.wrong += (!right) as usize;
                        s.won += usize::from(right && !old);
                        s.lost += usize::from(!right && old);
                    }
                }
            }
            outcomes.push(serde_json::json!({"id":r.id,"seed":r.seed,"label":base,"full":full,"first":first,"listed":listed,"top":top,"pick":r.pick}));
        }
    }
    save(&d.join("stats.json"), &counts);
    save(&d.join("outcomes.json"), &outcomes);
}

// A separate representational probe, not fed into the discovery benchmark.
// Equal field indices must stay bound in 'rename'. 'roles' explicitly allows
// independent leaf bindings but keeps the two historical operators and wiring.
fn ports(g: Graph, split: bool) -> Vec<Graph> {
    if !split {
        return PERM.iter().map(|&p| rename(g, p)).collect();
    }
    let leaves = (6..12)
        .filter(|i| i % 3 != 0 && g[*i] < 3)
        .collect::<Vec<_>>();
    assert_eq!(leaves.len(), 3);
    (0..27)
        .map(|mut n| {
            let mut h = g;
            for &j in &leaves {
                h[j] = n % 3;
                n /= 3;
            }
            h
        })
        .collect()
}
fn set_eval(g: &Graph, x: X) -> i16 {
    let mut v = [0; 7];
    v[..3].copy_from_slice(&x);
    for i in 2..4 {
        let k = 3 * i;
        let (a, b) = (v[g[k + 1] as usize], v[g[k + 2] as usize]);
        v[i + 3] = match g[k] {
            0 => a | b,
            2 => a & b,
            _ => unreachable!(),
        };
    }
    v[6]
}
fn flip(mut g: Graph) -> Graph {
    for j in [6, 9] {
        g[j] = 2 - g[j]
    }
    g
}
fn cross(d: &Path) {
    let records: Vec<Old> = load(Path::new(OLD));
    let mut scores = BTreeMap::<String, [usize; 4]>::new();
    for (i, r) in records.iter().filter(|r| r.task == 9).enumerate() {
        let (g, pass, _) = r.choices["wide/extended"];
        assert!(pass && size(&g) == 2);
        assert!(grid(6)
            .iter()
            .all(|&x| extended(&g, x) == x[0] * x[0] + x[0] * x[1]));
        let p = PERM[i % 6];
        for domain in ["number", "sets"] {
            let mut inputs = if domain == "sets" {
                grid(8)
                    .into_iter()
                    .map(|x| x.map(|k| k - 1))
                    .collect::<Vec<_>>()
            } else {
                grid(6)
            };
            shuffle(&mut inputs, 8300000 + i as u64);
            let eval = if domain == "sets" { set_eval } else { extended };
            for foil in [false, true] {
                let target = |x: X| {
                    let [a, b, c] = p.map(|j| x[j as usize]);
                    match (domain, foil) {
                        ("number", false) => a * b + a * c,
                        ("number", true) => a * b + c * c,
                        (_, false) => (a & b) | (a & c),
                        (_, true) => (a & b) | c,
                    }
                };
                let samples = inputs[..12]
                    .iter()
                    .map(|&x| (x, target(x)))
                    .collect::<Vec<_>>();
                for mode in ["rename", "roles", "reverse", "random27", "all108"] {
                    let mut candidates = match mode {
                        "rename" => ports(g, false),
                        "roles" => ports(g, true),
                        "reverse" => ports(flip(g), true),
                        _ => {
                            let mut v = vec![];
                            for a in [0, 2] {
                                for b in [0, 2] {
                                    let mut h = g;
                                    h[6] = a;
                                    h[9] = b;
                                    v.extend(ports(h, true));
                                }
                            }
                            v
                        }
                    };
                    shuffle(&mut candidates, 8400000 + i as u64);
                    if mode == "random27" {
                        candidates.truncate(27)
                    }
                    let accepted = candidates
                        .iter()
                        .find(|h| samples.iter().all(|&(x, y)| eval(h, x) == y));
                    let hit = accepted
                        .is_some_and(|h| inputs[12..].iter().all(|&x| eval(h, x) == target(x)));
                    let s = scores.entry(format!("{domain}/{foil}/{mode}")).or_default();
                    s[0] += 1;
                    s[1] += candidates.len();
                    s[2] += accepted.is_some() as usize;
                    s[3] += hit as usize;
                }
            }
        }
    }
    save(&d.join("cross.json"), &scores);
}
// Check that no archive proposal after slot permutation solves any complete
// new function. Besides output success, audit first appearance and survival.
fn audit(d: &Path, wave: u64) {
    let grid = grid(6);
    let mut surfaces = BTreeSet::new();
    for id in 0..8 {
        for p in PERM {
            surfaces.insert(
                grid.iter()
                    .map(|&x| teacher(id, x, p)[0])
                    .collect::<Vec<_>>(),
            );
        }
    }
    let mut aliases = 0;
    for m in [11, 23, 37] {
        let mut offered = BTreeSet::new();
        for i in 0..12 {
            let bank = memories(m, 7200000 + wave * 100000 + m as u64 * 100 + i);
            offered.extend(recall("eight", &bank, 0));
        }
        for g in offered {
            aliases += usize::from(
                surfaces.contains(&grid.iter().map(|&x| extended(&g, x)).collect::<Vec<_>>()),
            );
        }
    }
    println!("wave {wave}: {aliases} ready-made solutions from history");
    assert_eq!(aliases, 0);
    let mut correct = 0;
    let mut total = 0;
    for m in [11, 23, 37] {
        let rows: Vec<Decision> = load(&d.join(format!("{m}.json")));
        let t = native(m);
        let mut n = BTreeMap::<(String, usize), [usize; 4]>::new();
        for r in rows
            .iter()
            .filter(|r| !r.ideal && r.matched == 0 && r.mode == "combined")
        {
            if let Some(g) = r.pick {
                let mut ok = true;
                for x in trials(r.id, r.p, r.seed, 0).into_iter().skip(28) {
                    let good = trace(&t, &g, x)[3] == teacher(r.id, x, r.p)[0];
                    ok &= good;
                    correct += good as usize;
                    total += 1;
                    let s = n.entry((r.mode.clone(), r.id)).or_default();
                    let a = usize::from(x.contains(&6)) * 2;
                    s[a] += good as usize;
                    s[a + 1] += 1;
                }
                assert!(!ok || extended(&g, [1, 1, 1]) >= 0);
            }
        }
        println!(
            "model {m}, accepted combined graphs on native executor (hits,total by range): {n:?}"
        );
    }
    println!("native held-out hits {correct}/{total}");
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disjoint_and_balanced() {
        for p in PERM {
            for id in 0..8 {
                for level in 0..=if id == 0 { 2 } else { 0 } {
                    let a = trials(id, p, 42, level);
                    assert_eq!(a.len(), 216);
                    assert_eq!(a.iter().collect::<BTreeSet<_>>().len(), 216);
                    assert!(a.iter().all(|&x| teacher(id, x, p)[0] < 100));
                    if level != 0 {
                        assert_eq!(
                            a[..12]
                                .iter()
                                .filter(|x| x[p[0] as usize] != x[p[2] as usize])
                                .count(),
                            if level == 1 { 0 } else { 2 }
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn identities() {
        let a = [3, 0, 0, 3, 0, 0, 0, 0, 1, 2, 5, 0];
        for p in PERM {
            for x in grid(4) {
                assert_eq!(
                    extended(&rename(a, p), x),
                    extended(&a, p.map(|j| x[j as usize]))
                );
            }
        }
        assert!(ports(a, false)
            .iter()
            .all(|g| grid(3)
                .iter()
                .any(|&[x, y, z]| extended(g, [x, y, z]) != x * y + x * z)));
    }
    #[test]
    fn prior_is_withdrawn() {
        let t = exact();
        let a = [3, 0, 0, 3, 0, 0, 0, 0, 1, 2, 5, 0];
        let samples = [([2, 3, 4], 10); 4];
        assert_eq!(
            grade(&t, a, &samples, None),
            grade(&t, a, &samples, Some([90; 4]))
        );
    }
    #[test]
    fn no_peek_before_128() {
        let t = exact();
        let ex = grid(3)
            .into_iter()
            .map(|x| (x, teacher(0, x, PERM[0])[0]))
            .collect::<Vec<_>>();
        let a = explore(&t, &ex[..12], None, vec![], false, 33);
        let b = explore(&t, &ex[..12], Some([1; 4]), vec![], false, 33);
        assert_eq!(&a[..128], &b[..128]);
        assert_eq!(a.iter().collect::<BTreeSet<_>>().len(), BUDGET);
    }
}
