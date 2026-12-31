//! Read-only V4 inference and executable relation search. No optimizer.
use cra_general::{lm::TokenBatch, rng::SplitMix64, train::Trainer, Tensor};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};
const D: usize = 64;
type Table = Vec<i16>;
fn save(path: &Path, v: &impl Serialize) {
    serde_json::to_writer(fs::File::create_new(path).unwrap(), v).unwrap()
}
fn load<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
// Match primary_four/internal/shared/residual.rs trace(q,0), first (uncorrected) answer.
fn capture(src: &str) -> Table {
    let t = Trainer::load_checkpoint(src).unwrap();
    let mut table = vec![];
    for op in 0..3 {
        for a in 0..D {
            let mut ids = vec![];
            let mut data = vec![0.; D * 42];
            for b in 0..D {
                ids.extend([0, 1, 10 + op as i64]);
                let v = &mut data[b * 42..];
                v[0] = a as f64 / 20.;
                v[15] = b as f64 / 10.;
                v[38 + op] = 1.;
            }
            let tokens = TokenBatch::from_i64(vec![D, 3], ids, None).unwrap();
            let out = t
                .model()
                .forward_continuous_low_memory(
                    &tokens,
                    &Tensor::from_vec(vec![D, 3, 14], data).unwrap(),
                )
                .unwrap();
            for v in out.logits().data().chunks_exact(42) {
                let y = ((v[38] - v[39]) * 10.).round();
                table.push(if (0.0..=99.).contains(&y) {
                    y as i16
                } else {
                    -1
                });
            }
        }
    }
    assert_eq!(table.len(), 3 * D * D);
    table
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    match a[1].as_str() {
        "discover" | "stress" => discover(Path::new(&a[2]), a[1] == "stress"),
        "replay" => replay(Path::new(&a[2])),
        "capture" => save(Path::new(&a[3]), &capture(&a[2])),
        _ => panic!(),
    }
}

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
fn size(g: &Graph) -> usize {
    4 - g.chunks_exact(3).take(3).take_while(|p| p[0] == 3).count()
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
fn run(t: &[i16], g: &Graph, x: X) -> i16 {
    let mut v = [-1; 7];
    v[..3].copy_from_slice(&x);
    for (i, p) in g.chunks_exact(3).enumerate() {
        if p[0] == 3 {
            continue;
        }
        let (a, b) = (v[p[1] as usize], v[p[2] as usize]);
        if !(0..D as i16).contains(&a) || !(0..D as i16).contains(&b) {
            return -1;
        }
        v[i + 3] = t[p[0] as usize * D * D + a as usize * D + b as usize];
    }
    v[6]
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
fn rank(t: &[i16], g: Graph, examples: &[Sample]) -> Ranked {
    let mut miss = 0;
    let mut loss = 0;
    for &(x, y) in examples {
        let p = run(t, &g, x);
        miss += usize::from(p != y);
        loss += if p < 0 { 100 } else { p.abs_diff(y) as usize };
    }
    (miss, loss, size(&g), g)
}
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

fn input(i: u8) -> Graph {
    let mut g = [3; 12];
    g[10] = i;
    g
}
// Compose two graph outputs while sharing common subexpressions.
fn join(a: Graph, b: Graph, op: u8) -> Option<Graph> {
    let mut nodes = Vec::new();
    let mut roots = [0; 2];
    for (r, g) in [a, b].iter().enumerate() {
        if g[9] == 3 {
            roots[r] = g[10];
            continue;
        }
        let mut map = [0, 1, 2, 0, 0, 0, 0];
        for (i, p) in g.chunks_exact(3).enumerate() {
            if p[0] == 3 {
                continue;
            }
            let node = [p[0], map[p[1] as usize], map[p[2] as usize]];
            let id = nodes.iter().position(|v| *v == node).unwrap_or_else(|| {
                nodes.push(node);
                nodes.len() - 1
            });
            map[i + 3] = (3 + id) as u8;
        }
        roots[r] = map[6];
    }
    if nodes.len() > 3 {
        return None;
    }
    nodes.push([op, roots[0], roots[1]]);
    let shift = 4 - nodes.len();
    let mut g = [0; 12];
    for (i, node) in nodes.iter().enumerate() {
        let k = (shift + i) * 3;
        g[k] = node[0];
        for d in 1..3 {
            g[k + d] = node[d] + if node[d] >= 3 { shift as u8 } else { 0 };
        }
    }
    Some(compact(g))
}
const METHODS: [&str; 6] = [
    "random",
    "local",
    "best_first",
    "compose",
    "mixture",
    "diffusion",
];
const BUDGET: usize = 384;
fn search(t: &[i16], examples: &[Sample], mode: &str, seed: u64) -> (Graph, Graph, usize) {
    use std::collections::BTreeSet;
    let mut r = SplitMix64::new(seed);
    let mut seen = BTreeSet::new();
    let mut queue = BTreeSet::new();
    for g in roots() {
        seen.insert(g);
        queue.insert(rank(t, g, examples));
    }
    let first = queue.first().unwrap().3;
    let mut elite = queue.iter().take(12).copied().collect::<Vec<_>>();
    let mut pending = Vec::new();
    let mut at = 27;
    while seen.len() < BUDGET {
        let g = match mode {
            "random" => compact(random(&mut r)),
            "local" | "diffusion" | "mixture" => diffuse(&elite, &mut r, mode),
            "compose" => {
                if pending.is_empty() {
                    let mut pool = (0..3).map(input).collect::<Vec<_>>();
                    pool.extend(queue.iter().take(24).map(|e| e.3));
                    pool.extend(roots());
                    'pairs: for sum in 0..pool.len() * 2 - 1 {
                        for i in 0..=sum {
                            if i >= pool.len() || sum - i >= pool.len() {
                                continue;
                            }
                            for op in 0..3 {
                                if let Some(h) = join(pool[i], pool[sum - i], op) {
                                    if !seen.contains(&h) && !pending.contains(&h) {
                                        pending.push(h);
                                    }
                                    if pending.len() >= 24 {
                                        break 'pairs;
                                    }
                                }
                            }
                        }
                    }
                    pending.reverse();
                }
                pending.pop().unwrap()
            }
            "best_first" => {
                while pending.is_empty() {
                    let parent = queue.pop_first().unwrap().3;
                    let mut z = parent;
                    for i in 0..4 {
                        if z[i * 3] == 3 {
                            z[i * 3] = 0;
                        }
                    }
                    // Deterministic frontier: single field changes, then insertion of
                    // one node on each active input edge (all legal binary assignments).
                    let start = 4 - size(&parent);
                    for i in 3 * start..12 {
                        for x in 0..arity(i) {
                            let mut h = z;
                            h[i] = x;
                            pending.push(compact(h));
                        }
                    }
                    if start > 0 {
                        let k = 3 * (start - 1);
                        for a in 0..3 {
                            for b in 0..arity(k + 1) {
                                for c in 0..arity(k + 2) {
                                    for i in 3 * start..12 {
                                        if i % 3 != 0 {
                                            let mut h = z;
                                            h[k..k + 3].copy_from_slice(&[a, b, c]);
                                            h[i] = (start + 2) as u8;
                                            pending.push(compact(h));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    pending.reverse();
                }
                pending.pop().unwrap()
            }
            _ => panic!(),
        };
        if !seen.insert(g) {
            continue;
        }
        let e = rank(t, g, examples);
        if mode == "best_first" || mode == "compose" {
            queue.insert(e);
        }
        if e < elite[0] {
            at = seen.len();
        }
        if e < elite[11] {
            elite.push(e);
            elite.sort_unstable();
            elite.truncate(12);
        }
    }
    (first, elite[0].3, at)
}

// Environment only. No reference expression is supplied to search.
fn oracle(id: usize, [x, y, z]: X) -> i16 {
    [
        x + y + z,
        2 * x + y,
        3 * x + y,
        2 * (x + y),
        x * y + z,
        (x + y) * z,
        x * y + y * z + z,
        x * x + y * y,
        x * y + z * z,
        x * x + x * y,
        2 * x * y + z,
        x * y + y * z + x,
    ][id]
}
fn world(id: usize, seed: u64, stress: bool) -> Vec<Sample> {
    let mut within = vec![];
    let mut outside = vec![];
    for x in 1..=5 {
        for y in 1..=5 {
            for z in 1..=5 {
                let a = [x, y, z];
                let e = (a, oracle(id, a));
                if x.max(y).max(z) <= 4 {
                    within.push(e)
                } else {
                    outside.push(e)
                }
            }
        }
    }
    let mut r = SplitMix64::new(seed);
    for j in 1..within.len() {
        within.swap(j, draw(&mut r, j + 1))
    }
    {
        for j in 1..outside.len() {
            outside.swap(j, draw(&mut r, j + 1))
        }
        if stress {
            for i in 0..6 {
                std::mem::swap(&mut within[18 + i], &mut outside[i]);
            }
        }
    }
    within.extend(outside);
    within
}
#[derive(Serialize, Deserialize)]
struct Record {
    stress: bool,
    model: usize,
    task: usize,
    split: u64,
    method: String,
    first: Graph,
    best: Graph,
    at: usize,
    fit: usize,
    validation: usize,
    keep: Option<Graph>,
}
fn table(root: &Path, m: usize) -> Table {
    if m == 0 {
        exact()
    } else {
        load(&root.join(format!("{m}.json")))
    }
}
fn discover(root: &Path, stress: bool) {
    let mut jobs = vec![];
    for model in [0, 11, 23, 37] {
        let t = table(root, model);
        jobs.push(std::thread::spawn(move || {
            let mut records = vec![];
            for task in 0..12 {
                for rep in 0..12 {
                    let split = 5440000 + task as u64 * 100 + rep;
                    let data = world(task, split, stress);
                    for method in METHODS {
                        let (first, best, at) = search(&t, &data[..12], method, split + 99_000);
                        let fit = 12 - rank(&t, best, &data[..12]).0;
                        let validation = 12 - rank(&t, best, &data[12..24]).0;
                        let keep =
                            (fit == 12 && validation == 12 && size(&best) > 1).then_some(best);
                        records.push(Record {
                            stress,
                            model,
                            task,
                            split,
                            method: method.into(),
                            first,
                            best,
                            at,
                            fit,
                            validation,
                            keep,
                        });
                    }
                }
            }
            records
        }));
    }
    let records = jobs
        .into_iter()
        .flat_map(|j| j.join().unwrap())
        .collect::<Vec<_>>();
    save(&root.join("memory.json"), &records);
}
#[derive(Default, Serialize)]
struct Stats {
    n: usize,
    fit: usize,
    keep: usize,
    full: usize,
    inside: usize,
    outside: usize,
    base: usize,
    best: usize,
    retained: usize,
    old_right: usize,
    lost: usize,
    gained: usize,
    exact_replay: usize,
    common_lost: usize,
    common_gained: usize,
    common_full: usize,
    common_right: usize,
}
fn replay(root: &Path) {
    let items: Vec<Record> = load(&root.join("memory.json"));
    let mut stats = std::collections::BTreeMap::<String, Stats>::new();
    let exact = exact();
    for model in [0, 11, 23, 37] {
        let t = table(root, model);
        for e in items.iter().filter(|e| e.model == model) {
            let data = world(e.task, e.split, e.stress);
            let held = &data[24..];
            let g = e.keep.unwrap_or(e.first);
            let is_full = e.keep.is_some() && rank(&t, g, held).0 == 0;
            let keys = [
                format!("{model}/{}", e.method),
                format!(
                    "{}/{}",
                    if model == 0 { "ideal" } else { "native" },
                    e.method
                ),
                format!(
                    "{}-task{}/{}",
                    if model == 0 { "ideal" } else { "native" },
                    e.task,
                    e.method
                ),
            ];
            for name in keys {
                let s = stats.entry(name).or_default();
                s.n += 1;
                s.fit += usize::from(e.fit == 12);
                s.keep += usize::from(e.keep.is_some());
                s.full += usize::from(is_full);
                s.exact_replay += usize::from(e.keep.is_some() && rank(&exact, g, &data).0 == 0);
                let mut complete = true;
                for (index, &(x, y)) in held.iter().enumerate() {
                    let old = run(&t, &e.first, x) == y;
                    let new = run(&t, &g, x) == y;
                    s.base += old as usize;
                    s.best += usize::from(run(&t, &e.best, x) == y);
                    s.retained += new as usize;
                    if e.keep.is_some() {
                        if !(40..46).contains(&index) {
                            s.common_right += old as usize;
                            s.common_lost += usize::from(old && !new);
                            s.common_gained += usize::from(!old && new);
                            complete &= new;
                        }
                        s.old_right += old as usize;
                        s.lost += usize::from(old && !new);
                        s.gained += usize::from(!old && new);
                        if x.iter().max().unwrap() <= &4 {
                            s.inside += new as usize
                        } else {
                            s.outside += new as usize
                        }
                    }
                }
                s.common_full += usize::from(e.keep.is_some() && complete);
            }
        }
    }
    save(&root.join("score.json"), &stats);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shares_and_prunes() {
        let a = join(input(0), input(1), 0).unwrap();
        let h = join(a, a, 0).unwrap();
        assert_eq!(size(&a), 1);
        assert_eq!(size(&h), 2);
        assert_eq!(run(&exact(), &h, [2, 3, 4]), 10);
        let mut z = h;
        z[10] = 0;
        z[11] = 1;
        assert_eq!(compact(z), a);
    }
    #[test]
    fn splits() {
        use std::collections::BTreeSet;
        for task in 0..12 {
            let a = world(task, 5440000, false);
            let b = world(task, 5440000, true);
            for d in [&a, &b] {
                assert_eq!(d.iter().map(|q| q.0).collect::<BTreeSet<_>>().len(), 125);
            }
            assert_eq!(a[..18], b[..18]);
            assert_eq!(a[24..64], b[24..64]);
            assert_eq!(a[70..], b[70..]);
        }
    }
    #[test]
    fn valid_rewiring() {
        let t = exact();
        let d = world(0, 1, false);
        let elite = roots()
            .iter()
            .take(12)
            .map(|&g| rank(&t, g, &d[..12]))
            .collect::<Vec<_>>();
        let mut r = SplitMix64::new(4321);
        for mode in ["mixture", "local", "diffusion"] {
            for _ in 0..1000 {
                let g = diffuse(&elite, &mut r, mode);
                assert_eq!(compact(g), g);
                assert!((1..=4).contains(&size(&g)));
            }
        }
    }
}
