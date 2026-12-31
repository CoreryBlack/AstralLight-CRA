//! Widen relation search, then independently verify a bounded shortlist.
//! Local snapshot of the immutable cra_relation.rs graph and masking kernels.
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
        x * x + 2 * y + z,
        (x + y) * z + x,
        x * y + y * y + z,
        (x + z) * y + z,
        x * x + z * z + y,
        x * y + x * z + y,
        (x + y) * z + z,
        x * y + 2 * z + x,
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
fn data(task: usize, split: u64) -> Vec<Sample> {
    let mut d = world(task, split, true);
    for x in 1..=6 {
        for y in 1..=6 {
            for z in 1..=6 {
                if x.max(y).max(z) == 6 {
                    let a = [x, y, z];
                    d.push((a, oracle(task, a)))
                }
            }
        }
    }
    d
}
const ARMS: [&str; 10] = [
    "native384",
    "native1536",
    "wide",
    "blend",
    "exact",
    "random",
    "exact_random",
    "exact_single",
    "quarter",
    "exact384",
];
#[derive(Serialize, Deserialize)]
struct Round {
    m: usize,
    task: usize,
    split: u64,
    lists: Vec<Vec<Graph>>,
}
// All lanes share only the set of already evaluated graphs. No extra feedback
// for duplicates. Each lane has a separate elite archive and RNG.
fn pool(arm: &str, native: &Table, precise: &Table, examples: &[Sample], seed: u64) -> Vec<Graph> {
    search(arm, native, precise, examples, seed, &mut BTreeSet::new())
}
fn search(
    arm: &str,
    native: &Table,
    precise: &Table,
    examples: &[Sample],
    seed: u64,
    seen: &mut BTreeSet<Graph>,
) -> Vec<Graph> {
    let count = if arm.ends_with("duo384") {
        2
    } else if arm == "exact_prefix" {
        3
    } else if matches!(arm, "wide" | "blend" | "exact" | "quarter") {
        4
    } else {
        1
    };
    let budget = if arm == "exact_prefix" {
        1152
    } else if arm.ends_with("384") {
        seen.len() + 384
    } else {
        1536
    };
    let mut rng = (0..count)
        .map(|j| SplitMix64::new(seed + j as u64 * 10000019))
        .collect::<Vec<_>>();
    let mut lanes = vec![];
    let tables = (0..count)
        .map(|j| {
            if arm.starts_with("exact")
                || matches!(arm, "blend" | "blend_duo384") && j % 2 == 1
                || arm == "quarter" && j != 0
            {
                precise
            } else {
                native
            }
        })
        .collect::<Vec<_>>();
    for &table in &tables {
        let mut lane = roots()
            .into_iter()
            .map(|g| {
                seen.insert(g);
                rank(table, g, examples)
            })
            .collect::<Vec<_>>();
        lane.sort_unstable();
        lane.truncate(12);
        lanes.push(lane);
    }
    while seen.len() < budget {
        let i = (seen.len() - 27) % count;
        let g = if arm.ends_with("random") {
            compact(random(&mut rng[i]))
        } else {
            diffuse(&lanes[i], &mut rng[i], "diffusion")
        };
        if !seen.insert(g) {
            continue;
        }
        let item = rank(tables[i], g, examples);
        let lane = &mut lanes[i];
        if item < lane[11] {
            lane.push(item);
            lane.sort_unstable();
            lane.truncate(12);
        }
    }
    // Round robin, never compare a native score to an exact score.
    let mut list = vec![];
    for k in 0..12 {
        for lane in &lanes {
            let g = lane[k].3;
            if !list.contains(&g) {
                list.push(g)
            }
        }
    }
    list.truncate(12);
    assert_eq!(list.len(), 12);
    list
}
fn explore(d: &Path) {
    let jobs = [11, 23, 37].map(|m| {
        std::thread::spawn(move || {
            let t = native(m);
            let p = exact();
            let mut out = vec![];
            for task in 0..12 {
                for rep in 0..12 {
                    let split = 5520000 + m as u64 * 10000 + 100 * task as u64 + rep;
                    let a = data(task, split);
                    let lists = ARMS
                        .map(|arm| pool(arm, &t, &p, &a[..12], split + 99000))
                        .to_vec();
                    out.push(Round {
                        m,
                        task,
                        split,
                        lists,
                    });
                }
            }
            out
        })
    });
    save(
        &d.join("lists.json"),
        &jobs
            .into_iter()
            .flat_map(|j| j.join().unwrap())
            .collect::<Vec<_>>(),
    );
}
#[derive(Serialize, Deserialize)]
struct Choice {
    model: usize,
    task: usize,
    split: u64,
    base: Graph,
    choices: BTreeMap<String, (Graph, bool, bool)>,
}
// Check all arithmetic calls of each candidate against a separate executor.
// No solver, target expression, or held-out answer enters this selector.
fn select(list: &[Graph], t: &Table, examples: &[Sample]) -> Option<Graph> {
    list.iter()
        .copied()
        .filter(|g| size(g) > 1 && rank(t, *g, examples).0 == 0)
        .min_by_key(size)
}
fn decide(d: &Path) {
    let rounds: Vec<Round> = load(&d.join("lists.json"));
    let p = exact();
    let mut decisions = vec![];
    let banks = [11, 23, 37].map(native);
    for r in rounds {
        let t = &banks[[11, 23, 37].iter().position(|&m| m == r.m).unwrap()];
        let a = data(r.task, r.split);
        let base = r.lists[0][0];
        let mut choices = BTreeMap::new();
        for (arm, list) in ARMS.iter().zip(&r.lists) {
            let first = &list[..1];
            for (name, items, judge, execute) in [
                ("native", list.as_slice(), t, false),
                ("check", list.as_slice(), &p, false),
                ("execute", list.as_slice(), t, true),
                ("both", list.as_slice(), &p, true),
                ("single", first, &p, true),
                ("extended", list.as_slice(), &p, true),
            ] {
                let g = select(items, judge, &a[..24]);
                choices.insert(
                    format!("{arm}/{name}"),
                    (g.unwrap_or(base), g.is_some(), execute && g.is_some()),
                );
            }
        }
        decisions.push(Choice {
            model: r.m,
            task: r.task,
            split: r.split,
            base,
            choices,
        });
    }
    save(&d.join("chosen.json"), &decisions);
}
#[derive(Serialize, Default)]
struct Stats {
    n: usize,
    passed: usize,
    full: usize,
    precise_full: usize,
    inside: usize,
    outside: usize,
    base: usize,
    won: usize,
    lost: usize,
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
// Three lanes share a prefix. Only first-stage failures receive a fourth lane.
// Each retry has exactly 384 distinct additional proposals and the same seed.
fn retry(d: &Path) {
    let p = exact();
    let mut decisions = vec![];
    for m in [11, 23, 37] {
        let t = native(m);
        for task in 0..20 {
            for rep in 0..12 {
                let split = 6200000 + m as u64 * 10000 + 100 * task as u64 + rep;
                let a = data(task, split);
                let mut seen = BTreeSet::new();
                let first = search("exact_prefix", &t, &p, &a[..12], split + 99000, &mut seen);
                assert_eq!(seen.len(), 1152);
                let approved = select(&first, &p, &a[..24]);
                let base = first[0];
                let mut choices = BTreeMap::new();
                choices.insert(
                    "prefix/extended".to_string(),
                    (
                        approved.unwrap_or(base),
                        approved.is_some(),
                        approved.is_some(),
                    ),
                );
                for arm in ["native384", "exact384", "exact_duo384", "blend_duo384"] {
                    let g = approved.or_else(|| {
                        let mut cache = seen.clone();
                        let extra = search(arm, &t, &p, &a[..12], split + 880000, &mut cache);
                        assert_eq!(cache.len(), 1536);
                        select(&extra, &p, &a[..24])
                    });
                    choices.insert(
                        format!("{arm}/extended"),
                        (g.unwrap_or(base), g.is_some(), g.is_some()),
                    );
                }
                decisions.push(Choice {
                    model: m,
                    task,
                    split,
                    base,
                    choices,
                });
            }
        }
    }
    save(&d.join("chosen.json"), &decisions);
}
fn score(d: &Path) {
    let decisions: Vec<Choice> = load(&d.join("chosen.json"));
    let p = exact();
    let banks = [11, 23, 37].map(native);
    let mut stats = BTreeMap::<String, Stats>::new();
    let mut wins = Vec::new();
    for c in &decisions {
        let mut solved = BTreeSet::new();
        let t = &banks[[11, 23, 37].iter().position(|&m| m == c.model).unwrap()];
        let a = data(c.task, c.split);
        for (name, &(g, pass, execute)) in &c.choices {
            let mut inside = 0;
            let mut outside = 0;
            let mut won = 0;
            let mut lost = 0;
            let mut base = 0;
            for (i, &(x, y)) in a[24..].iter().enumerate() {
                let old = run(t, &c.base, x) == y;
                let hit = if execute && name.ends_with("/extended") {
                    extended(&g, x) == y
                } else {
                    run(if execute { &p } else { t }, &g, x) == y
                };
                base += old as usize;
                won += usize::from(hit && !old);
                lost += usize::from(!hit && old);
                if i < 101 {
                    inside += hit as usize
                } else {
                    outside += hit as usize
                }
            }
            if pass && inside + outside == 192 {
                solved.insert(name.clone());
            }
            for key in [
                name.clone(),
                format!("{}/{name}", c.model),
                format!("task{}/{name}", c.task),
                format!("group{}/{name}", c.task >= 12),
            ] {
                let s = stats.entry(key).or_default();
                s.n += 1;
                s.passed += pass as usize;
                s.full += usize::from(pass && inside + outside == 192);
                s.precise_full += usize::from(pass && rank(&p, g, &a[24..]).0 == 0);
                s.inside += inside;
                s.outside += outside;
                s.base += base;
                s.won += won;
                s.lost += lost;
            }
        }
        wins.push(solved);
    }
    save(&d.join("wins.json"), &wins);
    save(&d.join("score.json"), &stats);
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let d = Path::new(&a[2]);
    match a[1].as_str() {
        "explore" => explore(d),
        "decide" => decide(d),
        "score" => score(d),
        "retry" => retry(d),
        _ => panic!("explore|decide|score DIR"),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scope() {
        for id in 0..20 {
            let a = data(id, 5520000);
            assert_eq!(a.len(), 216);
            assert_eq!(a.iter().map(|p| p.0).collect::<BTreeSet<_>>().len(), 216);
            assert!(a.iter().all(|p| (0..100).contains(&p.1)));
        }
    }
    #[test]
    fn boundary() {
        let g = [3, 0, 0, 2, 0, 1, 0, 4, 4, 0, 5, 2];
        assert_eq!(extended(&g, [6, 6, 6]), 78);
        assert_eq!(run(&exact(), &g, [6, 6, 6]), -1);
        assert_eq!(extended(&g, [5, 5, 5]), run(&exact(), &g, [5, 5, 5]));
    }
    #[test]
    fn no_target_in_graph() {
        let t = exact();
        let ex = data(0, 11);
        let list = pool("blend", &t, &t, &ex[..12], 42);
        assert_eq!(list.iter().collect::<BTreeSet<_>>().len(), 12);
        assert!(select(&list, &t, &[([1, 1, 1], -5)]).is_none());
    }
}
