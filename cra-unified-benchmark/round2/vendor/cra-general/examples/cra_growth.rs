//! Chronological, frozen CRA-D experiment. Reuse the graph kernel only.
//! No previous bindings, named symbols, cross-domain dictionary or optimizer.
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
fn size(g: &Graph) -> usize {
    g.chunks_exact(3).filter(|n| n[0] != 3).count()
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
fn address(scenes: &[Scene]) -> usize {
    // Estimate persistence of an unambiguous observation across frames.
    (0..3)
        .max_by_key(|&k| {
            let mut freq = [0usize; 8];
            for s in scenes {
                for o in s {
                    if s.iter().filter(|x| x[k] == o[k]).count() == 1 {
                        freq[o[k] as usize] += 1;
                    }
                }
            }
            freq.iter().map(|&n| n * n).sum::<usize>()
        })
        .unwrap()
}
#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq)]
struct Plan {
    read: Read,
    g: Graph,
}
fn invoke(t: &Table, p: Plan, s: Scene) -> [i16; 4] {
    trace(t, &p.g, read(p.read, s))
}

// Each fragment is the equality partition of opaque tokens in an observed
// stretch of activity, including produced tokens. No operation or object names
// are retained. Outputs referenced outside the stretch are opaque as well.
fn pattern(g: &Graph, start: usize, len: usize) -> u64 {
    let mut names = [0u64; 10];
    let mut next = 1;
    let mut code = 0;
    for i in start..start + len {
        let k = i * 3;
        for id in [g[k] + 7, g[k + 1], g[k + 2], (i + 3) as u8] {
            let slot = &mut names[id as usize];
            if *slot == 0 {
                *slot = next;
                next += 1;
            }
            code = code << 4 | *slot;
        }
    }
    code
}
fn fragments(g: &Graph) -> Vec<u64> {
    let n = size(g);
    let mut f = vec![];
    for len in 1..=n {
        for i in 4 - n..=4 - len {
            f.push(pattern(g, i, len));
        }
    }
    f
}
#[derive(Default, Serialize, Deserialize, Clone)]
struct Life {
    age: usize,
    accepted: Vec<Graph>,
    frequencies: BTreeMap<u64, usize>,
}
impl Life {
    fn observe(&mut self, graph: Option<Graph>) {
        self.age += 1;
        if let Some(g) = graph {
            for f in fragments(&g).into_iter().collect::<BTreeSet<_>>() {
                *self.frequencies.entry(f).or_default() += 1;
            }
            self.accepted.push(g);
        }
    }
    fn affinity(&self, g: &Graph, whole: bool) -> usize {
        let n = size(g);
        let support = |x| self.frequencies.get(&x).copied().unwrap_or(0);
        if whole {
            return support(pattern(g, 4 - n, n));
        }
        let mut score = 0;
        let mut norm = 0;
        for len in 1..=n {
            for i in 4 - n..=4 - len {
                score += len * len * support(pattern(g, i, len));
                norm += len * len;
            }
        }
        score * 100 / norm
    }
    fn disrupted(&self, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut other = Life::default();
        for g in &self.accepted {
            let mut h = *g;
            let offset = 4 - size(g);
            loop {
                for i in offset..4 {
                    for j in 1..3 {
                        let id = draw(&mut rng, i + 3 - offset);
                        h[3 * i + j] = if id < 3 { id } else { id + offset } as u8;
                    }
                }
                if size(&compact(h)) == size(g) {
                    break;
                }
            }
            other.observe(Some(compact(h)));
        }
        other
    }
}
const BUDGET: usize = 384;
fn seed_pool(seed: u64) -> Vec<Graph> {
    let mut rng = SplitMix64::new(seed);
    let mut set = BTreeSet::new();
    let mut v = vec![];
    while v.len() < 1024 {
        let g = compact(random(&mut rng));
        if size(&g) > 1 && set.insert(g) {
            v.push(g)
        }
    }
    v
}
fn start(life: &Life, pool: &[Graph], whole: bool) -> Vec<Graph> {
    let mut v = roots();
    // Tournaments are local to the new problem; memory never proposes a
    // substitution for an old variable, and never calls a source operation.
    for group in pool.chunks_exact(8) {
        let best = group
            .iter()
            .rev()
            .max_by_key(|g| life.affinity(g, whole))
            .unwrap();
        v.push(*best);
    }
    v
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
fn evaluate(
    t: &Table,
    p: Plan,
    known: &Observations,
    work: &[Scene],
    hints: &[(usize, Vec<i16>)],
) -> Ranked {
    let mut wrong = 0;
    let mut loss = 0;
    for &(s, y) in known {
        let z = invoke(t, p, s)[3];
        wrong += usize::from(z != y);
        loss += if z < 0 { 100 } else { z.abs_diff(y) as usize };
    }
    let mut penalty = 0;
    if wrong > 0 && !hints.is_empty() {
        let mut v = [[0; 4]; 3];
        for (i, &s) in work.iter().enumerate() {
            v[i] = invoke(t, p, s)
        }
        // A valid substep may occur at a different position. Match consistently
        // across demonstrations. Do not overwrite a predicted intermediate.
        for (_, ys) in hints {
            penalty += (0..3)
                .map(|k| {
                    ys.iter()
                        .enumerate()
                        .filter(|(i, y)| v[*i][k] != **y)
                        .count()
                })
                .min()
                .unwrap();
        }
    }
    (wrong + penalty, loss, size(&p.g), p.g)
}
fn rank_all(
    t: &Table,
    by: usize,
    candidates: &[Graph],
    known: &Observations,
    work: &[Scene],
    hints: &[(usize, Vec<i16>)],
) -> Vec<(Ranked, usize)> {
    let mut scores = vec![];
    for &g in candidates {
        let best = (0..3)
            .filter(|&v| v != by)
            .map(|value| {
                let p = Plan {
                    g,
                    read: Read { by, value },
                };
                (evaluate(t, p, known, work, hints), value)
            })
            .min()
            .unwrap();
        scores.push(best);
    }
    scores.sort_unstable();
    scores
}
fn predict(rows: &[(Ranked, usize)], idx: usize, by: usize) -> Plan {
    let (rank, value) = rows[idx];
    Plan {
        read: Read { by, value },
        g: rank.3,
    }
}
fn extend(
    t: &Table,
    by: usize,
    v: &mut Vec<Graph>,
    known: &Observations,
    work: &[Scene],
    hints: &[(usize, Vec<i16>)],
    rng: &mut SplitMix64,
    limit: usize,
) -> Vec<(Ranked, usize)> {
    let rows = rank_all(t, by, v, known, work, hints);
    let mut lane: Vec<_> = rows[..12].iter().map(|e| e.0).collect();
    let mut seen = v.iter().copied().collect::<BTreeSet<_>>();
    while v.len() < limit {
        let g = diffuse(&lane, rng, "diffusion");
        if !seen.insert(g) {
            continue;
        }
        v.push(g);
        let item = rank_all(t, by, &[g], known, work, hints)[0].0;
        if item < lane[11] {
            lane.push(item);
            lane.sort_unstable();
            lane.truncate(12);
        }
    }
    rank_all(t, by, v, known, work, hints)
}

// Reference schedules are public, the contents are private. No answer can
// arrive until an actual proposal (including any missing steps) is recorded.
fn proposal(t: &Table, p: Plan, scenes: &[Scene], step: usize, depth: usize) -> Vec<i16> {
    let n = size(&p.g);
    scenes
        .iter()
        .map(|&s| {
            let v = invoke(t, p, s);
            if step == depth {
                v[3]
            } else if step < n {
                v[4 - n + step - 1]
            } else {
                -1
            }
        })
        .collect()
}
struct Reply {
    values: Vec<i16>,
    extra: Observations,
}
fn solve(
    t: &Table,
    public: &Public,
    depth: usize,
    life: &Life,
    mode: &str,
    seed: u64,
    mut reveal: impl FnMut(&Attempt) -> Reply,
) -> Answer {
    let scenes: Vec<_> = public.examples.iter().map(|x| x.0).collect();
    let by = if mode == "rows" {
        3
    } else if mode == "sort" {
        4
    } else {
        address(&scenes)
    };
    let mut known = public.examples.clone();
    let mut rng = SplitMix64::new(seed);
    let mut v = start(life, &seed_pool(seed ^ 70891), mode == "whole");
    let mut hints = vec![];
    let mut steps = vec![];
    let mut mismatch = false;
    for step in 1..=depth {
        let rows = extend(
            t,
            by,
            &mut v,
            &known,
            &public.worked,
            &hints,
            &mut rng,
            160 + (step - 1) * 48,
        );
        let make = |p| proposal(t, p, &public.worked, step, depth);
        // Ask about an executable attempt, not a placeholder for a missing unit.
        let mut viable = (0..rows.len())
            .map(|i| predict(&rows, i, by))
            .filter(|&p| !make(p).contains(&-1));
        let plan = viable.next().expect("no executable step");
        let proposed = make(plan);
        let disagree = viable.take(3).any(|p| make(p) != proposed);
        let ask = if step == depth {
            mode != "blind"
        } else {
            match mode {
                "first" => step == 1,
                "two" => step <= 2,
                "walk" | "shift" | "extra" => true,
                "unsure" => disagree || mismatch,
                _ => false,
            }
        };
        let attempt = Attempt {
            committed: None,
            step,
            plan,
            proposed,
            extra: vec![],
            revealed: None,
            disagree,
        };
        steps.push(attempt);
        if ask {
            let a = steps.last_mut().unwrap();
            let reply = reveal(a);
            if !reply.extra.is_empty() {
                assert!(reply.values.is_empty() && step < depth);
                a.extra = reply.extra;
                known.extend(a.extra.iter().copied());
            } else {
                mismatch = a.proposed != reply.values;
                if step == depth {
                    known.extend(
                        public
                            .worked
                            .iter()
                            .copied()
                            .zip(reply.values.iter().copied()),
                    );
                } else {
                    hints.push((step, reply.values.clone()));
                }
                a.revealed = Some(reply.values);
            }
        }
    }
    // Do not break ties with the intermediate reference. Execute the selected
    // graph from scratch on future inputs, never feeding it teacher values.
    extend(
        t,
        by,
        &mut v,
        &known,
        &public.worked,
        &hints,
        &mut rng,
        BUDGET,
    );
    let rows = rank_all(t, by, &v, &known, &[], &[]);
    Answer {
        plan: predict(&rows, 0, by),
        steps,
        candidates: v.len(),
        distinct: v.iter().collect::<BTreeSet<_>>().len(),
    }
}

// A four-line scratchpad, with a separate, paired feedback experiment.
// Each line is an expression over the three observations and OWN earlier
// lines. The teacher returns numbers only, never instructions or new inputs.
fn notebook(
    t: &Table,
    public: &Public,
    life: &Life,
    mode: &str,
    seed: u64,
    mut reveal: impl FnMut(&Attempt) -> Reply,
) -> Answer {
    let by = address(&public.examples.iter().map(|e| e.0).collect::<Vec<_>>());
    let mut rng = SplitMix64::new(seed);
    let mut known = public.examples.clone();
    let mut v = start(life, &seed_pool(seed ^ 70891), false);
    // One temporary continuation per legal next line (27+48+75+108).
    // Proposals can collapse to the same graph after dead-code elimination.
    v.truncate(BUDGET - 258);
    let mut prefix: Option<Plan> = None;
    let mut steps = vec![];
    let mut mismatch = false;
    for i in 0..4 {
        let mut choices = vec![];
        for op in 0..3u8 {
            for l in 0..3 + i {
                for r in 0..3 + i {
                    let mut g = random(&mut rng);
                    if let Some(p) = prefix.as_ref() {
                        g[..3 * i].copy_from_slice(&p.g[..3 * i]);
                    }
                    g[3 * i..3 * i + 3].copy_from_slice(&[op, l as u8, r as u8]);
                    // Roll out the proposed line on the public examples. Only its prefix is committed.
                    for j in i + 1..4 {
                        g[j * 3 + 1 + draw(&mut rng, 2)] = (j + 2) as u8;
                    }
                    let completed = compact(g);
                    v.push(completed);
                    for value in 0..3 {
                        let read = Read { by, value };
                        if value == by || prefix.is_some_and(|p| p.read != read) {
                            continue;
                        }
                        let p = Plan { g, read };
                        let ys: Vec<_> =
                            public.worked.iter().map(|&s| invoke(t, p, s)[i]).collect();
                        if ys.contains(&-1) {
                            continue;
                        }
                        let rank = evaluate(t, Plan { g: completed, read }, &known, &[], &[]);
                        choices.push((rank, p, ys));
                    }
                }
            }
        }
        choices.sort_by_key(|e| e.0);
        let (_, plan, ref proposed) = choices[0];
        let disagree = choices.iter().skip(1).take(3).any(|e| e.2 != *proposed);
        let ask = i == 3
            || match mode {
                "line-first" => i == 0,
                "line-two" => i < 2,
                "line-ask" => disagree || mismatch,
                "line-all" | "line-extra" | "line-shift" => true,
                _ => false,
            };
        steps.push(Attempt {
            step: i + 1,
            plan,
            proposed: proposed.clone(),
            disagree,
            extra: vec![],
            revealed: None,
            committed: None,
        });
        let a = steps.last_mut().unwrap();
        let mut chosen = plan;
        if ask {
            let reply = reveal(a);
            if !reply.extra.is_empty() {
                a.extra = reply.extra;
                known.extend(a.extra.iter().copied());
            } else {
                let target = reply.values;
                mismatch = target != *proposed;
                // Re-evaluate only this line. Keep the submitted computation if it fits.
                // Even on disagreement, the next input comes from an executable graph.
                if mismatch {
                    chosen = choices
                        .iter()
                        .min_by_key(|(_, _, ys)| {
                            ys.iter().zip(&target).filter(|(x, y)| x != y).count()
                        })
                        .unwrap()
                        .1;
                }
                if i == 3 {
                    known.extend(public.worked.iter().copied().zip(target.iter().copied()));
                }
                a.revealed = Some(target);
            }
        }
        a.committed = Some(chosen);
        prefix = Some(chosen);
    }
    let rows = rank_all(t, by, &v, &known, &[], &[]);
    Answer {
        plan: predict(&rows, 0, by),
        steps,
        candidates: v.len(),
        distinct: v.iter().collect::<BTreeSet<_>>().len(),
    }
}

// Private environment. Order of the following arrays is never a port ID in solve.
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
    inputs: Vec<X>,
    keys: X,
    ops: [usize; 3],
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
            extra: all[a..b].to_vec(),
            check: all[b..c].to_vec(),
            held: all[c..].to_vec(),
            inputs: grid[c..].to_vec(),
            keys: [keys[0], keys[1], keys[2]],
            ops,
        }
    }
    // Scorer-only interventions keep row order and all unrelated fields fixed.
    fn intervene(&self, mut s: Scene, role: usize, val: i16) -> Scene {
        let row = s
            .iter_mut()
            .find(|o| o[self.fields.by] == self.keys[role])
            .unwrap();
        row[self.fields.value] = val;
        s
    }
    fn operands(&self, s: Scene) -> X {
        self.keys
            .map(|key| s.iter().find(|o| o[self.fields.by] == key).unwrap()[self.fields.value])
    }
    fn run(&self, life: &Life, mode: &str, seed: u64) -> Answer {
        let reveal = |a: &Attempt| {
            assert!(a.revealed.is_none() && a.proposed.len() == WORK);
            let j = a.step - 1;
            if mode.ends_with("extra") && a.step < self.refs.len() {
                return Reply {
                    values: vec![],
                    extra: self.extra[j * WORK..(j + 1) * WORK].to_vec(),
                };
            }
            let mut values = self.refs[j].clone();
            if mode.ends_with("shift") && a.step < self.refs.len() {
                values.rotate_left(1);
            }
            Reply {
                values,
                extra: vec![],
            }
        };
        if mode.starts_with("line-") {
            assert_eq!(self.refs.len(), 4);
            notebook(&self.t, &self.public, life, mode, seed, reveal)
        } else {
            solve(
                &self.t,
                &self.public,
                self.refs.len(),
                life,
                mode,
                seed,
                reveal,
            )
        }
    }
    fn hits(&self, p: Plan, obs: &Observations) -> usize {
        obs.iter()
            .filter(|&&(s, y)| invoke(&self.t, p, s)[3] == y)
            .count()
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
const AGES: [usize; 4] = [0, 12, 48, 96];
const INDIVIDUALS: [usize; 3] = [11, 23, 37];
const TRIALS: usize = 72;
const MODES: [&str; 23] = [
    "end",
    "walk",
    "first",
    "two",
    "unsure",
    "extra",
    "shift",
    "blind",
    "whole",
    "disrupt",
    "repeat",
    "rows",
    "sort",
    "coldblind",
    "line-end",
    "line-first",
    "line-two",
    "line-all",
    "line-ask",
    "line-extra",
    "line-shift",
    "cold-line-end",
    "cold-line-all",
];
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

fn grow(out: &Path, m: usize, native: &Table) -> Vec<Life> {
    let mut life = Life::default();
    let mut states = vec![];
    let mut log = vec![];
    let mut rng = SplitMix64::new(m as u64 * 1_000_003);
    let mut kinds = [0, 1, 2, 3, 4, 5, 6, 7];
    for age in AGES {
        while life.age < age {
            if life.age % 8 == 0 {
                shuffle(&mut kinds, rng.next_u64());
            }
            let k = kinds[life.age % 8];
            let seed = rng.next_u64();
            let env = World::new(native, seed, Math, k, true);
            let answer = env.run(&life, "walk", seed ^ 0x278a);
            let validated = env.hits(answer.plan, &env.public.examples) == DEMO
                && env.hits(answer.plan, &env.check) == CHECK
                && env.public.worked.iter().enumerate().all(|(i, &s)| {
                    invoke(&env.t, answer.plan, s)[3] == env.refs.last().unwrap()[i]
                });
            life.observe(validated.then_some(answer.plan.g));
            log.push(Event {
                seed,
                k,
                answer,
                validated,
            });
        }
        let path = out.join(format!("life-{m}-{age}.json"));
        save(&path, &life);
        life = load(&path);
        eprintln!("V4-{m}: age {age}, retained {}", life.accepted.len());
        states.push(life.clone());
    }
    save(&out.join(format!("events-{m}.json")), &log);
    states
}
fn controls(life: &Life, m: usize) -> [Life; 3] {
    let mut whole = Life::default();
    let mut repeat = Life::default();
    for g in &life.accepted {
        let n = size(g);
        *whole.frequencies.entry(pattern(g, 4 - n, n)).or_default() += 1;
        repeat.observe(Some(life.accepted[0]));
    }
    [whole, life.disrupted(m as u64), repeat]
}
fn probe_seed(m: usize, id: usize, domain: Domain) -> u64 {
    7_000_000_000 + (domain as u64 + 1) * 100_000_000 + m as u64 * 1000 + id as u64
}
fn generate(out: &Path, m: usize) {
    let native = native(m);
    let states = grow(out, m, &native);
    let [whole, disrupt, repeat] = controls(states.last().unwrap(), m);
    let mut trials = vec![];
    for domain in [Math, Set, Order] {
        for id in 0..TRIALS {
            let seed = probe_seed(m, id, domain);
            let env = World::new(&native, seed, domain, id % 6, false);
            for state in &states {
                for mode in MODES {
                    if state.age != 96 && !matches!(mode, "end" | "walk") {
                        continue;
                    }
                    let (life, method) = match mode {
                        "whole" => (&whole, mode),
                        "disrupt" => (&disrupt, "end"),
                        "repeat" => (&repeat, "end"),
                        "cold-line-end" => (&states[0], "line-end"),
                        "cold-line-all" => (&states[0], "line-all"),
                        "coldblind" => (&states[0], "blind"),
                        _ => (state, mode),
                    };
                    let answer = env.run(
                        life,
                        method,
                        SplitMix64::new(0xb100_0000 + m as u64 * 1000 + id as u64).next_u64(),
                    );
                    assert_eq!(answer.candidates, BUDGET);
                    trials.push(Trial {
                        domain,
                        id,
                        age: state.age,
                        mode: mode.into(),
                        answer,
                    });
                }
            }
        }
    }
    save(&out.join(format!("sealed-{m}.json")), &trials);
}

// Only the scorer consults held inputs. A recombination witness requires
// two distinct, overlapping two-step patterns that were seen in different
// histories but never together, and an unseen whole pattern.
fn witness(life: &Life, g: &Graph) -> (bool, bool) {
    let n = size(g);
    let is_new = !life.frequencies.contains_key(&pattern(g, 4 - n, n));
    if !is_new || n < 3 {
        return (is_new, false);
    }
    for i in 4 - n..=1 {
        let a = pattern(g, i, 2);
        let b = pattern(g, i + 1, 2);
        if life.frequencies.contains_key(&a)
            && life.frequencies.contains_key(&b)
            && !life.accepted.iter().any(|h| {
                let f = fragments(h);
                f.contains(&a) && f.contains(&b)
            })
        {
            return (true, true);
        }
    }
    (is_new, false)
}
#[derive(Serialize)]
struct ResultRow<'a> {
    m: usize,
    domain: Domain,
    id: usize,
    age: usize,
    mode: &'a str,
    identity: bool,
    value: bool,
    hits: usize,
    n: usize,
    perfect: bool,
    method: bool,
    equal: usize,
    equal_ok: usize,
    changed: usize,
    changed_ok: usize,
    new_shape: bool,
    recombined: bool,
    matched: [usize; 4],
    after: [usize; 4],
    revisions: usize,
    committed_held: bool,
    committed_method: bool,
    pre_method: bool,
    consistent: bool,
    distinct: usize,
    seen: [bool; 4],
    replans: usize,
    same_plan: bool,
    pre_full: bool,
    pre_held: bool,
    first_held: bool,
}
fn score(out: &Path, m: usize) {
    let native = native(m);
    let ideal = exact();
    let life: Life = load(&out.join(format!("life-{m}-96.json")));
    let trials: Vec<Trial> = load(&out.join(format!("sealed-{m}.json")));
    let mut results = vec![];
    let mut counterexamples = BTreeMap::new();
    assert_eq!(trials.len(), 3 * TRIALS * (MODES.len() + 6));
    for batch in trials.chunks_exact(MODES.len() + 6) {
        let f = &batch[0];
        let seed = probe_seed(m, f.id, f.domain);
        let env = World::new(&native, seed, f.domain, f.id % 6, false);
        let clean = World::new(&ideal, seed, f.domain, f.id % 6, false);
        let index: BTreeMap<_, _> = env
            .inputs
            .iter()
            .copied()
            .enumerate()
            .map(|(i, x)| (x, i))
            .collect();
        let mut matched_key = BTreeSet::new();
        for r in batch {
            assert_eq!((r.domain, r.id), (f.domain, f.id));
            assert!(matched_key.insert((r.age, &r.mode)));
            let p = r.answer.plan;
            let (new_shape, recombined) = witness(&life, &p.g);
            let hits = env.hits(p, &env.held);
            let n = env.held.len();
            let mut equal = 0;
            let mut equal_ok = 0;
            let mut changes = vec![];
            for (i, &(s, y)) in env.held.iter().enumerate() {
                let [a, b, c] = env.inputs[i];
                if a == b || a == c || b == c {
                    equal += 1;
                    let ok = invoke(&env.t, p, s)[3] == y;
                    equal_ok += usize::from(ok);
                    // Counterfactual: separate two previously equal objects one at a
                    // time. Require both outcomes, with a different true result per role.
                    for (u, v) in [(0, 1), (0, 2), (1, 2)] {
                        if env.inputs[i][u] != env.inputs[i][v] {
                            continue;
                        }
                        let mut x = env.inputs[i];
                        let mut z = x;
                        let inc = if f.domain == Math {
                            x[u] % 4 + 1
                        } else {
                            (x[u] + 1) % 8
                        };
                        x[u] = inc;
                        z[v] = inc;
                        if let (Some(&j), Some(&k)) = (index.get(&x), index.get(&z)) {
                            let sx = env.intervene(s, u, inc);
                            let yx = env.held[j].1;
                            let sz = env.intervene(s, v, inc);
                            let yz = env.held[k].1;
                            if yx != yz {
                                changes.push(
                                    ok && invoke(&env.t, p, sx)[3] == yx
                                        && invoke(&env.t, p, sz)[3] == yz,
                                )
                            }
                        }
                    }
                }
            }
            let steps = &r.answer.steps;
            let matched = std::array::from_fn(|j| {
                steps[j]
                    .proposed
                    .iter()
                    .zip(&env.refs[j])
                    .filter(|(a, b)| a == b)
                    .count()
            });
            let after = std::array::from_fn(|j| {
                if let Some(p) = steps[j].committed {
                    env.public
                        .worked
                        .iter()
                        .zip(&env.refs[j])
                        .filter(|(s, y)| invoke(&env.t, p, **s)[j] == **y)
                        .count()
                } else {
                    matched[j]
                }
            });
            let revisions = steps
                .iter()
                .filter(|a| a.committed.is_some_and(|p| p != a.plan))
                .count();
            let committed_held = steps[3]
                .committed
                .is_some_and(|p| env.hits(p, &env.held) == n);
            let seen = std::array::from_fn(|j| steps[j].revealed.is_some());
            let replans = steps.windows(2).filter(|w| w[0].plan != w[1].plan).count();
            let last = steps[3].plan;
            let committed_method = steps[3]
                .committed
                .is_some_and(|p| clean.hits(p, &clean.held) == n);
            let consistent = steps[3].committed.is_some() && after == [WORK; 4];
            if r.mode == "line-all" && consistent && !committed_method {
                let q = steps[3].committed.unwrap();
                if q.read == env.fields {
                    let (scene, y) = clean
                        .held
                        .iter()
                        .find(|(s, y)| invoke(&clean.t, q, *s)[3] != *y)
                        .unwrap();
                    let key = format!("{:?}", f.domain);
                    counterexamples.entry(key).or_insert_with(||serde_json::json!({
                "id":r.id,"k":r.id%6,"domain":r.domain,"m":m,
                "ops":env.ops,"keys":env.keys,"ledger":q,
                "worked":env.public.worked.iter().map(|s|env.operands(*s)).collect::<Vec<_>>(),
                "ref":env.refs,"before":steps.iter().map(|a|&a.proposed).collect::<Vec<_>>(),
                "case":env.operands(*scene),"want":y,"got":invoke(&clean.t,q,*scene)
                }));
                }
            }
            results.push(ResultRow {
                distinct: r.answer.distinct,
                committed_method,
                consistent,
                pre_method: clean.hits(last, &clean.held) == n,
                m,
                domain: f.domain,
                id: f.id,
                mode: &r.mode,
                age: r.age,
                identity: p.read.by == env.fields.by,
                value: p.read.value == env.fields.value,
                hits,
                n,
                perfect: hits == n,
                method: clean.hits(p, &clean.held) == n,
                equal,
                equal_ok,
                changed: changes.len(),
                changed_ok: changes.iter().filter(|x| **x).count(),
                new_shape,
                recombined,
                after,
                revisions,
                committed_held,
                matched,
                seen,
                replans,
                same_plan: steps.iter().all(|a| a.plan == last),
                pre_full: matched[3] == WORK,
                pre_held: env.hits(last, &env.held) == n,
                first_held: env.hits(steps[0].plan, &env.held) == n,
            });
        }
    }
    save(&out.join(format!("score-{m}.json")), &results);
    save(
        &out.join(format!("counterexamples-{m}.json")),
        &counterexamples,
    );
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dir = Path::new(&args[2]);
    let m = args[3].parse().unwrap();
    assert!(INDIVIDUALS.contains(&m));
    match args[1].as_str() {
        "generate" => generate(dir, m),
        "score" => score(dir, m),
        _ => panic!("expected generate|score <new-dir> 11|23|37"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn patterns_ignore_names_but_preserve_repeated_roles() {
        let a = [3, 0, 0, 0, 0, 1, 0, 0, 2, 2, 4, 5];
        let b = [3, 0, 0, 1, 2, 0, 1, 2, 1, 0, 4, 5];
        assert_eq!(fragments(&a), fragments(&b));
        let mut c = b;
        c[7] = 0;
        assert_ne!(fragments(&a), fragments(&c));
        c = b;
        c[6] = 2;
        assert_ne!(fragments(&a), fragments(&c));
    }
    #[test]
    fn memory_roundtrip_and_interference() {
        let mut life = Life::default();
        life.observe(None);
        assert!(life.frequencies.is_empty());
        for g in seed_pool(5).into_iter().take(15) {
            life.observe(Some(g));
        }
        let decoded: Life = serde_json::from_slice(&serde_json::to_vec(&life).unwrap()).unwrap();
        let shuffled = life.disrupted(876);
        assert_eq!(life.age, 16);
        assert_eq!(life.frequencies, decoded.frequencies);
        assert_eq!(
            life.accepted.iter().map(size).collect::<Vec<_>>(),
            shuffled.accepted.iter().map(size).collect::<Vec<_>>()
        );
        assert_ne!(life.frequencies, shuffled.frequencies);
    }
    #[test]
    fn split_and_single_field_intervention() {
        let ideal = exact();
        for domain in [Math, Set, Order] {
            for k in 0..6 {
                let env = World::new(&ideal, 379 + k as u64, domain, k, false);
                let all = env
                    .public
                    .examples
                    .iter()
                    .chain(&env.check)
                    .chain(&env.held)
                    .chain(&env.extra)
                    .map(|e| env.operands(e.0))
                    .chain(env.public.worked.iter().map(|s| env.operands(*s)))
                    .collect::<BTreeSet<_>>();
                assert_eq!(all.len(), if domain == Math { 64 } else { 512 });
                let (s, _) = env.held[0];
                let old = env.operands(s);
                let mut new = old;
                new[1] += 1;
                let changed = env.intervene(s, 1, new[1]);
                assert_eq!(env.operands(changed), new);
                assert_eq!(
                    s.iter()
                        .flatten()
                        .zip(changed.iter().flatten())
                        .filter(|(x, y)| x != y)
                        .count(),
                    1
                );
                let mut shuffled = s;
                shuffled.swap(0, 2);
                assert_eq!(read(env.fields, s), read(env.fields, shuffled));
            }
        }
    }
    #[test]
    fn committed_prefix_is_recomputed_not_copied() {
        let w = World::new(&exact(), 74, Set, 3, false);
        let mut seen = vec![];
        let a = notebook(
            &w.t,
            &w.public,
            &Life::default(),
            "line-all",
            43,
            |attempt| {
                assert!(attempt.revealed.is_none());
                assert_eq!(attempt.step, seen.len() + 1);
                seen.push(attempt.proposed.clone());
                Reply {
                    values: vec![99; WORK],
                    extra: vec![],
                }
            },
        );
        assert_eq!(seen.len(), 4);
        for (j, s) in a.steps.iter().enumerate() {
            let p = s.committed.unwrap();
            assert!(s.proposed.iter().all(|z| (0..8).contains(z)));
            if j < 3 {
                let q = a.steps[j + 1].plan;
                assert_eq!(q.read, p.read);
                assert_eq!(&q.g[..3 * (j + 1)], &p.g[..3 * (j + 1)]);
            }
        }
    }
    #[test]
    fn same_prefix_until_first_different_disclosure() {
        let mut w = World::new(&exact(), 97, Order, 4, false);
        let life = Life::default();
        let a = w.run(&life, "line-all", 120);
        let b = w.run(&life, "line-two", 120);
        assert_eq!(a.candidates, BUDGET);
        assert_eq!(
            a.steps
                .iter()
                .map(|s| s.revealed.is_some())
                .collect::<Vec<_>>(),
            vec![true; 4]
        );
        assert!(b.steps[2].revealed.is_none() && b.steps[3].revealed.is_some());
        for j in 0..3 {
            assert_eq!(a.steps[j].plan, b.steps[j].plan);
        }
        w.refs[3] = vec![88; WORK];
        let c = w.run(&life, "line-all", 120);
        assert_eq!(a.steps[3].plan, c.steps[3].plan);
        assert_eq!(a.steps[3].proposed, c.steps[3].proposed);
    }
    #[test]
    fn indistinguishable_examples_cannot_fix_identity() {
        // The observed objects may have different roles despite equal values.
        let f = |a, b, c| truth(Math, 0, [a, b, c], false);
        let swapped = |a, b, c| truth(Math, 0, [b, a, c], false);
        for x in 1..=4 {
            for c in 1..=4 {
                assert_eq!(f(x, x, c), swapped(x, x, c));
            }
        }
        assert_ne!(f(2, 4, 3).last(), swapped(2, 4, 3).last());
    }
}
