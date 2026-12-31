//! Frozen relation attribution. The observer only gets receipts, never a task ID,
//! a reference expression, the correct intermediate values or the hidden error tags.
use cra_general::rng::SplitMix64;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};
fn save(path: &Path, v: &impl Serialize) {
    use std::io::Write;
    fs::File::create_new(path)
        .unwrap()
        .write_all(&serde_json::to_vec(v).unwrap())
        .unwrap()
}
fn load<T: DeserializeOwned>(path: &Path) -> T {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
type X = [i16; 3];
type Graph = [u8; 12];
type Sample = (X, i16);
#[derive(Deserialize)]
struct Old {
    model: usize,
    task: usize,
    method: String,
    split: u64,
    best: Graph,
    first: Graph,
    fit: usize,
    validation: usize,
}
#[derive(Deserialize)]
struct Receipt {
    key: X,
    feedback: i16,
}
#[derive(Serialize, Deserialize, Clone)]
struct Trace {
    x: X,
    calls: Vec<X>,
    output: i16,
    old: i16,
}
#[derive(Serialize, Deserialize)]
struct Feedback {
    t: Trace,
    ok: bool,
}
#[derive(Serialize, Deserialize)]
struct Episode {
    g: Graph,
    past: Vec<Feedback>,
    prior: Vec<(X, bool)>,
}
#[derive(Serialize, Deserialize)]
struct Truth {
    model: usize,
    task: usize,
    split: u64,
    valid: bool,
    bad: Vec<Option<usize>>,
    wrong: Vec<bool>,
    answers: Vec<i16>,
}
fn draw(r: &mut SplitMix64, n: usize) -> usize {
    (r.next_u64() % n as u64) as usize
}
// Environment: original V5.3 stress ordering.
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
fn trace(g: Graph, x: X, mut unit: impl FnMut(X) -> i16) -> Trace {
    let mut v = [-1; 7];
    v[..3].copy_from_slice(&x);
    let mut calls = vec![];
    for (i, p) in g.chunks_exact(3).enumerate() {
        if p[0] == 3 {
            continue;
        }
        let (a, b) = (v[p[1] as usize], v[p[2] as usize]);
        if !(0..64).contains(&a) || !(0..64).contains(&b) {
            break;
        }
        let c = [a, p[0] as i16, b];
        calls.push(c);
        v[3 + i] = unit(c);
    }
    Trace {
        x,
        calls,
        output: v[6],
        old: -1,
    }
}
fn prepare(d: &Path) {
    let root = Path::new("experiments/verification/cra-d-relation/paired-v1/stress");
    let records: Vec<Old> = load(&root.join("memory.json"));
    let mut past = vec![];
    let mut future = vec![];
    let mut test = vec![];
    let mut keys = vec![];
    for model in [11, 23, 37] {
        let table: Vec<i16> = load(&root.join(format!("{model}.json")));
        let unit = |[a, k, b]: X| table[(k * 4096 + a * 64 + b) as usize];
        let prior: Vec<Receipt> = load(
            &Path::new("experiments/runs/cra-v5.3-recall/history")
                .join(format!("{model}/bank.json")),
        );
        let history = prior
            .iter()
            .filter(|p| p.key[1] < 3 && p.key[0] < 64 && p.key[2] < 64)
            .map(|p| (p.key, unit(p.key) == p.feedback))
            .collect::<BTreeMap<_, _>>();
        for e in records
            .iter()
            .filter(|v| v.method == "diffusion" && v.model == model)
        {
            let mut data = world(e.task, e.split, true);
            // Interleave 16 inside and 16 boundary observations. Hold out all others.
            for i in 0..16 {
                data.swap(40 + i, 70 + i);
            }
            for x in 1..=6 {
                for y in 1..=6 {
                    for z in 1..=6 {
                        if x.max(y).max(z) == 6 {
                            let q = [x, y, z];
                            data.push((q, oracle(e.task, q)));
                        }
                    }
                }
            }
            let mut labels = vec![];
            let mut bad = vec![];
            let mut wrong = vec![];
            let mut evidence = BTreeMap::new();
            let mut answers = vec![];
            let exact = |[a, k, b]: X| {
                let y = [a + b, a - b, a * b][k as usize];
                if (0..100).contains(&y) {
                    y
                } else {
                    -1
                }
            };
            for (x, y) in data {
                let mut t = trace(e.best, x, unit);
                t.old = trace(e.first, x, unit).output;
                let ideal = trace(e.best, x, exact);
                wrong.push(ideal.output != y);
                bad.push(t.calls.iter().position(|&c| unit(c) != exact(c)));
                if labels.len() < 24 {
                    for c in &t.calls {
                        if let Some(&ok) = history.get(c) {
                            evidence.insert(*c, ok);
                        }
                    }
                }
                answers.push(y);
                labels.push(Feedback {
                    ok: t.output == y,
                    t,
                });
            }
            assert_eq!(e.fit, labels[..12].iter().filter(|p| p.ok).count());
            assert_eq!(e.validation, labels[12..24].iter().filter(|p| p.ok).count());
            test.push(
                labels
                    .split_off(56)
                    .into_iter()
                    .map(|p| p.t)
                    .collect::<Vec<_>>(),
            );
            future.push(labels.split_off(24));
            past.push(Episode {
                g: e.best,
                past: labels,
                prior: evidence.into_iter().collect(),
            });
            keys.push(Truth {
                model,
                task: e.task,
                split: e.split,
                valid: !wrong[..125].contains(&true),
                bad,
                wrong,
                answers,
            });
        }
    }
    assert_eq!(past.len(), 432);
    for j in 0..432 {
        let inputs = past[j]
            .past
            .iter()
            .chain(&future[j])
            .map(|p| p.t.x)
            .chain(test[j].iter().map(|t| t.x))
            .collect::<BTreeSet<_>>();
        assert_eq!(inputs.len(), 216);
    }
    save(&d.join("past.json"), &past);
    save(&d.join("later.json"), &future);
    save(&d.join("test.json"), &test);
    save(&d.join("sealed.json"), &keys);
}

const MODES: [&str; 5] = ["end", "history", "mispaired", "perfect", "lookup"];
#[derive(Serialize, Deserialize)]
struct Memory {
    g: Option<Graph>,
    contradiction: bool,
    success: usize,
    known: BTreeMap<String, bool>,
    fault: Vec<Option<usize>>,
}
fn key(c: X) -> String {
    format!("{},{},{}", c[0], c[1], c[2])
}
fn diagnose(e: &Episode, mode: &str) -> Memory {
    let mut known = BTreeMap::new();
    for f in &e.past {
        if f.ok && mode != "lookup" {
            for &c in &f.t.calls {
                known.insert(key(c), true);
            }
        }
    }
    if matches!(mode, "history" | "lookup" | "mispaired") {
        for (i, &(c, ok)) in e.prior.iter().enumerate() {
            let value = if mode != "mispaired" {
                ok
            } else {
                e.prior[(i + e.prior.len() / 2) % e.prior.len()].1
            };
            known.insert(key(c), value);
        }
    }
    let success = e.past.iter().filter(|f| f.ok).count();
    let mut contradiction = false;
    let mut fault = vec![];
    for f in &e.past {
        let calls = &f.t.calls;
        let first = calls
            .iter()
            .position(|&c| known.get(&key(c)) == Some(&false));
        let unknown = calls
            .iter()
            .enumerate()
            .filter(|(_, c)| !known.contains_key(&key(**c)))
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        // No intermediate supervision. With more than one unconfirmed step abstain.
        let suspect = first.or_else(|| {
            if unknown.len() == 1 && mode != "lookup" {
                Some(unknown[0])
            } else {
                None
            }
        });
        if !f.ok && first.is_none() && unknown.is_empty() {
            contradiction = true
        }
        fault.push(suspect);
    }
    let retain = if mode == "perfect" {
        success == e.past.len()
    } else {
        !contradiction && success > 0
    };
    Memory {
        g: retain.then_some(e.g),
        contradiction,
        success,
        known,
        fault,
    }
}
fn remember(d: &Path) {
    let past: Vec<Episode> = load(&d.join("past.json"));
    let all = MODES.map(|m| past.iter().map(|e| diagnose(e, m)).collect::<Vec<_>>());
    save(&d.join("memory.json"), &all);
}
#[derive(Serialize, Deserialize)]
struct Decision {
    wake: bool,
    confirmed: usize,
    use_graph: Vec<bool>,
    novel: Vec<bool>,
}
fn revisit(m: &Memory, later: &[Feedback], test: &[Trace], frozen: bool) -> Decision {
    let mut known = m.known.clone();
    let mut confirmed = 0;
    let mut wake = m.g.is_some();
    if !frozen {
        for f in later {
            if !f.ok && f.t.calls.iter().all(|&c| known.get(&key(c)) == Some(&true)) {
                wake = false
            }
            if f.ok && f.t.calls.iter().any(|&c| !known.contains_key(&key(c))) {
                confirmed += 1;
            }
        }
        for f in later {
            if f.ok {
                for &c in &f.t.calls {
                    known.entry(key(c)).or_insert(true);
                }
            }
        }
        wake &= confirmed > 0;
    }
    let covered = |t: &Trace| t.calls.iter().all(|&c| known.get(&key(c)) == Some(&true));
    Decision {
        wake,
        confirmed,
        use_graph: test.iter().map(|t| wake && covered(t)).collect(),
        novel: test
            .iter()
            .map(|t| t.calls.iter().any(|&c| !m.known.contains_key(&key(c))))
            .collect(),
    }
}
fn predict(d: &Path) {
    let mem: Vec<Vec<Memory>> = load(&d.join("memory.json"));
    let later: Vec<Vec<Feedback>> = load(&d.join("later.json"));
    let test: Vec<Vec<Trace>> = load(&d.join("test.json"));
    let mut out = BTreeMap::new();
    // Re-run only the saved topology with the same frozen primitive interface.
    // No graph search or target table is available to this stage.
    for (block, id) in [11, 23, 37].iter().enumerate() {
        let t: Vec<i16> = load(
            &Path::new("experiments/verification/cra-d-relation/paired-v1/stress")
                .join(format!("{id}.json")),
        );
        for j in block * 144..(block + 1) * 144 {
            if let Some(g) = mem.iter().find_map(|v| v[j].g) {
                for row in mem.iter().filter_map(|v| v[j].g) {
                    assert_eq!(row, g);
                }
                for receipt in later[j].iter().map(|p| &p.t).chain(test[j].iter()) {
                    let live = trace(g, receipt.x, |[a, k, b]| {
                        t[(k * 4096 + a * 64 + b) as usize]
                    });
                    assert_eq!(
                        (live.calls, live.output),
                        (receipt.calls.clone(), receipt.output)
                    );
                }
            }
        }
    }
    for (i, name) in MODES.iter().enumerate() {
        for frozen in [false, true] {
            let decisions = mem[i]
                .iter()
                .enumerate()
                .map(|(j, m)| revisit(m, &later[j], &test[j], frozen))
                .collect::<Vec<_>>();
            out.insert(format!("{name}-{frozen}"), decisions);
        }
    }
    save(&d.join("decisions.json"), &out);
}

#[derive(Default, Serialize)]
struct Stats {
    failed: usize,
    valid: usize,
    kept: usize,
    good: usize,
    rejected: usize,
    false_reject: usize,
    awake: usize,
    awake_good: usize,
    used_graphs: usize,
    used_good: usize,
    unique_good: usize,
    tests: usize,
    uses: usize,
    hits: usize,
    won: usize,
    lost: usize,
    new_uses: usize,
    new_hits: usize,
    always_won: usize,
    always_lost: usize,
    base: usize,
    // by failed receipt: [count, called execution, called structure, abstained, exact first bad call, last step baseline]
    ext: [usize; 6],
    unseen: [usize; 4],
    new_sequence: [usize; 4],
    joint_flags: [usize; 4],
    structure: [usize; 6],
    execution: [usize; 6],
    mixed: [usize; 6],
}
fn score(d: &Path) {
    let mem: Vec<Vec<Memory>> = load(&d.join("memory.json"));
    let decisions: BTreeMap<String, Vec<Decision>> = load(&d.join("decisions.json"));
    let truth: Vec<Truth> = load(&d.join("sealed.json"));
    let past: Vec<Episode> = load(&d.join("past.json"));
    let test: Vec<Vec<Trace>> = load(&d.join("test.json"));
    let later: Vec<Vec<Feedback>> = load(&d.join("later.json"));
    let mut summary = BTreeMap::new();
    let mut log = vec![];
    for (i, name) in MODES.iter().enumerate() {
        for frozen in [false, true] {
            let label = format!("{name}-{frozen}");
            let mut stats = Stats::default();
            let s = &mut stats;
            let mut unique = BTreeSet::new();
            for j in 0..truth.len() {
                let k = &truth[j];
                let e = &past[j];
                let m = &mem[i][j];
                let a = &decisions[&label][j];
                assert_eq!(k.answers.len(), 216);
                assert_eq!(test[j].len(), 160);
                assert_eq!(a.use_graph.len(), 160);
                if m.success == 24 {
                    continue;
                }
                s.failed += 1;
                s.valid += k.valid as usize;
                s.kept += m.g.is_some() as usize;
                s.good += usize::from(m.g.is_some() && k.valid);
                s.rejected += m.contradiction as usize;
                s.false_reject += usize::from(m.contradiction && k.valid);
                s.awake += a.wake as usize;
                s.awake_good += usize::from(a.wake && k.valid);
                for (u, f) in e.past.iter().enumerate() {
                    if f.ok {
                        continue;
                    }
                    let c = match (k.wrong[u], k.bad[u]) {
                        (true, Some(_)) => &mut s.mixed,
                        (true, None) => &mut s.structure,
                        (false, Some(_)) => &mut s.execution,
                        _ => panic!("unexplained failure"),
                    };
                    c[0] += 1;
                    if let Some(pos) = k.bad[u] {
                        if !e.prior.iter().any(|p| p.0 == f.t.calls[pos]) {
                            s.unseen[0] += 1;
                            s.unseen[1] += usize::from(m.fault[u] == Some(pos));
                            s.unseen[2] += usize::from(pos + 1 == f.t.calls.len());
                            s.unseen[3] += usize::from(m.fault[u].is_some());
                        }
                    }
                    let both = m.contradiction && m.fault[u].is_some();
                    s.joint_flags
                        [2 * usize::from(k.wrong[u] && k.bad[u].is_some()) + usize::from(both)] +=
                        1;
                    if let Some(pos) = m.fault[u] {
                        c[1] += 1;
                        c[4] += usize::from(Some(pos) == k.bad[u]);
                    } else if f
                        .t
                        .calls
                        .iter()
                        .all(|&x| m.known.get(&key(x)) == Some(&true))
                    {
                        c[2] += 1;
                    } else {
                        c[3] += 1
                    }
                    c[5] += usize::from(k.bad[u] == Some(f.t.calls.len() - 1));
                }
                let mut used = 0;
                let mut correct = 0;
                for (u, t) in test[j].iter().enumerate() {
                    let y = k.answers[56 + u];
                    let old = t.old == y;
                    let hit = t.output == y;
                    let unseen_route =
                        || !e.past.iter().chain(&later[j]).any(|p| p.t.calls == t.calls);
                    if u >= 69 {
                        s.ext[0] += 1;
                        s.ext[1] += usize::from(a.use_graph[u]);
                        s.ext[2] += usize::from(a.use_graph[u] && hit);
                        s.ext[3] += usize::from(a.use_graph[u] && unseen_route());
                        s.ext[4] += usize::from(a.use_graph[u] && unseen_route() && hit);
                        s.ext[5] += usize::from(a.use_graph[u] && old && !hit);
                        continue;
                    }
                    s.tests += 1;
                    s.base += old as usize;
                    s.always_won += usize::from(!old && hit);
                    s.always_lost += usize::from(old && !hit);
                    if a.use_graph[u] {
                        assert_eq!(m.g, Some(e.g));
                        if unseen_route() {
                            s.new_sequence[0] += 1;
                            s.new_sequence[1] += hit as usize;
                            s.new_sequence[2] += usize::from(!old && hit);
                            s.new_sequence[3] += usize::from(old && !hit);
                        }
                        used += 1;
                        correct += hit as usize;
                        s.uses += 1;
                        s.hits += hit as usize;
                        s.won += usize::from(!old && hit);
                        s.lost += usize::from(old && !hit);
                        s.new_uses += a.novel[u] as usize;
                        s.new_hits += usize::from(a.novel[u] && hit);
                    }
                }
                if used > 0 {
                    s.used_graphs += 1;
                    s.used_good += k.valid as usize;
                    if k.valid {
                        unique.insert((k.model, k.task, e.g));
                    }
                    if !frozen {
                        log.push(serde_json::json!({"mode":name,"model":k.model,"task":k.task,"split":k.split,"g":e.g,"valid":k.valid,"past":m.success,"fresh":a.confirmed,"uses":used,"hits":correct}));
                    }
                }
            }
            s.unique_good = unique.len();
            summary.insert(label, stats);
        }
    }
    save(&d.join("cases.json"), &log);
    save(&d.join("score.json"), &summary);
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let d = Path::new(&args[2]);
    match args[1].as_str() {
        "prepare" => prepare(d),
        "remember" => remember(d),
        "predict" => predict(d),
        "score" => score(d),
        _ => panic!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(ok: bool, calls: Vec<X>) -> Feedback {
        Feedback {
            ok,
            t: Trace {
                x: [0; 3],
                calls,
                output: 1,
                old: 0,
            },
        }
    }
    fn sample() -> Episode {
        Episode {
            g: [0; 12],
            past: vec![
                row(true, vec![[1, 0, 1]]),
                row(false, vec![[1, 0, 1], [2, 0, 5]]),
            ],
            prior: vec![],
        }
    }
    #[test]
    fn insufficient_evidence() {
        let mut e = sample();
        e.past[1].t.calls.push([3, 0, 4]);
        let m = diagnose(&e, "end");
        assert_eq!(m.fault[1], None);
        assert!(!m.contradiction);
    }
    #[test]
    fn contradiction_and_prior() {
        let mut e = sample();
        e.prior.push(([2, 0, 5], true));
        assert!(diagnose(&e, "history").g.is_none());
        e.prior[0].1 = false;
        let m = diagnose(&e, "history");
        assert!(m.g.is_some());
        assert_eq!(m.fault[1], Some(1));
    }
    #[test]
    fn reuse_needs_evidence() {
        let e = sample();
        let m = diagnose(&e, "end");
        let later = vec![row(true, vec![[1, 0, 3]])];
        let mut test = vec![row(false, vec![[1, 0, 1], [1, 0, 3]]).t];
        assert!(!revisit(&m, &[], &test, false).wake);
        assert!(!revisit(&m, &later, &test, true).use_graph[0]);
        assert!(revisit(&m, &later, &test, false).use_graph[0]);
        test[0].calls.push([5, 0, 6]);
        assert!(!revisit(&m, &later, &test, false).use_graph[0]);
    }
}
