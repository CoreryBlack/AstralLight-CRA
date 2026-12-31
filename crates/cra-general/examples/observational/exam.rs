//! Closed-loop grading on reserved machines. No labels cross the action API.
use super::{machine::*, *};
use std::collections::BTreeMap;
type Policy = BTreeMap<Vec<u32>, u32>;
fn lookup(m: &GeneralCraLm, mut inputs: Vec<Vec<u32>>) -> R<Policy> {
    inputs.sort();
    inputs.dedup();
    let mut map = BTreeMap::new();
    for part in inputs.chunks(128) {
        let xs = part.iter().map(|v| (v.as_slice(), YES)).collect::<Vec<_>>();
        for (v, s) in part.iter().zip(m.motor_logits(&xs, &ACT)?) {
            let best = (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
            map.insert(v.clone(), ACT[best]);
        }
    }
    Ok(map)
}
fn play(table: &Policy, w: &Machine, t: &mut Task, e: &Evidence, public: bool) -> (bool, Vec<u32>) {
    let mut path = vec![];
    for _ in 0..4 {
        let a = table[&observe(*t, e, public)];
        path.push(a);
        if w.attempt(t, a) {
            return (true, path);
        }
    }
    (false, path)
}
fn panel(held: bool) -> Vec<Task> {
    let mut tasks = vec![];
    for panel in 0..6 {
        for order in 0..6 {
            for lights in 0..8 {
                let t = Task {
                    panel,
                    order,
                    lights,
                    noise: 0,
                    phrasing: 0,
                };
                if Machine::held(t) == held {
                    tasks.push(t);
                }
            }
        }
    }
    tasks
}
#[derive(Default, serde::Serialize, Debug)]
struct Stats {
    n: usize,
    success: usize,
    optimal: usize,
    off: usize,
    missing: usize,
    ready: usize,
    send: usize,
    paired: usize,
    both_right: usize,
    blank: usize,
    beats_demo: usize,
    success_actions: usize,
}
fn test(
    m: &GeneralCraLm,
    w: &Machine,
    kind: &str,
    held: bool,
    traces: &mut Vec<Value>,
) -> R<Value> {
    let public = kind == "bare";
    let mut cases = vec![];
    let mut inputs = vec![];
    for t in panel(held) {
        for noise in 0..if public || kind == "none" { 1 } else { 2 } {
            let t = Task {
                noise,
                phrasing: if kind.ends_with("-new") { 3 } else { 0 },
                ..t
            };
            let mut e = w.evidence(t, kind.trim_end_matches("-new"));
            if kind == "misled" {
                e = w.evidence(t, "wrong");
                e.post = None;
            }
            if kind == "post" {
                e = w.evidence(t, "peer");
                e.pre = None;
                e.first = None;
            }
            if kind == "last" {
                e = w.evidence(t, "peer");
                e.pre = None;
                e.first = None;
                e.post = None;
            }
            if kind == "scrambled-text" {
                e = w.evidence(t, "covered");
                e.message = e.message.chars().rev().collect();
            }
            inputs.push(observe(t, &e, public));
            cases.push((t, e));
        }
    }
    let table = lookup(m, inputs)?;
    let mut stats = Stats::default();
    for (mut t, e) in cases {
        let orig = t;
        let (success, path) = play(&table, w, &mut t, &e, public);
        let (need, unlock, release) = w.judge(orig);
        let on = orig.lights & (1 << need) != 0;
        let correct = |a: u32| a as usize == if on { release } else { unlock };
        stats.n += 1;
        stats.success += success as usize;
        stats.success_actions += if success { path.len() } else { 0 };
        let optimal = success && path.len() == if on { 1 } else { 2 };
        stats.optimal += optimal as usize;
        if on {
            stats.ready += 1;
            stats.send += correct(path[0]) as usize;
        } else {
            stats.off += 1;
            stats.missing += correct(path[0]) as usize;
            let mut twin = Task {
                lights: orig.lights | (1 << need),
                ..orig
            };
            let (ok, other) = play(&table, w, &mut twin, &e, public);
            stats.paired += 1;
            stats.both_right += (optimal && ok && other.len() == 1) as usize;
        }
        if orig.lights == 0 {
            stats.blank += 1;
            stats.beats_demo += (success && path.len() < 3) as usize;
        }
        if held
            && matches!(
                kind,
                "bare" | "peer" | "covered-new" | "veil" | "wrong" | "none" | "both"
            )
        {
            traces.push(json!({"arm":kind,"panel":orig.panel,"order":orig.order,"initial":orig.lights,"evidence":e,"actions":path,"success":success,"optimal":optimal,"final":t.lights,"audit_only":[need,unlock,release]}));
        }
    }
    Ok(serde_json::to_value(stats)?)
}
fn series(m: &GeneralCraLm, w: &Machine) -> R<Value> {
    let e = Evidence::default();
    let tasks = panel(true);
    let table = lookup(m, tasks.iter().map(|&t| observe(t, &e, true)).collect())?;
    let mut total = 0;
    let mut passed = 0;
    let mut best = 0;
    for a in 0..6 {
        for b in 0..6 {
            for c in 0..6 {
                if a == b || b == c || a == c {
                    continue;
                }
                let mut lights = 0;
                let mut hit = true;
                let mut optimal = true;
                for panel in [a, b, c] {
                    let mut t = Task {
                        panel,
                        order: (panel + 2) % 6,
                        lights,
                        noise: 0,
                        phrasing: 0,
                    };
                    let n = w.judge(t).0;
                    let (ok, path) = play(&table, w, &mut t, &e, true);
                    if !ok {
                        hit = false;
                        break;
                    }
                    optimal &= path.len() == if lights & (1 << n) != 0 { 1 } else { 2 };
                    lights = t.lights;
                }
                total += 1;
                passed += hit as usize;
                best += (hit && optimal) as usize;
            }
        }
    }
    Ok(json!({"n":total,"pass":passed,"optimal":best}))
}
fn random(w: &Machine) -> Value {
    let mut n = 0;
    let mut ok = 0;
    let mut best = 0;
    for t in panel(true) {
        let need = w.judge(t).0;
        for i in 0..6_usize.pow(4) {
            n += 1;
            let mut a = i;
            let mut card = t;
            for j in 0..4 {
                if w.attempt(&mut card, ACT[a % 6]) {
                    ok += 1;
                    best += (j == usize::from(t.lights & (1 << need) == 0)) as usize;
                    break;
                }
                a /= 6;
            }
        }
    }
    json!({"n":n,"success":ok,"optimal":best})
}
pub fn run(src: &Path, out: &Path, seed: u64) -> R<()> {
    let base = Trainer::load_checkpoint(parent(seed))?;
    let t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    let w = Machine::new(seed);
    let mut traces = vec![];
    let mut arms = json!({});
    let mut parent = json!({});
    for kind in [
        "bare",
        "none",
        "last",
        "gesture",
        "scene",
        "post",
        "peer",
        "veil",
        "covered",
        "covered-new",
        "misled",
        "scrambled-text",
        "wrong",
        "words",
        "both",
        "both-new",
        "swapped",
        "full",
    ] {
        arms[kind] = test(t.model(), &w, kind, true, &mut traces)?;
        parent[kind] = test(base.model(), &w, kind, true, &mut vec![])?;
    }
    let recall = blind(t.model(), seed, &mut traces)?;
    let seen = test(t.model(), &w, "bare", false, &mut vec![])?;
    let chain = series(t.model(), &w)?;
    let g = learn::Guard::new(base.model())?;
    let (a, b, c) = g.mistakes(t.model())?;
    let mut before = retention::check(base.model())?;
    let mut after = retention::check(t.model())?;
    let original: Value = serde_json::from_slice(&fs::read(format!(
        "{ROOT}/cra-skill-growth-v1/grade/scores-{seed}.json"
    ))?)?;
    for (k, v) in before.as_object().unwrap() {
        assert_eq!(v, &original["after"][k]);
    }
    for gap in [8, 32] {
        let name = format!("fresh{gap}");
        before[&name] = memory_holdout(base.model(), gap, 0xe641_7900)?;
        after[&name] = memory_holdout(t.model(), gap, 0xe641_7900)?;
    }
    eprintln!(
        "seed {seed} misses {} {} {} chain {chain}",
        a.len(),
        b.len(),
        c.len()
    );
    for kind in ["bare", "peer", "veil", "covered", "wrong", "both"] {
        let a = &arms[kind];
        eprintln!(
            "{seed} {kind} {} / {} optimal {} switch {} send {}",
            a["success"], a["n"], a["optimal"], a["missing"], a["send"]
        );
    }
    save(&out.join(format!("traces-{seed}.json")), &json!(traces))?;
    save(
        &out.join(format!("scores-{seed}.json")),
        &json!({"seed":seed,"steps":t.step_count(),"parameters":weights(&t),"arms":arms,"recall":recall,"before":before,"after":after,"parent":parent,"seen":seen,"chain":chain,"random":random(&w),"misses":[a.len(),b.len(),c.len()]}),
    )
}

// No reference demonstration or transcript required for action selection.
pub fn imagined(m: &GeneralCraLm, t: Task, other: bool, arm: &str) -> R<Vec<u32>> {
    let mut input = observe(t, &Evidence::default(), false);
    let mut cue = Machine::label(t, other);
    if arm == "direct" {
        input[12..14].copy_from_slice(&cue);
        return Ok(input);
    }
    if arm == "scramble" {
        cue = Machine::label(
            Task {
                panel: (t.panel + 1) % 6,
                order: (t.order + 1) % 6,
                ..t
            },
            other,
        );
    }
    let selected = match arm {
        "one" => &cue[..1],
        "two" => &cue[1..],
        _ => &cue[..],
    };
    let v = m.recall_view(
        selected,
        11,
        14,
        cra_general::multimodal::observation::Addressing::Repeated,
    )?;
    input[1..12].copy_from_slice(&v);
    if arm == "omit_text" {
        input[1..7].fill(14);
    }
    if arm == "omit_motion" {
        input[7..12].fill(14);
    }
    Ok(input)
}
fn transfer(
    m: &GeneralCraLm,
    w: &Machine,
    other: bool,
    arm: &str,
    traces: &mut Vec<Value>,
) -> R<Value> {
    let mut tasks = vec![];
    let mut contexts = BTreeMap::new();
    let mut inputs = vec![];
    for panel in 0..6 {
        for order in 0..6 {
            let t = Task {
                panel,
                order,
                lights: 0,
                noise: usize::from(other),
                phrasing: 0,
            };
            if !Machine::held(t) && !(other && (order + 6 - panel) % 6 >= 4) {
                continue;
            }
            let mut v = imagined(m, t, other, arm)?;
            for k in 0..8 {
                v[14] = k;
                inputs.push(v.clone());
            }
            contexts.insert((panel, order), v);
            tasks.push(t);
        }
    }
    let table = lookup(m, inputs)?;
    let mut stats = Stats::default();
    let mut all = 0;
    let mut reconstructed = 0;
    for &t in &tasks {
        let mut v = contexts[&(t.panel, t.order)].clone();
        let mut exact = true;
        let mut solves = [false; 8];
        let mut paths = vec![];
        for (k, good) in solves.iter_mut().enumerate() {
            let mut state = Task { lights: k, ..t };
            let mut path = vec![];
            let mut done = false;
            for _ in 0..4 {
                v[14] = state.lights as u32;
                let a = table[&v];
                path.push(a);
                if w.attempt(&mut state, a) {
                    done = true;
                    break;
                }
            }
            let (need, switch, deliver) = w.judge(t);
            let lit = k & (1 << need) != 0;
            stats.n += 1;
            stats.success += done as usize;
            stats.success_actions += if done { path.len() } else { 0 };
            *good = done && path.len() == if lit { 1 } else { 2 };
            exact &= *good;
            stats.optimal += *good as usize;
            if !lit {
                stats.off += 1;
                stats.missing += (path[0] as usize == switch) as usize;
            } else {
                stats.ready += 1;
                stats.send += (path[0] as usize == deliver) as usize;
            }
            if k == 0 {
                stats.blank += 1;
                stats.beats_demo += (done && path.len() < 3) as usize;
            }
            paths.push(json!([k, path, done, *good]));
        }
        let bit = 1 << w.judge(t).0;
        for k in 0..8 {
            if k & bit == 0 {
                stats.paired += 1;
                stats.both_right += (solves[k] && solves[k | bit]) as usize;
            }
        }
        all += exact as usize;
        // Generate the held instructor observation for grading only, after execution.
        reconstructed += (v[1..12] == w.display(t, other)) as usize;
        if matches!(arm, "recall" | "direct") {
            traces.push(json!({"other":other,"arm":arm,"context":Machine::label(t,other),"predicted":&v[1..12],"paths":paths,"audit_only":w.judge(t)}));
        }
    }
    let mut chains = 0;
    let mut chain_ok = 0;
    let mut short = 0;
    for a in &tasks {
        for b in &tasks {
            for c in &tasks {
                if a.panel == b.panel || b.panel == c.panel || a.panel == c.panel {
                    continue;
                }
                let mut lights = 0;
                let mut passed = true;
                let mut optimal = true;
                for t in [a, b, c] {
                    let mut v = contexts[&(t.panel, t.order)].clone();
                    let mut active = Task { lights, ..*t };
                    let mut ok = false;
                    for j in 0..4 {
                        v[14] = active.lights as u32;
                        if w.attempt(&mut active, table[&v]) {
                            ok = true;
                            optimal &= j == usize::from(lights & (1 << w.judge(*t).0) == 0);
                            break;
                        }
                    }
                    if !ok {
                        passed = false;
                        break;
                    }
                    lights = active.lights;
                }
                chains += 1;
                chain_ok += passed as usize;
                short += (passed && optimal) as usize;
            }
        }
    }
    Ok(
        json!({"trials":stats,"combinations":tasks.len(),"reconstructed":reconstructed,"all_states":all,"chains":chains,"chain_success":chain_ok,"chain_optimal":short}),
    )
}
pub fn blind(m: &GeneralCraLm, seed: u64, traces: &mut Vec<Value>) -> R<Value> {
    let first = Machine::new(seed);
    let mut report = json!({});
    for (key, w, other) in [("a", first.clone(), false), ("b", first.other(seed), true)] {
        for arm in [
            "direct",
            "recall",
            "scramble",
            "omit_text",
            "omit_motion",
            "one",
            "two",
        ] {
            let v = transfer(m, &w, other, arm, traces)?;
            if arm == "recall" || arm == "direct" {
                eprintln!(
                    "{seed} {key} {arm} {} / {} optimum {} all {} reconstruct {}",
                    v["trials"]["success"],
                    v["trials"]["n"],
                    v["trials"]["optimal"],
                    v["all_states"],
                    v["reconstructed"]
                );
            }
            report[key][arm] = v;
        }
    }
    Ok(report)
}

// Fresh holdout after freezing the checkpoint. Same paired V2 protocol.
fn memory_holdout(m: &GeneralCraLm, gap: usize, start: u64) -> R<Value> {
    memory_with_mode(m, gap, start, super::WorkingMode::Learned)
}
pub(super) fn memory_with_mode(
    m: &GeneralCraLm,
    gap: usize,
    start: u64,
    mode: super::WorkingMode,
) -> R<Value> {
    use super::earlier;
    use cra_general::{core::evolution::ReadMode, rng::SplitMix64};
    let mut hits = vec![];
    for key in start..start + 96 {
        let w = earlier::World::new(key)?;
        let mut copy = m.clone();
        for (x, y) in &w.support {
            copy.observe(copy.forward_low_memory(x)?, *y)?;
        }
        let mut r = SplitMix64::new(key ^ 0x3314);
        let mut rows = vec![];
        for order in &earlier::ORDERS[4..] {
            for a in 0..8 {
                let v = [a, (a + 1) % 8, (a + 4 + earlier::pick(&mut r, 4)) % 8];
                let mut ids = vec![];
                for &role in order {
                    let ix = w.outcome.iter().position(|&x| x == v[role]).unwrap();
                    ids.extend([8 + role as u32, ix as u32]);
                }
                ids.extend((0..gap).map(|_| 15 + earlier::pick(&mut r, 4) as u32));
                for (cue, &selected) in v[..2].iter().enumerate() {
                    for op in 0..2 {
                        let mut q = ids.clone();
                        q.insert(6 + gap / 2, 11 + cue as u32);
                        q.push(13 + op as u32);
                        rows.push(earlier::Sample {
                            ids: q,
                            y: earlier::apply(selected, op),
                        });
                    }
                }
            }
        }
        let (events, labels) = w.batch(&rows);
        let f = copy.forward_events(&events, ReadMode::Full, mode)?;
        for (z, y) in f.logits().data().chunks_exact(30).zip(labels) {
            hits.push(usize::from(
                (0..30).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap() as i64 == y,
            ));
        }
    }
    Ok(json!({"n":hits.len(),"correct":hits.iter().sum::<usize>(),"hits":hits}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cra_general::multimodal::observation::Addressing;
    #[test]
    fn holdout_is_disjoint_for_both_sites() {
        for seed in SEEDS {
            let rows = learn::pairs(seed, Addressing::Repeated).unwrap();
            assert_eq!(rows.len(), 264);
            let table = rows
                .into_iter()
                .map(|d| (d.cue, d.token))
                .collect::<BTreeMap<_, _>>();
            assert_eq!(table.len(), 264);
            let first = Machine::new(seed);
            let next = first.other(seed);
            for (other, w) in [(false, first), (true, next)] {
                let mut tested = 0;
                for panel in 0..6 {
                    for order in 0..6 {
                        let t = Task {
                            panel,
                            order,
                            lights: 0,
                            noise: other as usize,
                            phrasing: 0,
                        };
                        let train =
                            order != (panel + 2) % 6 && (!other || (order + 6 - panel) % 6 < 4);
                        if train {
                            continue;
                        }
                        tested += 1;
                        for (i, expected) in w.display(t, other).into_iter().enumerate() {
                            let ys = Machine::label(t, other)
                                .map(|c| table[&[23, c, i as u32, c, i as u32]]);
                            assert!(ys.contains(&(expected as i64)));
                            assert!(ys.iter().all(|&v| v == 29 || v == expected as i64));
                        }
                    }
                }
                assert_eq!(tested, if other { 18 } else { 6 });
            }
        }
    }
}
