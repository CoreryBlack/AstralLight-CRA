//! Exhaustive paired interventions. No access by the training loop.
use super::{arena::*, *};
use std::collections::{BTreeMap, BTreeSet};
type Policy = BTreeMap<Vec<u32>, [u32; 6]>;
fn scores(m: &GeneralCraLm, inputs: BTreeSet<Vec<u32>>) -> R<Policy> {
    let mut table = BTreeMap::new();
    for len in [9, 11] {
        let rows = inputs.iter().filter(|v| v.len() == len).collect::<Vec<_>>();
        for part in rows.chunks(128) {
            let xs = part.iter().map(|v| (v.as_slice(), CUE)).collect::<Vec<_>>();
            for (v, z) in part.iter().zip(m.motor_logits(&xs, &ACT)?) {
                let mut rank = ACT;
                rank.sort_by(|a, b| {
                    z[(b - 6) as usize]
                        .total_cmp(&z[(a - 6) as usize])
                        .then(b.cmp(a))
                });
                table.insert((**v).clone(), rank);
            }
        }
    }
    Ok(table)
}
fn cases(split: &str) -> Vec<Scene> {
    let mut rows = vec![];
    let forms = match split {
        "mix" | "shift" => [[0, 1], [1, 0]],
        "novel" => [[2, 0], [1, 2]],
        _ => [[0, 0], [1, 1]],
    };
    for form in forms {
        for left in 0..3 {
            for right in 0..3 {
                for peer in 0..3 {
                    for visible in [true, false] {
                        for target in 0..3 {
                            let s = Scene {
                                left,
                                right,
                                peer,
                                visible,
                                form,
                                target,
                            };
                            if !match split {
                                "shift" => {
                                    left != right
                                        && target != left
                                        && target != right
                                        && visible
                                        && peer == target
                                }
                                "held" => s.held() && (target == left || target == right),
                                "seen" => !s.held() && (target == left || target == right),
                                _ => target == left || target == right,
                            } {
                                continue;
                            }
                            rows.push(s);
                        }
                    }
                }
            }
        }
    }
    rows
}
fn input(s: Scene, arm: &str) -> Vec<u32> {
    let mut v = s.view();
    match arm {
        "no_text" => v[1..7].fill(BLANK),
        "no_peer" => v[7..].fill(BLANK),
        "no_result" => v[8] = BLANK,
        "left_only" => v[4..7].fill(BLANK),
        "right_only" => v[1..4].fill(BLANK),
        "false_peer" if s.visible => v[8] = 57 - v[8],
        _ => (),
    }
    v
}
const ARMS: [&str; 9] = [
    "live",
    "no_text",
    "no_peer",
    "no_result",
    "false_peer",
    "left_only",
    "right_only",
    "invert",
    "submit",
];
fn policy(m: &GeneralCraLm, w: &Bench, cases: &[Scene]) -> R<Policy> {
    let mut xs = BTreeSet::new();
    for &s in cases {
        for arm in ARMS {
            let v = input(s, arm);
            if xs.insert(v.clone()) {
                for k in 3..6 {
                    for y in [28, 29] {
                        xs.insert(append(&v, w.motor(k), y));
                    }
                }
            }
        }
    }
    scores(m, xs)
}
#[derive(Debug, Clone, Copy, serde::Serialize)]
struct PathTaken {
    first: u32,
    result: Option<u32>,
    last: Option<u32>,
    ok: bool,
    cost: usize,
    separates: bool,
}
fn act(p: &Policy, w: &Bench, s: Scene, arm: &str, forced: Option<u32>) -> PathTaken {
    let v = input(s, arm);
    let first = forced.unwrap_or_else(|| {
        *p[&v]
            .iter()
            .find(|&&a| arm != "submit" || w.effect(a) < 3)
            .unwrap()
    });
    let mut path = PathTaken {
        first,
        result: None,
        last: None,
        ok: false,
        cost: 0,
        separates: false,
    };
    match w.apply(first, s.target) {
        ResultOf::End(ok) => path.ok = ok,
        ResultOf::Reading(y) => {
            path.cost += 1;
            path.result = Some(y);
            path.separates = match (w.apply(first, s.left), w.apply(first, s.right)) {
                (ResultOf::Reading(a), ResultOf::Reading(b)) => a != b,
                _ => false,
            };
            let last = p[&append(&v, first, if arm == "invert" { 57 - y } else { y })][0];
            path.last = Some(last);
            match w.apply(last, s.target) {
                ResultOf::End(ok) => path.ok = ok,
                ResultOf::Reading(_) => path.cost += 1,
            }
        }
    }
    path
}
fn classify(s: Scene) -> &'static str {
    if s.left == s.right {
        "agree"
    } else if !s.visible {
        "hidden"
    } else if s.peer == s.target {
        "success"
    } else if s.peer == s.left || s.peer == s.right {
        "failure"
    } else {
        "other"
    }
}
pub fn run(src: &Path, out: &Path, seed: u64) -> R<()> {
    let t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    let w = Bench::new(seed);
    let mut traces = vec![];
    let mut report = json!({});
    for split in ["seen", "held", "mix", "novel", "shift"] {
        let scenes = cases(split);
        let p = policy(t.model(), &w, &scenes)?;
        let mut totals = BTreeMap::<&str, [usize; 8]>::new();
        for s in scenes {
            let live = act(&p, &w, s, "live", None);
            let random = [3, 4, 5].map(|k| act(&p, &w, s, "live", Some(w.motor(k))));
            let group = classify(s);
            let mut ctrls = json!({});
            for arm in &ARMS[1..] {
                let a = act(&p, &w, s, arm, None);
                ctrls[*arm] = json!([a.ok, a.cost]);
            }
            let alt = if live.cost > 0 { random } else { [live; 3] };
            for key in ["all", group] {
                let z = totals.entry(key).or_default();
                z[0] += 1;
                z[1] += usize::from(live.ok);
                z[2] += usize::from(live.cost > 0);
                z[3] += usize::from(live.separates);
                z[4] += alt.iter().filter(|x| x.ok).count();
                z[5] += usize::from(act(&p, &w, s, "invert", None).ok);
                z[6] += usize::from(act(&p, &w, s, "submit", None).ok);
                z[7] += live.cost;
            }
            traces.push(json!({"split":split,"s":s,"group":group,"words":s.words(),"input":s.view(),"path":live,"controls":ctrls,"random":random.map(|a|(a.ok,a.cost))}));
        }
        if matches!(split, "mix" | "held" | "shift") {
            eprintln!("{seed} {split} {totals:?}");
        }
        report[split] = json!(totals);
    }
    save(
        &out.join(format!("scores-{seed}.json")),
        &json!({"seed":seed,"steps":t.step_count(),"parameters":weights(&t),"effects":ACT.map(|a|w.effect(a)),"summary":report}),
    )?;
    save(&out.join(format!("traces-{seed}.json")), &json!(traces))
}

// A new task concatenates two physical interfaces. Successful submission
// powers one lamp on an old B machine. No demonstration is shown there.
// The same checkpoint is used for every choice; the machine supplies the
// phase change and the old recall protocol remains fixed.
pub fn transfer(src: &Path, out: &Path, seed: u64) -> R<()> {
    use machine::{Machine, Task};
    let t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    let m = t.model();
    let w = Bench::new(seed);
    let shop = Machine::new(seed).other(seed);
    let mut jobs = vec![];
    let mut inputs = vec![];
    for panel in 0..6 {
        for order in 0..6 {
            let task = Task {
                panel,
                order,
                lights: 0,
                noise: 1,
                phrasing: 0,
            };
            if !Machine::held(task) && (order + 6 - panel) % 6 < 4 {
                continue;
            }
            let mut v = exam::imagined(m, task, true, "recall")?;
            for k in 0..8 {
                v[14] = k;
                inputs.push(v.clone());
            }
            jobs.push(task);
        }
    }
    let responses = m.choose_events(&inputs, machine::YES, &machine::ACT, None)?;
    let mut records = vec![];
    for split in ["held", "mix", "shift"] {
        let scenes = cases(split);
        let p = policy(m, &w, &scenes)?;
        for s in scenes {
            let live = act(&p, &w, s, "live", None);
            // Only the submitted motor action switches on the lamp.
            let mut results = vec![];
            if live.ok {
                let lit = w.effect(live.last.unwrap_or(live.first));
                for (i, job) in jobs.iter().enumerate() {
                    let mut state = Task {
                        lights: 1 << lit,
                        ..*job
                    };
                    let mut path = vec![];
                    let mut done = false;
                    for _ in 0..4 {
                        let a = responses[8 * i + state.lights];
                        path.push(a);
                        if shop.attempt(&mut state, a) {
                            done = true;
                            break;
                        }
                    }
                    let ready = shop.judge(*job).0 == lit;
                    results.push(json!([job.panel, job.order, ready, path, done]));
                }
            }
            records.push(
                json!({"split":split,"scene":s,"gate":live,"jobs":jobs.len(),"results":results}),
            );
        }
    }
    save(
        &out.join(format!("transfer-{seed}.json")),
        &json!({"seed":seed,"steps":t.step_count(),"records":records}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn blind_views_have_two_possible_truths_and_no_first_step_leak() {
        for seed in SEEDS {
            let w = Bench::new(seed);
            let mut keys = BTreeMap::new();
            for s in cases("mix") {
                if matches!(classify(s), "hidden" | "other") {
                    keys.entry(s.view()).or_insert_with(Vec::new).push(s);
                }
            }
            assert_eq!(keys.len(), 48);
            for pair in keys.values() {
                assert_eq!(pair.len(), 2);
                assert_ne!(pair[0].target, pair[1].target);
                let n=ACT.iter().filter(|&&a|matches!((w.apply(a,pair[0].target),w.apply(a,pair[1].target)),(ResultOf::Reading(x),ResultOf::Reading(y)) if x!=y)).count();
                assert_eq!(n, 2);
            }
        }
    }
    #[test]
    fn withholding_is_by_input_not_just_by_label() {
        let mut r = SplitMix64::new(33);
        let mut xs = BTreeSet::new();
        for stage in ["train", "refine", "expand", "retain", "regret", "uniform"] {
            for _ in 0..30000 {
                let s = Scene::lesson(&mut r, stage);
                assert!(!s.held());
                xs.insert(s.view());
            }
        }
        assert_eq!(xs.len(), 378);
        for name in ["held", "mix", "novel", "shift"] {
            for s in cases(name) {
                assert!(!xs.contains(&s.view()));
            }
        }
        assert!(cases("seen").iter().all(|s| xs.contains(&s.view())));
    }
    #[test]
    fn speaker_and_demo_results_are_balanced_in_conflicts() {
        for group in ["held", "mix", "novel"] {
            let mut a = [0; 2];
            let mut b = [0; 2];
            for s in cases(group) {
                if s.left != s.right {
                    a[usize::from(s.target == s.left)] += 1;
                }
                if matches!(classify(s), "success" | "failure") {
                    b[usize::from(s.target == s.peer)] += 1;
                }
            }
            assert_eq!(a[0], a[1]);
            assert_eq!(b[0], b[1]);
        }
    }
}
