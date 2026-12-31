//! Paired evaluation only. The actor sees no action semantics, masks of
//! candidates or posterior scores. Evaluate all branches on frozen weights.
use super::{arena::*, *};
use cra_general::cognitive_probe::relevance::project;
use std::collections::{BTreeMap, BTreeSet};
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
struct Output {
    action: u32,
    p: Vec<f64>,
}
type Table = BTreeMap<Vec<u32>, Output>;
// Replace ignored coordinates by one joint modal pattern, estimated
// exclusively from the initial training stream. No field semantics needed.
fn pattern(seed: u64, indices: &[usize]) -> Vec<(usize, u32)> {
    let mut rng = SplitMix64::new(seed + 0x8831_0000);
    let mut counts = BTreeMap::new();
    for _ in 0..36000 {
        let v = Scene::lesson(&mut rng, "regret").view();
        pick(&mut rng, 6);
        pick(&mut rng, 6);
        let key = indices.iter().map(|&i| (i, v[i])).collect::<Vec<_>>();
        *counts.entry(key).or_insert(0usize) += 1;
    }
    counts.into_iter().max_by_key(|x| x.1).unwrap().0
}
fn view(s: Scene, mask: &[usize], fixed: &[(usize, u32)]) -> Vec<u32> {
    let mut v = s.view();
    for &(i, x) in fixed {
        v[i] = x;
    }
    project(&v, mask)
}
fn table(
    fixed: &[(usize, u32)],
    m: &GeneralCraLm,
    mask: &[usize],
    w: &Bench,
    scenes: &[Scene],
) -> R<Table> {
    let mut all = BTreeSet::new();
    for s in scenes {
        let v = view(*s, mask, fixed);
        if all.insert(v.clone()) {
            for a in ACT {
                for y in [28, 29] {
                    all.insert(append(&v, a, y));
                }
            }
        }
    }
    let mut map = Table::new();
    for n in [9 - mask.len(), 11 - mask.len()] {
        let xs = all
            .iter()
            .filter(|x| x.len() == n)
            .cloned()
            .collect::<Vec<_>>();
        for batch in xs.chunks(128) {
            let acts = m.choose_events(batch, CUE, &ACT, None)?;
            let views = batch.iter().map(|v| (v.as_slice(), 26)).collect::<Vec<_>>();
            // Independent readout, normalized only for scoring hypotheses.
            let z = m.motor_logits(&views, &[w.motor(0), w.motor(1), w.motor(2)])?;
            for ((v, action), scores) in batch.iter().zip(acts).zip(z) {
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut p = scores.iter().map(|x| (x - max).exp()).collect::<Vec<_>>();
                let norm = p.iter().sum::<f64>();
                for x in &mut p {
                    *x /= norm;
                }
                map.insert(v.clone(), Output { action, p });
            }
        }
    }
    Ok(map)
}
fn play(map: &Table, w: &Bench, v: &[u32], target: usize, a: u32, flip: bool) -> Value {
    match w.apply(a, target) {
        ResultOf::End(ok) => json!({"a":a,"ok":ok,"cost":0}),
        ResultOf::Reading(y) => {
            let b = &map[&append(v, a, if flip { 57 - y } else { y })];
            let result = w.apply(b.action, target);
            json!({"a":a,"y":y,"b":b.action,"p":b.p,"ok":matches!(result,ResultOf::End(true)),"cost":1+usize::from(matches!(result,ResultOf::Reading(_)))})
        }
    }
}
pub fn score(src: &Path, out: &Path, seed: u64, source: Option<&Path>) -> R<()> {
    let t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    let file = src.join(format!("fit-{seed}.json"));
    let mask: Vec<usize> = if file.exists() {
        let d: Value = serde_json::from_slice(&fs::read(file)?)?;
        assert_eq!(d["steps"], t.step_count());
        serde_json::from_value(d["mask"].clone())?
    } else {
        vec![]
    };
    let fixed = if let Some(dir) = source {
        let d: Value = serde_json::from_slice(&fs::read(dir.join(format!("fit-{seed}.json")))?)?;
        pattern(
            seed,
            &serde_json::from_value::<Vec<usize>>(d["found"].clone())?,
        )
    } else {
        vec![]
    };
    let w = Bench::new(seed);
    let mut records = vec![];
    for split in ["mix", "held", "novel", "shift"] {
        let scenes = cases(split);
        let map = table(&fixed, t.model(), &mask, &w, &scenes)?;
        for s in scenes {
            let v = view(s, &mask, &fixed);
            let state = &map[&v];
            let live = play(&map, &w, &v, s.target, state.action, false);
            let flipped = play(&map, &w, &v, s.target, state.action, true);
            let random = [3, 4, 5].map(|k| play(&map, &w, &v, s.target, w.motor(k), false));
            records.push(json!({"split":split,"s":s,"input":v,"p":state.p,"live":live,"flip":flipped,"random":random}));
        }
    }
    save(
        &out.join(format!("evidence-{seed}.json")),
        &json!({"seed":seed,"steps":t.step_count(),"mask":mask,"fixed":fixed,"effects":ACT.map(|a|w.effect(a)),"records":records}),
    )
}
#[test]
fn twin_truths_are_not_observable() {
    for s in cases("mix") {
        if s.left == s.right {
            continue;
        }
        let t = Scene {
            target: if s.target == s.left { s.right } else { s.left },
            ..s
        };
        assert_eq!(
            s.view() == t.view(),
            !s.visible || ![s.left, s.right].contains(&s.peer)
        );
    }
    assert!(cases("held").iter().all(|s| s.held()));
}
