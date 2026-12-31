//! Paired evaluation only. The actor sees no action semantics, masks of
//! candidates or posterior scores. Evaluate all branches on frozen weights.
use super::{arena::*, *};
use cra_general::{core::evolution::ReadMode, lm::working::WorkingForward};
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
    scores: Vec<f64>,
    change: f64,
}
type Table = BTreeMap<Vec<u32>, Output>;
fn read(f: &WorkingForward, w: &Bench, n: usize, i: usize, t: usize) -> Output {
    let row = &f.logits().data()[i * n..(i + 1) * n];
    let action = ACT
        .into_iter()
        .max_by(|&a, &b| row[a as usize].total_cmp(&row[b as usize]))
        .unwrap();
    // Only the grader interprets the six scores after the decision.
    let scores = ACT.map(|a| row[a as usize]).to_vec();
    let mut p = (0..3).map(|k| row[w.motor(k) as usize]).collect::<Vec<_>>();
    let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let norm = p.iter().map(|x| (x - max).exp()).sum::<f64>();
    for x in &mut p {
        *x = (*x - max).exp() / norm;
    }
    let change = if let Some(a) = f.trace(t) {
        let b = f.trace(t - 1).unwrap();
        let len = a.shape()[1];
        (i * len..(i + 1) * len)
            .map(|j| (a.data()[j] - b.data()[j]).powi(2))
            .sum::<f64>()
            .sqrt()
    } else if let Some(a) = f.links(t) {
        let b = f.links(t - 1).unwrap();
        let len = a.shape()[1] * a.shape()[2];
        (i * len..(i + 1) * len)
            .map(|j| (a.data()[j] - b.data()[j]).powi(2))
            .sum::<f64>()
            .sqrt()
    } else {
        0.
    };
    Output {
        action,
        p,
        scores,
        change,
    }
}
fn table(m: &GeneralCraLm, w: &Bench, scenes: &[Scene], mode: WorkingMode) -> R<Table> {
    let all = scenes
        .iter()
        .map(|s| s.view())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let mut map = Table::new();
    let n = m.config().vocab_size;
    for batch in all.chunks(64) {
        let first = if matches!(mode, WorkingMode::HoldLocal(_)) {
            WorkingMode::LocalPlastic
        } else if matches!(mode, WorkingMode::HoldPlastic(_)) {
            WorkingMode::Plastic
        } else if matches!(mode, WorkingMode::FreezeLinks(_)) {
            WorkingMode::Linked
        } else {
            mode
        };
        let prefix = m.forward_events(&stream(m, batch)?, ReadMode::Full, first)?;
        for (i, x) in batch.iter().enumerate() {
            map.insert(x.clone(), read(&prefix, w, n, i, x.len() - 1));
        }
        // Fork from exactly the same state for the actual branch and blind controls.
        for a in ACT {
            for y in [28, 29] {
                let tail = vec![vec![a, y]; batch.len()];
                let f =
                    m.continue_events(&stream(m, &tail)?, ReadMode::Full, mode, Some(&prefix))?;
                for (i, x) in batch.iter().enumerate() {
                    map.insert(append(x, a, y), read(&f, w, n, i, 1));
                }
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
            json!({"a":a,"y":y,"b":b.action,"p":b.p,"scores":b.scores,"change":b.change,"ok":matches!(result,ResultOf::End(true)),"cost":1+usize::from(matches!(result,ResultOf::Reading(_)))})
        }
    }
}
pub fn score(src: &Path, out: &Path, seed: u64, mode: WorkingMode) -> R<()> {
    let t = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    score_model(t.model(), t.step_count(), out, seed, mode)
}
pub(super) fn score_model(
    m: &GeneralCraLm,
    steps: u64,
    out: &Path,
    seed: u64,
    mode: WorkingMode,
) -> R<()> {
    let w = Bench::new(seed);
    let mut records = vec![];
    for split in ["mix", "held", "novel", "shift"] {
        let scenes = cases(split);
        let map = table(m, &w, &scenes, mode)?;
        for s in scenes {
            let v = s.view();
            let state = &map[&v];
            let live = play(&map, &w, &v, s.target, state.action, false);
            let flipped = play(&map, &w, &v, s.target, state.action, true);
            let random = [3, 4, 5].map(|k| play(&map, &w, &v, s.target, w.motor(k), false));
            records.push(json!({"split":split,"s":s,"input":v,"p":state.p,"scores":state.scores,"change":state.change,"live":live,"flip":flipped,"random":random}));
        }
    }
    save(
        &out.join(format!("evidence-{seed}.json")),
        &json!({"seed":seed,"steps":steps,"mode":format!("{mode:?}"),"effects":ACT.map(|a|w.effect(a)),"records":records}),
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
