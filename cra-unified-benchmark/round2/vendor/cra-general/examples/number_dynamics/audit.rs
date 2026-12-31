//! Fixed checkpoints only. Compare emitted edits to archived event positions
//! and results. Missing answers and unfinished steps stay in the denominator.
use super::{
    GeneralCraLm, Path, R, Trainer, Value, engine, json,
    paper::{self, Case},
    parent, retention,
    run::Trace,
    runtime::{self, Runtime},
    save, weights,
};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Default, Serialize)]
struct Counts {
    n: usize,
    answered: usize,
    correct: usize,
    full: usize,
    steps: usize,
    emitted: usize,
    correct_steps: usize,
    value_hits: usize,
    first: usize,
    head: usize,
    slot_hits: usize,
    slot_first: usize,
}
fn positions(c: &Case, t: &Trace) -> Vec<Option<usize>> {
    if !(c.requests_trace() || c.set.starts_with("sequence")) {
        return vec![];
    }
    // The School grader numbers even omitted operator signs. Reconstruct
    // their *positions* for scoring only, without changing the model input.
    let mut n = 0;
    let mut ids = vec![];
    let mut before = vec![];
    let atom = |s: &str| {
        s.starts_with(|c: char| c.is_ascii_digit()) || (s.starts_with('-') && s.len() > 1)
    };
    for (i, w) in c.input.words.iter().enumerate() {
        let boundary = i > 0
            && (atom(&c.input.words[i - 1]) || c.input.words[i - 1] == ")")
            && (atom(w) || w == "(");
        before.push(if boundary {
            n += 1;
            Some(n - 1)
        } else {
            None
        });
        ids.push(if matches!(w.as_str(), "+" | "-" | "*" | "/" | "^") {
            n += 1;
            Some(n - 1)
        } else {
            None
        });
    }
    assert_eq!(
        n,
        c.order.len(),
        "unmatched reference coordinates {:?}",
        c.input.words
    );
    let mut slots = vec![];
    for &(start, len, l, r, _) in &t.edits {
        let mut symbols = ids[start..start + len]
            .iter()
            .chain(&before[start + 1..start + len])
            .flatten();
        let pos = symbols.next().copied();
        slots.push(if symbols.next().is_none() { pos } else { None });
        ids.splice(start - l..start + len + r, [None]);
        before.drain(start - l + 1..start + len + r);
    }
    slots
}
impl Counts {
    fn record(&mut self, c: &Case, t: &Trace, slots: &[Option<usize>]) {
        self.n += 1;
        self.answered += usize::from(t.answer.is_some());
        let final_hit = t.answer.as_ref() == Some(&c.target);
        self.correct += usize::from(final_hit);
        let mut full = final_hit && t.edits.len() == c.steps.len();
        self.steps += c.steps.len();
        self.emitted += t.edits.len();
        if !c.steps.is_empty() {
            self.head += usize::from(slots.first() == Some(&Some(0)));
        }
        for (i, expected) in c.steps.iter().enumerate() {
            let value = t.edits.get(i).is_some_and(|e| e.4 == *expected);
            let slot = slots.get(i) == Some(&Some(c.order[i]));
            self.value_hits += usize::from(value);
            self.slot_hits += usize::from(slot);
            self.slot_first += usize::from(i == 0 && slot);
            self.correct_steps += usize::from(value && slot);
            self.first += usize::from(i == 0 && slot && value);
            full &= value && slot;
        }
        self.full += usize::from(full);
    }
}
pub fn evaluate(m: &GeneralCraLm, rt: Option<&Runtime>, cases: &[Case]) -> R<(Value, Value)> {
    let mut scores = BTreeMap::<String, Counts>::new();
    let mut log = vec![];
    for sequence in [false, true] {
        let tasks = cases
            .iter()
            .filter(|c| (c.requests_trace() || c.set.starts_with("sequence")) == sequence)
            .collect::<Vec<_>>();
        let traces = if sequence {
            engine::execute(
                m,
                rt,
                &tasks.iter().map(|c| c.input.clone()).collect::<Vec<_>>(),
            )?
        } else {
            engine::emit(
                m,
                rt,
                &tasks
                    .iter()
                    .map(|c| c.input.words.concat())
                    .collect::<Vec<_>>(),
            )?
            .into_iter()
            .map(|answer| Trace {
                edits: vec![],
                answer,
            })
            .collect()
        };
        for (c, t) in tasks.into_iter().zip(traces) {
            let slots = positions(c, &t);
            let mut keys = vec![c.set.clone(), format!("{}/{}", c.set, c.subgroup)];
            if c.set.starts_with("v4-")
                && let Some((_, op, _)) = engine::pair(&c.input.words.concat())
            {
                keys.push(format!("{}/op-{}", c.set, op as char));
            }
            if c.set == "v4-chain" {
                let symbols = c
                    .input
                    .words
                    .iter()
                    .filter(|s| s.len() == 1 && runtime::MARKS.contains(&s.as_bytes()[0]))
                    .cloned()
                    .collect::<String>();
                keys.push(format!("v4-operators/{symbols}"));
            }
            for key in keys {
                scores.entry(key).or_default().record(c, &t, &slots);
            }
            log.push(json!([t.answer, t.edits]));
        }
    }
    Ok((json!(scores), json!(log)))
}

use super::{feedback, induce, raw::Input};
use std::collections::BTreeSet;
fn extras(seed: u64, cases: &mut Vec<Case>) -> R<Value> {
    use cra_general::rng::SplitMix64;
    let (fit, hold) = feedback::course();
    let mut past = paper::prior(seed)?;
    let original = past.len();
    past.extend(fit.iter().chain(&hold).map(induce::Episode::prompt));
    assert_eq!(past.len(), original + fit.len() + hold.len());
    past.extend(
        super::context::lessons(seed)?
            .into_iter()
            .map(|(_, x, _, _)| x),
    );
    let mut overlap = BTreeMap::<String, usize>::new();
    for c in cases.iter() {
        if past.contains(&c.input.words.concat()) {
            *overlap.entry(c.set.clone()).or_default() += 1;
        }
    }
    // Unique signed pairs outside the numerical course and prior prompts.
    let mut rng = SplitMix64::new(0x831901 + seed);
    let mut draw = |d: u32| {
        let p = 10_i64.pow(d - 1);
        p + (rng.next_u64() % (9 * p) as u64) as i64
    };
    let mut used = BTreeSet::new();
    for d in [2, 3, 6, 8, 12, 16] {
        let mut i = 0;
        while i < 256 {
            let a = draw(d) * if i & 2 == 0 { 1 } else { -1 };
            let b = draw(d) * if i & 4 == 0 { 1 } else { -1 };
            let op = b"+-"[i % 2];
            let text = format!("{a}{}{b}", op as char);
            if past.contains(&text) || !used.insert(text.clone()) {
                continue;
            }
            cases.push(Case {
                set: "digits".into(),
                subgroup: d.to_string(),
                input: Input::plain(&text),
                target: feedback::respond(a, op, b),
                steps: vec![],
                order: vec![],
            });
            i += 1;
        }
    }
    for d in 5..=17 {
        let x = 10_i64.pow(d);
        for (a, b, op) in [
            (x - 1, 1, b'+'),
            (x, 1, b'-'),
            (1, x, b'-'),
            (-x, 1, b'+'),
            (x, x, b'-'),
        ] {
            let text = format!("{a}{}{b}", op as char);
            assert!(!past.contains(&text));
            cases.push(Case {
                set: "cascade".into(),
                subgroup: d.to_string(),
                input: Input::plain(&text),
                target: feedback::respond(a, op, b),
                steps: vec![],
                order: vec![],
            });
        }
    }
    for width in [2, 3, 5] {
        for i in 0..256 {
            let mut x = draw(8);
            let mut q = x.to_string();
            let mut steps = vec![];
            for j in 0..width {
                let op = b"+-"[(i >> j) & 1];
                let y = draw(8);
                let reply = feedback::respond(x, op, y);
                assert!(!past.contains(&format!("{x}{}{y}", op as char)));
                x = reply.parse()?;
                steps.push(reply);
                q.push(op as char);
                q.push_str(&y.to_string());
            }
            assert!(!past.contains(&q) && used.insert(q.clone()));
            cases.push(Case {
                set: "sequence".into(),
                subgroup: width.to_string(),
                input: Input::plain(&q),
                target: x.to_string(),
                steps,
                order: (0..width).collect(),
            });
        }
    }
    // Additional combinations reserved for the final comparison. Different
    // magnitude on each side, both operand orders, signs and four glyphs.
    let mut fresh = SplitMix64::new(seed ^ 0x95a4_cee1);
    for i in 0..1024 {
        let op = b"+-*/"[i % 4];
        let mut x = 10_000_000 + (fresh.next_u64() % 90_000_000) as i64;
        let mut y = 100 + (fresh.next_u64() % 900) as i64;
        if i & 4 != 0 {
            std::mem::swap(&mut x, &mut y);
        }
        if i & 8 != 0 {
            x = -x;
        }
        if i & 16 != 0 {
            y = -y;
        }
        let text = format!("{x}{}{y}", op as char);
        assert!(!past.contains(&text) && used.insert(text.clone()));
        cases.push(Case {
            set: "asymmetric".into(),
            subgroup: (op as char).to_string(),
            input: Input::plain(&text),
            target: feedback::respond(x, op, y),
            steps: vec![],
            order: vec![],
        });
    }
    Ok(
        json!({"prior":original,"course":fit.len()+hold.len(),"classroom_added":past.len()-original-fit.len()-hold.len(),"overlap":overlap}),
    )
}
pub fn check(dir: &Path, out: &Path, seed: u64) -> R<()> {
    let mut cases = paper::all(seed)?;
    let common = cases.len();
    let exposure = extras(seed, &mut cases)?;
    let mut summary = BTreeMap::new();
    let course: induce::Lesson =
        serde_json::from_slice(&std::fs::read(dir.join("course/lesson.json"))?)?;
    let probes = super::study::samples(&course);
    let headers = runtime::teach(&course.scheme);
    save(
        &out.join(format!("inputs-{seed}.json")),
        &json!(
            cases
                .iter()
                .map(|c| json!([c.set, c.subgroup, c.input, c.target, c.order, c.steps]))
                .collect::<Vec<_>>()
        ),
    )?;
    for (arm, prefix) in [
        ("compact", "compact/compact"),
        ("conserved", "conserved/conserved"),
        ("final", "final/final"),
        ("balanced", "balanced/balanced"),
        ("protected", "protected/protected"),
        ("parent", ""),
        ("refined", "refined/refined"),
        ("reset", "compact/compact"),
        ("raw", "compact/compact"),
        ("learn", "main/learn"),
        ("shuffle", "ctrl/shuffle"),
    ] {
        let t = Trainer::load_checkpoint(if prefix.is_empty() {
            parent(seed)
        } else {
            dir.join(format!("{prefix}-{seed}.ckpt"))
        })?;
        assert_eq!(weights(&t), 8478);
        let m = t.model();
        let hits = |rows: &[super::edit::Sample]| -> R<usize> {
            let y = runtime::next(m, &rows.iter().map(|x| x.0.clone()).collect::<Vec<_>>())?;
            Ok(y.iter().zip(rows).filter(|(a, r)| **a == r.1).count())
        };
        let stage1 = matches!(arm, "learn" | "shuffle");
        let rt = if matches!(arm, "parent" | "raw") {
            None
        } else {
            let scheme = if stage1 {
                let v = paper::json_file(
                    dir.join(format!("{prefix}-{seed}.json"))
                        .display()
                        .to_string(),
                )?;
                serde_json::from_value(v["scheme"].clone())?
            } else {
                runtime::decode(m)?
            };
            let mut rt = Runtime::load(m, scheme)?;
            if arm == "compact" {
                rt.verify(m)?;
            }
            rt.reset = arm == "reset";
            Some(rt)
        };
        let (scores, log) = evaluate(
            m,
            rt.as_ref(),
            if stage1 { &cases[common..] } else { &cases },
        )?;
        let mut retention = if matches!(
            arm,
            "parent" | "refined" | "protected" | "balanced" | "final" | "conserved" | "compact"
        ) {
            retention::check(m)?
        } else {
            Value::Null
        };
        if arm == "parent" {
            let old = paper::json_file(format!(
                "{}/cra-method-learning-v1/final/scores-{seed}.json",
                super::ROOT
            ))?;
            for (k, v) in old["lexical"]["scores"].as_object().unwrap() {
                assert_eq!(&scores[k], v, "{k}");
            }
            assert_eq!(retention, old["lexical"]["retention"]);
        }
        if !retention.is_null() {
            for gap in [8, 32] {
                retention[format!("fresh{gap}")] = new_worlds(m, gap, 0xac11_0000)?;
                retention[format!("reserved{gap}")] = new_worlds(m, gap, 0xaca2_0000)?;
            }
        }
        eprintln!(
            "{arm}-{seed} V4 {} school {} digits {} sequence {} history {} gap8 {} gap32 {}",
            scores["v4-chain"]["correct"],
            scores["school-expr"]["correct"],
            scores["digits"]["correct"],
            scores["sequence"]["full"],
            retention["history"]["correct"],
            retention["gap8"]["correct"],
            retention["gap32"]["correct"]
        );
        save(&out.join(format!("{arm}-{seed}-predictions.json")), &log)?;
        summary.insert(
            arm,
            json!({
               "probes":[hits(&probes)?,probes.len()],
               "headers":[hits(&headers)?,headers.len()],
               "scores":scores,"retention":retention,
               "steps":t.step_count(),"parameters":weights(&t)
            }),
        );
    }
    save(
        &out.join(format!("scores-{seed}.json")),
        &json!({"measures":summary,"exposure":exposure}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_edits_or_a_wrong_slot_do_not_earn_credit() {
        let c = Case {
            set: "sequence".into(),
            subgroup: "2".into(),
            input: Input::plain("1+2+1"),
            target: "4".into(),
            order: vec![0, 1],
            steps: vec!["3".into(), "4".into()],
        };
        let t = Trace {
            edits: vec![(2, 3, 0, 0, "3".into()), (0, 3, 0, 0, "4".into())],
            answer: Some("4".into()),
        };
        let mut scores = Counts::default();
        scores.record(&c, &t, &positions(&c, &t));
        scores.record(&c, &Trace::default(), &[]);
        assert_eq!(
            (
                scores.correct,
                scores.full,
                scores.steps,
                scores.correct_steps,
                scores.value_hits
            ),
            (1, 0, 4, 0, 2)
        );
    }
}

// Independent worlds reserved until the last training schedule was fixed.
// The same held-out orders and value-pair restriction as the V2 transfer test.
fn new_worlds(m: &GeneralCraLm, gap: usize, start: u64) -> R<Value> {
    use super::{WorkingMode, earlier};
    use cra_general::{core::evolution::ReadMode, rng::SplitMix64};
    let mut hits = vec![];
    for key in start..start + 24 {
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
        let f = copy.forward_events(&events, ReadMode::Full, WorkingMode::Learned)?;
        for (z, y) in f.logits().data().chunks_exact(30).zip(labels) {
            hits.push(usize::from(
                (0..30).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap() as i64 == y,
            ));
        }
    }
    Ok(json!({"n":hits.len(),"correct":hits.iter().sum::<usize>(),"hits":hits}))
}
