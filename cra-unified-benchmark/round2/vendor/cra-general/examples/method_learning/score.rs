//! Fixed checkpoints only. Compare emitted edits to archived event positions
//! and results. Missing answers and unfinished steps stay in the denominator.
use super::{
    GeneralCraLm, Path, R, Trainer, Value, json,
    paper::{self, Case},
    parent, retention,
    run::{self, Trace},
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
    if !c.requests_trace() {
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
pub fn evaluate(m: &GeneralCraLm, cases: &[Case]) -> R<(Value, Value)> {
    let mut scores = BTreeMap::<String, Counts>::new();
    let mut log = vec![];
    for sequence in [false, true] {
        let tasks = cases
            .iter()
            .filter(|c| c.requests_trace() == sequence)
            .collect::<Vec<_>>();
        let traces = if sequence {
            run::execute(
                m,
                &tasks.iter().map(|c| c.input.clone()).collect::<Vec<_>>(),
            )?
        } else {
            run::emit(
                m,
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
            for key in [c.set.clone(), format!("{}/{}", c.set, c.subgroup)] {
                scores.entry(key).or_default().record(c, &t, &slots);
            }
            log.push(json!([t.answer, t.edits]));
        }
    }
    Ok((json!(scores), json!(log)))
}
pub fn check(dir: &Path, out: &Path, seed: u64) -> R<()> {
    let cases = paper::all(seed)?;
    let mut summary = BTreeMap::new();
    let arms: &[&str] = if dir.join(format!("varied-{seed}.ckpt")).exists() {
        &super::context::FINAL
    } else if dir.join(format!("context-{seed}.ckpt")).exists() {
        &super::context::ARMS
    } else {
        &["induced", "replay", "scrambled", "parent"]
    };
    for &arm in arms {
        let t = Trainer::load_checkpoint(if arm == "parent" {
            parent(seed)
        } else {
            dir.join(format!("{arm}-{seed}.ckpt"))
        })?;
        assert_eq!(weights(&t), 8478);
        let (scores, log) = evaluate(t.model(), &cases)?;
        let retention = retention::check(t.model())?;
        eprintln!(
            "{arm}-{seed} V4 {} School {} history {} gap8 {}",
            scores["v4-chain"]["full"],
            scores["school-expr"]["full"],
            retention["history"]["correct"],
            retention["gap8"]["correct"]
        );
        save(&out.join(format!("{arm}-{seed}-predictions.json")), &log)?;
        summary.insert(
            arm,
            json!({"scores":scores,"retention":retention,"steps":t.step_count()}),
        );
    }
    save(&out.join(format!("scores-{seed}.json")), &json!(summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::Input;
    fn example(text: &str) -> Case {
        Case {
            set: "school-expr".into(),
            subgroup: "test".into(),
            input: Input::plain(text),
            target: "7".into(),
            steps: vec!["3".into(), "7".into()],
            order: vec![0, 1],
        }
    }
    #[test]
    fn the_right_answer_cannot_cover_an_incorrect_intermediate_result() {
        let case = example("1+2+4");
        let t = Trace {
            edits: vec![(0, 3, 0, 0, "8".into()), (0, 3, 0, 0, "7".into())],
            answer: Some("7".into()),
        };
        let mut s = Counts::default();
        s.record(&case, &t, &positions(&case, &t));
        assert_eq!((s.correct, s.full, s.correct_steps, s.steps), (1, 0, 1, 2));
        s.record(&case, &Trace::default(), &[]);
        assert_eq!((s.n, s.correct_steps, s.steps), (2, 1, 4));
    }
    #[test]
    fn equality_of_values_does_not_certify_the_order() {
        let c = example("1+2+4");
        let t = Trace {
            edits: vec![(2, 3, 0, 0, "3".into()), (0, 3, 0, 0, "7".into())],
            answer: Some("7".into()),
        };
        let mut s = Counts::default();
        s.record(&c, &t, &positions(&c, &t));
        assert_eq!(
            (s.correct, s.full, s.value_hits, s.correct_steps),
            (1, 0, 2, 0)
        );
    }
    #[test]
    fn implicit_position_is_only_added_by_the_grader() {
        let c = example("2(5+2)");
        let t = Trace {
            edits: vec![(2, 3, 1, 1, "7".into()), (0, 2, 0, 0, "14".into())],
            answer: Some("14".into()),
        };
        assert_eq!(positions(&c, &t), [Some(1), Some(0)]);
        assert_eq!(c.input.words.concat(), "2(5+2)");
    }
}
