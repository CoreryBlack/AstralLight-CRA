//! Same edit policy and fallback as method_learning/run.rs, now with an
//! additional response format for two signed decimal strings.
use super::{
    GeneralCraLm, R, WorkingMode, association, edit,
    raw::{self, Input, Trace},
    runtime::{MARKS, Runtime},
};
use cra_general::core::evolution::ReadMode;
use std::collections::{BTreeMap, BTreeSet};
pub fn pair(q: &str) -> Option<(&str, u8, &str)> {
    let (i, op) = q
        .bytes()
        .enumerate()
        .skip(1)
        .find(|(_, op)| MARKS.contains(op))?;
    let (x, y) = (&q[..i], &q[i + 1..]);
    for s in [x, y] {
        let t = s.strip_prefix('-').unwrap_or(s);
        if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
    }
    Some((x, op, y))
}
pub fn emit(m: &GeneralCraLm, rt: Option<&Runtime>, strings: &[String]) -> R<Vec<Option<String>>> {
    let Some(rt) = rt else {
        return raw::emit(m, strings);
    };
    let mut out = vec![None; strings.len()];
    let mut ids = vec![];
    let mut other = vec![];
    for (i, q) in strings.iter().enumerate() {
        if let Some((x, op, y)) = pair(q)
            && rt.scheme.routes.iter().any(|r| {
                r.key.0 == op && r.key.1 == x.starts_with('-') && r.key.2 == y.starts_with('-')
            })
        {
            out[i] = rt.emit(m, x, op, y)?;
        } else {
            ids.push(i);
            other.push(q.clone());
        }
    }
    for (i, y) in ids.into_iter().zip(raw::emit(m, &other)?) {
        out[i] = y;
    }
    Ok(out)
}
pub fn ask(path: &std::path::Path, s: &str) -> R<()> {
    let t = super::Trainer::load_checkpoint(path)?;
    let m = t.model();
    let rt = Runtime::online(m)?;
    let trace = if pair(s).is_some() {
        Trace {
            edits: vec![],
            answer: emit(m, Some(&rt), &[s.into()])?.pop().unwrap(),
        }
    } else {
        execute(m, Some(&rt), &[Input::plain(s)])?.pop().unwrap()
    };
    println!("{}", serde_json::to_string(&trace)?);
    Ok(())
}
fn logits(model: &GeneralCraLm, rows: &[&[u32]]) -> R<Vec<(u32, f64)>> {
    let mut out = vec![];
    for batch in rows.chunks(128) {
        let z = model.forward_events(
            &association::batch(batch)?,
            ReadMode::Full,
            WorkingMode::Learned,
        )?;
        for row in z.logits().data().chunks_exact(30) {
            let (k, &top) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            let logp = -row.iter().map(|x| (x - top).exp()).sum::<f64>().ln();
            out.push((k as u32, logp));
        }
    }
    Ok(out)
}

pub fn execute(m: &GeneralCraLm, rt: Option<&Runtime>, inputs: &[Input]) -> R<Vec<Trace>> {
    if rt.is_none() {
        return raw::execute(m, inputs);
    }
    let mut work = inputs.to_vec();
    let mut out: Vec<_> = inputs.iter().map(|_| Trace::default()).collect();
    let mut live: Vec<_> = (0..work.len()).collect();
    // Memoize only the network's classification of identical context windows.
    let mut actions = BTreeMap::new();
    while !live.is_empty() {
        let views: Vec<Vec<_>> = live
            .iter()
            .map(|&i| {
                let q = &work[i];
                (0..q.words.len())
                    .map(|j| edit::view(&q.words, j, q.mode))
                    .collect()
            })
            .collect();
        let keys = views
            .iter()
            .flatten()
            .filter(|w| !actions.contains_key(*w))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let rows: Vec<_> = keys.iter().map(Vec::as_slice).collect();
        let scores = logits(m, &rows)?;
        actions.extend(keys.into_iter().zip(scores));
        let mut pending = vec![];
        let mut prompts = vec![];
        for (i, row) in live.drain(..).zip(views) {
            let mut best = None;
            for (start, w) in row.iter().enumerate() {
                let (token, confidence) = actions[w];
                let Some((len, l, r)) = super::context::span(token) else {
                    continue;
                };
                if start >= l
                    && start + len + r <= row.len()
                    && best.is_none_or(|(_, _, _, _, s)| confidence > s)
                {
                    best = Some((start, len, l, r, confidence));
                }
            }
            if let Some((start, len, l, r, _)) = best {
                prompts.push(work[i].words[start..start + len].concat());
                pending.push((i, start, len, l, r));
            }
        }
        for ((i, start, len, l, r), response) in pending.into_iter().zip(emit(m, rt, &prompts)?) {
            if let Some(y) = response {
                let w = &mut work[i].words;
                w.splice(start - l..start + len + r, [y.clone()]);
                out[i].edits.push((start, len, l, r, y.clone()));
                if w.len() == 1 {
                    out[i].answer = Some(y);
                } else {
                    live.push(i);
                }
            }
        }
    }
    Ok(out)
}

#[test]
fn two_signed_runs_only() {
    assert_eq!(pair("-42--1"), Some(("-42", b'-', "-1")));
    for s in [
        "--1", "1//3", "2+3-4", "9/", "a+1", "1.3+2", "1+(-1)", "二+2",
    ] {
        assert!(pair(s).is_none());
    }
}
