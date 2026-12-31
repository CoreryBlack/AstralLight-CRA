//! At evaluation there are no examples, cached answers, allowed operator pairs,
//! candidate numbers or gold prefixes. A single model chooses edits and emits text.
use super::{GeneralCraLm, R, WorkingMode, association, edit};
use cra_general::core::evolution::ReadMode;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Input {
    pub words: Vec<String>,
    pub mode: u32,
}
impl Input {
    pub fn plain(s: &str) -> Self {
        Self {
            words: edit::lex(s),
            mode: edit::MODE,
        }
    }
}
#[derive(Serialize, Deserialize, Debug, Default)]
pub struct Trace {
    // Query start, width, how many adjacent tokens were erased on each side, response.
    pub edits: Vec<(usize, usize, usize, usize, String)>,
    pub answer: Option<String>,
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

const TEXT: &[u8] = b"0123456789+-*/=";
const STOP: u32 = 15;
fn encode(s: &str) -> Vec<u32> {
    s.bytes()
        .map(|b| {
            TEXT.iter()
                .position(|&x| x == b)
                .map(|i| i as u32)
                .unwrap_or(match b {
                    b'^' => 16,
                    b'(' => 17,
                    b')' => 18,
                    b'.' => 19,
                    _ => 29,
                })
        })
        .collect()
}

// Retain the parent's codes, including the full competition from non-digits.
// The limit permits a signed i64 or an explicit ratio, with no oracle length.
pub fn emit(model: &GeneralCraLm, strings: &[String]) -> R<Vec<Option<String>>> {
    let mut tokens: Vec<_> = strings.iter().map(|x| encode(&format!("{x}="))).collect();
    let mut actual = vec![String::new(); strings.len()];
    let mut answers = vec![None; strings.len()];
    let mut live: Vec<usize> = (0..strings.len()).collect();
    for _ in 0..44 {
        if live.is_empty() {
            break;
        }
        let mut groups = BTreeMap::<usize, Vec<usize>>::new();
        for k in live.drain(..) {
            groups.entry(tokens[k].len()).or_default().push(k);
        }
        for ids in groups.values() {
            let rows: Vec<_> = ids.iter().map(|&k| tokens[k].as_slice()).collect();
            for (&k, (v, _)) in ids.iter().zip(logits(model, &rows)?) {
                if v == STOP {
                    if !actual[k].is_empty() {
                        answers[k] = Some(std::mem::take(&mut actual[k]));
                    }
                } else if let Some(&b) = TEXT.get(v as usize) {
                    actual[k].push(b as char);
                    tokens[k].push(v);
                    live.push(k);
                }
            }
        }
    }
    Ok(answers)
}

pub fn execute(m: &GeneralCraLm, inputs: &[Input]) -> R<Vec<Trace>> {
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
        for ((i, start, len, l, r), response) in pending.into_iter().zip(emit(m, &prompts)?) {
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
