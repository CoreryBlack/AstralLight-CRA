//! A generic string editor. One classification at each possible start predicts
//! skip or a span width. No operator table, parser or numerical interpreter.
use super::{Example, GeneralCraLm, R, WorkingMode, generate};
use serde_json::{Value, json};
use std::collections::BTreeMap;
pub const SKIP: u32 = 20;
pub const MODE: u32 = 21;
pub(super) const PAD: u32 = 19;
const ATOM: u32 = 18;

pub fn lex(s: &str) -> Vec<String> {
    let mut out = vec![];
    let mut iter = s.char_indices().peekable();
    while let Some((i, c)) = iter.next() {
        if c.is_ascii_digit() || c.is_ascii_alphabetic() {
            while iter.peek().is_some_and(|(_, next)| {
                if c.is_ascii_digit() {
                    next.is_ascii_digit()
                } else {
                    next.is_ascii_alphabetic()
                }
            }) {
                iter.next();
            }
        }
        out.push(s[i..iter.peek().map_or(s.len(), |x| x.0)].to_owned());
    }
    out
}
pub fn view(words: &[String], i: usize, mode: u32) -> Vec<u32> {
    let mut x = vec![mode];
    for k in 0..7 {
        let token = (i + k).checked_sub(2).and_then(|j| words.get(j));
        x.push(match token {
            None => PAD,
            Some(s)
                if s.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '-') && s != "-" =>
            {
                ATOM
            }
            Some(s) => ["+", "-", "*", "/", "=", "^", "(", ")"]
                .iter()
                .position(|x| x == s)
                .map_or(29, |a| 10 + a as u32),
        });
    }
    x.push(28);
    x
}
pub type Sample = (Vec<u32>, i64);
pub fn windows(w: &[String], start: usize, width: usize, rows: &mut Vec<Sample>) {
    for i in 0..w.len() {
        rows.push((
            view(w, i, MODE),
            if i == start {
                (SKIP + width as u32) as i64
            } else {
                SKIP as i64
            },
        ));
    }
}

// Only observed and independently reproduced facts may support a path.
// Try every proper contiguous edit and check its continuation. Exclude ties.
pub fn paths(
    w: &[String],
    answer: &str,
    known: &BTreeMap<Vec<String>, String>,
) -> (usize, Vec<(usize, usize)>) {
    let mut tried = 0;
    let mut good = vec![];
    for i in 0..w.len() {
        for j in i + 1..=w.len() {
            if j - i == w.len() {
                continue;
            }
            if let Some(v) = known.get(&w[i..j]) {
                let mut updated = w.to_vec();
                updated.splice(i..j, [v.clone()]);
                if let Some(out) = known.get(&updated) {
                    tried += 1;
                    if out == answer {
                        good.push((i, j - i));
                    }
                }
            }
        }
    }
    (tried, good)
}
pub fn discover(m: &GeneralCraLm, old: &[Example]) -> R<(Vec<Sample>, Value)> {
    let inputs: Vec<_> = old.iter().map(|e| e.prompt.as_str()).collect();
    let preds = generate(m, &inputs, WorkingMode::Learned)?;
    let mut known = BTreeMap::new();
    for (e, y) in old.iter().zip(preds) {
        if e.answer == y {
            known.insert(lex(e.prompt.trim_end_matches('=')), y);
        }
    }
    let mut log = vec![];
    let mut rows = vec![];
    for (w, y) in &known {
        let (tried, good) = paths(w, y, &known);
        let chosen = match good.as_slice() {
            [] if tried == 0 => Some((0, w.len())),
            [one] => Some(*one),
            _ => None,
        };
        if let Some((i, n)) = chosen {
            if n > 1 && n < 10 {
                windows(w, i, n, &mut rows);
            }
        }
        log.push(json!({"input":w,"output":y,"evaluated":tried,"consistent":good,"chosen":chosen}));
    }
    Ok((rows, json!(log)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn indistinguishable_outcomes_leave_the_action_unresolved() {
        let w = lex("1+2+4");
        let facts = BTreeMap::from([
            (lex("1+2"), "3".into()),
            (lex("3+4"), "7".into()),
            (lex("2+4"), "6".into()),
            (lex("1+6"), "7".into()),
            (w.clone(), "7".into()),
        ]);
        assert_eq!(paths(&w, "7", &facts), (2, vec![(0, 3), (2, 3)]));
        assert_eq!(paths(&w, "8", &facts), (2, vec![]));
    }
    #[test]
    fn control_is_invariant_to_digit_values_and_lengths() {
        let a = lex("2+5+99");
        let b = lex("907+118+1");
        for i in 0..a.len() {
            assert_eq!(view(&a, i, MODE), view(&b, i, MODE));
        }
    }
}
