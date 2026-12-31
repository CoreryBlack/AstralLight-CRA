//! Bounded string transduction interface. No numeric labels or lesson records.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
pub type Code = (u8, bool, bool, bool);
pub fn mag(s: &str) -> &str {
    s.strip_prefix('-').unwrap_or(s)
}
pub fn align(s: &str, n: usize, reverse: bool) -> Option<Vec<u8>> {
    let s = mag(s);
    if s.is_empty() || s.len() > n || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut out = vec![0; n - s.len()];
    out.extend(s.bytes().map(|c| c - b'0'));
    if reverse {
        out.reverse();
    }
    Some(out)
}
pub fn format_output(mut ys: Vec<u8>, reverse: bool, negative: bool) -> String {
    if reverse {
        ys.reverse();
    }
    let s = ys
        .iter()
        .skip_while(|&&y| y == 0)
        .map(|c| (b'0' + c) as char)
        .collect::<String>();
    if s.is_empty() {
        "0".into()
    } else if negative {
        format!("-{s}")
    } else {
        s
    }
}
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Route {
    pub key: Code,
    pub channel: u8,
    pub reverse: bool,
    pub swap: bool,
    pub ends: Vec<u8>,
}
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Scheme {
    pub routes: Vec<Route>,
    pub sizes: Vec<u8>,
}
pub fn solve(
    scheme: &Scheme,
    a: &str,
    op: u8,
    b: &str,
    mut step: impl FnMut(u8, u8, u8, u8) -> Option<(u8, u8)>,
) -> Option<String> {
    let n = mag(a).len().max(mag(b).len()) + 1;
    let mut out = BTreeSet::new();
    for r in &scheme.routes {
        if r.key.0 != op || r.key.1 != a.starts_with('-') || r.key.2 != b.starts_with('-') {
            continue;
        }
        let x = align(a, n, r.reverse)?;
        let z = align(b, n, r.reverse)?;
        let mut state = 0;
        let mut answer = vec![];
        for i in 0..n {
            let (x, z) = if r.swap { (z[i], x[i]) } else { (x[i], z[i]) };
            let Some((symbol, new)) = step(r.channel, state, x, z) else {
                break;
            };
            answer.push(symbol);
            state = new;
        }
        if answer.len() == n && r.ends.contains(&state) {
            out.insert(format_output(answer, r.reverse, r.key.3));
        }
    }
    if out.len() == 1 {
        out.pop_first()
    } else {
        None
    }
}
