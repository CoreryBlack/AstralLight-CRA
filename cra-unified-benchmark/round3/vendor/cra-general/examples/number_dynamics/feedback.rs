//! Isolated environment. Only entire responses cross this boundary.
//! Four opaque labels in the learner. No intermediate states or digit targets.
use super::induce::Episode;
use cra_general::rng::SplitMix64;
use std::collections::BTreeSet;
pub fn respond(a: i64, op: u8, b: i64) -> String {
    match op {
        b'+' => (a + b).to_string(),
        b'-' => (a - b).to_string(),
        b'*' => (a * b).to_string(),
        b'/' if b != 0 && a % b == 0 => (a / b).to_string(),
        b'/' if b != 0 => format!("{}/{}", a / b, a % b),
        _ => "?".into(),
    }
}
pub fn course() -> (Vec<Episode>, Vec<Episode>) {
    let mut r = SplitMix64::new(0x8a12_0010);
    let mut seen = BTreeSet::new();
    let mut fit = vec![];
    let mut check = vec![];
    // New numerical exercises have two four-digit magnitudes. No small
    // single-step probe or multi-step question is used as a training example.
    while seen.len() < 20000 {
        let x = 1000 + (r.next_u64() % 9000) as i64;
        let y = 1000 + (r.next_u64() % 9000) as i64;
        if !seen.insert((x, y)) {
            continue;
        }
        let to = if seen.len() <= 18000 {
            &mut fit
        } else {
            &mut check
        };
        for a in [x, -x] {
            for b in [y, -y] {
                for &op in b"+-*/" {
                    to.push(Episode::new(
                        a.to_string(),
                        op,
                        b.to_string(),
                        respond(a, op, b),
                    ));
                }
            }
        }
    }
    (fit, check)
}
