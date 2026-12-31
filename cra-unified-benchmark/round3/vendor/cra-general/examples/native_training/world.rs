//! Hidden environment. Only support prefixes, their outcomes, and query
//! prefixes reach the model. The terminal labels stay on the scoring side.
use cra_general::{Result, lm::TokenBatch, rng::SplitMix64};

pub const V: usize = 30;
pub type Support = Vec<(TokenBatch, i64)>;
pub struct Episode {
    pub support: Support,
    pub queries: TokenBatch,
    pub labels: Vec<i64>,
}

fn alphabet(key: u64) -> [i64; V] {
    let mut rng = SplitMix64::new(key);
    let mut s = std::array::from_fn(|i| i as i64);
    for i in (1..V).rev() {
        s.swap(i, rng.next_u64() as usize % (i + 1));
    }
    s
}

// These two symbols are absent from the observations and targets.
// Delay the answer without adding a label, a padding token, or a new event.
impl Episode {
    pub fn delayed(mut self, key: u64, delay: usize) -> Result<Self> {
        if delay == 0 {
            return Ok(self);
        }
        let s = alphabet(key);
        let mut ids = vec![];
        for row in self.queries.ids.chunks_exact(4) {
            ids.extend_from_slice(row);
            ids.extend_from_slice(&s[28..28 + delay]);
        }
        self.queries = TokenBatch::from_i64(vec![self.labels.len(), 4 + delay], ids, None)?;
        Ok(self)
    }
}

fn event(xs: &[i64], y: i64) -> Result<(TokenBatch, i64)> {
    Ok((
        TokenBatch::from_i64(vec![1, xs.len()], xs.to_vec(), None)?,
        y,
    ))
}

const DEMO: [[usize; 4]; 5] = [
    [0, 1, 2, 3],
    [3, 0, 1, 2],
    [3, 0, 2, 1],
    [0, 3, 1, 2],
    [0, 3, 2, 1],
];
const TRAIN: [[usize; 4]; 4] = [[0, 1, 3, 2], [0, 2, 3, 1], [1, 0, 2, 3], [2, 0, 1, 3]];

// Reserve both polarities of each order, even when only one was demonstrated.
fn held_out() -> Vec<[usize; 4]> {
    let mut layouts = vec![];
    for i in 0..256 {
        let p = std::array::from_fn(|j| (i >> (2 * j)) & 3);
        if !(0..4).all(|k| p.contains(&k)) {
            continue;
        }
        let reverse = p.map(|x| match x {
            1 => 2,
            2 => 1,
            _ => x,
        });
        if [p, reverse]
            .iter()
            .all(|q| !DEMO.contains(q) && !TRAIN.contains(q))
        {
            layouts.push(p);
        }
    }
    assert_eq!(layouts.len(), 14);
    layouts
}

fn applies(p: &[usize; 4]) -> bool {
    p.iter().position(|&x| x == 1) < p.iter().position(|&x| x == 2)
}

// As in the discrete V7 reconstruction test, two base routes agree.
// Change both bijections across episodes. The alternative has opposite
// parity from the ordinary result, so every local decision matters.
pub fn world(key: u64, training: bool, counterfactual: bool) -> Result<Episode> {
    let s = alphabet(key);
    let mut rng = SplitMix64::new(key ^ 0x6212);
    let mut sample = || rng.next_u64() as usize % 8;
    let (a, b, c, d) = (sample() | 1, sample(), sample() | 1, sample() & 6);
    let mid = |i| 8 + (a * i + b) % 8;
    let alt = |i| s[(c * i + d + 2 * usize::from(counterfactual)) % 8];
    let base = |i| s[(i + 3) % 8];
    let mut support = Vec::new();
    for _ in 0..2 {
        for i in 0..8 {
            for (x, range, y) in [
                (i, 16..17, s[(i + 1) % 8]),
                (i, 17..19, s[(i + 2) % 8]),
                (i, 19..23, s[mid(i)]),
                (mid(i), 23..28, alt(i)),
            ] {
                let mut ids = vec![s[x]];
                ids.extend_from_slice(&s[range]);
                support.push(event(&ids, y)?);
            }
        }
    }
    let query = |i: usize, p: [usize; 4]| p.map(|j| [s[i], s[16], s[17], s[18]][j]);
    let label = |i, p: &[usize; 4]| if applies(p) { alt(i) } else { base(i) };
    for p in DEMO {
        let n = if p == DEMO[0] {
            4
        } else if applies(&p) {
            2
        } else {
            1
        };
        for i in 0..n {
            support.push(event(&query(i, p), label(i, &p))?);
        }
    }
    let mut ids = vec![];
    let mut labels = vec![];
    for p in if training { TRAIN.to_vec() } else { held_out() } {
        for i in 4..8 {
            ids.extend(query(i, p));
            labels.push(label(i, &p));
        }
    }
    Ok(Episode {
        support,
        queries: TokenBatch::from_i64(vec![labels.len(), 4], ids, None)?,
        labels,
    })
}

// Transfer to unfamiliar *partial* transitions, no demonstrations of
// composition. Both digit and operation codes are permuted for each world.
pub fn arithmetic(key: u64) -> Result<Episode> {
    let s = alphabet(key);
    let mut support = vec![];
    for _ in 0..2 {
        for i in 0..7 {
            support.push(event(&[s[i], s[8]], s[i + 1])?);
        }
        for i in 2..8 {
            support.push(event(&[s[i], s[9], s[10]], s[i - 2])?);
        }
    }
    let mut ids = vec![];
    let mut labels = vec![];
    for i in 1..=6 {
        ids.extend([s[i], s[8], s[9], s[10]]);
        labels.push(s[i - 1]);
        ids.extend([s[i + 1], s[9], s[10], s[8]]);
        labels.push(s[i]);
    }
    Ok(Episode {
        support,
        queries: TokenBatch::from_i64(vec![labels.len(), 4], ids, None)?,
        labels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_withholds_queries_and_paired_changes_are_balanced() -> Result<()> {
        for train in [true, false] {
            let a = world(43, train, false)?;
            let b = world(43, train, true)?;
            assert_eq!(a.support.len(), 74);
            assert_eq!(a.queries, b.queries);
            assert_eq!(a.labels.len(), if train { 16 } else { 56 });
            let changed = a
                .labels
                .iter()
                .zip(&b.labels)
                .filter(|(x, y)| x != y)
                .count();
            assert_eq!(2 * changed, a.labels.len());
            for row in a.queries.ids.chunks_exact(4) {
                assert!(a.support.iter().all(|(x, _)| x.ids != row));
            }
        }
        let seen = world(43, true, false)?;
        let held = world(43, false, false)?;
        for row in held.queries.ids.chunks_exact(4) {
            assert!(seen.queries.ids.chunks_exact(4).all(|x| x != row));
        }
        Ok(())
    }

    #[test]
    fn a_pause_adds_no_feedback_or_terminal_unit() -> Result<()> {
        let w = world(43, false, false)?;
        let mut m = super::super::fresh(101)?;
        for (input, y) in &w.support {
            m.observe(m.forward(input)?, *y)?;
        }
        let before = m.forward(&w.queries)?;
        let after = world(43, false, false)?.delayed(43, 2)?;
        assert_eq!(after.labels, w.labels);
        assert_eq!(after.support, w.support);
        let f = m.forward(&after.queries)?;
        for i in 0..w.labels.len() {
            assert_eq!(
                &before.logits().data()[i * 4 * V..(i + 1) * 4 * V],
                &f.logits().data()[i * 6 * V..(i * 6 + 4) * V]
            );
            assert!(f.circuit(i, 3).is_some());
            assert!(f.circuit(i, 4).is_none() && f.circuit(i, 5).is_none());
        }
        Ok(())
    }
}
