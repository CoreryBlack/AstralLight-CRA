//! Only this environment knows the answers and the role of each event.
use cra_general::{
    Result,
    lm::{TokenBatch, working::EventBatch},
    rng::SplitMix64,
};

pub const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 2, 0],
    [2, 1, 0],
    [1, 0, 2],
    [2, 0, 1],
];
pub type Support = Vec<(TokenBatch, i64)>;
pub struct World {
    pub support: Support,
    pub events: TokenBatch,
    pub outcome: [usize; 8],
}
pub fn pick(r: &mut SplitMix64, n: usize) -> usize {
    r.next_u64() as usize % n
}
fn permutation(r: &mut SplitMix64) -> [usize; 8] {
    let mut a = std::array::from_fn(|i| i);
    for i in (1..8).rev() {
        a.swap(i, pick(r, i + 1));
    }
    a
}
fn pack(rows: &[Vec<i64>]) -> Result<TokenBatch> {
    let n = rows.len();
    let w = rows.iter().map(Vec::len).max().unwrap();
    let mut ids = vec![-1; n * w];
    for (i, r) in rows.iter().enumerate() {
        ids[i * w..i * w + r.len()].copy_from_slice(r);
    }
    let valid = cra_general::Mask::new(vec![n, w], ids.iter().map(|&v| v >= 0).collect())?;
    TokenBatch::from_i64(vec![n, w], ids, Some(valid))
}
impl World {
    pub fn new(key: u64) -> Result<Self> {
        Self::with_depth(key, false)
    }
    // Use the second relation one extra time, without new support.
    pub fn with_depth(key: u64, deeper: bool) -> Result<Self> {
        let mut r = SplitMix64::new(key);
        let a = permutation(&mut r);
        let b = permutation(&mut r);
        let outcome = std::array::from_fn(|i| if deeper { b[b[a[i]]] } else { b[a[i]] });
        let mut support = vec![];
        for _ in 0..2 {
            for i in 0..8 {
                for (input, label) in [
                    (vec![i as i64 + 8, 16], a[i]),
                    (vec![i as i64, 17, 18], b[i]),
                ] {
                    support.push((pack(&[input])?, label as i64));
                }
            }
        }
        let mut rows: Vec<_> = (8..16).map(|x| vec![x, 16, 17, 18]).collect();
        if deeper {
            for row in &mut rows {
                row.extend([17, 18]);
            }
        }
        rows.extend((19..30).map(|x| vec![x]));
        Ok(Self {
            outcome,
            support,
            events: pack(&rows)?,
        })
    }

    pub fn batch(&self, samples: &[Sample]) -> (EventBatch, Vec<i64>) {
        let steps = (0..samples[0].ids.len())
            .map(|t| samples.iter().map(|s| s.ids[t]).collect())
            .collect();
        let labels = samples.iter().map(|s| s.y as i64).collect();
        (
            EventBatch {
                events: self.events.clone(),
                steps,
            },
            labels,
        )
    }
}
#[derive(Clone)]
pub struct Sample {
    pub ids: Vec<u32>,
    pub y: usize,
}
pub fn apply(x: usize, op: usize) -> usize {
    (x + if op == 0 { 1 } else { 7 }) % 8
}
pub fn train(key: u64, batch: usize, paired: bool) -> Result<(World, EventBatch, Vec<i64>)> {
    let w = World::new(key)?;
    let mut r = SplitMix64::new(key ^ 0xbad5105);
    let gap = pick(&mut r, 4);
    let mut samples = vec![];
    for i in 0..batch {
        let order = ORDERS[pick(&mut r, 4)];
        let mut v = permutation(&mut r);
        while w.outcome[v[1]] == (w.outcome[v[0]] + 1) % 8 {
            v = permutation(&mut r);
        }
        let mut ids = vec![];
        for role in order {
            ids.extend([8 + role as u32, v[role] as u32]);
        }
        let cue = pick(&mut r, 2);
        let op = pick(&mut r, 2);
        let offset = pick(&mut r, gap + 1);
        for j in 0..=gap {
            ids.push(if j == offset {
                11 + cue as u32
            } else {
                15 + pick(&mut r, 4) as u32
            });
        }
        let y = if i % 5 == 0 {
            let k = pick(&mut r, 8);
            ids.push(k as u32);
            w.outcome[k]
        } else {
            ids.push(13 + op as u32);
            apply(w.outcome[v[cue]], op)
        };
        samples.push(Sample { ids, y });
    }
    if paired {
        // Replace half the reasoning rows with their preceding partner's
        // counterfactual. Same number of endpoints, still terminal CE only.
        for group in samples.chunks_exact_mut(5) {
            for i in [2, 4] {
                let mut other = group[i - 1].clone();
                let at = other
                    .ids
                    .iter()
                    .position(|x| matches!(*x, 11 | 12))
                    .unwrap();
                other.ids[at] = 23 - other.ids[at];
                let tag = other.ids[at] - 3;
                let pos = other.ids.iter().position(|&x| x == tag).unwrap() + 1;
                other.y = apply(
                    w.outcome[other.ids[pos] as usize],
                    *other.ids.last().unwrap() as usize - 13,
                );
                assert_ne!(other.y, group[i - 1].y);
                group[i] = other;
            }
        }
    }
    let (b, y) = w.batch(&samples);
    Ok((w, b, y))
}
