//! Random per-example symbol tables. No global dictionary or key-to-value
//! function exists. A query asks for one link or two linked facts.
//! Only the final byte is scored. All edges are explicitly in the prefix.
use super::data::{Kind, Split, shuffle};
use cra_general::{
    multimodal::Batch,
    rng::{SplitMix64, fnv1a64},
};

pub const VALUES: &[u8] = b"abcdefghijklmnop";
const KEYS: &[u8] = b"ABCDEFGHIJKLMNOP";
const PIVOTS: &[u8] = b"0123456789:;<=>?";

pub fn length(k: Kind, facts: usize) -> usize {
    if k == Kind::Compose {
        4 * facts + 1
    } else {
        2 * facts + 1
    }
}

fn fold(row: &[u8]) -> u64 {
    // All symbols above are ASCII. Partition by input alone so identical
    // observed episodes cannot occur on opposite sides of a split.
    fnv1a64(std::str::from_utf8(row).unwrap()) % 8
}

fn episode(kind: Kind, facts: usize, id: usize, split: Split, eval: Option<bool>) -> (Vec<u8>, u8) {
    let lane = match (eval, split) {
        (None, _) => 0,
        (_, Split::Dev) => 6,
        (_, Split::Confirm) => 7,
    };
    let mut rng = SplitMix64::new(
        (id as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ (lane << 52) ^ ((kind as u64) << 48),
    );
    let mut keys: Vec<usize> = (0..16).collect();
    let mut pivots = PIVOTS.to_vec();
    let mut edges = Vec::new();
    loop {
        shuffle(&mut keys, &mut rng);
        shuffle(&mut pivots, &mut rng);
        edges.clear();
        let target = rng.next_u64() as usize % facts;
        let mut answer = 0;
        for i in 0..facts {
            let j = keys[i];
            // The endpoint split holds out four values for every key.
            // Apply it to distractors too. Pivots are independent of it.
            let u = rng.next_u64() as usize;
            let shift = if eval == Some(true) {
                u % 4
            } else {
                4 + u % 12
            };
            let val = VALUES[(j + shift) % 16];
            if i == target {
                answer = val;
            }
            if kind == Kind::Compose {
                edges.push([KEYS[j], pivots[i]]);
                edges.push([pivots[i], val]);
            } else {
                edges.push([KEYS[j], val]);
            }
        }
        shuffle(&mut edges, &mut rng);
        let mut row: Vec<_> = edges.iter().flatten().copied().collect();
        row.push(KEYS[keys[target]]);
        let bucket = fold(&row);
        if (lane == 0 && bucket < 6) || (lane != 0 && bucket == lane) {
            return (row, answer);
        }
    }
}

pub fn batch(
    k: Kind,
    facts: usize,
    ids: &[usize],
    split: Split,
    eval: Option<bool>,
) -> (Batch, Vec<u8>) {
    let len = length(k, facts);
    let mut text = Vec::with_capacity(len * ids.len());
    let mut targets = Vec::with_capacity(ids.len());
    for &id in ids {
        let (row, answer) = episode(k, facts, id, split, eval);
        text.extend(row);
        targets.push(answer);
    }
    (
        Batch {
            size: ids.len(),
            patches: None,
            text,
            positions: vec![len - 1],
        },
        targets,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solve_by_visible_links_and_check_support_for_every_distractor() {
        for k in [Kind::Lookup, Kind::Compose] {
            for eval in [None, Some(false), Some(true)] {
                for split in [Split::Dev, Split::Confirm] {
                    for i in 0..96 {
                        let (r, a) = episode(k, 5, i, split, eval);
                        assert_eq!(r.len(), length(k, 5));
                        match (eval, split) {
                            (None, _) => assert!(fold(&r) < 6),
                            (_, Split::Dev) => assert_eq!(fold(&r), 6),
                            (_, Split::Confirm) => assert_eq!(fold(&r), 7),
                        }
                        let edges: std::collections::BTreeMap<u8, u8> =
                            r.chunks_exact(2).map(|x| (x[0], x[1])).collect();
                        assert_eq!(edges.len(), r.len() / 2);
                        for &key in edges.keys().filter(|&&b| KEYS.contains(&b)) {
                            let mut v = edges[&key];
                            if k == Kind::Compose {
                                v = edges[&v];
                            }
                            assert_eq!((v - b'a' + 16 - (key - b'A')) % 16 < 4, eval == Some(true));
                            if *r.last().unwrap() == key {
                                assert_eq!(v, a);
                            }
                        }
                    }
                }
            }
        }
    }
}
